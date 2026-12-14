#!/usr/bin/env python3
"""Validate a locally supplied HydroRIVERS Africa source package.

This is a source gate only.  It never downloads data, edits the source, builds a
river centreline, or creates cross sections.  Detailed geometry checks are
limited to the ten planning envelopes retained by the river-recession package.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from osgeo import gdal, ogr, osr

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AOI = ROOT / "outputs" / "river_recession" / "vectors" / "spatial_scope_preview.gpkg"
DEFAULT_NILE_BASIN = ROOT / "data" / "gis" / "nile_basin.geojson"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "river_recession" / "qc"
DEFAULT_CSV = "hydrorivers_source_qc.csv"
DEFAULT_JSON = "hydrorivers_source_qc.json"

SUPPORTED_SUFFIXES = {".shp", ".gpkg", ".geojson", ".json"}
LINE_TYPES = {ogr.wkbLineString, ogr.wkbMultiLineString, ogr.wkbMultiCurve, ogr.wkbCurve}

# These fields are needed to preserve HydroRIVERS identity/topology, calculate
# source chainage, and keep major-network selection separate from tributaries.
REQUIRED_FIELDS = (
    "HYRIV_ID",
    "NEXT_DOWN",
    "MAIN_RIV",
    "LENGTH_KM",
    "DIST_DN_KM",
    "ORD_STRA",
    "UPLAND_SKM",
    "HYBAS_L12",
)
OPTIONAL_OFFICIAL_FIELDS = (
    "DIST_UP_KM",
    "CATCH_SKM",
    "ENDORHEIC",
    "DIS_AV_CMS",
    "ORD_CLAS",
    "ORD_FLOW",
)

EXPECTED_REACH_IDS = (
    "white_nile_jebel_aulia_to_khartoum",
    "blue_nile_upstream_khartoum",
    "khartoum_confluence",
    "main_nile_khartoum_to_shendi",
    "shendi_to_atbara",
    "atbara_confluence",
    "atbara_to_abu_hamad",
    "abu_hamad_to_merowe",
    "merowe_to_dongola",
    "dongola_to_wadi_halfa",
)

# These are checks against configured geographic zones, not names assigned to
# HydroRIVERS features.  HydroRIVERS v1.0 does not provide a dependable river-
# name attribute for this purpose.
NETWORK_COVERAGE_ZONES = {
    "white_nile_zone": ("white_nile_jebel_aulia_to_khartoum",),
    "blue_nile_zone": ("blue_nile_upstream_khartoum",),
    "main_nile_zones": (
        "khartoum_confluence",
        "main_nile_khartoum_to_shendi",
        "shendi_to_atbara",
        "atbara_to_abu_hamad",
        "abu_hamad_to_merowe",
        "merowe_to_dongola",
        "dongola_to_wadi_halfa",
    ),
    "atbara_confluence_zone": ("atbara_confluence",),
}

CSV_FIELDS = (
    "check_id",
    "category",
    "check",
    "status",
    "essential",
    "scope",
    "result",
    "details",
)


class ValidationInputError(ValueError):
    """Raised when a local input cannot be resolved safely."""


@dataclass(frozen=True)
class ResolvedSource:
    path: Path
    companion_files: tuple[Path, ...]


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _is_remote_reference(value: str) -> bool:
    lowered = value.strip().lower()
    return (
        "://" in lowered
        or lowered.startswith("/vsi")
        or lowered.startswith("vsicurl:")
        or lowered.startswith("s3:")
        or lowered.startswith("gs:")
    )


def _candidate_score(path: Path) -> tuple[int, str]:
    name = path.name.lower().replace("-", "_")
    score = 0
    score += 8 if "hydrorivers" in name else 0
    score += 4 if "v10" in name or "v1_0" in name else 0
    score += 3 if "_af" in name or "africa" in name else 0
    score += 1 if path.suffix.lower() == ".shp" else 0
    return score, name


def _shapefile_companions(path: Path) -> tuple[Path, ...]:
    stem = path.stem.lower()
    files = [
        candidate
        for candidate in path.parent.iterdir()
        if candidate.is_file() and candidate.name.lower().startswith(stem + ".")
    ]
    return tuple(sorted(files, key=lambda item: item.name.lower()))


def resolve_local_source(raw_input: str | os.PathLike[str]) -> ResolvedSource:
    """Resolve exactly one local supported vector dataset.

    Directories are supported for an unpacked official package.  Ambiguity is a
    validation failure rather than an implicit choice between conversions.
    """

    raw = os.fspath(raw_input)
    if _is_remote_reference(raw):
        raise ValidationInputError("REMOTE_INPUT_PROHIBITED: only a local directory or vector file is accepted")
    path = Path(raw)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        raise ValidationInputError(f"LOCAL_INPUT_NOT_FOUND: {path}")
    if path.is_dir():
        candidates = sorted(
            (
                item
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES
            ),
            key=lambda item: str(item).lower(),
        )
        if not candidates:
            raise ValidationInputError(f"NO_SUPPORTED_VECTOR_FOUND: {path}")
        if len(candidates) > 1:
            scored = sorted((_candidate_score(item), item) for item in candidates)
            best_score = scored[-1][0][0]
            best = [item for score, item in scored if score[0] == best_score]
            if best_score <= 0 or len(best) != 1:
                names = ", ".join(str(item.relative_to(path)) for item in candidates)
                raise ValidationInputError(f"AMBIGUOUS_VECTOR_PACKAGE: {names}")
            path = best[0]
        else:
            path = candidates[0]
    if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValidationInputError(
            "UNSUPPORTED_LOCAL_VECTOR: expected .shp, .gpkg, .geojson, or .json"
        )
    companions = _shapefile_companions(path) if path.suffix.lower() == ".shp" else (path,)
    return ResolvedSource(path=path, companion_files=companions)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_sha256(files: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    ordered = sorted(files, key=lambda item: item.name.lower())
    for path in ordered:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _flattened_geometry_type(layer: ogr.Layer) -> int:
    return ogr.GT_Flatten(layer.GetLayerDefn().GetGeomType())


def _line_layer_candidates(dataset: gdal.Dataset) -> list[ogr.Layer]:
    candidates: list[ogr.Layer] = []
    for index in range(dataset.GetLayerCount()):
        layer = dataset.GetLayerByIndex(index)
        if layer is not None and _flattened_geometry_type(layer) in LINE_TYPES:
            candidates.append(layer)
    return candidates


def select_line_layer(dataset: gdal.Dataset) -> ogr.Layer:
    candidates = _line_layer_candidates(dataset)
    if not candidates:
        if dataset.GetLayerCount() == 1:
            layer = dataset.GetLayerByIndex(0)
            if layer is not None:
                return layer
        raise ValidationInputError("NO_LINE_LAYER_FOUND")
    if len(candidates) == 1:
        return candidates[0]
    scored: list[tuple[tuple[int, str], ogr.Layer]] = []
    for layer in candidates:
        pseudo_path = Path(layer.GetName() + ".gpkg")
        scored.append((_candidate_score(pseudo_path), layer))
    best_score = max(score[0] for score, _ in scored)
    best = [layer for score, layer in scored if score[0] == best_score]
    if best_score <= 0 or len(best) != 1:
        names = ", ".join(layer.GetName() for layer in candidates)
        raise ValidationInputError(f"AMBIGUOUS_LINE_LAYERS: {names}")
    return best[0]


def _traditional_srs(srs: osr.SpatialReference | None) -> osr.SpatialReference | None:
    if srs is None:
        return None
    clone = srs.Clone()
    clone.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return clone


def _transform_geometry(
    geometry: ogr.Geometry,
    source_srs: osr.SpatialReference,
    target_srs: osr.SpatialReference,
) -> ogr.Geometry:
    result = geometry.Clone()
    source = _traditional_srs(source_srs)
    target = _traditional_srs(target_srs)
    if source is None or target is None:
        raise ValidationInputError("REFERENCE_CRS_UNAVAILABLE")
    if not bool(source.IsSame(target)):
        transform = osr.CoordinateTransformation(source, target)
        result.Transform(transform)
    result.AssignSpatialReference(target)
    return result


def _field_index(definition: ogr.FeatureDefn, requested: str) -> int:
    wanted = requested.upper()
    for index in range(definition.GetFieldCount()):
        if definition.GetFieldDefn(index).GetName().upper() == wanted:
            return index
    return -1


def load_reference_geometries(
    path: Path,
    target_srs: osr.SpatialReference,
    *,
    id_field: str | None = None,
    layer_name: str | None = None,
) -> tuple[dict[str, ogr.Geometry], dict[str, Any]]:
    dataset = gdal.OpenEx(str(path), gdal.OF_VECTOR | gdal.OF_READONLY)
    if dataset is None or dataset.GetLayerCount() == 0:
        raise ValidationInputError(f"REFERENCE_OPEN_FAILED: {path}")
    layer = dataset.GetLayerByName(layer_name) if layer_name else dataset.GetLayerByIndex(0)
    if layer is None:
        raise ValidationInputError(f"REFERENCE_LAYER_MISSING: {layer_name}")
    source_srs = layer.GetSpatialRef()
    if source_srs is None:
        raise ValidationInputError(f"REFERENCE_CRS_UNAVAILABLE: {path}")
    identifier_index = _field_index(layer.GetLayerDefn(), id_field) if id_field else -1
    if id_field and identifier_index < 0:
        raise ValidationInputError(f"REFERENCE_FIELD_MISSING: {id_field}")
    geometries: dict[str, ogr.Geometry] = {}
    layer.ResetReading()
    for ordinal, feature in enumerate(layer, start=1):
        geometry = feature.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            continue
        identifier = str(feature.GetField(identifier_index)) if identifier_index >= 0 else str(ordinal)
        if identifier in geometries:
            raise ValidationInputError(f"REFERENCE_DUPLICATE_ID: {identifier}")
        geometries[identifier] = _transform_geometry(geometry, source_srs, target_srs)
    metadata = {
        "path": str(path),
        "layer": layer.GetName(),
        "feature_count": len(geometries),
    }
    dataset = None
    return geometries, metadata


def _extent_polygon(extent: tuple[float, float, float, float]) -> ogr.Geometry:
    min_x, max_x, min_y, max_y = extent
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in (
        (min_x, min_y),
        (max_x, min_y),
        (max_x, max_y),
        (min_x, max_y),
        (min_x, min_y),
    ):
        ring.AddPoint_2D(x, y)
    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    return polygon


def _combined_extent(geometries: Iterable[ogr.Geometry]) -> tuple[float, float, float, float]:
    envelopes = [geometry.GetEnvelope() for geometry in geometries]
    if not envelopes:
        raise ValidationInputError("REFERENCE_GEOMETRIES_EMPTY")
    return (
        min(value[0] for value in envelopes),
        max(value[1] for value in envelopes),
        min(value[2] for value in envelopes),
        max(value[3] for value in envelopes),
    )


def _normalise_identifier(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _as_finite_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _largest_component_size(nodes: set[str], edges: list[tuple[str, str]]) -> int:
    if not nodes:
        return 0
    adjacency: dict[str, set[str]] = {node: set() for node in nodes}
    for left, right in edges:
        if left in adjacency and right in adjacency:
            adjacency[left].add(right)
            adjacency[right].add(left)
    largest = 0
    remaining = set(nodes)
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            unseen = adjacency[node] & remaining
            remaining.difference_update(unseen)
            stack.extend(unseen)
        largest = max(largest, size)
    return largest


def _source_file_metadata(source: ResolvedSource) -> dict[str, Any]:
    files = source.companion_files
    latest_mtime = max(path.stat().st_mtime for path in files)
    return {
        "input_path": str(source.path),
        "input_kind": source.path.suffix.lower().lstrip("."),
        "package_size_bytes": sum(path.stat().st_size for path in files),
        "package_sha256": package_sha256(files),
        "file_sha256": {path.name: sha256_file(path) for path in files},
        "received_or_modified_at": datetime.fromtimestamp(latest_mtime, UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "companion_files": [path.name for path in files],
        "expected_product": "HydroRIVERS Africa v1.0",
        "provider": "HydroSHEDS",
        "version_evidence": "filename_and_required_schema_must_be_reviewed",
        "license": "NOT_EMBEDDED_IN_VECTOR; retain official package/source documentation",
    }


def _add_check(
    checks: list[dict[str, Any]],
    check_id: str,
    category: str,
    check: str,
    status: str,
    *,
    essential: bool,
    scope: str,
    result: Any,
    details: Any = "",
) -> None:
    if status not in {"PASS", "WARN", "FAIL", "INFO"}:
        raise ValueError(status)
    checks.append(
        {
            "check_id": check_id,
            "category": category,
            "check": check,
            "status": status,
            "essential": essential,
            "scope": scope,
            "result": result,
            "details": details,
        }
    )


def _failed_report(
    check_id: str,
    message: str,
    *,
    source_input: str,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    _add_check(
        checks,
        check_id,
        "source",
        "local source resolution and open",
        "FAIL",
        essential=True,
        scope="source_package",
        result=message,
        details="No network access was attempted.",
    )
    return _finalise_report(checks, {"requested_input": source_input})


def _finalise_report(checks: list[dict[str, Any]], source: dict[str, Any]) -> dict[str, Any]:
    essential_failures = [row for row in checks if row["essential"] and row["status"] == "FAIL"]
    warnings = [row for row in checks if row["status"] == "WARN"]
    state = "SOURCE_VALIDATION_FAILED" if essential_failures else "SOURCE_VALIDATED"
    return {
        "status": state,
        "generated_at": utc_now(),
        "validation_scope": "local_source_and_configured_planning_envelopes_only",
        "network_access_attempted": False,
        "centerline_created": False,
        "cross_sections_created": False,
        "source": source,
        "summary": {
            "check_count": len(checks),
            "essential_failure_count": len(essential_failures),
            "warning_count": len(warnings),
            "centerline_processing_allowed": not essential_failures,
        },
        "checks": checks,
    }


def validate_source(
    source_input: str | os.PathLike[str],
    *,
    aoi_path: str | os.PathLike[str] = DEFAULT_AOI,
    nile_basin_path: str | os.PathLike[str] = DEFAULT_NILE_BASIN,
) -> dict[str, Any]:
    """Run source validation and return a serialisable QC report."""

    checks: list[dict[str, Any]] = []
    try:
        resolved = resolve_local_source(source_input)
    except (OSError, ValidationInputError) as exc:
        return _failed_report("HR-SRC-001", str(exc), source_input=os.fspath(source_input))

    source_meta = _source_file_metadata(resolved)
    _add_check(
        checks,
        "HR-SRC-001",
        "source",
        "local input resolved without network access",
        "PASS",
        essential=True,
        scope="source_package",
        result=str(resolved.path),
        details={"network_access_attempted": False},
    )

    if resolved.path.suffix.lower() == ".shp":
        companion_suffixes = {path.suffix.lower() for path in resolved.companion_files}
        missing_sidecars = sorted({".dbf", ".shx", ".prj"} - companion_suffixes)
        _add_check(
            checks,
            "HR-SRC-002",
            "source",
            "required Shapefile sidecars present",
            "FAIL" if missing_sidecars else "PASS",
            essential=True,
            scope="source_package",
            result="missing=" + ",".join(missing_sidecars) if missing_sidecars else "present",
            details={"companion_files": source_meta["companion_files"]},
        )

    gdal.ErrorReset()
    dataset = gdal.OpenEx(str(resolved.path), gdal.OF_VECTOR | gdal.OF_READONLY)
    if dataset is None:
        _add_check(
            checks,
            "HR-SRC-003",
            "source",
            "vector source opens read-only",
            "FAIL",
            essential=True,
            scope="source_package",
            result=gdal.GetLastErrorMsg() or "GDAL_OPEN_FAILED",
        )
        return _finalise_report(checks, source_meta)
    _add_check(
        checks,
        "HR-SRC-003",
        "source",
        "vector source opens read-only",
        "PASS",
        essential=True,
        scope="source_package",
        result=dataset.GetDriver().GetDescription(),
    )

    try:
        layer = select_line_layer(dataset)
    except ValidationInputError as exc:
        _add_check(
            checks,
            "HR-SRC-004",
            "source",
            "unambiguous line layer available",
            "FAIL",
            essential=True,
            scope="source_package",
            result=str(exc),
        )
        dataset = None
        return _finalise_report(checks, source_meta)

    source_meta["layer_name"] = layer.GetName()
    declared_geom_name = ogr.GeometryTypeToName(layer.GetLayerDefn().GetGeomType())
    source_meta["declared_geometry_type"] = declared_geom_name
    line_declared = _flattened_geometry_type(layer) in LINE_TYPES
    _add_check(
        checks,
        "HR-SRC-004",
        "source",
        "selected layer has line geometry",
        "PASS" if line_declared else "FAIL",
        essential=True,
        scope="source_layer",
        result=declared_geom_name,
    )

    source_srs = _traditional_srs(layer.GetSpatialRef())
    known_crs = source_srs is not None and source_srs.Validate() == ogr.OGRERR_NONE
    authority = ""
    if source_srs is not None:
        source_srs.AutoIdentifyEPSG()
        authority_name = source_srs.GetAuthorityName(None)
        authority_code = source_srs.GetAuthorityCode(None)
        authority = f"{authority_name}:{authority_code}" if authority_name and authority_code else "WKT_DEFINED"
        source_meta["crs_wkt"] = source_srs.ExportToWkt()
        source_meta["crs"] = authority
    _add_check(
        checks,
        "HR-CRS-001",
        "crs",
        "known and valid layer CRS",
        "PASS" if known_crs else "FAIL",
        essential=True,
        scope="source_layer",
        result=authority or "CRS_UNAVAILABLE_OR_INVALID",
    )

    feature_count = int(layer.GetFeatureCount(force=1))
    source_meta["feature_count"] = feature_count
    _add_check(
        checks,
        "HR-DATA-001",
        "content",
        "source layer is non-empty",
        "PASS" if feature_count > 0 else "FAIL",
        essential=True,
        scope="source_layer",
        result=feature_count,
    )

    definition = layer.GetLayerDefn()
    field_names = [definition.GetFieldDefn(index).GetName() for index in range(definition.GetFieldCount())]
    fields_by_upper = {name.upper(): name for name in field_names}
    source_meta["fields"] = field_names
    missing_required = sorted(field for field in REQUIRED_FIELDS if field not in fields_by_upper)
    missing_optional = sorted(field for field in OPTIONAL_OFFICIAL_FIELDS if field not in fields_by_upper)
    _add_check(
        checks,
        "HR-FLD-001",
        "schema",
        "required HydroRIVERS identity, topology, distance, and order fields",
        "FAIL" if missing_required else "PASS",
        essential=True,
        scope="source_layer",
        result="missing=" + ",".join(missing_required) if missing_required else "all_required_fields_present",
        details={"required": list(REQUIRED_FIELDS)},
    )
    _add_check(
        checks,
        "HR-FLD-002",
        "schema",
        "optional official HydroRIVERS fields recorded",
        "WARN" if missing_optional else "PASS",
        essential=False,
        scope="source_layer",
        result="missing=" + ",".join(missing_optional) if missing_optional else "all_optional_fields_present",
        details={"optional": list(OPTIONAL_OFFICIAL_FIELDS)},
    )

    id_index = _field_index(definition, "HYRIV_ID")
    next_index = _field_index(definition, "NEXT_DOWN")
    order_index = _field_index(definition, "ORD_STRA")
    upland_index = _field_index(definition, "UPLAND_SKM")

    # Source-wide integrity is checked once before spatial filtering.  This is a
    # streaming validation pass only; it writes no Africa-wide derivative.
    global_empty_count = 0
    global_invalid_count = 0
    global_non_line_count = 0
    global_null_id_count = 0
    global_ids: set[str] = set()
    global_duplicate_ids: set[str] = set()
    global_geometry_hashes: set[bytes] = set()
    global_duplicate_geometry_count = 0
    layer.SetSpatialFilter(None)
    layer.ResetReading()
    for feature in layer:
        geometry = feature.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            global_empty_count += 1
        elif not bool(geometry.IsValid()):
            global_invalid_count += 1
        elif ogr.GT_Flatten(geometry.GetGeometryType()) not in LINE_TYPES:
            global_non_line_count += 1
        else:
            normalised = geometry.Normalize()
            digest = hashlib.sha256(bytes(normalised.ExportToWkb())).digest()
            if digest in global_geometry_hashes:
                global_duplicate_geometry_count += 1
            else:
                global_geometry_hashes.add(digest)
        identifier = _normalise_identifier(feature.GetField(id_index)) if id_index >= 0 else ""
        if not identifier:
            global_null_id_count += 1
        elif identifier in global_ids:
            global_duplicate_ids.add(identifier)
        else:
            global_ids.add(identifier)
    layer.ResetReading()
    _add_check(
        checks,
        "HR-GEO-000",
        "geometry",
        "source-wide geometries are non-empty, valid lines",
        "PASS"
        if not (global_empty_count or global_invalid_count or global_non_line_count)
        else "FAIL",
        essential=True,
        scope="source_layer_streaming_validation",
        result={
            "feature_count": feature_count,
            "empty": global_empty_count,
            "invalid": global_invalid_count,
            "non_line": global_non_line_count,
        },
        details="No source geometry is repaired or rewritten by this validator.",
    )
    _add_check(
        checks,
        "HR-GEO-002",
        "geometry",
        "no source-wide duplicate feature identifiers or exact geometries",
        "PASS"
        if not global_duplicate_ids
        and global_duplicate_geometry_count == 0
        and global_null_id_count == 0
        else "FAIL",
        essential=True,
        scope="source_layer_streaming_validation",
        result={
            "null_hyriv_id": global_null_id_count,
            "duplicate_hyriv_id_count": len(global_duplicate_ids),
            "duplicate_exact_geometry_count": global_duplicate_geometry_count,
        },
        details={"duplicate_hyriv_id_sample": sorted(global_duplicate_ids)[:20]},
    )
    del global_ids, global_duplicate_ids, global_geometry_hashes

    if not known_crs or feature_count <= 0:
        dataset = None
        return _finalise_report(checks, source_meta)

    try:
        aoi_geometries, aoi_meta = load_reference_geometries(
            Path(aoi_path).resolve(),
            source_srs,
            id_field="reach_id",
            layer_name="study_aoi_preview",
        )
    except (RuntimeError, ValidationInputError) as exc:
        _add_check(
            checks,
            "HR-AOI-001",
            "reference",
            "ten planning envelopes open with identifiers and CRS",
            "FAIL",
            essential=True,
            scope="planning_envelopes",
            result=str(exc),
        )
        dataset = None
        return _finalise_report(checks, source_meta)

    actual_ids = set(aoi_geometries)
    missing_aoi_ids = sorted(set(EXPECTED_REACH_IDS) - actual_ids)
    extra_aoi_ids = sorted(actual_ids - set(EXPECTED_REACH_IDS))
    aoi_ok = len(aoi_geometries) == 10 and not missing_aoi_ids and not extra_aoi_ids
    _add_check(
        checks,
        "HR-AOI-001",
        "reference",
        "ten planning envelopes open with expected reach identifiers",
        "PASS" if aoi_ok else "FAIL",
        essential=True,
        scope="planning_envelopes",
        result=len(aoi_geometries),
        details={"missing_reach_ids": missing_aoi_ids, "extra_reach_ids": extra_aoi_ids, **aoi_meta},
    )
    if not aoi_ok:
        dataset = None
        return _finalise_report(checks, source_meta)

    try:
        nile_geometries, nile_meta = load_reference_geometries(
            Path(nile_basin_path).resolve(), source_srs
        )
    except (RuntimeError, ValidationInputError) as exc:
        _add_check(
            checks,
            "HR-NILE-001",
            "reference",
            "documented Nile basin reference opens",
            "FAIL",
            essential=True,
            scope="nile_basin_reference",
            result=str(exc),
        )
        dataset = None
        return _finalise_report(checks, source_meta)
    _add_check(
        checks,
        "HR-NILE-001",
        "reference",
        "documented Nile basin reference opens",
        "PASS" if nile_geometries else "FAIL",
        essential=True,
        scope="nile_basin_reference",
        result=len(nile_geometries),
        details=nile_meta,
    )

    extent = layer.GetExtent(force=1)
    source_meta["extent"] = {
        "min_x": extent[0],
        "max_x": extent[1],
        "min_y": extent[2],
        "max_y": extent[3],
    }
    source_extent = _extent_polygon(extent)
    nile_extent_intersection = any(source_extent.Intersects(geometry) for geometry in nile_geometries.values())
    _add_check(
        checks,
        "HR-NILE-002",
        "coverage",
        "source extent intersects documented Nile basin reference",
        "PASS" if nile_extent_intersection else "FAIL",
        essential=True,
        scope="source_extent",
        result=nile_extent_intersection,
        details="This is an extent/reference check; named rivers are not inferred from source attributes.",
    )

    aoi_extent = _combined_extent(aoi_geometries.values())
    # OGR geometries expose envelopes as (min_x, max_x, min_y, max_y), while
    # SetSpatialFilterRect expects (min_x, min_y, max_x, max_y).
    layer.SetSpatialFilterRect(aoi_extent[0], aoi_extent[2], aoi_extent[1], aoi_extent[3])
    layer.ResetReading()

    reach_counts = {reach_id: 0 for reach_id in EXPECTED_REACH_IDS}
    relevant_count = 0
    empty_count = 0
    invalid_count = 0
    non_line_count = 0
    ids_seen: set[str] = set()
    next_by_id: dict[str, str] = {}
    order_values: list[float] = []
    upland_values: list[float] = []
    nile_line_count = 0
    nile_reach_counts = {reach_id: 0 for reach_id in EXPECTED_REACH_IDS}

    for feature in layer:
        geometry = feature.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            empty_count += 1
            continue
        memberships = [
            reach_id for reach_id, envelope in aoi_geometries.items() if geometry.Intersects(envelope)
        ]
        if not memberships:
            continue
        relevant_count += 1
        for reach_id in memberships:
            reach_counts[reach_id] += 1
        if not bool(geometry.IsValid()):
            invalid_count += 1
            continue
        if ogr.GT_Flatten(geometry.GetGeometryType()) not in LINE_TYPES:
            non_line_count += 1
            continue
        if any(geometry.Intersects(nile) for nile in nile_geometries.values()):
            nile_line_count += 1
            for reach_id in memberships:
                nile_reach_counts[reach_id] += 1

        identifier = _normalise_identifier(feature.GetField(id_index)) if id_index >= 0 else ""
        if identifier and identifier not in ids_seen:
            ids_seen.add(identifier)
            next_by_id[identifier] = (
                _normalise_identifier(feature.GetField(next_index)) if next_index >= 0 else ""
            )

        order = _as_finite_number(feature.GetField(order_index)) if order_index >= 0 else None
        upland = _as_finite_number(feature.GetField(upland_index)) if upland_index >= 0 else None
        if order is not None and order > 0:
            order_values.append(order)
        if upland is not None and upland >= 0:
            upland_values.append(upland)

    layer.SetSpatialFilter(None)
    layer.ResetReading()

    _add_check(
        checks,
        "HR-GEO-001",
        "geometry",
        "relevant geometries are non-empty, valid lines",
        "PASS" if relevant_count > 0 and not (invalid_count or non_line_count) else "FAIL",
        essential=True,
        scope="ten_planning_envelopes",
        result={
            "relevant_features": relevant_count,
            "empty_in_spatial_query": empty_count,
            "invalid": invalid_count,
            "non_line": non_line_count,
        },
        details="Invalid geometries are reported and never repaired by this validator.",
    )
    missing_coverage = [reach_id for reach_id, count in reach_counts.items() if count == 0]
    _add_check(
        checks,
        "HR-COV-001",
        "coverage",
        "line features intersect all ten planning envelopes",
        "PASS" if not missing_coverage else "FAIL",
        essential=True,
        scope="ten_planning_envelopes",
        result=reach_counts,
        details={"missing_reaches": missing_coverage},
    )
    _add_check(
        checks,
        "HR-NILE-003",
        "coverage",
        "line features in every planning envelope intersect documented Nile basin geometry",
        "PASS" if all(count > 0 for count in nile_reach_counts.values()) else "FAIL",
        essential=True,
        scope="ten_planning_envelopes_and_nile_basin_reference",
        result={"total_relevant_lines": nile_line_count, "by_reach": nile_reach_counts},
    )

    for ordinal, (zone, reach_ids) in enumerate(NETWORK_COVERAGE_ZONES.items(), start=1):
        counts = {reach_id: reach_counts.get(reach_id, 0) for reach_id in reach_ids}
        zone_ok = all(value > 0 for value in counts.values())
        _add_check(
            checks,
            f"HR-NET-{ordinal:03d}",
            "network",
            f"broad line-network presence in configured {zone}",
            "PASS" if zone_ok else "FAIL",
            essential=True,
            scope="configured_planning_zones",
            result=counts,
            details=(
                "Coverage proxy only. No river name is invented or assigned to a HydroRIVERS feature; "
                "topology-based identity remains a centreline-build task."
            ),
        )

    internal_edges = [
        (identifier, downstream)
        for identifier, downstream in next_by_id.items()
        if downstream and downstream not in {"0", "-1"} and downstream in ids_seen
    ]
    largest_component = _largest_component_size(ids_seen, internal_edges)
    internal_ratio = len(internal_edges) / max(len(ids_seen), 1)
    connectivity_ok = len(ids_seen) <= 1 or (len(internal_edges) > 0 and internal_ratio >= 0.01)
    _add_check(
        checks,
        "HR-NET-005",
        "network",
        "reasonable local NEXT_DOWN connectivity is present",
        "PASS" if connectivity_ok else "FAIL",
        essential=True,
        scope="ten_planning_envelopes",
        result={
            "unique_ids": len(ids_seen),
            "internal_next_down_links": len(internal_edges),
            "internal_link_ratio": round(internal_ratio, 6),
            "largest_local_component": largest_component,
        },
        details=(
            "Links exiting the planning envelopes are retained as unresolved external references and are not failures."
        ),
    )

    order_fraction = len(order_values) / max(relevant_count, 1)
    upland_fraction = len(upland_values) / max(relevant_count, 1)
    selection_ok = relevant_count > 0 and order_fraction >= 0.95 and upland_fraction >= 0.95
    _add_check(
        checks,
        "HR-NET-006",
        "network",
        "numeric stream-order and upstream-area fields support later major-network filtering",
        "PASS" if selection_ok else "FAIL",
        essential=True,
        scope="ten_planning_envelopes",
        result={
            "ord_stra_valid_fraction": round(order_fraction, 6),
            "upland_skm_valid_fraction": round(upland_fraction, 6),
            "ord_stra_min": min(order_values) if order_values else None,
            "ord_stra_max": max(order_values) if order_values else None,
        },
        details=(
            "The validator does not classify or select a main stem. The later builder must use topology/order "
            "and must not treat every tributary as a study reach."
        ),
    )

    _add_check(
        checks,
        "HR-SCOPE-001",
        "scope",
        "detailed checks are bounded to the configured study envelopes",
        "PASS",
        essential=True,
        scope="validator_execution",
        result={"source_feature_count": feature_count, "detailed_feature_count": relevant_count},
        details=(
            "No Africa-wide derivative was written. Later processing must clip/buffer the approved reaches before "
            "centreline construction."
        ),
    )

    dataset = None
    return _finalise_report(checks, source_meta)


def _serialise_csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, bool)) or value is None:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / DEFAULT_CSV
    json_path = output_dir / DEFAULT_JSON
    csv_tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    json_tmp = json_path.with_suffix(json_path.suffix + ".tmp")
    with csv_tmp.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for check in report["checks"]:
            writer.writerow({field: _serialise_csv_value(check.get(field, "")) for field in CSV_FIELDS})
    with json_tmp.open("w", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
        target.write("\n")
    os.replace(csv_tmp, csv_path)
    os.replace(json_tmp, json_path)
    return csv_path, json_path


def check_report_outputs(report: dict[str, Any], csv_path: Path, json_path: Path) -> None:
    with json_path.open(encoding="utf-8") as source:
        stored = json.load(source)
    with csv_path.open(encoding="utf-8", newline="") as source:
        csv_rows = list(csv.DictReader(source))
    if stored.get("status") != report.get("status"):
        raise ValidationInputError("QC_JSON_STATUS_MISMATCH")
    if len(csv_rows) != len(report.get("checks", [])):
        raise ValidationInputError("QC_CSV_CHECK_COUNT_MISMATCH")
    if [row.get("check_id") for row in csv_rows] != [row.get("check_id") for row in report["checks"]]:
        raise ValidationInputError("QC_CSV_CHECK_ORDER_MISMATCH")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a local HydroRIVERS Africa v1.0 package without network access."
    )
    parser.add_argument("--input", required=True, help="Local directory, Shapefile, GeoPackage, or GeoJSON.")
    parser.add_argument("--check", action="store_true", help="Verify the emitted CSV/JSON after validation.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and describe the local plan; write nothing.")
    parser.add_argument("--aoi", default=str(DEFAULT_AOI), help="Planning-envelope vector used for validation.")
    parser.add_argument("--nile-basin", default=str(DEFAULT_NILE_BASIN), help="Documented Nile-basin reference.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="QC report directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        try:
            source = resolve_local_source(args.input)
            result = {
                "status": "DRY_RUN",
                "network_access_attempted": False,
                "resolved_input": str(source.path),
                "aoi": str(Path(args.aoi).resolve()),
                "nile_basin": str(Path(args.nile_basin).resolve()),
                "planned_outputs": [
                    str(Path(args.output_dir).resolve() / DEFAULT_CSV),
                    str(Path(args.output_dir).resolve() / DEFAULT_JSON),
                ],
                "planned_actions": [
                    "open source read-only",
                    "validate schema/CRS/geometries within planning envelopes",
                    "write QC reports",
                ],
                "prohibited_actions": ["network access", "source mutation", "centerline generation"],
            }
            print(json.dumps(result, ensure_ascii=False))
            return 0
        except (OSError, ValidationInputError) as exc:
            print(json.dumps({"status": "SOURCE_VALIDATION_FAILED", "error": str(exc)}, ensure_ascii=False))
            return 2

    report = validate_source(args.input, aoi_path=args.aoi, nile_basin_path=args.nile_basin)
    csv_path, json_path = write_report(report, Path(args.output_dir).resolve())
    try:
        if args.check:
            check_report_outputs(report, csv_path, json_path)
    except (OSError, ValidationInputError, json.JSONDecodeError) as exc:
        print(
            json.dumps(
                {"status": "SOURCE_VALIDATION_FAILED", "error": str(exc)}, ensure_ascii=False
            )
        )
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "essential_failure_count": report["summary"]["essential_failure_count"],
                "outputs": [str(csv_path), str(json_path)],
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "SOURCE_VALIDATED" else 2


if __name__ == "__main__":
    sys.exit(main())
