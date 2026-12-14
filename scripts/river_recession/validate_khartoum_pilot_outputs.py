#!/usr/bin/env python3
"""Offline QC and phase records for the Khartoum area-only Pilot.

The command validates materialized June 2026 masks, lineage metadata, metrics,
comparisons, and task-log checksums without importing or initializing Earth
Engine.  It writes a machine-readable QC report and a separate fail-closed gate
for the June 2025 tranche.  After that tranche is executed, ``stage=previous``
checks its six current-period COGs and records QC completion without opening a
later-period gate.  Automated QC cannot approve visual checks for wet sand,
turbidity, urban edges, bridges, or threshold behaviour; those require a small,
explicit review record.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "river_recession" / "pilot"
AOI_ID = "khartoum_confluence"
AOI_BBOX_WGS84 = (32.44, 15.54, 32.66, 15.73)
PERIOD_ID = "2026_06"
PERIOD_START = "2026-06-01"
PERIOD_END_EXCLUSIVE = "2026-07-01"
NEXT_PERIOD_ID = "2025_06"
PREVIOUS_PERIOD_ID = "2025_06"
PREVIOUS_PERIOD_START = "2025-06-01"
PREVIOUS_PERIOD_END_EXCLUSIVE = "2025-07-01"
OUTPUT_CRS_EPSG = 32636
ALLOWED_CLASSES = {0, 1, 255}
MANUAL_REVIEW_ITEMS = (
    "threshold_behavior",
    "wet_sand",
    "turbidity",
    "urban_edges",
    "bridges",
)
CANARY_MANUAL_REVIEW_ITEMS = (
    "canary_mask_visual_integrity",
    "s1_threshold_behavior",
)
PREVIOUS_MANUAL_REVIEW_ITEMS = (
    "threshold_behavior",
    "sensor_mask_alignment",
    "wet_sand",
    "turbidity",
    "urban_edges",
    "bridges",
)
STAGES = ("canary", "full", "previous")
DEFAULT_CANARY_MANIFEST_NAME = "khartoum_area_pilot_june_2026_first_output_run.json"
DEFAULT_REMAINDER_MANIFEST_NAME = "khartoum_area_pilot_june_2026_remainder_run.json"
DEFAULT_PREVIOUS_MANIFEST_NAME = "khartoum_area_pilot_june_2025_after_2026_qc_run.json"
CANARY_PREVIEW_METHODS = {
    "VV_MEDIAN_BACKSCATTER_PREVIEW",
}
FULL_PREVIEW_METHODS = CANARY_PREVIEW_METHODS | {
    "SR_HARMONIZED_RGB_QC",
    "MNDWI_PREVIEW",
    "AWEI_SH_PREVIEW",
}

# (sensor, method, artifact type, scale metres, logical key)
REQUIRED_ARTIFACTS = (
    ("Sentinel-1", "VV_OTSU_PER_AOI_PRIMARY_ORBIT", "water_mask", 10, "s1_water"),
    ("Sentinel-1", "VV_VALID_DATA_PRIMARY_ORBIT", "valid_mask", 10, "s1_valid"),
    ("Sentinel-2", "SCL_QA60_MNDWI_THRESHOLD_0", "water_mask", 20, "s2_mndwi"),
    ("Sentinel-2", "SCL_QA60_AWEI_SH_THRESHOLD_0", "water_mask", 20, "s2_awei"),
    ("Sentinel-2", "SCL_QA60_VALID", "valid_mask", 20, "s2_valid"),
    ("Sentinel-2", "MNDWI_VS_AWEI_SH_XOR", "disagreement_mask", 20, "s2_disagreement"),
    ("JRC-GSW", "JRC_ALL_MONTH_MAXIMUM_WATER_1984_2021", "water_mask", 30, "jrc_envelope"),
    ("JRC-GSW", "JRC_JUNE_OCCURRENCE_GTE_0_5", "water_mask", 30, "jrc_june"),
    ("JRC-GSW", "JRC_JUNE_VALID_ANY_1984_2021", "valid_mask", 30, "jrc_valid"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, check_id: str, passed: bool, message: str, **context: Any) -> None:
        self.items.append({
            "check_id": check_id,
            "status": "PASS" if passed else "FAIL",
            "severity": "INFO" if passed else "ERROR",
            "message": message,
            **context,
        })

    def warn(self, check_id: str, message: str, **context: Any) -> None:
        self.items.append({
            "check_id": check_id, "status": "WARN", "severity": "WARNING",
            "message": message, **context,
        })

    @property
    def failure_count(self) -> int:
        return sum(item["status"] == "FAIL" for item in self.items)


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def resolve_output_path(value: str, output_root: Path) -> Path:
    candidate = Path(value)
    options = [candidate] if candidate.is_absolute() else [output_root / candidate, ROOT / candidate]
    for option in options:
        if option.exists() and _inside(option, output_root):
            return option.resolve()
    resolved = options[0].resolve()
    if not _inside(resolved, output_root):
        raise ValueError("OUTPUT_PATH_OUTSIDE_PILOT_ROOT")
    return resolved


def _projected_bbox(bbox: Sequence[float], epsg: int) -> tuple[float, float, float, float]:
    from pyproj import Transformer

    transform = Transformer.from_crs(4326, epsg, always_xy=True)
    xmin, ymin, xmax, ymax = (float(item) for item in bbox)
    points = [transform.transform(x, y) for x, y in (
        (xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax)
    )]
    xs, ys = [item[0] for item in points], [item[1] for item in points]
    return min(xs), min(ys), max(xs), max(ys)


def inspect_raster(
    path: Path,
    *,
    expected_scale: int,
    expected_bbox_wgs84: Sequence[float],
    checks: Checks,
    logical_key: str,
) -> dict[str, Any] | None:
    try:
        import rasterio
    except ImportError:
        checks.add("raster_dependency", False, "rasterio is required")
        return None
    try:
        dataset = rasterio.open(path)
    except Exception:
        checks.add("raster_open", False, "Raster cannot be opened", artifact=logical_key)
        return None
    with dataset:
        checks.add("raster_open", True, "Raster opens", artifact=logical_key)
        epsg = dataset.crs.to_epsg() if dataset.crs else None
        checks.add("raster_crs", epsg == OUTPUT_CRS_EPSG, f"Expected EPSG:{OUTPUT_CRS_EPSG}; found {epsg}", artifact=logical_key)
        checks.add("raster_band_count", dataset.count == 1, "Expected one band", artifact=logical_key)
        transform = dataset.transform
        checks.add("raster_geotransform", transform is not None, "Geotransform is present", artifact=logical_key)
        if transform is None or dataset.count != 1:
            return None
        resolution = (abs(float(transform.a)), abs(float(transform.e)))
        north_up = abs(transform.b) < 1e-9 and abs(transform.d) < 1e-9 and transform.e < 0
        scale_ok = all(abs(value - expected_scale) <= 1e-6 for value in resolution)
        checks.add("raster_resolution", scale_ok, f"Expected {expected_scale} m; found {resolution}", artifact=logical_key)
        checks.add("raster_north_up", north_up, "Raster must be unrotated and north-up", artifact=logical_key)
        checks.add("raster_dimensions", dataset.width > 0 and dataset.height > 0, "Raster grid is non-empty", artifact=logical_key)
        nodata = dataset.nodata
        checks.add("raster_nodata", nodata == 255, f"Expected nodata=255; found {nodata}", artifact=logical_key)
        array = dataset.read(1)
        values = {int(item) for item in np.unique(array)}
        checks.add("raster_classes", bool(values) and values.issubset(ALLOWED_CLASSES), f"Classes: {sorted(values)}", artifact=logical_key)
        valid_count = int(np.count_nonzero(array != 255))
        checks.add("raster_has_observed_pixels", valid_count > 0, "Raster contains observed pixels", artifact=logical_key)
        image_structure = dataset.tags(ns="IMAGE_STRUCTURE")
        checks.add("raster_cog", image_structure.get("LAYOUT") == "COG", "GeoTIFF must report LAYOUT=COG", artifact=logical_key)
        actual_bounds = tuple(float(value) for value in dataset.bounds)
        expected_bounds = _projected_bbox(expected_bbox_wgs84, OUTPUT_CRS_EPSG)
        tolerance = expected_scale * 2.1
        bounds_ok = all(abs(a - b) <= tolerance for a, b in zip(actual_bounds, expected_bounds))
        checks.add("raster_bounds", bounds_ok, "Raster bounds must match the fixed Pilot AOI within two pixels", artifact=logical_key, actual_bounds=list(actual_bounds), expected_bounds=list(expected_bounds))
        return {
            "path": str(path), "epsg": epsg, "resolution": list(resolution),
            "bounds": list(actual_bounds), "nodata": nodata,
            "class_values": sorted(values), "width": dataset.width,
            "height": dataset.height, "observed_pixel_count": valid_count,
            "water_pixel_count": int(np.count_nonzero(array == 1)),
            "array": array,
            "geotransform": list(transform)[:6],
        }


def _artifact_index(manifest: Mapping[str, Any]) -> dict[tuple[str, str, str, str], Mapping[str, Any]]:
    result: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    for item in manifest.get("downloads", []):
        if not isinstance(item, Mapping):
            continue
        key = (
            str(item.get("period", "")), str(item.get("sensor", "")),
            str(item.get("processing_method", "")), str(item.get("artifact_type", "")),
        )
        if key in result:
            result[key] = {"duplicate": True}
        else:
            result[key] = item
    return result


def merge_phase_manifests(values: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge phase manifests without weakening per-phase lineage checks."""
    if not values:
        return {}
    result = dict(values[-1])
    result["downloads"] = []
    result["periods"] = []
    result["s1_inventory"] = {}
    result["s2_inventory"] = {}
    result["s1_threshold_metadata"] = {}
    result["processing_metadata"] = {}
    orbits: list[Mapping[str, Any]] = []
    phases: list[str] = []
    for value in values:
        result["downloads"].extend(value.get("downloads", []))
        for period in value.get("periods", []):
            if period not in result["periods"]:
                result["periods"].append(period)
        for key in ("s1_inventory", "s2_inventory", "s1_threshold_metadata", "processing_metadata"):
            item = value.get(key)
            if isinstance(item, Mapping):
                result[key].update(item)
        if isinstance(value.get("selected_s1_orbit"), Mapping):
            orbits.append(value["selected_s1_orbit"])
        if value.get("execution_phase"):
            phases.append(str(value["execution_phase"]))
    result["execution_phases"] = phases
    result["selected_s1_orbit"] = dict(orbits[-1]) if orbits else None
    result["phase_orbit_consistent"] = len({
        (item.get("orbitProperties_pass"), item.get("relativeOrbitNumber_start"))
        for item in orbits
    }) <= 1
    return result


def _metadata_checks(
    manifest: Mapping[str, Any], checks: Checks, *, stage: str,
    period_id: str, period_start: str, period_end_exclusive: str,
) -> None:
    checks.add("manifest_status", manifest.get("status") == "PILOT_EXECUTION_COMPLETE_PENDING_QC_REVIEW", "Execution manifest must be pending QC review")
    checks.add("manifest_aoi", manifest.get("study_aoi_id") == AOI_ID, "Manifest AOI must be Khartoum confluence")
    checks.add("manifest_period", period_id in manifest.get("periods", []), f"Manifest must contain {period_id}")
    checks.add("manifest_processing_version", bool(manifest.get("processing_version")), "Processing version is required")
    orbit = manifest.get("selected_s1_orbit")
    orbit_ok = isinstance(orbit, Mapping) and orbit.get("orbitProperties_pass") in {"ASCENDING", "DESCENDING"} and isinstance(orbit.get("relativeOrbitNumber_start"), int)
    checks.add("s1_orbit_metadata", orbit_ok, "S1 pass and relative orbit are required")
    checks.add("s1_orbit_phase_consistency", manifest.get("phase_orbit_consistent", True) is True, "Canary and remainder must use the same S1 orbit")
    s1_records = manifest.get("s1_inventory", {}).get(period_id, []) if isinstance(manifest.get("s1_inventory"), Mapping) else []
    start_ms = int(datetime.fromisoformat(period_start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime.fromisoformat(period_end_exclusive).replace(tzinfo=timezone.utc).timestamp() * 1000)
    valid_s1 = bool(s1_records)
    for item in s1_records:
        if not isinstance(item, Mapping):
            valid_s1 = False
            continue
        timestamp = item.get("system:time_start")
        valid_s1 &= (
            bool(item.get("system:index")) and isinstance(timestamp, (int, float))
            and start_ms <= int(timestamp) < end_ms
            and item.get("instrumentMode") == "IW"
            and "VV" in (item.get("transmitterReceiverPolarisation") or [])
            and (not orbit_ok or (
                item.get("orbitProperties_pass") == orbit.get("orbitProperties_pass")
                and item.get("relativeOrbitNumber_start") == orbit.get("relativeOrbitNumber_start")
            ))
        )
    checks.add("s1_scene_lineage", valid_s1, "S1 source IDs, dates, IW/VV, and selected orbit must be recorded")
    if stage in {"full", "previous"}:
        s2 = manifest.get("s2_inventory", {}).get(period_id, {}) if isinstance(manifest.get("s2_inventory"), Mapping) else {}
        times = s2.get("acquisition_times_ms", []) if isinstance(s2, Mapping) else []
        s2_ok = bool(s2.get("source_image_ids")) and bool(s2.get("mgrs_tiles")) and bool(times) and all(start_ms <= int(value) < end_ms for value in times)
        checks.add("s2_scene_lineage", s2_ok, "S2 source IDs, MGRS tiles, and acquisition dates must be recorded")
    threshold = manifest.get("s1_threshold_metadata", {}).get(period_id, {}) if isinstance(manifest.get("s1_threshold_metadata"), Mapping) else {}
    threshold_ok = as_float(threshold.get("threshold")) is not None and (as_float(threshold.get("histogram_support")) or 0) > 0 and (as_float(threshold.get("histogram_pixel_count")) or 0) > 0
    checks.add("s1_threshold_metadata", threshold_ok, "S1 threshold, histogram support, and histogram pixel count are required")
    processing = manifest.get("processing_metadata", {})
    s1_method = processing.get("Sentinel-1", {}) if isinstance(processing, Mapping) else {}
    s2_method = processing.get("Sentinel-2", {}) if isinstance(processing, Mapping) else {}
    checks.add("s1_method_metadata", s1_method.get("threshold_method") == "OTSU_PER_AOI_PERIOD" and s1_method.get("morphology") in {"NONE", "DISABLED"}, "S1 threshold method and morphology state must be explicit")
    if stage in {"full", "previous"}:
        checks.add("s2_method_metadata", s2_method.get("cloud_mask_method") == "SCL_CLEAR_4_5_6_7_AND_QA60_BITS_10_11_CLEAR" and s2_method.get("shadow_mask_applied") is True, "S2 cloud/shadow method must be explicit")


def _metric_checks(
    rows: list[dict[str, str]], rasters: Mapping[str, Mapping[str, Any]],
    checks: Checks, *, period_id: str, period_start: str,
    period_end_exclusive: str,
) -> None:
    selected = [row for row in rows if (row.get("period") or row.get("period_id")) == period_id]
    expected = {
        ("Sentinel-1", "VV_OTSU_PER_AOI_PRIMARY_ORBIT"): ("s1_water", 10),
        ("Sentinel-2", "SCL_QA60_MNDWI_THRESHOLD_0"): ("s2_mndwi", 20),
        ("Sentinel-2", "SCL_QA60_AWEI_SH_THRESHOLD_0"): ("s2_awei", 20),
    }
    indexed = {(row.get("sensor", ""), row.get("processing_method", "")): row for row in selected}
    checks.add("metric_row_count", len(selected) == 3 and len(indexed) == 3, "Exactly three unique June 2026 metric rows are required")
    for key, (raster_key, expected_scale) in expected.items():
        row = indexed.get(key)
        if row is None:
            checks.add("metric_row_present", False, "Required metric row is missing", sensor=key[0], method=key[1])
            continue
        water = as_float(row.get("water_surface_area_km2"))
        valid = as_float(row.get("valid_area_km2"))
        valid_fraction = as_float(row.get("valid_fraction"))
        water_fraction = as_float(row.get("water_fraction"))
        numeric_ok = water is not None and valid is not None and 0 <= water <= valid and valid_fraction is not None and 0 <= valid_fraction <= 1 and water_fraction is not None and 0 <= water_fraction <= 1
        checks.add("metric_numeric_ranges", numeric_ok, "Area and fraction ranges must be valid", sensor=key[0], method=key[1])
        area_contract_ok = (
            row.get("area_method") == "EE_PIXEL_AREA_SUM"
            and row.get("analysis_crs") == "EPSG:32636"
            and row.get("area_crs_scope") == "KHARTOUM_PILOT_ONLY"
            and as_float(row.get("analysis_scale_m")) == expected_scale
            and row.get("source_sensor") == key[0]
            and row.get("source_mask_method") == key[1]
        )
        checks.add(
            "metric_area_contract",
            area_contract_ok,
            "Every area metric must carry the Khartoum pixelArea method, CRS, scale, sensor, and mask method",
            sensor=key[0],
            method=key[1],
        )
        dates_ok = row.get("source_date_start") == period_start and (row.get("source_date_end_exclusive") or row.get("source_date_end")) == period_end_exclusive
        checks.add("metric_dates", dates_ok, f"Metric dates must match {period_id} and remain end-exclusive", sensor=key[0], method=key[1])
        checks.add("metric_scene_count", (as_float(row.get("source_scene_count")) or 0) > 0, "Source scene count must be positive", sensor=key[0], method=key[1])
        checks.add("metric_threshold", as_float(row.get("threshold")) is not None, "Threshold must be stored", sensor=key[0], method=key[1])
        lineage_ok = (
            bool(row.get("quality_flags"))
            and row.get("source_class") == "SATELLITE_RETRIEVAL"
            and bool(row.get("processing_version"))
            and bool(row.get("orbit_or_tile"))
        )
        checks.add("metric_lineage", lineage_ok, "Quality flags, source class, processing version, and orbit/tile are required", sensor=key[0], method=key[1])
        if key[0] == "Sentinel-2":
            cloud_fraction = as_float(row.get("cloud_fraction"))
            checks.add("metric_cloud_fraction", cloud_fraction is not None and 0 <= cloud_fraction <= 1, "Sentinel-2 cloud fraction must be within [0,1]", method=key[1])
        raster = rasters.get(raster_key)
        if raster and water is not None:
            local_area = raster["water_pixel_count"] * raster["resolution"][0] * raster["resolution"][1] / 1_000_000.0
            tolerance = max(0.1, abs(water) * 0.05)
            checks.add("metric_local_raster_area", abs(local_area - water) <= tolerance, "Server metric and local raster pixel area differ beyond 5% or 0.1 km2", sensor=key[0], method=key[1], local_area_km2=local_area, metric_area_km2=water)


def _comparison_checks(rows: list[dict[str, str]], checks: Checks, *, period_id: str) -> None:
    selected = [row for row in rows if (row.get("period") or row.get("period_id")) == period_id]
    keys = {(row.get("candidate_method") or row.get("left_sensor_method"), row.get("reference_method") or row.get("right_sensor_method")) for row in selected}
    checks.add("comparison_row_count", len(selected) == 9 and len(keys) == 9, "Exactly nine unique June 2026 comparison rows are required")
    valid = True
    for row in selected:
        candidate_method = row.get("candidate_method") or row.get("left_sensor_method") or ""
        reference_method = row.get("reference_method") or row.get("right_sensor_method") or ""
        expected_scale = 30 if (
            candidate_method.startswith("JRC_")
            or reference_method.startswith("JRC_")
        ) else 20
        common = as_float(row.get("common_valid_area_km2") or row.get("valid_overlapping_area_km2"))
        intersection = as_float(row.get("intersection_area_km2"))
        union = as_float(row.get("union_area_km2"))
        disagreement = as_float(row.get("disagreement_area_km2"))
        jaccard = as_float(row.get("jaccard_index"))
        if None in (common, intersection, union, disagreement):
            valid = False
            continue
        valid &= 0 <= intersection <= union <= common and 0 <= disagreement <= common
        valid &= (union == 0 and jaccard is None) or (union > 0 and jaccard is not None and 0 <= jaccard <= 1 and abs(jaccard - intersection / union) <= 1e-6)
        valid_fraction = as_float(row.get("valid_fraction"))
        valid &= (
            row.get("area_method") == "EE_PIXEL_AREA_SUM"
            and row.get("analysis_crs") == "EPSG:32636"
            and row.get("comparison_crs") == "EPSG:32636"
            and row.get("area_crs_scope") == "KHARTOUM_PILOT_ONLY"
            and as_float(row.get("analysis_scale_m")) == expected_scale
            and as_float(row.get("comparison_scale_m")) == expected_scale
            and bool(row.get("source_sensor"))
            and row.get("source_mask_method")
            == f"{candidate_method}|{reference_method}"
            and valid_fraction is not None
            and 0 <= valid_fraction <= 1
            and bool(row.get("processing_version"))
        )
    checks.add("comparison_numeric_integrity", valid, "Comparison areas and Jaccard must use a coherent common-valid domain")


def _manual_review(
    path: Path | None, checks: Checks, *, stage: str, period_id: str,
) -> tuple[bool, dict[str, Any] | None]:
    required_items = {
        "canary": CANARY_MANUAL_REVIEW_ITEMS,
        "full": MANUAL_REVIEW_ITEMS,
        "previous": PREVIOUS_MANUAL_REVIEW_ITEMS,
    }[stage]
    required_status = {
        "canary": "APPROVED_AFTER_FIRST_OUTPUT_QC",
        "full": "APPROVED_FOR_2025_PERIOD",
        "previous": "REVIEW_COMPLETE_2025_PERIOD",
    }[stage]
    if path is None or not path.is_file():
        checks.warn("manual_visual_review", "Visual review record is required before June 2025")
        return False, None
    try:
        value = read_json(path)
    except Exception as exc:
        checks.add("manual_visual_review", False, f"Manual review record cannot be parsed: {type(exc).__name__}")
        return False, None
    reviews = value.get("reviews", {})
    approved = (
        value.get("period_id") == period_id
        and value.get("status") == required_status
        and bool(value.get("reviewed_by")) and bool(value.get("reviewed_at_utc"))
        and isinstance(reviews, Mapping)
        and all(reviews.get(item) == "PASS" for item in required_items)
    )
    checks.add("manual_visual_review", approved, "Wet sand, turbidity, urban edges, bridges, and threshold behaviour require explicit PASS records")
    return approved, value


def _preview_checks(
    manifest: Mapping[str, Any], output_root: Path, checks: Checks, *, stage: str
) -> dict[str, bool]:
    from PIL import Image

    required = CANARY_PREVIEW_METHODS if stage == "canary" else FULL_PREVIEW_METHODS
    records = [item for item in manifest.get("qc_previews", []) if isinstance(item, Mapping)]
    by_method = {str(item.get("method_id", "")): item for item in records}
    checks.add(
        "qc_preview_inventory", required.issubset(by_method),
        "Required bounded visual-QC previews must be materialized",
        missing_methods=sorted(required - set(by_method)),
    )
    for method in sorted(required & set(by_method)):
        item = by_method[method]
        try:
            path = resolve_output_path(str(item.get("output_path", "")), output_root)
        except ValueError as exc:
            checks.add("qc_preview_path", False, str(exc), method_id=method)
            continue
        valid = False
        if path.is_file() and sha256(path) == str(item.get("checksum", "")).lower():
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    valid = image.format == "PNG" and image.width > 0 and image.height > 0
            except Exception:
                valid = False
        checks.add("qc_preview_integrity", valid, "Preview must be a checksum-matched readable PNG", method_id=method, path=str(path))
    return {
        "backscatter_preview_available": "VV_MEDIAN_BACKSCATTER_PREVIEW" in by_method,
        "rgb_preview_available": "SR_HARMONIZED_RGB_QC" in by_method,
        "water_index_preview_available": {"MNDWI_PREVIEW", "AWEI_SH_PREVIEW"}.issubset(by_method),
    }


def create_mask_contact_sheet(
    rasters: Mapping[str, Mapping[str, Any]], path: Path, *, stage: str,
    period_id: str,
) -> None:
    """Create a mask-only contact sheet; it is not a visual-science review."""
    from PIL import Image, ImageDraw

    keys = ["s1_water"] if stage == "canary" else [
        "s1_water", "s1_valid", "s2_mndwi", "s2_awei",
        "s2_valid", "s2_disagreement", "jrc_envelope", "jrc_june", "jrc_valid",
    ]
    panels: list[tuple[str, Image.Image]] = []
    for key in keys:
        item = rasters.get(key)
        if not item:
            continue
        array = item["array"]
        rgb = np.empty((*array.shape, 3), dtype=np.uint8)
        rgb[array == 0] = (18, 18, 18)
        rgb[array == 1] = (0, 190, 255)
        rgb[array == 255] = (170, 170, 170)
        image = Image.fromarray(rgb, mode="RGB")
        image.thumbnail((260, 180), Image.Resampling.NEAREST)
        panels.append((key, image))
    columns = 3
    rows = max(1, math.ceil(len(panels) / columns))
    sheet = Image.new("RGB", (columns * 280, 80 + rows * 220), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"Khartoum {period_id} — mask-only QC contact sheet", fill="black")
    draw.text(
        (12, 32),
        "Mask-only contact sheet; inspect the separately checksum-validated RGB/backscatter/index previews when present.",
        fill=(150, 0, 0),
    )
    draw.text((12, 52), "This sheet does not constitute visual or scientific approval.", fill=(150, 0, 0))
    for index, (key, image) in enumerate(panels):
        x = (index % columns) * 280 + 10
        y = (index // columns) * 220 + 86
        draw.text((x, y), key, fill="black")
        sheet.paste(image, (x, y + 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.png")
    sheet.save(temporary, format="PNG")
    os.replace(temporary, path)


def _annotated_png(
    image: Any, path: Path, title: str, *, period_start: str,
    period_end_exclusive: str,
) -> None:
    from PIL import Image, ImageDraw

    rgb = image.convert("RGB")
    header = 66
    canvas = Image.new("RGB", (rgb.width, rgb.height + header), "white")
    canvas.paste(rgb, (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill="black")
    draw.text((10, 27), f"AOI: {AOI_ID} | Period: {period_start} to {period_end_exclusive} (end-exclusive)", fill="black")
    draw.text((10, 46), "Pilot QC visualization — not final river-width analysis; manual review required.", fill=(150, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.png")
    canvas.save(temporary, format="PNG", optimize=True)
    os.replace(temporary, path)


def _preview_body(path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    # Executor annotations use 12 px margins and four 18 px lines: 96 px.
    # Fail safe to the full image for legacy preview fixtures without a header.
    return image.crop((0, 96, image.width, image.height)) if image.height > 196 else image


def _class_image(array: np.ndarray, size: tuple[int, int], palette: Mapping[int, tuple[int, int, int]]) -> Any:
    from PIL import Image

    rgb = np.zeros((*array.shape, 3), dtype=np.uint8)
    for value, colour in palette.items():
        rgb[array == value] = colour
    return Image.fromarray(rgb, mode="RGB").resize(size, Image.Resampling.NEAREST)


def _mask_on_background(background: Any, array: np.ndarray) -> Any:
    from PIL import Image

    mask = Image.fromarray((array == 1).astype(np.uint8) * 255, mode="L").resize(
        background.size, Image.Resampling.NEAREST
    )
    colour = Image.new("RGB", background.size, (0, 229, 255))
    return Image.composite(colour, background, mask.point(lambda value: int(value * 0.62)))


def create_local_qc_figures(
    rasters: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Any],
    output_root: Path,
    figures_dir: Path,
    *,
    stage: str,
    period_id: str,
    period_start: str,
    period_end_exclusive: str,
) -> list[dict[str, Any]]:
    """Create bounded local QC figures from masks and checksum-verified previews."""
    from PIL import Image, ImageDraw

    preview_paths: dict[str, Path] = {}
    for item in manifest.get("qc_previews", []):
        if not isinstance(item, Mapping) or not item.get("method_id"):
            continue
        path = resolve_output_path(str(item.get("output_path", "")), output_root)
        if path.is_file() and sha256(path) == str(item.get("checksum", "")).lower():
            preview_paths[str(item["method_id"])] = path
    outputs: list[tuple[str, Any, str]] = []
    backscatter = _preview_body(preview_paths["VV_MEDIAN_BACKSCATTER_PREVIEW"])
    outputs.append((
        "sentinel1_water_overlay",
        _mask_on_background(backscatter, rasters["s1_water"]["array"]),
        "Sentinel-1 VV backscatter with Otsu water-mask overlay",
    ))
    if stage in {"full", "previous"}:
        rgb = _preview_body(preview_paths["SR_HARMONIZED_RGB_QC"])
        outputs.append((
            "sentinel2_mndwi_water_overlay",
            _mask_on_background(rgb, rasters["s2_mndwi"]["array"]),
            "Sentinel-2 RGB with MNDWI water-mask overlay",
        ))
        size = rgb.size
        invalid = np.where(rasters["s2_valid"]["array"] == 1, 0, 1).astype(np.uint8)
        outputs.append((
            "sentinel2_cloud_shadow_or_no_valid",
            _class_image(invalid, size, {0: (255, 255, 255), 1: (215, 48, 39)}),
            "Sentinel-2 cloud/shadow/no-valid coverage mask",
        ))
        method_code = (
            (rasters["s2_mndwi"]["array"] == 1).astype(np.uint8)
            + 2 * (rasters["s2_awei"]["array"] == 1).astype(np.uint8)
        )
        method_code = np.where(rasters["s2_valid"]["array"] == 1, method_code, 4)
        outputs.append((
            "sentinel2_method_disagreement",
            _class_image(method_code, size, {
                0: (34, 34, 34), 1: (0, 229, 255),
                2: (255, 127, 0), 3: (106, 61, 154), 4: (180, 180, 180),
            }),
            "Sentinel-2 MNDWI/AWEI-sh mask comparison",
        ))
        jrc = Image.fromarray((rasters["jrc_june"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        current = Image.fromarray((rasters["s2_mndwi"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        historical_code = np.asarray(jrc, dtype=np.uint8) + 2 * np.asarray(current, dtype=np.uint8)
        jrc_valid = Image.fromarray((rasters["jrc_valid"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        s2_valid_for_compare = Image.fromarray((rasters["s2_valid"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        historical_code = np.where(
            (np.asarray(jrc_valid) == 1) & (np.asarray(s2_valid_for_compare) == 1),
            historical_code, 4,
        )
        outputs.append((
            "jrc_june_vs_current",
            _class_image(historical_code, size, {
                0: (34, 34, 34), 1: (255, 127, 0),
                2: (0, 229, 255), 3: (106, 61, 154), 4: (180, 180, 180),
            }),
            "JRC June historical reference versus Sentinel-2 MNDWI",
        ))
        s1 = Image.fromarray((rasters["s1_water"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        sensor_code = np.asarray(s1, dtype=np.uint8) + 2 * np.asarray(current, dtype=np.uint8)
        s1_valid_for_compare = Image.fromarray((rasters["s1_valid"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        sensor_code = np.where(
            (np.asarray(s1_valid_for_compare) == 1)
            & (np.asarray(s2_valid_for_compare) == 1),
            sensor_code, 4,
        )
        outputs.append((
            "sentinel1_vs_sentinel2",
            _class_image(sensor_code, size, {
                0: (34, 34, 34), 1: (255, 127, 0),
                2: (0, 229, 255), 3: (106, 61, 154), 4: (180, 180, 180),
            }),
            "Sentinel-1 Otsu versus Sentinel-2 MNDWI",
        ))
        s1_valid = Image.fromarray((rasters["s1_valid"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        s2_valid = Image.fromarray((rasters["s2_valid"]["array"] == 1).astype(np.uint8), mode="L").resize(size, Image.Resampling.NEAREST)
        valid_code = np.asarray(s1_valid, dtype=np.uint8) + 2 * np.asarray(s2_valid, dtype=np.uint8)
        outputs.append((
            "sensor_valid_coverage",
            _class_image(valid_code, size, {
                0: (215, 48, 39), 1: (253, 174, 97),
                2: (171, 221, 164), 3: (26, 152, 80),
            }),
            "Sentinel-1 and Sentinel-2 valid-data coverage",
        ))
    inventory: list[dict[str, Any]] = []
    rendered: list[tuple[str, Any]] = []
    for suffix, image, title in outputs:
        path = figures_dir / f"{AOI_ID}_{period_id}_{suffix}_local_qc.png"
        _annotated_png(
            image, path, title, period_start=period_start,
            period_end_exclusive=period_end_exclusive,
        )
        inventory.append({
            "figure_id": suffix, "output_path": str(path),
            "checksum": sha256(path), "size_bytes": path.stat().st_size,
            "source": "LOCAL_MASK_AND_PREVIEW_COMPOSITION",
            "visual_review_automated": False,
        })
        rendered.append((suffix, _preview_body(path)))
    columns = 3
    rows = max(1, math.ceil(len(rendered) / columns))
    contact = Image.new("RGB", (columns * 300, 82 + rows * 230), "white")
    draw = ImageDraw.Draw(contact)
    draw.text((12, 10), f"{AOI_ID} {period_id} — comparison contact sheet", fill="black")
    draw.text((12, 31), "Local QC compositions from masks and bounded previews; no raw scene export.", fill="black")
    draw.text((12, 52), "Pilot output — manual visual review required; not final river-width analysis.", fill=(150, 0, 0))
    for index, (label, image) in enumerate(rendered):
        thumb = image.copy()
        thumb.thumbnail((280, 180), Image.Resampling.NEAREST)
        x, y = (index % columns) * 300 + 10, (index // columns) * 230 + 88
        draw.text((x, y), label, fill="black")
        contact.paste(thumb, (x, y + 20))
    contact_path = figures_dir / f"{AOI_ID}_{period_id}_comparison_contact_sheet_local_qc.png"
    contact.save(contact_path, format="PNG", optimize=True)
    inventory.append({
        "figure_id": "comparison_contact_sheet",
        "output_path": str(contact_path), "checksum": sha256(contact_path),
        "size_bytes": contact_path.stat().st_size,
        "source": "LOCAL_QC_FIGURE_COMPOSITION",
        "visual_review_automated": False,
    })
    return inventory


def validate(
    output_root: Path,
    *,
    manifest_paths: Sequence[Path],
    reference_manifest_path: Path | None,
    stage: str,
    metrics_path: Path | None,
    comparisons_path: Path | None,
    task_log_path: Path,
    manual_review_path: Path | None,
    contact_sheet_path: Path | None,
    expected_bbox_wgs84: Sequence[float] = AOI_BBOX_WGS84,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if stage not in STAGES:
        raise ValueError(f"unknown QC stage: {stage}")
    if stage == "previous":
        period_id, period_start, period_end_exclusive = (
            PREVIOUS_PERIOD_ID, PREVIOUS_PERIOD_START,
            PREVIOUS_PERIOD_END_EXCLUSIVE,
        )
    else:
        period_id, period_start, period_end_exclusive = (
            PERIOD_ID, PERIOD_START, PERIOD_END_EXCLUSIVE,
        )
    checks = Checks()
    if stage == "previous":
        checks.add(
            "jrc_reference_manifest_configured",
            reference_manifest_path is not None,
            "June-2026 remainder manifest is required for fixed JRC visual references",
        )
    required_paths: list[tuple[Path, str]] = [
        *[(path, f"phase_manifest_{index + 1}") for index, path in enumerate(manifest_paths)],
        (task_log_path, "task_log"),
    ]
    if stage in {"full", "previous"}:
        if metrics_path is not None:
            required_paths.append((metrics_path, "metrics"))
        if comparisons_path is not None:
            required_paths.append((comparisons_path, "comparisons"))
    if stage == "previous" and reference_manifest_path is not None:
        required_paths.append((reference_manifest_path, "jrc_reference_manifest"))
    for path, label in required_paths:
        checks.add(f"{label}_exists", path.is_file(), f"Required {label} file exists", path=str(path))
    if checks.failure_count:
        manifest, metrics, comparisons, task_rows = {}, [], [], []
    else:
        try:
            manifest = merge_phase_manifests([read_json(path) for path in manifest_paths])
            reference_manifest = (
                read_json(reference_manifest_path)
                if reference_manifest_path is not None and reference_manifest_path.is_file()
                else {}
            )
            metrics = read_csv(metrics_path) if metrics_path is not None and metrics_path.is_file() else []
            comparisons = read_csv(comparisons_path) if comparisons_path is not None and comparisons_path.is_file() else []
            task_rows = read_csv(task_log_path)
        except Exception as exc:
            checks.add("input_parse", False, f"Input parse failed: {type(exc).__name__}: {exc}")
            manifest, reference_manifest, metrics, comparisons, task_rows = {}, {}, [], [], []
    if 'reference_manifest' not in locals():
        reference_manifest = {}
    _metadata_checks(
        manifest, checks, stage=stage, period_id=period_id,
        period_start=period_start, period_end_exclusive=period_end_exclusive,
    )
    index = _artifact_index(manifest)
    rasters: dict[str, dict[str, Any]] = {}
    task_index = {row.get("internal_job_id", ""): row for row in task_rows}
    required_artifacts = {
        "canary": REQUIRED_ARTIFACTS[:1],
        "full": REQUIRED_ARTIFACTS,
        "previous": REQUIRED_ARTIFACTS[:6],
    }[stage]
    for sensor, method, artifact_type, scale, logical_key in required_artifacts:
        period = "1984_03_to_2021_12_june_only" if sensor == "JRC-GSW" else period_id
        item = index.get((period, sensor, method, artifact_type))
        checks.add("artifact_manifest_entry", isinstance(item, Mapping) and not item.get("duplicate"), "Required artifact has one manifest entry", artifact=logical_key)
        if not isinstance(item, Mapping) or item.get("duplicate"):
            continue
        try:
            path = resolve_output_path(str(item.get("output_path", "")), output_root)
        except ValueError as exc:
            checks.add("artifact_path", False, str(exc), artifact=logical_key)
            continue
        checks.add("artifact_exists", path.is_file(), "Artifact file exists", artifact=logical_key, path=str(path))
        if not path.is_file():
            continue
        digest = sha256(path)
        checks.add("artifact_checksum", digest == str(item.get("checksum", "")).lower(), "Manifest checksum matches file", artifact=logical_key)
        task = task_index.get(str(item.get("internal_job_id", "")))
        task_ok = bool(task) and task.get("status") == "COMPLETED" and task.get("output_checksum", "").lower() == digest
        checks.add("task_log_lineage", task_ok, "Completed task-log row and checksum are required", artifact=logical_key)
        if task and sensor != "JRC-GSW":
            dates_ok = (
                task.get("time_start") == period_start
                and task.get("time_end") == period_end_exclusive
            )
            checks.add("task_log_dates", dates_ok, "Task log must store actual start/end dates, not a period label", artifact=logical_key)
        info = inspect_raster(path, expected_scale=scale, expected_bbox_wgs84=expected_bbox_wgs84, checks=checks, logical_key=logical_key)
        if info:
            rasters[logical_key] = info
    if stage == "previous":
        reference_index = _artifact_index(reference_manifest)
        checks.add(
            "jrc_reference_manifest_role",
            PERIOD_ID in reference_manifest.get("periods", [])
            and reference_manifest.get("study_aoi_id") == AOI_ID,
            "JRC visual references must come from the checksum-pinned June-2026 remainder manifest",
        )
        for sensor, method, artifact_type, scale, logical_key in REQUIRED_ARTIFACTS[6:]:
            item = reference_index.get((
                "1984_03_to_2021_12_june_only", sensor, method, artifact_type
            ))
            checks.add(
                "jrc_reference_artifact_entry",
                isinstance(item, Mapping) and not item.get("duplicate"),
                "Required fixed JRC visual-reference artifact is recorded once",
                artifact=logical_key,
            )
            if not isinstance(item, Mapping) or item.get("duplicate"):
                continue
            try:
                path = resolve_output_path(str(item.get("output_path", "")), output_root)
            except ValueError as exc:
                checks.add("jrc_reference_artifact_path", False, str(exc), artifact=logical_key)
                continue
            digest = sha256(path) if path.is_file() else ""
            checks.add(
                "jrc_reference_artifact_checksum",
                path.is_file() and digest == str(item.get("checksum", "")).lower(),
                "Fixed JRC visual reference must exist and match its June-2026 checksum",
                artifact=logical_key, path=str(path),
            )
            if not path.is_file() or digest != str(item.get("checksum", "")).lower():
                continue
            info = inspect_raster(
                path, expected_scale=scale,
                expected_bbox_wgs84=expected_bbox_wgs84,
                checks=checks, logical_key=logical_key,
            )
            if info:
                info["reference_role"] = "VISUAL_CONTEXT_ONLY_FROM_JUNE_2026"
                rasters[logical_key] = info
    if stage in {"full", "previous"}:
        for water_key, valid_key in (("s1_water", "s1_valid"), ("s2_mndwi", "s2_valid"), ("s2_awei", "s2_valid"), ("jrc_envelope", "jrc_valid"), ("jrc_june", "jrc_valid")):
            water, valid = rasters.get(water_key), rasters.get(valid_key)
            if not water or not valid or water["array"].shape != valid["array"].shape:
                checks.add("water_valid_alignment", False, "Water and valid masks must have the same grid", water=water_key, valid=valid_key)
                continue
            outside = np.count_nonzero((water["array"] == 1) & (valid["array"] != 1))
            checks.add("water_within_valid", outside == 0, "Water pixels must be within valid observations", water=water_key, invalid_water_pixels=int(outside))
        mndwi, awei, disagreement, valid = (rasters.get(key) for key in ("s2_mndwi", "s2_awei", "s2_disagreement", "s2_valid"))
        if all(item is not None for item in (mndwi, awei, disagreement, valid)) and len({item["array"].shape for item in (mndwi, awei, disagreement, valid)}) == 1:
            domain = valid["array"] == 1
            expected = np.logical_xor(mndwi["array"] == 1, awei["array"] == 1)
            mismatch = int(np.count_nonzero((disagreement["array"] == 1) != (expected & domain)))
            checks.add("s2_disagreement_xor", mismatch == 0, "Disagreement raster must equal MNDWI XOR AWEI on valid pixels", mismatch_pixels=mismatch)
        else:
            checks.add("s2_disagreement_xor", False, "S2 method rasters are unavailable or not aligned")
        _metric_checks(
            metrics, rasters, checks, period_id=period_id,
            period_start=period_start,
            period_end_exclusive=period_end_exclusive,
        )
        _comparison_checks(comparisons, checks, period_id=period_id)
    preview_availability = _preview_checks(manifest, output_root, checks, stage=stage)
    local_qc_figures: list[dict[str, Any]] = []
    if contact_sheet_path is not None and rasters:
        try:
            create_mask_contact_sheet(
                rasters, contact_sheet_path, stage=stage, period_id=period_id
            )
            checks.add("mask_contact_sheet", contact_sheet_path.is_file(), "Mask-only contact sheet created", path=str(contact_sheet_path))
        except Exception as exc:
            checks.add("mask_contact_sheet", False, f"Contact-sheet creation failed: {type(exc).__name__}: {exc}")
    if contact_sheet_path is not None and rasters:
        try:
            local_qc_figures = create_local_qc_figures(
                rasters, manifest, output_root, contact_sheet_path.parent,
                stage=stage, period_id=period_id, period_start=period_start,
                period_end_exclusive=period_end_exclusive,
            )
            expected_count = 2 if stage == "canary" else 8
            checks.add(
                "local_qc_figure_inventory",
                len(local_qc_figures) == expected_count,
                "Expected local overlays and comparison contact sheet were created",
                expected_count=expected_count, actual_count=len(local_qc_figures),
            )
        except Exception as exc:
            checks.add("local_qc_figure_inventory", False, f"Local QC figure generation failed: {type(exc).__name__}: {exc}")
    manual_approved, manual_value = _manual_review(
        manual_review_path, checks, stage=stage, period_id=period_id
    )
    # Manual review is intentionally separate from automated raster/metadata QC.
    automated_failures = [item for item in checks.items if item["status"] == "FAIL" and item["check_id"] != "manual_visual_review"]
    automated_passed = not automated_failures
    if not automated_passed:
        status = "AUTOMATED_QC_FAILED"
    elif not manual_approved:
        status = "AUTOMATED_QC_PASSED_MANUAL_REVIEW_REQUIRED"
    else:
        status = "QC_PASSED"
    raster_summary = {key: {name: value for name, value in item.items() if name not in {"array", "geotransform"}} for key, item in rasters.items()}
    report = {
        "qc_id": f"RR-KHARTOUM-{period_id.replace('_', '-')}-{stage.upper()}-LOCAL-QC",
        "generated_at_utc": utc_now(),
        "status": status,
        "study_aoi_id": AOI_ID,
        "period_id": period_id,
        "qc_stage": stage,
        "earth_engine_imported": False,
        "network_access_attempted": False,
        "automated_qc_passed": automated_passed,
        "manual_visual_review_approved": manual_approved,
        "automated_capabilities": [
            "raster open/CRS/geotransform/resolution/bounds/nodata/classes/COG checks",
            "mask-validity and Sentinel-2 XOR checks",
            "file/task checksum and lineage checks",
            "scene/orbit/tile/date/threshold metadata checks",
            "area/fraction/comparison numeric integrity checks",
        ],
        "manual_review_required": list({
            "canary": CANARY_MANUAL_REVIEW_ITEMS,
            "full": MANUAL_REVIEW_ITEMS,
            "previous": PREVIOUS_MANUAL_REVIEW_ITEMS,
        }[stage]),
        "visual_qc_scope": {
            "mask_contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
            "mask_only": True,
            **preview_availability,
            "visual_review_automated": False,
            "warning": (
                "Mask-only contact sheet; visual review remains manual even when separately checksum-validated RGB/backscatter/index previews are present."
                if all(preview_availability.values())
                else "One or more RGB/backscatter/index visual-QC preview classes are unavailable; do not grant visual approval."
            ),
        },
        "scientific_decision_required": ["final production choice between Sentinel-2 MNDWI and AWEI-sh candidates"],
        "checks": checks.items,
        "failure_count": len(automated_failures),
        "warning_count": sum(item["status"] == "WARN" for item in checks.items),
        "raster_summary": raster_summary,
        "current_period_cog_count": sum(
            key in rasters for key in (
                ["s1_water"] if stage == "canary" else [
                    "s1_water", "s1_valid", "s2_mndwi", "s2_awei",
                    "s2_valid", "s2_disagreement",
                ]
            )
        ),
        "fixed_jrc_visual_reference_cog_count": (
            sum(key in rasters for key in ("jrc_envelope", "jrc_june", "jrc_valid"))
            if stage == "previous" else 0
        ),
        "jrc_reference_use": (
            "VISUAL_COMPARISON_ONLY_FROM_CHECKSUM_PINNED_JUNE_2026_OUTPUTS"
            if stage == "previous" else "CURRENT_STAGE_REFERENCE_CONTEXT"
        ),
        "local_qc_figures": local_qc_figures,
        "manual_review_record": manual_value,
    }
    gate_allowed = automated_passed and manual_approved
    gate = {
        "gate_id": (
            "RR-KHARTOUM-RELEASE-2026-REMAINDER"
            if stage == "canary" else (
                "RR-KHARTOUM-RELEASE-2025-06"
                if stage == "full" else "RR-KHARTOUM-2025-06-QC-COMPLETION"
            )
        ),
        "generated_at_utc": utc_now(),
        "prerequisite_period_id": period_id,
        "next_period_id": (
            "2026_06_REMAINDER" if stage == "canary"
            else (NEXT_PERIOD_ID if stage == "full" else None)
        ),
        "status": (
            ({
                "canary": "APPROVED_AFTER_FIRST_OUTPUT_QC",
                "full": "APPROVED_FOR_2025_PERIOD",
                "previous": "QC_COMPLETE_2025_PERIOD",
            }[stage])
            if gate_allowed else ("BLOCKED_MANUAL_REVIEW_REQUIRED" if automated_passed else "BLOCKED_AUTOMATED_QC_FAILED")
        ),
        "next_period_execution_allowed": gate_allowed if stage != "previous" else None,
        "no_next_period_gate": stage == "previous",
        "study_aoi_id": AOI_ID,
        "processing_version": manifest.get("processing_version"),
        "selected_s1_orbit": manifest.get("selected_s1_orbit"),
        "qc_checks": {
            "automated_qc": "PASS" if automated_passed else "FAIL",
            "manual_visual_review": "PASS" if manual_approved else "FAIL",
            "mask_contact_sheet": "PASS" if contact_sheet_path and contact_sheet_path.is_file() else "FAIL",
            "local_qc_figures": "PASS" if local_qc_figures else "FAIL",
        },
        "earth_engine_tasks_submitted": 0,
        "reason": (
            "Automated and manual 2025 QC complete; no later-period gate created"
            if gate_allowed and stage == "previous"
            else ("All automated and visual-review gates passed" if gate_allowed else status)
        ),
    }
    return report, gate


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    result.add_argument("--stage", choices=STAGES, required=True)
    result.add_argument("--canary-manifest", type=Path)
    result.add_argument("--remainder-manifest", type=Path)
    result.add_argument("--previous-manifest", type=Path)
    result.add_argument("--jrc-reference-manifest", type=Path)
    result.add_argument("--metrics", type=Path)
    result.add_argument("--comparisons", type=Path)
    result.add_argument("--task-log", type=Path)
    result.add_argument("--manual-review", type=Path)
    result.add_argument("--qc-output", type=Path)
    result.add_argument("--gate-output", type=Path)
    result.add_argument("--check", action="store_true", required=True)
    return result


def run(args: argparse.Namespace) -> int:
    output_root = args.output_root.resolve()
    canary_manifest = args.canary_manifest or output_root / "manifests" / DEFAULT_CANARY_MANIFEST_NAME
    remainder_manifest = args.remainder_manifest or output_root / "manifests" / DEFAULT_REMAINDER_MANIFEST_NAME
    previous_manifest = args.previous_manifest or output_root / "manifests" / DEFAULT_PREVIOUS_MANIFEST_NAME
    # The executor's remainder manifest carries the checksum-bound canary
    # artifact forward, so it is the single complete manifest for full QC.
    manifest_paths = (
        [canary_manifest] if args.stage == "canary"
        else ([remainder_manifest] if args.stage == "full" else [previous_manifest])
    )
    period_slug = "2025_06" if args.stage == "previous" else "2026_06"
    metrics = args.metrics or output_root / "tables" / f"pilot_water_area_metrics_{period_slug}.csv"
    comparisons = args.comparisons or output_root / "tables" / f"pilot_sensor_comparison_{period_slug}.csv"
    task_log = args.task_log or output_root / "logs" / "earth_engine_tasks.csv"
    qc_output = args.qc_output or output_root / "qc" / f"khartoum_{period_slug}_{args.stage}_qc.json"
    gate_output = args.gate_output or output_root / "qc" / (
        "khartoum_2026_first_output_approval.json" if args.stage == "canary"
        else (
            "khartoum_2026_phase_approval.json" if args.stage == "full"
            else "khartoum_2025_qc_completion.json"
        )
    )
    contact_sheet = output_root / "figures" / f"khartoum_{period_slug}_{args.stage}_mask_contact_sheet.png"
    report, gate = validate(
        output_root, manifest_paths=manifest_paths,
        reference_manifest_path=(
            args.jrc_reference_manifest or remainder_manifest
            if args.stage == "previous" else None
        ),
        stage=args.stage,
        metrics_path=metrics if args.stage in {"full", "previous"} else None,
        comparisons_path=comparisons if args.stage in {"full", "previous"} else None,
        task_log_path=task_log, manual_review_path=args.manual_review,
        contact_sheet_path=contact_sheet,
    )
    atomic_json(qc_output, report)
    report_sha = sha256(qc_output)
    gate["qc_report"] = str(qc_output)
    gate["qc_report_sha256"] = report_sha
    if args.stage == "canary":
        artifact = report.get("raster_summary", {}).get("s1_water", {})
        gate["approved_artifact_path"] = artifact.get("path")
        gate["approved_artifact_checksum"] = sha256(Path(artifact["path"])) if artifact.get("path") else None
    else:
        gate["approved_artifact_path"] = str(qc_output)
        gate["approved_artifact_checksum"] = report_sha
    atomic_json(gate_output, gate)
    print(json.dumps({"qc": report, "gate": gate}, ensure_ascii=False, indent=2))
    if not report["automated_qc_passed"]:
        return 2
    if args.stage == "previous":
        return 0 if gate["status"] == "QC_COMPLETE_2025_PERIOD" else 3
    return 0 if gate["next_period_execution_allowed"] else 3


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
