#!/usr/bin/env python3
"""Build source-traceable river centrelines from a validated HydroRIVERS source.

The command refuses to run unless the independent source-QC JSON reports PASS.
It never uses candidate reference points, planning-envelope edges, or hand-drawn
geometry as a substitute for HydroRIVERS features.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from osgeo import ogr, osr

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "outputs" / "river_recession" / "vectors" / "river_centerline.gpkg"
DEFAULT_QC = ROOT / "outputs" / "river_recession" / "qc" / "hydrorivers_source_qc.json"
BUILD_QC = ROOT / "outputs" / "river_recession" / "qc" / "river_centerline_build_qc.csv"
DEFAULT_MANIFEST = ROOT / "outputs" / "river_recession" / "metadata" / "river_centerline_manifest.json"

ID_FIELDS = ("HYRIV_ID", "HYRIVID", "RIVER_ID")
NEXT_FIELDS = ("NEXT_DOWN", "NEXTDOWN", "NEXT_DN")
DISCHARGE_FIELDS = ("DIS_AV_CMS", "DIS_AV", "DISCHARGE")
LENGTH_FIELDS = ("LENGTH_KM", "LENGTHKM")
ORDER_FIELDS = ("ORD_CLAS", "ORD_FLOW", "ORD_STRA")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_source(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(path)
    candidates = sorted(
        item for item in path.rglob("*")
        if item.suffix.lower() in {".shp", ".gpkg", ".geojson", ".json"} and item.is_file()
    )
    preferred = [item for item in candidates if "hydrorivers" in item.name.lower()]
    if len(preferred) == 1:
        return preferred[0]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        f"Expected exactly one HydroRIVERS vector source under {path}; "
        f"found {len(candidates)} candidates."
    )


def require_matching_source_qc(path: Path, source_path: Path) -> dict[str, Any]:
    """Require the exact local source to have passed the independent gate."""

    if not path.is_file():
        raise RuntimeError("source-QC JSON is absent")
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    if (
        payload.get("status") != "SOURCE_VALIDATED"
        or summary.get("essential_failure_count") != 0
        or summary.get("centerline_processing_allowed") is not True
    ):
        raise RuntimeError("source-QC JSON does not report SOURCE_VALIDATED")
    source = payload.get("source") or {}
    recorded_path = source.get("input_path")
    if not recorded_path or Path(recorded_path).resolve() != source_path.resolve():
        raise RuntimeError("source-QC JSON refers to a different vector file")
    recorded_hashes = source.get("file_sha256") or {}
    if not recorded_hashes:
        raise RuntimeError("source-QC JSON has no companion-file checksums")
    for filename, recorded_hash in recorded_hashes.items():
        companion = source_path.parent / filename
        if not companion.is_file() or sha256(companion) != recorded_hash:
            raise RuntimeError(f"source companion checksum differs from source QC: {filename}")
    return payload


def first_field(layer: ogr.Layer, choices: tuple[str, ...], required: bool = True) -> str | None:
    existing = {layer.GetLayerDefn().GetFieldDefn(i).GetName().upper(): layer.GetLayerDefn().GetFieldDefn(i).GetName() for i in range(layer.GetLayerDefn().GetFieldCount())}
    for name in choices:
        if name.upper() in existing:
            return existing[name.upper()]
    if required:
        raise RuntimeError(f"HydroRIVERS field missing; expected one of {choices}")
    return None


def bbox_geometry(values: list[float]) -> ogr.Geometry:
    xmin, ymin, xmax, ymax = values
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)):
        ring.AddPoint_2D(x, y)
    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    return polygon


def utm_srs(lon: float, lat: float) -> osr.SpatialReference:
    zone = max(1, min(60, int((lon + 180.0) // 6.0) + 1))
    reference = osr.SpatialReference()
    reference.ImportFromEPSG((32600 if lat >= 0 else 32700) + zone)
    reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return reference


def wgs84() -> osr.SpatialReference:
    reference = osr.SpatialReference()
    reference.ImportFromEPSG(4326)
    reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return reference


def transform_geometry(geometry: ogr.Geometry, source: osr.SpatialReference, target: osr.SpatialReference) -> ogr.Geometry:
    clone = geometry.Clone()
    source_copy = source.Clone()
    target_copy = target.Clone()
    source_copy.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target_copy.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    clone.Transform(osr.CoordinateTransformation(source_copy, target_copy))
    return clone


def point_distance(point: tuple[float, float], geometry: ogr.Geometry) -> float:
    candidate = ogr.Geometry(ogr.wkbPoint)
    candidate.AddPoint_2D(point[0], point[1])
    return candidate.Distance(geometry)


def reverse_line(line: ogr.Geometry) -> ogr.Geometry:
    result = ogr.Geometry(ogr.wkbLineString)
    for index in range(line.GetPointCount() - 1, -1, -1):
        x, y, *_ = line.GetPoint(index)
        result.AddPoint_2D(x, y)
    return result


def orient_parts(parts: list[ogr.Geometry]) -> list[ogr.Geometry]:
    oriented: list[ogr.Geometry] = []
    for index, part in enumerate(parts):
        line = part.Clone()
        if line.GetGeometryType() not in {ogr.wkbLineString, ogr.wkbLineString25D}:
            line = line.GetGeometryRef(0).Clone()
        if index + 1 < len(parts):
            following = parts[index + 1]
            start = line.GetPoint(0)[:2]
            end = line.GetPoint(line.GetPointCount() - 1)[:2]
            if point_distance(start, following) < point_distance(end, following):
                line = reverse_line(line)
        elif oriented:
            previous_end = oriented[-1].GetPoint(oriented[-1].GetPointCount() - 1)[:2]
            if math.dist(previous_end, line.GetPoint(0)[:2]) > math.dist(previous_end, line.GetPoint(line.GetPointCount() - 1)[:2]):
                line = reverse_line(line)
        oriented.append(line)
    return oriented


def choose_chain(features: dict[int, dict[str, Any]]) -> tuple[list[int], dict[str, Any]]:
    if not features:
        return [], {"status": "FAIL", "reason": "NO_FEATURES_IN_REACH"}
    discharges = [float(item["discharge"]) for item in features.values() if item["discharge"] is not None]
    if not discharges:
        return [], {"status": "FAIL", "reason": "DISCHARGE_FIELD_EMPTY"}
    maximum = max(discharges)
    threshold = max(25.0, maximum * 0.12)
    major = {fid: item for fid, item in features.items() if item["discharge"] is not None and float(item["discharge"]) >= threshold}
    if not major:
        return [], {"status": "FAIL", "reason": "NO_MAJOR_CHANNEL_CANDIDATES"}
    referenced = {int(item["next_down"]) for item in major.values() if item["next_down"] in major}
    starts = [fid for fid in major if fid not in referenced]
    if not starts:
        starts = sorted(major, key=lambda fid: float(major[fid]["discharge"]), reverse=True)[:5]
    paths: list[list[int]] = []
    for start in starts:
        path: list[int] = []
        seen: set[int] = set()
        current = start
        while current in major and current not in seen:
            path.append(current)
            seen.add(current)
            nxt = major[current]["next_down"]
            if nxt is None:
                break
            current = int(nxt)
        paths.append(path)
    def score(path: list[int]) -> tuple[float, float, int]:
        length = sum(float(major[fid]["length_km"] or 0.0) for fid in path)
        peak = max(float(major[fid]["discharge"]) for fid in path)
        return length, peak, len(path)
    paths.sort(key=score, reverse=True)
    selected = paths[0]
    ambiguity = False
    if len(paths) > 1:
        best = score(paths[0])
        second = score(paths[1])
        ambiguity = second[0] >= best[0] * 0.85 and second[1] >= best[1] * 0.70
    return selected, {
        "status": "PASS" if selected and not ambiguity else "REVIEW",
        "reason": "AMBIGUOUS_MAJOR_PATHS" if ambiguity else "SELECTED_CONNECTED_SOURCE_PATH",
        "max_discharge_cms": maximum,
        "threshold_cms": threshold,
        "candidate_count": len(features),
        "major_count": len(major),
        "path_count": len(paths),
        "selected_count": len(selected),
    }


def add_fields(layer: ogr.Layer, fields: list[tuple[str, int, int]]) -> None:
    for name, kind, width in fields:
        definition = ogr.FieldDefn(name, kind)
        if width:
            definition.SetWidth(width)
        layer.CreateField(definition)


def write_qc(rows: list[dict[str, Any]]) -> None:
    BUILD_QC.parent.mkdir(parents=True, exist_ok=True)
    fields = ["reach_id", "status", "reason", "candidate_count", "major_count", "path_count", "selected_count", "max_discharge_cms", "threshold_cms"]
    with BUILD_QC.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build(args: argparse.Namespace) -> int:
    try:
        source_path = resolve_source(Path(args.source)).resolve()
        source_qc = require_matching_source_qc(Path(args.qc_json), source_path)
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"SOURCE_VALIDATION_FAILED: {exc}") from exc
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    reaches = cfg["reaches"]
    requested = set(args.reach_id or [])
    if requested:
        unknown = requested - {item["reach_id"] for item in reaches}
        if unknown:
            raise SystemExit("Unknown --reach-id: " + ", ".join(sorted(unknown)))
        reaches = [item for item in reaches if item["reach_id"] in requested]

    dataset = ogr.Open(str(source_path), 0)
    if dataset is None:
        raise SystemExit("SOURCE_VALIDATION_FAILED: cannot open HydroRIVERS source")
    validated_layer_name = (source_qc.get("source") or {}).get("layer_name")
    layer = dataset.GetLayerByName(validated_layer_name) if validated_layer_name else None
    if layer is None:
        raise SystemExit("SOURCE_VALIDATION_FAILED: validated source layer is unavailable")
    source_srs = layer.GetSpatialRef()
    if source_srs is None:
        raise SystemExit("SOURCE_VALIDATION_FAILED: source CRS is unknown")
    id_field = first_field(layer, ID_FIELDS)
    next_field = first_field(layer, NEXT_FIELDS)
    discharge_field = first_field(layer, DISCHARGE_FIELDS)
    length_field = first_field(layer, LENGTH_FIELDS, required=False)
    order_field = first_field(layer, ORDER_FIELDS, required=False)

    selected_by_reach: dict[str, dict[str, Any]] = {}
    qc: list[dict[str, Any]] = []
    for reach in reaches:
        envelope = bbox_geometry(reach["planning_bbox_wgs84"])
        source_envelope = transform_geometry(envelope, wgs84(), source_srs)
        layer.SetSpatialFilter(source_envelope)
        candidates: dict[int, dict[str, Any]] = {}
        for feature in layer:
            geometry = feature.GetGeometryRef()
            if geometry is None or geometry.IsEmpty():
                continue
            fid = int(feature.GetField(id_field))
            next_value = feature.GetField(next_field)
            candidates[fid] = {
                "id": fid,
                "next_down": int(next_value) if next_value not in (None, "", 0, "0") else None,
                "discharge": feature.GetField(discharge_field),
                "length_km": feature.GetField(length_field) if length_field else None,
                "order": feature.GetField(order_field) if order_field else None,
                "geometry": geometry.Clone(),
            }
        layer.SetSpatialFilter(None)
        chain, detail = choose_chain(candidates)
        detail["reach_id"] = reach["reach_id"]
        qc.append(detail)
        if detail["status"] != "PASS":
            continue
        parts = orient_parts([candidates[fid]["geometry"] for fid in chain])
        lon_mid = (reach["planning_bbox_wgs84"][0] + reach["planning_bbox_wgs84"][2]) / 2
        lat_mid = (reach["planning_bbox_wgs84"][1] + reach["planning_bbox_wgs84"][3]) / 2
        projected = utm_srs(lon_mid, lat_mid)
        length_km = sum(transform_geometry(part, source_srs, projected).Length() for part in parts) / 1000.0
        selected_by_reach[reach["reach_id"]] = {
            "reach": reach, "chain": chain, "parts": parts, "length_km": length_km,
            "candidates": candidates, "detail": detail, "projected_epsg": projected.GetAuthorityCode(None),
        }

    failed = [item for item in qc if item["status"] != "PASS"]
    if failed:
        if not args.dry_run:
            write_qc(qc)
        print(json.dumps({"status": "CENTERLINE_SELECTION_REQUIRES_REVIEW", "qc": qc}, ensure_ascii=False, indent=2))
        return 2
    if args.dry_run:
        print(json.dumps({
            "status": "DRY_RUN_PASS", "source": str(source_path),
            "source_sha256": sha256(source_path),
            "reaches": {key: {"feature_count": len(value["chain"]), "length_km": value["length_km"]} for key, value in selected_by_reach.items()},
        }, ensure_ascii=False, indent=2))
        return 0

    write_qc(qc)

    output = Path(args.output)
    if output.exists() and not args.resume:
        raise SystemExit(f"Output exists: {output}; use --resume to rebuild after recording the reason")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.building.{os.getpid()}{output.suffix}")
    if temporary.exists():
        raise SystemExit(f"Temporary output already exists: {temporary}")
    target = ogr.GetDriverByName("GPKG").CreateDataSource(str(temporary))
    if target is None:
        raise SystemExit(f"CENTERLINE_OUTPUT_CREATION_FAILED: {temporary}")
    out_srs = wgs84()
    common = [
        ("reach_id", ogr.OFTString, 64), ("source_feature_id", ogr.OFTInteger64, 0),
        ("next_down", ogr.OFTInteger64, 0), ("dis_av_cms", ogr.OFTReal, 0),
        ("length_km", ogr.OFTReal, 0), ("source_version", ogr.OFTString, 64),
        ("geometry_quality_flag", ogr.OFTString, 128),
    ]
    full_layer = target.CreateLayer("centerline_full", out_srs, ogr.wkbLineString)
    add_fields(full_layer, common)
    reach_fields = [
        ("reach_id", ogr.OFTString, 64), ("from_node", ogr.OFTString, 64),
        ("to_node", ogr.OFTString, 64), ("length_km", ogr.OFTReal, 0),
        ("upstream_downstream_order", ogr.OFTInteger, 0), ("start_chainage_km", ogr.OFTReal, 0),
        ("end_chainage_km", ogr.OFTReal, 0), ("source_feature_ids", ogr.OFTString, 0),
        ("source_version", ogr.OFTString, 64), ("centerline_version", ogr.OFTString, 96),
        ("geometry_quality_flag", ogr.OFTString, 128),
    ]
    reach_layer = target.CreateLayer("centerline_by_reach", out_srs, ogr.wkbMultiLineString)
    add_fields(reach_layer, reach_fields)
    node_fields = [("node_id", ogr.OFTString, 64), ("reach_id", ogr.OFTString, 64), ("node_type", ogr.OFTString, 24), ("chainage_km", ogr.OFTReal, 0)]
    node_layer = target.CreateLayer("network_nodes", out_srs, ogr.wkbPoint)
    add_fields(node_layer, node_fields)
    qc_fields = [("reach_id", ogr.OFTString, 64), ("flag", ogr.OFTString, 96), ("detail", ogr.OFTString, 254)]
    qc_layer = target.CreateLayer("centerline_qc_points", out_srs, ogr.wkbPoint)
    add_fields(qc_layer, qc_fields)

    source_metadata = source_qc.get("source") or {}
    source_version = str(source_metadata.get("expected_product") or "HydroRIVERS_VERSION_UNRECORDED")
    package_hash = str(source_metadata.get("package_sha256") or sha256(source_path))
    centerline_version = f"hydrorivers_v10:{package_hash[:16]}"
    for order_index, (reach_id, item) in enumerate(selected_by_reach.items(), 1):
        multi = ogr.Geometry(ogr.wkbMultiLineString)
        source_ids = []
        for fid, part in zip(item["chain"], item["parts"]):
            candidate = item["candidates"][fid]
            geometry_wgs = transform_geometry(part, source_srs, out_srs)
            multi.AddGeometry(geometry_wgs)
            feature = ogr.Feature(full_layer.GetLayerDefn())
            feature.SetField("reach_id", reach_id)
            feature.SetField("source_feature_id", fid)
            if candidate["next_down"] is not None:
                feature.SetField("next_down", candidate["next_down"])
            feature.SetField("dis_av_cms", candidate["discharge"])
            feature.SetField("length_km", candidate["length_km"] or transform_geometry(part, source_srs, utm_srs(32.5, 18)).Length() / 1000.0)
            feature.SetField("source_version", source_version)
            feature.SetField("geometry_quality_flag", "SOURCE_GEOMETRY_PENDING_WATER_MASK_REVIEW")
            feature.SetGeometry(geometry_wgs)
            full_layer.CreateFeature(feature)
            source_ids.append(fid)

        start_point = multi.GetGeometryRef(0).GetPoint(0)[:2]
        last_part = multi.GetGeometryRef(multi.GetGeometryCount() - 1)
        end_point = last_part.GetPoint(last_part.GetPointCount() - 1)[:2]
        from_node = f"{reach_id}:upstream"
        to_node = f"{reach_id}:downstream"
        feature = ogr.Feature(reach_layer.GetLayerDefn())
        for name, value in {
            "reach_id": reach_id, "from_node": from_node, "to_node": to_node,
            "length_km": item["length_km"], "upstream_downstream_order": order_index,
            "start_chainage_km": 0.0, "end_chainage_km": item["length_km"],
            "source_feature_ids": json.dumps(source_ids), "source_version": source_version,
            "centerline_version": centerline_version,
            "geometry_quality_flag": "SOURCE_CONNECTED_PENDING_WATER_MASK_REVIEW",
        }.items():
            feature.SetField(name, value)
        feature.SetGeometry(multi)
        reach_layer.CreateFeature(feature)
        for node_id, node_type, coordinates, chainage in (
            (from_node, "upstream", start_point, 0.0),
            (to_node, "downstream", end_point, item["length_km"]),
        ):
            node = ogr.Feature(node_layer.GetLayerDefn())
            node.SetField("node_id", node_id)
            node.SetField("reach_id", reach_id)
            node.SetField("node_type", node_type)
            node.SetField("chainage_km", chainage)
            geometry = ogr.Geometry(ogr.wkbPoint)
            geometry.AddPoint_2D(*coordinates)
            node.SetGeometry(geometry)
            node_layer.CreateFeature(node)
        for coordinates, flag in ((start_point, "UPSTREAM_ENDPOINT"), (end_point, "DOWNSTREAM_ENDPOINT")):
            marker = ogr.Feature(qc_layer.GetLayerDefn())
            marker.SetField("reach_id", reach_id)
            marker.SetField("flag", flag)
            marker.SetField("detail", "HydroRIVERS endpoint; verify against retained water masks before final use.")
            geometry = ogr.Geometry(ogr.wkbPoint)
            geometry.AddPoint_2D(*coordinates)
            marker.SetGeometry(geometry)
            qc_layer.CreateFeature(marker)
    target = None
    dataset = None

    check_ds = ogr.Open(str(temporary), 0)
    check_layer = check_ds.GetLayerByName("centerline_by_reach") if check_ds else None
    if check_layer is None or check_layer.GetFeatureCount() != len(reaches):
        raise SystemExit("CENTERLINE_OUTPUT_VALIDATION_FAILED")
    check_ds = None
    backup = ""
    manifest_path = Path(args.manifest)
    manifest_backup = ""
    if output.exists():
        previous_hash = sha256(output)
        backup_path = output.with_name(f"{output.stem}.previous.{previous_hash[:12]}{output.suffix}")
        if backup_path.exists():
            raise SystemExit(f"Recoverable backup already exists: {backup_path}")
        manifest_backup_path = manifest_path.with_name(
            f"{manifest_path.stem}.previous.{previous_hash[:12]}{manifest_path.suffix}"
        )
        if manifest_path.exists() and manifest_backup_path.exists():
            raise SystemExit(f"Recoverable manifest backup already exists: {manifest_backup_path}")
        output.replace(backup_path)
        backup = str(backup_path)
        if manifest_path.exists():
            manifest_path.replace(manifest_backup_path)
            manifest_backup = str(manifest_backup_path)
    temporary.replace(output)
    manifest = {
        "status": "AUTHORITATIVE_SOURCE_CENTERLINE_BUILT",
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "centerline_path": str(output),
        "centerline_sha256": sha256(output),
        "centerline_version": centerline_version,
        "source_path": str(source_path),
        "source_file_sha256": sha256(source_path),
        "source_package_sha256": package_hash,
        "source_version": source_version,
        "source_validation_qc": str(Path(args.qc_json)),
        "source_validation_qc_sha256": sha256(Path(args.qc_json)),
        "config": str(Path(args.config)),
        "config_sha256": sha256(Path(args.config)),
        "build_qc": str(BUILD_QC),
        "build_qc_sha256": sha256(BUILD_QC),
        "reach_ids": list(selected_by_reach),
        "reach_count": len(reaches),
        "output_layers": ["centerline_full", "centerline_by_reach", "network_nodes", "centerline_qc_points"],
        "approved_for_cross_sections": True,
        "water_mask_review_status": "PENDING",
        "candidate_reference_points_used": False,
        "recoverable_previous_output": backup,
        "recoverable_previous_manifest": manifest_backup,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(output), "manifest": str(manifest_path), "recoverable_previous_output": backup, "source_sha256": sha256(source_path), "source_package_sha256": package_hash, "centerline_version": centerline_version, "reach_count": len(reaches)}, ensure_ascii=False))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(ROOT / "config" / "river_recession_study.yaml"))
    result.add_argument("--source", required=True)
    result.add_argument("--output", default=str(DEFAULT_OUTPUT))
    result.add_argument("--qc-json", default=str(DEFAULT_QC))
    result.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    result.add_argument("--reach-id", action="append")
    result.add_argument("--resume", action="store_true")
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--check", action="store_true")
    result.add_argument("--from-date", help="Accepted for common CLI compatibility; not used by static hydrography.")
    result.add_argument("--to-date", help="Accepted for common CLI compatibility; not used by static hydrography.")
    return result


if __name__ == "__main__":
    sys.exit(build(parser().parse_args()))
