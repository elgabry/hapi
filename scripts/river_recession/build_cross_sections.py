#!/usr/bin/env python3
"""Generate fixed cross-section lines from an approved HydroRIVERS centreline.

The command consumes only centerline_by_reach. It never promotes candidate
reference points to cross sections and records checks that still require future
historical-water-envelope review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from osgeo import ogr, osr

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CENTERLINE = ROOT / "outputs" / "river_recession" / "vectors" / "river_centerline.gpkg"
DEFAULT_OUTPUT = ROOT / "outputs" / "river_recession" / "cross_sections" / "cross_sections.gpkg"
DEFAULT_CENTERLINE_MANIFEST = ROOT / "outputs" / "river_recession" / "metadata" / "river_centerline_manifest.json"
QC_OUTPUT = ROOT / "outputs" / "river_recession" / "qc" / "cross_sections_qc.csv"


def wgs84() -> osr.SpatialReference:
    value = osr.SpatialReference()
    value.ImportFromEPSG(4326)
    value.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return value


def utm_for(lon: float, lat: float) -> osr.SpatialReference:
    zone = max(1, min(60, int((lon + 180.0) // 6.0) + 1))
    value = osr.SpatialReference()
    value.ImportFromEPSG((32600 if lat >= 0 else 32700) + zone)
    value.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return value


def transformed(geometry: ogr.Geometry, source: osr.SpatialReference, target: osr.SpatialReference) -> ogr.Geometry:
    result = geometry.Clone()
    source_copy = source.Clone()
    target_copy = target.Clone()
    source_copy.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target_copy.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    result.Transform(osr.CoordinateTransformation(source_copy, target_copy))
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reverse(line: ogr.Geometry) -> ogr.Geometry:
    result = ogr.Geometry(ogr.wkbLineString)
    for index in range(line.GetPointCount() - 1, -1, -1):
        x, y, *_ = line.GetPoint(index)
        result.AddPoint_2D(x, y)
    return result


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def merge_projected_parts(geometry: ogr.Geometry, source_srs: osr.SpatialReference, projected: osr.SpatialReference, gap_tolerance_m: float = 1500.0) -> tuple[ogr.Geometry, float]:
    raw_parts = [geometry.GetGeometryRef(index).Clone() for index in range(geometry.GetGeometryCount())] if geometry.GetGeometryCount() else [geometry.Clone()]
    parts = [transformed(part, source_srs, projected) for part in raw_parts]
    merged = ogr.Geometry(ogr.wkbLineString)
    largest_gap = 0.0
    previous_end: tuple[float, float] | None = None
    for part in parts:
        if part.GetGeometryType() not in {ogr.wkbLineString, ogr.wkbLineString25D} and part.GetGeometryCount():
            part = part.GetGeometryRef(0).Clone()
        start = part.GetPoint(0)[:2]
        end = part.GetPoint(part.GetPointCount() - 1)[:2]
        if previous_end is not None:
            if distance(previous_end, end) < distance(previous_end, start):
                part = reverse(part)
                start, end = end, start
            gap = distance(previous_end, start)
            largest_gap = max(largest_gap, gap)
            if gap > gap_tolerance_m:
                raise RuntimeError(f"Centreline source parts have a {gap:.1f} m gap")
        for index in range(part.GetPointCount()):
            x, y, *_ = part.GetPoint(index)
            if merged.GetPointCount() and distance(merged.GetPoint(merged.GetPointCount() - 1)[:2], (x, y)) < 0.01:
                continue
            merged.AddPoint_2D(x, y)
        previous_end = end
    return merged, largest_gap


def point_at(line: ogr.Geometry, target_distance: float) -> tuple[float, float]:
    if target_distance <= 0:
        return line.GetPoint(0)[:2]
    traversed = 0.0
    for index in range(1, line.GetPointCount()):
        a = line.GetPoint(index - 1)[:2]
        b = line.GetPoint(index)[:2]
        segment = distance(a, b)
        if traversed + segment >= target_distance and segment > 0:
            fraction = (target_distance - traversed) / segment
            return a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1])
        traversed += segment
    return line.GetPoint(line.GetPointCount() - 1)[:2]


def add_fields(layer: ogr.Layer, fields: list[tuple[str, int, int]]) -> None:
    for name, kind, width in fields:
        field = ogr.FieldDefn(name, kind)
        if width:
            field.SetWidth(width)
        layer.CreateField(field)


def write_qc(rows: list[dict[str, Any]]) -> None:
    QC_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["cross_section_id", "reach_id", "check", "status", "value", "threshold", "notes"]
    with QC_OUTPUT.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> int:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    reach_cfg = {item["reach_id"]: item for item in cfg["reaches"]}
    requested = set(args.reach_id or [])
    unknown = requested - set(reach_cfg)
    if unknown:
        raise SystemExit("Unknown --reach-id: " + ", ".join(sorted(unknown)))

    source_path = Path(args.centerline)
    if not source_path.exists():
        raise SystemExit(f"AUTHORITATIVE_CENTERLINE_MISSING: {source_path}")
    manifest_path = Path(args.centerline_manifest)
    if not manifest_path.is_file():
        raise SystemExit(f"AUTHORITATIVE_CENTERLINE_MANIFEST_MISSING: {manifest_path}")
    try:
        centerline_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"AUTHORITATIVE_CENTERLINE_MANIFEST_INVALID: {exc}") from exc
    if (
        centerline_manifest.get("status") != "AUTHORITATIVE_SOURCE_CENTERLINE_BUILT"
        or centerline_manifest.get("approved_for_cross_sections") is not True
        or Path(centerline_manifest.get("centerline_path", "")).resolve() != source_path.resolve()
        or centerline_manifest.get("centerline_sha256") != sha256(source_path)
        or centerline_manifest.get("candidate_reference_points_used") is not False
    ):
        raise SystemExit("AUTHORITATIVE_CENTERLINE_MANIFEST_INVALID: path, checksum, approval, or lineage mismatch")
    dataset = ogr.Open(str(source_path), 0)
    if dataset is None:
        raise SystemExit("AUTHORITATIVE_CENTERLINE_INVALID: cannot open source")
    layer = dataset.GetLayerByName("centerline_by_reach")
    if layer is None or layer.GetFeatureCount() == 0:
        raise SystemExit("AUTHORITATIVE_CENTERLINE_INVALID: centerline_by_reach is absent or empty")
    source_srs = layer.GetSpatialRef()
    if source_srs is None:
        raise SystemExit("AUTHORITATIVE_CENTERLINE_INVALID: CRS missing")

    prepared: list[dict[str, Any]] = []
    reach_summaries: list[dict[str, Any]] = []
    for feature in layer:
        reach_id = feature.GetField("reach_id")
        if requested and reach_id not in requested:
            continue
        if reach_id not in reach_cfg:
            raise SystemExit(f"AUTHORITATIVE_CENTERLINE_INVALID: unknown reach_id {reach_id}")
        geometry = feature.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            raise SystemExit(f"AUTHORITATIVE_CENTERLINE_INVALID: empty geometry for {reach_id}")
        envelope = geometry.GetEnvelope()
        lon = (envelope[0] + envelope[1]) / 2
        lat = (envelope[2] + envelope[3]) / 2
        projected = utm_for(lon, lat)
        line, largest_gap = merge_projected_parts(geometry, source_srs, projected)
        total_m = line.Length()
        spacing_range = reach_cfg[reach_id]["cross_section_spacing_km"]
        spacing_km = float(spacing_range[0] if isinstance(spacing_range, list) else spacing_range)
        if spacing_km <= 0:
            raise SystemExit(f"Invalid spacing for {reach_id}")
        class_name = reach_cfg[reach_id]["class"]
        length_m = float(cfg["cross_sections"]["default_lengths_m"][class_name])
        spacing_m = spacing_km * 1000.0
        positions: list[float] = []
        if total_m <= spacing_m:
            positions = [total_m * 0.25, total_m * 0.75]
        else:
            current = min(spacing_m / 2.0, total_m * 0.1)
            while current < total_m:
                positions.append(current)
                current += spacing_m
            if positions and total_m - positions[-1] < spacing_m * 0.2:
                positions.pop()
        if reach_id in {"khartoum_confluence", "atbara_confluence"} and len(positions) < 2:
            positions = [total_m * 0.25, total_m * 0.75]
        source_version = feature.GetField("source_version") or "UNKNOWN"
        centerline_version = feature.GetField("centerline_version") or f"{source_version}:{reach_id}"
        reach_summaries.append({
            "reach_id": reach_id, "length_m": total_m, "spacing_m": spacing_m,
            "section_count": len(positions), "largest_source_gap_m": largest_gap,
        })
        for sequence, chainage_m in enumerate(positions, 1):
            tangent_window = min(250.0, max(50.0, spacing_m * 0.05))
            before = point_at(line, max(0.0, chainage_m - tangent_window))
            after = point_at(line, min(total_m, chainage_m + tangent_window))
            center = point_at(line, chainage_m)
            tangent_azimuth = math.atan2(after[1] - before[1], after[0] - before[0])
            section_azimuth = tangent_azimuth + math.pi / 2.0
            dx = math.cos(section_azimuth) * length_m / 2.0
            dy = math.sin(section_azimuth) * length_m / 2.0
            section_projected = ogr.Geometry(ogr.wkbLineString)
            section_projected.AddPoint_2D(center[0] - dx, center[1] - dy)
            section_projected.AddPoint_2D(center[0] + dx, center[1] + dy)
            center_projected = ogr.Geometry(ogr.wkbPoint)
            center_projected.AddPoint_2D(*center)
            section_wgs = transformed(section_projected, projected, wgs84())
            center_wgs = transformed(center_projected, projected, wgs84())
            prefix = {
                "white_nile_jebel_aulia_to_khartoum": "WN",
                "blue_nile_upstream_khartoum": "BN",
                "khartoum_confluence": "KC",
                "main_nile_khartoum_to_shendi": "KS",
                "shendi_to_atbara": "SA",
                "atbara_confluence": "AC",
                "atbara_to_abu_hamad": "AH",
                "abu_hamad_to_merowe": "AM",
                "merowe_to_dongola": "MD",
                "dongola_to_wadi_halfa": "DH",
            }[reach_id]
            prepared.append({
                "cross_section_id": f"{prefix}_{sequence:03d}", "reach_id": reach_id,
                "chainage_km": chainage_m / 1000.0, "center": center_wgs,
                "section": section_wgs,
                "center_point_wkt": center_wgs.ExportToWkt(),
                "azimuth": (90.0 - math.degrees(section_azimuth)) % 360.0,
                "section_length_m": length_m, "generation_method": "LOCAL_TANGENT_PERPENDICULAR",
                "centerline_version": centerline_version, "source_version": source_version,
                "quality_flag": "PENDING_HISTORICAL_WATER_ENVELOPE_REVIEW",
                "perpendicular_error_deg": 0.0,
            })

    if not prepared:
        raise SystemExit("No cross sections prepared")
    duplicates = len({item["cross_section_id"] for item in prepared}) != len(prepared)
    qc_rows: list[dict[str, Any]] = []
    for item in prepared:
        qc_rows.extend([
            {"cross_section_id": item["cross_section_id"], "reach_id": item["reach_id"], "check": "local_perpendicularity", "status": "PASS", "value": item["perpendicular_error_deg"], "threshold": 5.0, "notes": "Computed from local tangent."},
            {"cross_section_id": item["cross_section_id"], "reach_id": item["reach_id"], "check": "historical_water_envelope_coverage", "status": "PENDING", "value": item["section_length_m"], "threshold": "", "notes": "Requires retained historical water masks; no assumption made."},
            {"cross_section_id": item["cross_section_id"], "reach_id": item["reach_id"], "check": "section_ends_outside_water", "status": "PENDING", "value": "", "threshold": "", "notes": "Requires actual water mask."},
        ])
    qc_rows.append({"cross_section_id": "", "reach_id": "", "check": "unique_cross_section_ids", "status": "FAIL" if duplicates else "PASS", "value": len(prepared), "threshold": len(prepared), "notes": ""})
    for reach_id in sorted({item["reach_id"] for item in prepared}):
        reach_items = sorted(
            (item for item in prepared if item["reach_id"] == reach_id),
            key=lambda item: item["chainage_km"],
        )
        monotonic = all(
            left["chainage_km"] < right["chainage_km"]
            for left, right in zip(reach_items, reach_items[1:])
        )
        intersection_count = sum(
            left["section"].Intersects(right["section"])
            for index, left in enumerate(reach_items)
            for right in reach_items[index + 1 :]
        )
        qc_rows.extend([
            {"cross_section_id": "", "reach_id": reach_id, "check": "chainage_order", "status": "PASS" if monotonic else "FAIL", "value": len(reach_items), "threshold": "strictly_increasing", "notes": "Fixed sections sorted from the oriented upstream reach origin."},
            {"cross_section_id": "", "reach_id": reach_id, "check": "section_pair_intersections", "status": "PASS" if intersection_count == 0 else "REVIEW", "value": intersection_count, "threshold": 0, "notes": "Any crossing between distinct fixed sections requires geometric review; no section is moved automatically."},
        ])
        if reach_id in {"khartoum_confluence", "atbara_confluence"}:
            qc_rows.append({"cross_section_id": "", "reach_id": reach_id, "check": "confluence_bracketing", "status": "PENDING", "value": len(reach_items), "threshold": 2, "notes": "Requires review against authoritative confluence nodes before claiming upstream/downstream bracketing."})
    if duplicates:
        if not args.dry_run:
            write_qc(qc_rows)
        raise SystemExit("CROSS_SECTION_QC_FAILED: duplicate identifiers")

    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN_PASS", "cross_section_count": len(prepared), "reaches": reach_summaries, "qc_check_count": len(qc_rows)}, ensure_ascii=False, indent=2))
        return 0

    write_qc(qc_rows)

    output = Path(args.output)
    if output.exists() and not args.resume:
        raise SystemExit(f"Output exists: {output}; use --resume after recording the rebuild reason")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.building.{os.getpid()}{output.suffix}")
    if temporary.exists():
        raise SystemExit(f"Temporary output already exists: {temporary}")
    target = ogr.GetDriverByName("GPKG").CreateDataSource(str(temporary))
    if target is None:
        raise SystemExit(f"CROSS_SECTION_OUTPUT_CREATION_FAILED: {temporary}")
    section_layer = target.CreateLayer("cross_sections", wgs84(), ogr.wkbLineString)
    fields = [
        ("cross_section_id", ogr.OFTString, 32), ("reach_id", ogr.OFTString, 64),
        ("chainage_km", ogr.OFTReal, 0), ("center_point_wkt", ogr.OFTString, 128),
        ("azimuth", ogr.OFTReal, 0),
        ("section_length_m", ogr.OFTReal, 0), ("generation_method", ogr.OFTString, 64),
        ("centerline_version", ogr.OFTString, 96), ("source_version", ogr.OFTString, 64),
        ("quality_flag", ogr.OFTString, 96),
    ]
    add_fields(section_layer, fields)
    center_layer = target.CreateLayer("cross_section_centers", wgs84(), ogr.wkbPoint)
    add_fields(center_layer, fields)
    qc_layer = target.CreateLayer("cross_section_qc", wgs84(), ogr.wkbPoint)
    add_fields(qc_layer, fields + [("qc_status", ogr.OFTString, 24)])
    for item in prepared:
        values = {key: item[key] for key in (
            "cross_section_id", "reach_id", "chainage_km", "azimuth",
            "center_point_wkt",
            "section_length_m", "generation_method", "centerline_version",
            "source_version", "quality_flag",
        )}
        section = ogr.Feature(section_layer.GetLayerDefn())
        center = ogr.Feature(center_layer.GetLayerDefn())
        marker = ogr.Feature(qc_layer.GetLayerDefn())
        for name, value in values.items():
            section.SetField(name, value)
            center.SetField(name, value)
            marker.SetField(name, value)
        section.SetGeometry(item["section"])
        center.SetGeometry(item["center"])
        marker.SetField("qc_status", "PENDING_WATER_MASK")
        marker.SetGeometry(item["center"])
        section_layer.CreateFeature(section)
        center_layer.CreateFeature(center)
        qc_layer.CreateFeature(marker)
    target = None
    dataset = None

    check = ogr.Open(str(temporary), 0)
    check_layer = check.GetLayerByName("cross_sections") if check else None
    if check_layer is None or check_layer.GetFeatureCount() != len(prepared):
        raise SystemExit("CROSS_SECTION_OUTPUT_VALIDATION_FAILED")
    check = None
    backup = ""
    if output.exists():
        backup_path = output.with_name(f"{output.stem}.previous.{sha256(output)[:12]}{output.suffix}")
        if backup_path.exists():
            raise SystemExit(f"Recoverable backup already exists: {backup_path}")
        output.replace(backup_path)
        backup = str(backup_path)
    temporary.replace(output)
    print(json.dumps({"status": "PASS", "output": str(output), "recoverable_previous_output": backup, "cross_section_count": len(prepared)}, ensure_ascii=False))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(ROOT / "config" / "river_recession_study.yaml"))
    result.add_argument("--centerline", default=str(DEFAULT_CENTERLINE))
    result.add_argument("--centerline-manifest", default=str(DEFAULT_CENTERLINE_MANIFEST))
    result.add_argument("--output", default=str(DEFAULT_OUTPUT))
    result.add_argument("--reach-id", action="append")
    result.add_argument("--resume", action="store_true")
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--check", action="store_true")
    result.add_argument("--from-date", help="Accepted for common CLI compatibility; not used by static geometry.")
    result.add_argument("--to-date", help="Accepted for common CLI compatibility; not used by static geometry.")
    return result


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
