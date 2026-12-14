#!/usr/bin/env python3
"""Bounded AOI-area Earth Engine Pilot for the Khartoum confluence.

The module is deliberately narrow.  Its host-canary execution path is locked
to ``khartoum_confluence`` and June 2026.  That path materializes exactly one
Sentinel-1 water mask and stops for raster QC.  Later phases stay available as
plans but are not reachable through the host-canary contract:

* June 2026 (the catalog-confirmed latest complete common S1/S2 month), and
* June 2025 (the same calendar month one year earlier).

It never builds a centerline, cross-section, river width, discharge proxy, or
full-record time series.  Dry-run is fully offline and does not import Earth
Engine.  Execution reuses INWO's existing initializer and permits only bounded
single-band binary-mask downloads.  Signed download URLs are never logged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

import yaml

try:  # Works both as a repository module and as a directly-invoked script.
    from scripts.river_recession.check_earth_engine_access import (
        authentication_mode,
        classify_error,
        configured_project_id,
        initialize_existing_earth_engine,
        sanitize_error,
    )
    from scripts.river_recession.check_production_integrity import (
        DEFAULT_DATABASE as DEFAULT_PRODUCTION_DATABASE,
        DEFAULT_SNAPSHOT_MANIFEST,
        evaluate as evaluate_production_integrity,
    )
    from scripts.river_recession.earth_engine_crs import (
        canonicalize_earth_engine_crs,
    )
    from scripts.river_recession.manage_khartoum_pilot_code_manifest import (
        CodeManifestError,
        DEFAULT_OUTPUT as DEFAULT_CODE_MANIFEST,
        default_paths as code_manifest_paths,
        verify_manifest as verify_code_manifest,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use
    from check_earth_engine_access import (  # type: ignore
        authentication_mode,
        classify_error,
        configured_project_id,
        initialize_existing_earth_engine,
        sanitize_error,
    )
    from check_production_integrity import (  # type: ignore
        DEFAULT_DATABASE as DEFAULT_PRODUCTION_DATABASE,
        DEFAULT_SNAPSHOT_MANIFEST,
        evaluate as evaluate_production_integrity,
    )
    from earth_engine_crs import canonicalize_earth_engine_crs  # type: ignore
    from manage_khartoum_pilot_code_manifest import (  # type: ignore
        CodeManifestError,
        DEFAULT_OUTPUT as DEFAULT_CODE_MANIFEST,
        default_paths as code_manifest_paths,
        verify_manifest as verify_code_manifest,
    )


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STUDY_CONFIG = ROOT / "config" / "river_recession_study.yaml"
DEFAULT_EE_CONFIG = ROOT / "config" / "river_recession_earth_engine.yaml"
DEFAULT_CATALOG = (
    ROOT / "outputs" / "river_recession" / "tables" /
    "earth_engine_monthly_availability.csv"
)
DEFAULT_ACCESS_QC = (
    ROOT / "outputs" / "river_recession" / "qc" / "earth_engine_access_qc.json"
)
DEFAULT_CATALOG_QC = (
    ROOT / "outputs" / "river_recession" / "qc" / "earth_engine_catalog_qc.json"
)
DEFAULT_APPROVAL = (
    ROOT / "outputs" / "river_recession" / "metadata" /
    "khartoum_area_pilot_approval.json"
)
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "river_recession" / "pilot"
DEFAULT_FIRST_OUTPUT_QC = (
    DEFAULT_OUTPUT_ROOT / "qc" / "khartoum_2026_first_output_approval.json"
)
DEFAULT_JUNE_2026_QC = (
    DEFAULT_OUTPUT_ROOT / "qc" / "khartoum_2026_phase_approval.json"
)

AOI_ID = "khartoum_confluence"
HOST_CANARY_PERIOD = "2026-06"
HOST_CANARY_PERIOD_ID = "2026_06"
PERIODS: tuple[tuple[str, str, str], ...] = (
    ("2026_06", "2026-06-01", "2026-07-01"),
    ("2025_06", "2025-06-01", "2025-07-01"),
)
PHASE_2026_HOST_CANARY = "JUNE_2026_HOST_CANARY"
PHASE_2026_FIRST_OUTPUT = "JUNE_2026_FIRST_OUTPUT"
PHASE_2026_REMAINDER = "JUNE_2026_REMAINDER"
PHASE_2025 = "JUNE_2025_AFTER_2026_QC"
PHASE_MULTIYEAR_SINGLE_OUTPUT = "JUNE_MULTIYEAR_SINGLE_OUTPUT"
FIRST_OUTPUT_AUTHORIZATION_STATUS = "JUNE_2026_FIRST_OUTPUT_HOST_CANARY_AUTHORIZED"
AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID = "c421c1b6cbc724257238cdc2"
AUTHORIZED_FIRST_OUTPUT_FILENAME = (
    "khartoum_confluence_2026_06_sentinel1_vv_otsu_primary_orbit_water_mask.tif"
)
EXECUTION_PHASES = (
    PHASE_2026_HOST_CANARY,
    PHASE_2026_FIRST_OUTPUT,
    PHASE_2026_REMAINDER,
    PHASE_2025,
    PHASE_MULTIYEAR_SINGLE_OUTPUT,
)
S1_COLLECTION = "COPERNICUS/S1_GRD"
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
JRC_COLLECTION = "JRC/GSW1_4/MonthlyHistory"
JRC_START = "1984-03-01"
JRC_END_EXCLUSIVE = "2022-01-01"
JRC_REFERENCE_MONTH = 6
GEOMETRY_CRS = "EPSG:4326"
OUTPUT_CRS = "EPSG:32636"
KHARTOUM_ANALYSIS_CRS = "EPSG:32636"
AREA_METHOD = "EE_PIXEL_AREA_SUM"
AREA_CRS_SCOPE = "KHARTOUM_PILOT_ONLY"
BINARY_MASK_DTYPE = "uint8"
BINARY_MASK_NODATA = 255
BINARY_MASK_VALID_CLASSES = (0, 1, 255)
WATER_MASK_ENCODING_METHOD = "EE_EXPLICIT_VALID_DOMAIN_UINT8_0_1_NODATA_255"
SENSOR_AREA_SCALES_M = {
    "Sentinel-1": 10,
    "Sentinel-2": 20,
    "JRC-GSW": 30,
}
S1_S2_COMPARISON_SCALE_M = 20
JRC_COMPARISON_SCALE_M = 30
PROCESSING_VERSION = "rr_khartoum_area_pilot_v4"
GIB = 1024 ** 3

MAX_CONCURRENT_EXPORTS = 2
MAX_ANALYSIS_USAGE_GB = 45
STORAGE_RESERVE_GB = 20
MAX_EXPORT_PIXELS = 50_000_000
MAX_DOWNLOAD_BYTES = 2 * GIB
DOWNLOAD_CHUNK_BYTES = 1024 * 1024

TASK_LOG_FIELDS = (
    "run_id", "task_id", "internal_job_id", "study_aoi_id", "reach_id",
    "collection_id", "processing_method", "time_start", "time_end",
    "export_type", "destination", "submitted_at", "started_at",
    "completed_at", "status", "retry_count", "output_path",
    "output_checksum", "error_type", "error_message_sanitized",
    "processing_version",
)
ALLOWED_TASK_STATES = {
    "PLANNED", "SUBMITTED", "RUNNING", "COMPLETED", "FAILED",
    "CANCELLED", "QUOTA_BLOCKED", "AUTH_BLOCKED", "VALIDATION_FAILED",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected mapping in {path.name}")
    return value


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _bbox(study_config: Mapping[str, Any]) -> tuple[float, float, float, float]:
    for reach in study_config.get("reaches", []):
        if isinstance(reach, Mapping) and reach.get("reach_id") == AOI_ID:
            values = reach.get("planning_bbox_wgs84")
            if not isinstance(values, list) or len(values) != 4:
                break
            bbox = tuple(float(value) for value in values)
            xmin, ymin, xmax, ymax = bbox
            if not (-180 <= xmin < xmax <= 180 and -90 <= ymin < ymax <= 90):
                break
            return bbox
    raise ValueError(f"valid planning_bbox_wgs84 missing for {AOI_ID}")


def bbox_area_km2(bbox: Sequence[float]) -> float:
    """WGS84 geodesic rectangle area, used for resource preflight only."""
    xmin, ymin, xmax, ymax = (float(value) for value in bbox)
    try:
        from pyproj import Geod

        area_m2, _perimeter = Geod(ellps="WGS84").polygon_area_perimeter(
            [xmin, xmax, xmax, xmin], [ymin, ymin, ymax, ymax]
        )
        return abs(float(area_m2)) / 1_000_000.0
    except ImportError:  # pragma: no cover - repository geospatial env includes pyproj
        xmin_r, ymin_r, xmax_r, ymax_r = map(math.radians, (xmin, ymin, xmax, ymax))
        radius_km = 6371.0088
        return radius_km ** 2 * abs(xmax_r - xmin_r) * abs(
            math.sin(ymax_r) - math.sin(ymin_r)
        )


def expected_pixels(area_km2: float, scale_m: int) -> int:
    return int(math.ceil(area_km2 * 1_000_000 / (scale_m * scale_m)))


def estimated_binary_cog_bytes(pixel_count: int) -> int:
    """Conservative planning size; actual DEFLATE output is measured later."""
    return max(64 * 1024, int(math.ceil(pixel_count * 1.35)))


def _catalog_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def catalog_counts(path: Path) -> dict[tuple[str, str, int, int], int | None]:
    counts: dict[tuple[str, str, int, int], int | None] = {}
    for row in _catalog_rows(path):
        if row.get("study_aoi_id") != AOI_ID:
            continue
        try:
            key = (
                AOI_ID,
                row["collection_id"],
                int(row["year"]),
                int(row["month"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        if row.get("query_status") not in {"COMPLETE", "PASS", "SUCCESS"}:
            counts[key] = None
            continue
        try:
            value = (
                row.get("estimated_cloud_usable_count")
                if row.get("collection_id") == S2_COLLECTION
                and row.get("estimated_cloud_usable_count") not in (None, "")
                else row["image_count"]
            )
            counts[key] = int(value)
        except (KeyError, TypeError, ValueError):
            counts[key] = None
    return counts


def _artifact(
    *,
    period: str,
    sensor: str,
    method: str,
    kind: str,
    scale_m: int,
    filename: str,
    collection_id: str,
    area_km2: float,
    scene_count: int | None,
    dependencies: Sequence[str] = (),
    authorized_internal_job_id: str | None = None,
) -> dict[str, Any]:
    pixels = expected_pixels(area_km2, scale_m)
    generated_job_id = hashlib.sha256(
        f"{AOI_ID}|{period}|{sensor}|{method}|{kind}|{PROCESSING_VERSION}".encode()
    ).hexdigest()[:24]
    internal_job_id = authorized_internal_job_id or generated_job_id
    if not re.fullmatch(r"[0-9a-f]{24}", internal_job_id):
        raise ValueError("INTERNAL_JOB_ID_INVALID")
    return {
        "internal_job_id": internal_job_id,
        "study_aoi_id": AOI_ID,
        "period": period,
        "sensor": sensor,
        "collection_id": collection_id,
        "processing_method": method,
        "artifact_type": kind,
        "bands_exported": [kind],
        "scale_m": scale_m,
        "crs": canonicalize_earth_engine_crs(OUTPUT_CRS),
        "expected_pixels": pixels,
        "estimated_file_size_bytes": estimated_binary_cog_bytes(pixels),
        "source_scene_count": scene_count,
        "filename": filename,
        "destination": "LOCAL_BOUNDED_COG",
        "raw_scene_export": False,
        "dtype": BINARY_MASK_DTYPE,
        "nodata": BINARY_MASK_NODATA,
        "valid_classes": list(BINARY_MASK_VALID_CLASSES),
        "encoding_method": (
            WATER_MASK_ENCODING_METHOD
            if kind == "water_mask"
            else "BINARY_UINT8_NODATA_255_PENDING_ARTIFACT_SPECIFIC_REVIEW"
        ),
        "dependencies": list(dependencies),
        "processing_version": PROCESSING_VERSION,
        "status": "PLANNED",
    }


def build_offline_plan(
    study_config: Mapping[str, Any],
    ee_config: Mapping[str, Any],
    catalog_path: Path,
) -> dict[str, Any]:
    """Build a deterministic, network-free plan from materialized catalog rows."""
    bbox = _bbox(study_config)
    area_km2 = bbox_area_km2(bbox)
    area_contract = khartoum_area_contract(ee_config)
    counts = catalog_counts(catalog_path)
    artifacts: list[dict[str, Any]] = []
    blockers: list[dict[str, str]] = []

    if not counts:
        blockers.append({"gate": "catalog", "status": "MONTHLY_CATALOG_UNAVAILABLE"})

    for label, start, _end in PERIODS:
        year, month = (int(value) for value in start[:7].split("-"))
        s1_count = counts.get((AOI_ID, S1_COLLECTION, year, month))
        s2_count = counts.get((AOI_ID, S2_COLLECTION, year, month))
        for collection, count in ((S1_COLLECTION, s1_count), (S2_COLLECTION, s2_count)):
            if count is None:
                blockers.append({
                    "gate": f"catalog:{collection}:{label}",
                    "status": "CATALOG_COUNT_UNAVAILABLE",
                })
            elif count <= 0:
                blockers.append({
                    "gate": f"catalog:{collection}:{label}",
                    "status": "NO_MATCHING_SCENES_CONFIRMED",
                })

        s1_prefix = f"{AOI_ID}_{label}_sentinel1_vv_otsu_primary_orbit"
        artifacts.extend([
            _artifact(
                period=label, sensor="Sentinel-1", method="VV_OTSU_PER_AOI_PRIMARY_ORBIT",
                kind="water_mask", scale_m=10,
                filename=f"{s1_prefix}_water_mask.tif", collection_id=S1_COLLECTION,
                area_km2=area_km2, scene_count=s1_count,
                dependencies=("runtime_orbit_and_relative_orbit_inventory",),
                authorized_internal_job_id=(
                    AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID
                    if label == HOST_CANARY_PERIOD_ID else None
                ),
            ),
            _artifact(
                period=label, sensor="Sentinel-1", method="VV_VALID_DATA_PRIMARY_ORBIT",
                kind="valid_mask", scale_m=10,
                filename=f"{s1_prefix}_valid_mask.tif", collection_id=S1_COLLECTION,
                area_km2=area_km2, scene_count=s1_count,
                dependencies=("runtime_orbit_and_relative_orbit_inventory",),
            ),
        ])

        s2_prefix = f"{AOI_ID}_{label}_sentinel2_sr_harmonized"
        for method, kind, suffix in (
            ("SCL_QA60_MNDWI_THRESHOLD_0", "water_mask", "mndwi_water_mask"),
            ("SCL_QA60_AWEI_SH_THRESHOLD_0", "water_mask", "awei_sh_water_mask"),
            ("SCL_QA60_VALID", "valid_mask", "valid_mask"),
            ("MNDWI_VS_AWEI_SH_XOR", "disagreement_mask", "method_disagreement"),
        ):
            artifacts.append(_artifact(
                period=label, sensor="Sentinel-2", method=method, kind=kind,
                scale_m=20, filename=f"{s2_prefix}_{suffix}.tif",
                collection_id=S2_COLLECTION, area_km2=area_km2,
                scene_count=s2_count,
                dependencies=("SCL_CLEAR_4_5_6_7", "QA60_BITS_10_11_CLEAR", "B12_AT_20M"),
            ))

    jrc_june_count = sum(
        value
        for (aoi, collection, year, month), value in counts.items()
        if aoi == AOI_ID and collection == JRC_COLLECTION and month == 6
        and 1984 <= year <= 2021 and value is not None
    )
    jrc_prefix = f"{AOI_ID}_june_1984_2021_jrc_gsw1_4"
    jrc_all_month_count = sum(
        value
        for (aoi, collection, year, month), value in counts.items()
        if aoi == AOI_ID and collection == JRC_COLLECTION
        and 1984 <= year <= 2021 and value is not None
    )
    for method, kind, suffix, source_count in (
        ("JRC_ALL_MONTH_MAXIMUM_WATER_1984_2021", "water_mask", "historical_envelope", jrc_all_month_count),
        ("JRC_JUNE_OCCURRENCE_GTE_0_5", "water_mask", "monthly_reference_mask", jrc_june_count),
        ("JRC_JUNE_VALID_ANY_1984_2021", "valid_mask", "valid_mask", jrc_june_count),
    ):
        filename = (
            f"{AOI_ID}_all_months_1984_2021_jrc_gsw1_4_historical_envelope.tif"
            if method == "JRC_ALL_MONTH_MAXIMUM_WATER_1984_2021"
            else f"{jrc_prefix}_{suffix}.tif"
        )
        artifacts.append(_artifact(
            period="1984_03_to_2021_12_june_only", sensor="JRC-GSW",
            method=method, kind=kind, scale_m=30,
            filename=filename, collection_id=JRC_COLLECTION,
            area_km2=area_km2, scene_count=source_count,
        ))

    total_bytes = sum(item["estimated_file_size_bytes"] for item in artifacts)
    if area_km2 > float(ee_config.get("operational_limits", {}).get(
        "maximum_aoi_area_km2", 1500
    )):
        blockers.append({"gate": "aoi_area", "status": "MAXIMUM_AOI_AREA_EXCEEDED"})
    if any(item["expected_pixels"] > MAX_EXPORT_PIXELS for item in artifacts):
        blockers.append({"gate": "pixels", "status": "MAXIMUM_EXPORT_PIXELS_EXCEEDED"})
    if total_bytes > MAX_ANALYSIS_USAGE_GB * GIB:
        blockers.append({"gate": "storage_estimate", "status": "INSUFFICIENT_STORAGE"})

    # Area-only Pilot authorization is distinct from centerline/width geometry.
    authorization = ee_config.get("authorization", {})
    if authorization.get("pilot_export_execution") != FIRST_OUTPUT_AUTHORIZATION_STATUS:
        blockers.append({"gate": "pilot_export_execution", "status": "PILOT_EXPORT_NOT_APPROVED"})
    geometry_state = {
        "area_only_aoi_pilot": "AUTHORIZED_WITH_FIXED_BBOX_CHECKSUM",
        "authoritative_centerline_available": False,
        "fixed_cross_sections_available": False,
        "width_chainage_or_bank_metrics": "BLOCKED_BY_GEOMETRY",
    }

    return {
        "status": "DRY_RUN_COMPLETE",
        "study_id": "river_recession_sudan",
        "processing_version": PROCESSING_VERSION,
        "processing_mode": "EARTH_ENGINE_SERVER_SIDE",
        "earth_engine_imported": False,
        "earth_engine_initialized": False,
        "catalog_query_executed": False,
        "exports_submitted": 0,
        "downloads_started": 0,
        "task_log_mutated": False,
        "configuration_ready": not blockers,
        "execution_ready": False,
        "execution_blockers": blockers,
        "pending_runtime_gates": ["PRODUCTION_DATABASE_INTEGRITY_PREFLIGHT"],
        "scope": {
            "study_aoi_id": AOI_ID,
            "planning_bbox_wgs84": list(bbox),
            "planning_bbox_sha256": _json_sha256(list(bbox)),
            "estimated_area_km2": round(area_km2, 3),
            "periods": [
                {"period_id": label, "start": start, "end_exclusive": end}
                for label, start, end in PERIODS
            ],
            "sensors": ["Sentinel-1", "Sentinel-2", "JRC-GSW"],
            "river_width_calculation": False,
            "cross_section_calculation": False,
            "raw_scene_export": False,
        },
        "methods": {
            "sentinel_1": {
                "collection": S1_COLLECTION,
                "filter": "IW + VV + one consistent pass/relative-orbit group",
                "threshold": "AOI-specific Otsu from VV histogram",
                "morphology": "none",
            },
            "sentinel_2": {
                "collection": S2_COLLECTION,
                "cloud_shadow_mask": "SCL classes 4/5/6/7 AND QA60 bits 10/11 clear",
                "MNDWI": "(B3-B11)/(B3+B11), threshold > 0",
                "AWEI_sh": "B2+2.5*B3-1.5*(B8+B11)-0.25*B12, threshold > 0",
                "processing_scale_m": 20,
            },
            "jrc": {
                "collection": JRC_COLLECTION,
                "period": "1984-03 through 2021-12; all months for maximum envelope and June observations for monthly reference",
                "monthly_reference": "valid-observation occurrence >= 0.5",
                "role": "historical reference, not ground truth",
            },
            "metrics_and_comparisons": {
                **area_contract,
                "validity_rule": "pairwise common-valid area",
                "jaccard_zero_denominator": "null",
            },
        },
        "geometry_gate": geometry_state,
        "resource_limits": {
            "maximum_concurrent_exports": MAX_CONCURRENT_EXPORTS,
            "maximum_local_analysis_storage_gb": MAX_ANALYSIS_USAGE_GB,
            "storage_reserve_gb": STORAGE_RESERVE_GB,
            "maximum_export_pixels": MAX_EXPORT_PIXELS,
            "maximum_download_bytes_per_output": MAX_DOWNLOAD_BYTES,
            "estimated_total_output_bytes": total_bytes,
            "estimated_total_output_gb": round(total_bytes / GIB, 6),
        },
        "task_count": len(artifacts),
        "tasks": artifacts,
        "notes": [
            "Offline dry-run; no Earth Engine import, query, task, URL, or download.",
            "Planning bbox is authorized only for this checksum-bound AOI-area Pilot.",
            "Output list contains masks only; no raw reflectance or backscatter export.",
            "Thresholds and sensor comparisons are Pilot candidates, not final production choices.",
        ],
    }


def phase_tasks(plan: Mapping[str, Any], phase: str, requested_period: str | None = None) -> list[dict[str, Any]]:
    """Return the bounded task subset for exactly one execution phase."""
    tasks = [dict(item) for item in plan.get("tasks", [])]
    first = [
        item for item in tasks
        if item.get("period") == "2026_06"
        and item.get("sensor") == "Sentinel-1"
        and item.get("processing_method") == "VV_OTSU_PER_AOI_PRIMARY_ORBIT"
        and item.get("artifact_type") == "water_mask"
    ]
    if len(first) != 1:
        raise ValueError("INITIAL_2026_SINGLE_OUTPUT_TASK_NOT_UNIQUE")
    first_job_id = first[0]["internal_job_id"]
    if phase == PHASE_2026_HOST_CANARY:
        june_remainder = [
            item for item in tasks
            if item.get("period") == HOST_CANARY_PERIOD_ID
            and item.get("internal_job_id") != first_job_id
        ]
        jrc_reference = [item for item in tasks if item.get("sensor") == "JRC-GSW"]
        selected = first + june_remainder + jrc_reference
    elif phase == PHASE_2026_FIRST_OUTPUT:
        selected = first
    elif phase == PHASE_2026_REMAINDER:
        selected = [
            item for item in tasks
            if (
                item.get("period") == "2026_06"
                and item.get("internal_job_id") != first_job_id
            )
            or item.get("sensor") == "JRC-GSW"
        ]
    elif phase == PHASE_2025:
        selected = [item for item in tasks if item.get("period") == "2025_06"]
    elif phase == PHASE_MULTIYEAR_SINGLE_OUTPUT:
        allowed = {"2021-06", "2022-06", "2023-06", "2024-06", "2025-06"}
        if requested_period not in allowed:
            raise ValueError("MULTIYEAR_PHASE_PERIOD_NOT_AUTHORIZED")
        period_id = requested_period.replace("-", "_")
        candidates = [item for item in tasks if item.get("period") == "2025_06"
                      and item.get("sensor") == "Sentinel-1"
                      and item.get("processing_method") == "VV_OTSU_PER_AOI_PRIMARY_ORBIT"
                      and item.get("artifact_type") == "water_mask"]
        if len(candidates) != 1:
            raise ValueError("MULTIYEAR_SOURCE_TASK_NOT_UNIQUE")
        selected = [dict(candidates[0])]
        selected[0]["period"] = period_id
        selected[0]["time_start"] = f"{requested_period}-01"
        year = int(requested_period[:4])
        selected[0]["time_end"] = f"{year}-07-01"
        selected[0]["internal_job_id"] = f"khartoum_{period_id}_sentinel1_vv_otsu_primary_orbit_water_mask"
        selected[0]["filename"] = f"{AOI_ID}_{period_id}_sentinel1_vv_otsu_primary_orbit_water_mask.tif"
        selected[0]["host_sequence"] = 1
        selected[0]["canary_role"] = "MULTIYEAR_SINGLE_OUTPUT"
    else:
        raise ValueError(f"UNKNOWN_EXECUTION_PHASE: {phase}")
    modern_periods = {
        item["period"] for item in selected
        if item.get("period") in {"2026_06", "2025_06"}
    }
    if len(modern_periods) > 1:
        raise ValueError("PHASE_MIXES_2026_AND_2025")
    if phase == PHASE_2026_FIRST_OUTPUT and len(selected) != 1:
        raise ValueError("INITIAL_PHASE_MUST_HAVE_EXACTLY_ONE_OUTPUT")
    if phase == PHASE_MULTIYEAR_SINGLE_OUTPUT and len(selected) != 1:
        raise ValueError("MULTIYEAR_PHASE_MUST_HAVE_EXACTLY_ONE_OUTPUT")
    if phase == PHASE_2026_FIRST_OUTPUT:
        selected[0]["host_sequence"] = 1
        selected[0]["canary_role"] = "FIRST_RASTER_FAIL_FAST_GATE"
        if selected[0].get("internal_job_id") != AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID:
            raise ValueError("INITIAL_PHASE_AUTHORIZED_JOB_ID_MISMATCH")
    if phase == PHASE_2026_HOST_CANARY:
        if len(selected) != 9:
            raise ValueError("HOST_CANARY_MUST_HAVE_EXACTLY_NINE_OUTPUTS")
        if selected[0]["internal_job_id"] != first_job_id:
            raise ValueError("HOST_CANARY_FIRST_OUTPUT_MUST_BE_S1_WATER_MASK")
        if any(item.get("period") == "2025_06" for item in selected):
            raise ValueError("HOST_CANARY_MUST_NOT_INCLUDE_NEXT_PERIOD")
        if any(bool(item.get("raw_scene_export")) for item in selected):
            raise ValueError("HOST_CANARY_RAW_EXPORT_PROHIBITED")
        for sequence, item in enumerate(selected, start=1):
            item["host_sequence"] = sequence
            item["canary_role"] = (
                "FIRST_RASTER_FAIL_FAST_GATE" if sequence == 1 else "AFTER_CANARY_QC"
            )
    return selected


def phase_periods(phase: str, requested_period: str | None = None) -> tuple[tuple[str, str, str], ...]:
    if phase in {
        PHASE_2026_HOST_CANARY,
        PHASE_2026_FIRST_OUTPUT,
        PHASE_2026_REMAINDER,
    }:
        return (PERIODS[0],)
    if phase == PHASE_2025:
        return (PERIODS[1],)
    if phase == PHASE_MULTIYEAR_SINGLE_OUTPUT:
        if requested_period not in {"2021-06", "2022-06", "2023-06", "2024-06", "2025-06"}:
            raise ValueError("MULTIYEAR_PHASE_PERIOD_NOT_AUTHORIZED")
        year = int(requested_period[:4])
        return ((requested_period.replace("-", "_"), f"{requested_period}-01", f"{year}-07-01"),)
    raise ValueError(f"UNKNOWN_EXECUTION_PHASE: {phase}")


def phase_preview_plan(phase: str) -> list[dict[str, Any]]:
    if phase in {PHASE_2026_FIRST_OUTPUT, PHASE_MULTIYEAR_SINGLE_OUTPUT}:
        return []
    period = phase_periods(phase)[0][0]
    methods = [
        ("Sentinel-1", "VV_MEDIAN_BACKSCATTER_PREVIEW", "sentinel1_vv_backscatter_preview"),
    ]
    methods.extend([
        ("Sentinel-2", "SR_HARMONIZED_RGB_QC", "sentinel2_rgb_preview"),
        ("Sentinel-2", "MNDWI_PREVIEW", "sentinel2_mndwi_preview"),
        ("Sentinel-2", "AWEI_SH_PREVIEW", "sentinel2_awei_sh_preview"),
    ])
    return [
        {
            "period": period,
            "sensor": sensor,
            "method_id": method,
            "filename": f"{AOI_ID}_{period}_{suffix}.png",
            "request_type": "BOUNDED_SERVER_RENDERED_QC_THUMBNAIL_NOT_EXPORT_TASK",
            "raw_scene_export": False,
        }
        for sensor, method, suffix in methods
    ]


def _validated_phase_orbit(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    orbit_pass = value.get("orbitProperties_pass")
    relative = value.get("relativeOrbitNumber_start")
    if orbit_pass not in {"ASCENDING", "DESCENDING"}:
        return None
    try:
        relative_number = int(relative)
    except (TypeError, ValueError):
        return None
    if relative_number <= 0:
        return None
    return {
        "orbitProperties_pass": orbit_pass,
        "relativeOrbitNumber_start": relative_number,
        "selection_rule": "PINNED_BY_PRIOR_PHASE_QC",
    }


def phase_gate(
    phase: str,
    *,
    output_root: Path,
    first_output_qc: Path,
    june_2026_qc: Path,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Require checksum-bound QC before advancing beyond the first output."""
    if phase in {PHASE_2026_HOST_CANARY, PHASE_2026_FIRST_OUTPUT, PHASE_MULTIYEAR_SINGLE_OUTPUT}:
        return [], {
            "phase": phase,
            "prior_qc_required": False,
            "selected_s1_orbit": None,
        }
    approval_path = first_output_qc if phase == PHASE_2026_REMAINDER else june_2026_qc
    required_status = (
        "APPROVED_AFTER_FIRST_OUTPUT_QC"
        if phase == PHASE_2026_REMAINDER
        else "APPROVED_FOR_2025_PERIOD"
    )
    approval = _read_json(approval_path)
    blockers: list[dict[str, str]] = []
    if not approval:
        blockers.append({
            "gate": "phase_qc_approval",
            "status": f"{phase}_PRIOR_QC_APPROVAL_MISSING",
        })
        return blockers, {
            "phase": phase,
            "prior_qc_required": True,
            "approval_record": str(approval_path),
            "selected_s1_orbit": None,
        }
    if approval.get("status") != required_status:
        blockers.append({
            "gate": "phase_qc_approval",
            "status": f"{phase}_PRIOR_QC_NOT_APPROVED",
        })
    if approval.get("study_aoi_id") != AOI_ID:
        blockers.append({"gate": "phase_qc_approval", "status": "PHASE_QC_AOI_MISMATCH"})
    if approval.get("processing_version") != PROCESSING_VERSION:
        blockers.append({
            "gate": "phase_qc_approval", "status": "PHASE_QC_PROCESSING_VERSION_MISMATCH"
        })
    orbit = _validated_phase_orbit(approval.get("selected_s1_orbit"))
    if orbit is None:
        blockers.append({"gate": "phase_qc_approval", "status": "PHASE_QC_ORBIT_MISSING"})
    artifact_value = approval.get("approved_artifact_path")
    artifact_checksum = str(approval.get("approved_artifact_checksum", "")).lower()
    artifact_path = Path(str(artifact_value)) if artifact_value else None
    if artifact_path is not None and not artifact_path.is_absolute():
        artifact_path = ROOT / artifact_path
    if (
        artifact_path is None
        or not _within(artifact_path, output_root)
        or not artifact_path.is_file()
    ):
        blockers.append({
            "gate": "phase_qc_approval", "status": "PHASE_QC_ARTIFACT_MISSING_OR_OUTSIDE_ROOT"
        })
    elif (
        len(artifact_checksum) != 64
        or any(character not in "0123456789abcdef" for character in artifact_checksum)
        or _sha256(artifact_path) != artifact_checksum
    ):
        blockers.append({
            "gate": "phase_qc_approval", "status": "PHASE_QC_ARTIFACT_CHECKSUM_MISMATCH"
        })
    qc_checks = approval.get("qc_checks")
    if not isinstance(qc_checks, Mapping) or not qc_checks or any(
        value != "PASS" for value in qc_checks.values()
    ):
        blockers.append({"gate": "phase_qc_approval", "status": "PHASE_QC_CHECKS_NOT_PASSED"})
    return blockers, {
        "phase": phase,
        "prior_qc_required": True,
        "approval_record": str(approval_path),
        "approval_status": approval.get("status"),
        "approved_artifact_path": str(artifact_path) if artifact_path else None,
        "selected_s1_orbit": orbit,
    }


def otsu_threshold(histogram: Mapping[str, Sequence[float]]) -> tuple[float, int]:
    """Return Otsu threshold and histogram support without importing numpy."""
    counts = [float(value) for value in histogram.get("histogram", [])]
    means = [float(value) for value in histogram.get("bucketMeans", [])]
    if len(counts) != len(means) or len(counts) < 2 or sum(counts) <= 0:
        raise ValueError("OTSU_HISTOGRAM_INSUFFICIENT")
    total = sum(counts)
    total_mean = sum(count * mean for count, mean in zip(counts, means))
    left_count = 0.0
    left_sum = 0.0
    best_score = -1.0
    best_index = -1
    for index in range(len(counts) - 1):
        left_count += counts[index]
        left_sum += counts[index] * means[index]
        right_count = total - left_count
        if left_count <= 0 or right_count <= 0:
            continue
        left_mean = left_sum / left_count
        right_mean = (total_mean - left_sum) / right_count
        score = left_count * right_count * (left_mean - right_mean) ** 2
        if score > best_score:
            best_score = score
            best_index = index
    if best_index < 0:
        raise ValueError("OTSU_THRESHOLD_UNDETERMINED")
    return float((means[best_index] + means[best_index + 1]) / 2.0), int(total)


def select_consistent_s1_orbit(
    metadata_by_period: Mapping[str, Sequence[Mapping[str, Any]]]
) -> dict[str, Any]:
    """Select one pass/orbit present in every requested month, deterministically."""
    counts: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for period, records in metadata_by_period.items():
        for record in records:
            orbit_pass = str(record.get("orbitProperties_pass", ""))
            try:
                relative = int(record["relativeOrbitNumber_start"])
            except (KeyError, TypeError, ValueError):
                continue
            if orbit_pass not in {"ASCENDING", "DESCENDING"}:
                continue
            counts[(orbit_pass, relative)][period] += 1
    requested = set(metadata_by_period)
    candidates: list[tuple[tuple[str, int], int, int]] = []
    for key, per_period in counts.items():
        covered = sum(per_period.get(period, 0) > 0 for period in requested)
        total = sum(per_period.values())
        if covered == len(requested):
            candidates.append((key, covered, total))
    if not candidates:
        raise ValueError("NO_CONSISTENT_S1_ORBIT_ACROSS_PILOT_PERIODS")
    candidates.sort(key=lambda item: (-item[1], -item[2], item[0][0], item[0][1]))
    (orbit_pass, relative), _covered, total = candidates[0]
    return {
        "orbitProperties_pass": orbit_pass,
        "relativeOrbitNumber_start": relative,
        "scene_count": total,
        "scene_count_by_period": {
            period: counts[(orbit_pass, relative)].get(period, 0)
            for period in sorted(requested)
        },
        "selection_rule": "present_all_periods_then_maximum_total_scenes_then_lexical",
    }


def _directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def storage_preflight(analysis_root: Path, estimated_new_bytes: int) -> dict[str, Any]:
    used = _directory_bytes(analysis_root)
    disk_probe = analysis_root
    while not disk_probe.exists() and disk_probe != disk_probe.parent:
        disk_probe = disk_probe.parent
    free = shutil.disk_usage(disk_probe).free
    projected = used + estimated_new_bytes
    passed = (
        projected <= MAX_ANALYSIS_USAGE_GB * GIB
        and free - estimated_new_bytes >= STORAGE_RESERVE_GB * GIB
    )
    return {
        "passed": passed,
        "status": "PASS" if passed else "INSUFFICIENT_STORAGE",
        "current_analysis_bytes": used,
        "estimated_new_bytes": estimated_new_bytes,
        "projected_analysis_bytes": projected,
        "filesystem_free_bytes": free,
        "reserve_bytes": STORAGE_RESERVE_GB * GIB,
    }


def _approval_gates(
    plan: Mapping[str, Any],
    approval_path: Path,
    access_qc_path: Path,
    catalog_qc_path: Path,
    project_id: str | None,
) -> list[dict[str, str]]:
    blockers = list(plan.get("execution_blockers", []))
    approval = _read_json(approval_path)
    if not approval:
        blockers.append({"gate": "approval_record", "status": "PILOT_APPROVAL_MISSING"})
    else:
        required = {
            "status": "APPROVED_FOR_AOI_AREA_PILOT",
            "study_aoi_id": AOI_ID,
            "planning_bbox_sha256": plan["scope"]["planning_bbox_sha256"],
            "target_dates_approved": True,
            "production_database_access_required": False,
            "river_width_calculation_approved": False,
            "cross_section_calculation_approved": False,
            "raw_scene_export_approved": False,
        }
        for key, expected in required.items():
            if approval.get(key) != expected:
                blockers.append({"gate": f"approval_record:{key}", "status": "APPROVAL_VALUE_MISMATCH"})
        if approval.get("period_ids") != [item[0] for item in PERIODS]:
            blockers.append({"gate": "approval_record:period_ids", "status": "APPROVED_PERIODS_MISMATCH"})
        if approval.get("git_checkpoint_status") not in {
            "COMMITTED", "BLOCKED_GIT_METADATA_READ_ONLY_DOCUMENTED"
        }:
            blockers.append({"gate": "approval_record:git_checkpoint_status", "status": "GIT_STATUS_NOT_DOCUMENTED"})

    access_qc = _read_json(access_qc_path)
    if not access_qc or access_qc.get("initialized") is not True or access_qc.get(
        "catalog_query_success"
    ) is not True:
        blockers.append({"gate": "earth_engine_access_qc", "status": "LIVE_CONNECTION_NOT_VERIFIED"})
    elif project_id and access_qc.get("project_id") != project_id:
        blockers.append({"gate": "earth_engine_access_qc", "status": "PROJECT_ID_MISMATCH"})

    catalog_qc = _read_json(catalog_qc_path)
    if not catalog_qc or catalog_qc.get("status") not in {"PASS", "PASSED", "CATALOG_QC_PASSED"}:
        blockers.append({"gate": "catalog_qc", "status": "CATALOG_QC_NOT_PASSED"})
    return blockers


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator <= 0 else numerator / denominator


def _positive_configured_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"KHARTOUM_AREA_CONTRACT_INVALID:{name}")
    return value


def khartoum_area_contract(ee_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the fail-closed, AOI-scoped grid contract for area reductions."""
    scoped = ee_config.get("khartoum_area_only_pilot")
    if not isinstance(scoped, Mapping):
        raise ValueError("KHARTOUM_AREA_CONTRACT_MISSING")
    reduction = scoped.get("area_reduction")
    if not isinstance(reduction, Mapping):
        raise ValueError("KHARTOUM_AREA_REDUCTION_CONTRACT_MISSING")
    sensor_scales = reduction.get("sensor_scales_m")
    comparison_scales = reduction.get("comparison_scales_m")
    if not isinstance(sensor_scales, Mapping) or not isinstance(
        comparison_scales, Mapping
    ):
        raise ValueError("KHARTOUM_AREA_SCALE_CONTRACT_MISSING")

    analysis_crs = canonicalize_earth_engine_crs(scoped.get("area_crs"))
    contract = {
        "area_method": scoped.get("area_method"),
        "area_crs": analysis_crs,
        "area_crs_scope": scoped.get("area_crs_scope"),
        "sensor_scales_m": {
            sensor: _positive_configured_int(sensor_scales.get(sensor), sensor)
            for sensor in SENSOR_AREA_SCALES_M
        },
        "comparison_scales_m": {
            "S1_S2": _positive_configured_int(
                comparison_scales.get("S1_S2"), "comparison:S1_S2"
            ),
            "WITH_JRC": _positive_configured_int(
                comparison_scales.get("WITH_JRC"), "comparison:WITH_JRC"
            ),
        },
        "max_pixels": _positive_configured_int(
            ee_config.get("operational_limits", {}).get("maximum_export_pixels"),
            "maximum_export_pixels",
        ),
        "tile_scale": _positive_configured_int(
            reduction.get("tile_scale"), "tile_scale"
        ),
    }
    expected = {
        "area_method": AREA_METHOD,
        "area_crs": KHARTOUM_ANALYSIS_CRS,
        "area_crs_scope": AREA_CRS_SCOPE,
        "sensor_scales_m": dict(SENSOR_AREA_SCALES_M),
        "comparison_scales_m": {
            "S1_S2": S1_S2_COMPARISON_SCALE_M,
            "WITH_JRC": JRC_COMPARISON_SCALE_M,
        },
    }
    for key, expected_value in expected.items():
        if contract[key] != expected_value:
            raise ValueError(f"KHARTOUM_AREA_CONTRACT_MISMATCH:{key}")
    if contract["max_pixels"] > MAX_EXPORT_PIXELS:
        raise ValueError("KHARTOUM_AREA_MAX_PIXELS_EXCEEDS_CODE_LIMIT")
    return contract


def sensor_area_scale_m(sensor: str, contract: Mapping[str, Any]) -> int:
    try:
        return int(contract["sensor_scales_m"][sensor])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"UNKNOWN_AREA_SENSOR:{sensor}") from exc


def comparison_scale_m(
    left_method: str,
    right_method: str,
    contract: Mapping[str, Any],
) -> int:
    key = "WITH_JRC" if any(
        method.startswith("JRC_") for method in (left_method, right_method)
    ) else "S1_S2"
    try:
        return int(contract["comparison_scales_m"][key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"COMPARISON_SCALE_UNAVAILABLE:{key}") from exc


def comparison_source_sensor(method_id: str) -> str:
    for prefix, sensor in (
        ("S1_", "Sentinel-1"),
        ("S2_", "Sentinel-2"),
        ("JRC_", "JRC-GSW"),
    ):
        if method_id.startswith(prefix):
            return sensor
    raise ValueError(f"UNKNOWN_COMPARISON_METHOD:{method_id}")


def _reduce_area_image_km2(
    ee: Any,
    area_image: Any,
    geometry: Any,
    *,
    band_name: str,
    analysis_scale_m: int,
    max_pixels: int,
    tile_scale: int,
) -> float:
    analysis_crs = canonicalize_earth_engine_crs(KHARTOUM_ANALYSIS_CRS)
    result = (
        area_image.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=geometry,
            crs=analysis_crs,
            scale=analysis_scale_m,
            maxPixels=max_pixels,
            tileScale=tile_scale,
        )
        .get(band_name)
        .getInfo()
    )
    return 0.0 if result is None else float(result) / 1_000_000.0


def _water_area_km2(
    ee: Any,
    water_mask: Any,
    valid_mask: Any,
    geometry: Any,
    *,
    analysis_scale_m: int,
    max_pixels: int,
    tile_scale: int,
) -> float:
    water_area_image = (
        ee.Image.pixelArea()
        .updateMask(valid_mask)
        .updateMask(water_mask)
        .rename("water_area_m2")
    )
    return _reduce_area_image_km2(
        ee,
        water_area_image,
        geometry,
        band_name="water_area_m2",
        analysis_scale_m=analysis_scale_m,
        max_pixels=max_pixels,
        tile_scale=tile_scale,
    )


def _valid_area_km2(
    ee: Any,
    valid_mask: Any,
    geometry: Any,
    *,
    analysis_scale_m: int,
    max_pixels: int,
    tile_scale: int,
) -> float:
    valid_area_image = (
        ee.Image.pixelArea()
        .updateMask(valid_mask)
        .rename("valid_area_m2")
    )
    return _reduce_area_image_km2(
        ee,
        valid_area_image,
        geometry,
        band_name="valid_area_m2",
        analysis_scale_m=analysis_scale_m,
        max_pixels=max_pixels,
        tile_scale=tile_scale,
    )


def _comparison_area_km2(
    ee: Any,
    comparison_mask: Any,
    geometry: Any,
    *,
    analysis_scale_m: int,
    max_pixels: int,
    tile_scale: int,
) -> float:
    comparison_area_image = (
        ee.Image.pixelArea()
        .updateMask(comparison_mask)
        .rename("comparison_area_m2")
    )
    return _reduce_area_image_km2(
        ee,
        comparison_area_image,
        geometry,
        band_name="comparison_area_m2",
        analysis_scale_m=analysis_scale_m,
        max_pixels=max_pixels,
        tile_scale=tile_scale,
    )


def _aoi_area_km2(
    ee: Any,
    geometry: Any,
    *,
    analysis_scale_m: int,
    max_pixels: int,
    tile_scale: int,
) -> float:
    aoi_area_image = ee.Image.pixelArea().rename("aoi_area_m2")
    return _reduce_area_image_km2(
        ee,
        aoi_area_image,
        geometry,
        band_name="aoi_area_m2",
        analysis_scale_m=analysis_scale_m,
        max_pixels=max_pixels,
        tile_scale=tile_scale,
    )


def validate_first_output_area_qc(
    *,
    water_area_km2: float,
    valid_area_km2: float,
    grid_aoi_area_km2: float,
    source_scene_count: int,
    source_mask_method: str,
    analysis_scale_m: int,
) -> dict[str, Any]:
    """Validate and describe the server-side pixelArea first-output gate."""
    values = (water_area_km2, valid_area_km2, grid_aoi_area_km2)
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("FIRST_OUTPUT_AREA_METRIC_NONFINITE")
    if water_area_km2 < 0 or valid_area_km2 < 0 or grid_aoi_area_km2 <= 0:
        raise ValueError("FIRST_OUTPUT_AREA_METRIC_OUT_OF_RANGE")
    if valid_area_km2 <= 0:
        raise ValueError("FIRST_OUTPUT_VALID_AREA_EMPTY")
    tolerance = max(1e-9, valid_area_km2 * 1e-9)
    if water_area_km2 > valid_area_km2 + tolerance:
        raise ValueError("FIRST_OUTPUT_WATER_AREA_EXCEEDS_VALID_AREA")
    valid_fraction = valid_area_km2 / grid_aoi_area_km2
    if valid_fraction <= 0 or valid_fraction > 1.0 + 1e-6:
        raise ValueError("FIRST_OUTPUT_VALID_FRACTION_OUT_OF_RANGE")
    if isinstance(source_scene_count, bool) or int(source_scene_count) <= 0:
        raise ValueError("FIRST_OUTPUT_SOURCE_SCENE_COUNT_INVALID")
    if analysis_scale_m != SENSOR_AREA_SCALES_M["Sentinel-1"]:
        raise ValueError("FIRST_OUTPUT_AREA_SCALE_MISMATCH")
    if source_mask_method != "VV_OTSU_PER_AOI_PRIMARY_ORBIT":
        raise ValueError("FIRST_OUTPUT_AREA_METHOD_MISMATCH")
    return {
        "overall_status": "PASS",
        "area_method": AREA_METHOD,
        "analysis_crs": canonicalize_earth_engine_crs(KHARTOUM_ANALYSIS_CRS),
        "analysis_scale_m": analysis_scale_m,
        "area_crs_scope": AREA_CRS_SCOPE,
        "source_sensor": "Sentinel-1",
        "source_mask_method": source_mask_method,
        "source_scene_count": int(source_scene_count),
        "water_surface_area_km2": water_area_km2,
        "valid_area_km2": valid_area_km2,
        "grid_aoi_area_km2": grid_aoi_area_km2,
        "valid_fraction": min(1.0, valid_fraction),
        "water_fraction": water_area_km2 / valid_area_km2,
        "water_area_le_valid_area": True,
        "processing_version": PROCESSING_VERSION,
    }


def comparison_metrics(
    ee: Any,
    candidate_mask: Any,
    candidate_valid: Any,
    reference_mask: Any,
    reference_valid: Any,
    geometry: Any,
    *,
    comparison_scale_m: int,
    max_pixels: int,
    tile_scale: int,
) -> dict[str, float | None]:
    common = candidate_valid.And(reference_valid)
    candidate = candidate_mask.And(common)
    reference = reference_mask.And(common)
    intersection = candidate.And(reference)
    union = candidate.Or(reference)
    disagreement = candidate.neq(reference).And(common)
    omission = reference.And(candidate.Not()).And(common)
    commission = candidate.And(reference.Not()).And(common)
    area_kwargs = {
        "analysis_scale_m": comparison_scale_m,
        "max_pixels": max_pixels,
        "tile_scale": tile_scale,
    }
    common_area = _valid_area_km2(ee, common, geometry, **area_kwargs)
    candidate_area = _comparison_area_km2(ee, candidate, geometry, **area_kwargs)
    reference_area = _comparison_area_km2(ee, reference, geometry, **area_kwargs)
    intersection_area = _comparison_area_km2(
        ee, intersection, geometry, **area_kwargs
    )
    union_area = _comparison_area_km2(ee, union, geometry, **area_kwargs)
    disagreement_area = _comparison_area_km2(
        ee, disagreement, geometry, **area_kwargs
    )
    omission_area = _comparison_area_km2(ee, omission, geometry, **area_kwargs)
    commission_area = _comparison_area_km2(
        ee, commission, geometry, **area_kwargs
    )
    return {
        "common_valid_area_km2": common_area,
        "candidate_water_area_km2": candidate_area,
        "reference_water_area_km2": reference_area,
        "intersection_area_km2": intersection_area,
        "union_area_km2": union_area,
        "disagreement_area_km2": disagreement_area,
        "previously_water_currently_nonwater_area_km2": omission_area,
        "newly_inundated_area_km2": commission_area,
        "intersection_water_area_km2": intersection_area,
        "union_water_area_km2": union_area,
        "extent_difference_percent": (
            None if reference_area <= 0
            else 100.0 * (candidate_area - reference_area) / reference_area
        ),
        "jaccard_index": _safe_ratio(intersection_area, union_area),
        "omission_relative_to_reference": _safe_ratio(omission_area, reference_area),
        "commission_relative_to_reference": _safe_ratio(commission_area, candidate_area),
    }


def _s1_inventory(ee: Any, collection: Any) -> list[dict[str, Any]]:
    selectors = [
        "system:index", "system:time_start", "orbitProperties_pass",
        "relativeOrbitNumber_start", "instrumentMode", "resolution_meters",
        "transmitterReceiverPolarisation",
    ]
    values = collection.reduceColumns(ee.Reducer.toList(len(selectors)), selectors).get("list").getInfo()
    records: list[dict[str, Any]] = []
    for row in values or []:
        records.append(dict(zip(selectors, row)))
    return records


def validate_selected_s1_inventory(
    records: Sequence[Mapping[str, Any]],
    selected_orbit: Mapping[str, Any],
    *,
    start: str,
    end_exclusive: str,
) -> dict[str, Any]:
    """Validate the exact Sentinel-1 lineage used by the first output.

    This is a pure-Python, fail-closed check over materialized catalog
    metadata.  It does not import Earth Engine and it prevents a raster from
    being accepted without source IDs, acquisition times, and one explicit
    pass/relative-orbit group.
    """
    if not records:
        raise ValueError("S1_SELECTED_SOURCE_INVENTORY_EMPTY")
    orbit_pass = selected_orbit.get("orbitProperties_pass")
    relative_orbit = selected_orbit.get("relativeOrbitNumber_start")
    if orbit_pass not in {"ASCENDING", "DESCENDING"}:
        raise ValueError("S1_SELECTED_ORBIT_PASS_INVALID")
    if isinstance(relative_orbit, bool):
        raise ValueError("S1_SELECTED_RELATIVE_ORBIT_INVALID")
    try:
        relative_orbit = int(relative_orbit)
    except (TypeError, ValueError) as exc:
        raise ValueError("S1_SELECTED_RELATIVE_ORBIT_INVALID") from exc

    start_ms = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(
        datetime.fromisoformat(end_exclusive).replace(tzinfo=timezone.utc).timestamp()
        * 1000
    )
    normalized: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    for raw in records:
        identifier = raw.get("system:index")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("S1_SOURCE_SCENE_ID_MISSING")
        identifier = identifier.strip()
        if identifier in identifiers:
            raise ValueError("S1_SOURCE_SCENE_ID_DUPLICATED")
        identifiers.add(identifier)
        try:
            acquired_ms = int(raw.get("system:time_start"))
        except (TypeError, ValueError) as exc:
            raise ValueError("S1_SOURCE_ACQUISITION_TIME_INVALID") from exc
        if not start_ms <= acquired_ms < end_ms:
            raise ValueError("S1_SOURCE_DATE_OUTSIDE_APPROVED_PERIOD")
        if raw.get("orbitProperties_pass") != orbit_pass:
            raise ValueError("S1_SOURCE_ORBIT_PASS_MISMATCH")
        try:
            raw_relative = int(raw.get("relativeOrbitNumber_start"))
        except (TypeError, ValueError) as exc:
            raise ValueError("S1_SOURCE_RELATIVE_ORBIT_INVALID") from exc
        if raw_relative != relative_orbit:
            raise ValueError("S1_SOURCE_RELATIVE_ORBIT_MISMATCH")
        if raw.get("instrumentMode") != "IW":
            raise ValueError("S1_SOURCE_INSTRUMENT_MODE_MISMATCH")
        try:
            resolution_m = int(raw.get("resolution_meters"))
        except (TypeError, ValueError) as exc:
            raise ValueError("S1_SOURCE_RESOLUTION_INVALID") from exc
        if resolution_m != 10:
            raise ValueError("S1_SOURCE_RESOLUTION_MISMATCH")
        polarizations = raw.get("transmitterReceiverPolarisation")
        if (
            not isinstance(polarizations, Sequence)
            or isinstance(polarizations, (str, bytes))
            or "VV" not in polarizations
        ):
            raise ValueError("S1_SOURCE_VV_POLARIZATION_MISSING")
        normalized.append({
            "system:index": identifier,
            "system:time_start": acquired_ms,
            "orbitProperties_pass": orbit_pass,
            "relativeOrbitNumber_start": relative_orbit,
            "instrumentMode": "IW",
            "resolution_meters": resolution_m,
            "transmitterReceiverPolarisation": [str(item) for item in polarizations],
        })
    normalized.sort(key=lambda row: (row["system:time_start"], row["system:index"]))
    return {
        "source_scene_count": len(normalized),
        "source_scene_ids": [row["system:index"] for row in normalized],
        "source_date_start_ms": min(row["system:time_start"] for row in normalized),
        "source_date_end_ms": max(row["system:time_start"] for row in normalized),
        "orbitProperties_pass": orbit_pass,
        "relativeOrbitNumber_start": relative_orbit,
        "instrumentMode": "IW",
        "resolution_meters": 10,
        "polarization": "VV",
        "records": normalized,
    }


def _s2_inventory(ee: Any, collection: Any) -> dict[str, Any]:
    identifiers = collection.aggregate_array("system:index").getInfo() or []
    tiles = collection.aggregate_array("MGRS_TILE").getInfo() or []
    times = collection.aggregate_array("system:time_start").getInfo() or []
    clouds = collection.aggregate_array("CLOUDY_PIXEL_PERCENTAGE").getInfo() or []
    return {
        "source_image_ids": sorted(str(value) for value in identifiers),
        "mgrs_tiles": sorted({str(value) for value in tiles if value is not None}),
        "acquisition_times_ms": sorted(int(value) for value in times),
        "scene_cloud_percentages": [float(value) for value in clouds if value is not None],
    }


def _s1_product(ee: Any, geometry: Any, start: str, end: str, orbit: Mapping[str, Any]) -> dict[str, Any]:
    output_crs = canonicalize_earth_engine_crs(OUTPUT_CRS)
    collection = (
        ee.ImageCollection(S1_COLLECTION)
        .filterBounds(geometry).filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit["orbitProperties_pass"]))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", orbit["relativeOrbitNumber_start"]))
    )
    vv = collection.select("VV").median().rename("VV").clip(geometry)
    valid = vv.mask().reduce(ee.Reducer.min()).gt(0).rename("valid_mask")
    histogram = vv.reduceRegion(
        reducer=ee.Reducer.histogram(maxBuckets=255, minBucketWidth=0.1),
        geometry=geometry, scale=10, crs=output_crs,
        maxPixels=MAX_EXPORT_PIXELS, tileScale=4,
    ).get("VV").getInfo()
    threshold, support = otsu_threshold(histogram or {})
    water = vv.lt(threshold).And(valid).rename("water_mask")
    return {
        "backscatter": vv,
        "water_mask": water,
        "valid_mask": valid,
        "threshold": threshold,
        "histogram_support": support,
        "source_scene_count": int(collection.size().getInfo()),
        "orbit": dict(orbit),
    }


def _mask_s2(ee: Any, image: Any) -> Any:
    scl = image.select("SCL")
    scl_clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
    qa60 = image.select("QA60")
    qa_clear = qa60.bitwiseAnd(1 << 10).eq(0).And(qa60.bitwiseAnd(1 << 11).eq(0))
    return image.select(["B2", "B3", "B4", "B8", "B11", "B12"]).multiply(0.0001).updateMask(
        scl_clear.And(qa_clear)
    )


def _s2_product(ee: Any, geometry: Any, start: str, end: str) -> dict[str, Any]:
    collection = (
        ee.ImageCollection(S2_COLLECTION).filterBounds(geometry).filterDate(start, end)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 70))
    )
    inventory = _s2_inventory(ee, collection)
    composite = collection.map(lambda image: _mask_s2(ee, image)).median().clip(geometry)
    valid = composite.select("B3").mask().reduce(ee.Reducer.min()).gt(0).rename("valid_mask")
    green, swir1 = composite.select("B3"), composite.select("B11")
    mndwi = green.subtract(swir1).divide(green.add(swir1)).rename("MNDWI")
    awei = (
        composite.select("B2")
        .add(green.multiply(2.5))
        .subtract(composite.select("B8").add(swir1).multiply(1.5))
        .subtract(composite.select("B12").multiply(0.25))
        .rename("AWEI_sh")
    )
    mndwi_water = mndwi.gt(0).And(valid).rename("water_mask")
    awei_water = awei.gt(0).And(valid).rename("water_mask")
    disagreement = mndwi_water.neq(awei_water).And(valid).rename("disagreement_mask")
    return {
        "rgb_composite": composite.select(["B4", "B3", "B2"]),
        "mndwi": mndwi,
        "awei_sh": awei,
        "mndwi_water_mask": mndwi_water,
        "awei_sh_water_mask": awei_water,
        "valid_mask": valid,
        "disagreement_mask": disagreement,
        "thresholds": {"MNDWI": 0.0, "AWEI_sh": 0.0},
        "source_scene_count": int(collection.size().getInfo()),
        "inventory": inventory,
    }


def _jrc_product(ee: Any, geometry: Any) -> dict[str, Any]:
    full_collection = (
        ee.ImageCollection(JRC_COLLECTION)
        .filterBounds(geometry).filterDate(JRC_START, JRC_END_EXCLUSIVE)
    )
    collection = (
        full_collection
        .filter(ee.Filter.calendarRange(JRC_REFERENCE_MONTH, JRC_REFERENCE_MONTH, "month"))
    )
    water = collection.map(lambda image: image.select("water").eq(2).rename("water"))
    valid = collection.map(lambda image: image.select("water").gt(0).rename("valid"))
    water_count = water.sum()
    valid_count = valid.sum()
    occurrence = water_count.divide(valid_count).updateMask(valid_count.gt(0))
    reference = occurrence.gte(0.5).rename("water_mask").clip(geometry)
    full_water = full_collection.map(
        lambda image: image.select("water").eq(2).rename("water")
    )
    full_valid = full_collection.map(
        lambda image: image.select("water").gt(0).rename("valid")
    )
    envelope = full_water.max().rename("water_mask").clip(geometry)
    envelope_valid = full_valid.sum().gt(0).rename("valid_mask").clip(geometry)
    valid_any = valid_count.gt(0).rename("valid_mask").clip(geometry)
    return {
        "reference_mask": reference,
        "historical_envelope": envelope,
        "valid_mask": valid_any,
        "envelope_valid_mask": envelope_valid,
        "source_scene_count": int(collection.size().getInfo()),
        "full_source_scene_count": int(full_collection.size().getInfo()),
        "threshold": 0.5,
    }


def _encode_water_mask_uint8(
    ee: Any,
    water_mask: Any,
    valid_mask: Any,
) -> Any:
    """Encode one water mask as explicit uint8 0/1/255 values.

    This deliberately removes reliance on an Earth Engine image mask or on a
    transport-level GeoTIFF nodata option.  Invalid pixels are literal 255,
    valid non-water pixels are 0, and valid water pixels are 1.
    """
    valid = valid_mask.unmask(0).eq(1)
    water = water_mask.unmask(0).eq(1)
    return (
        ee.Image(255)
        .where(valid, 0)
        .where(valid.And(water), 1)
        .toUint8()
        .rename("water_mask")
    )


def _download_stream(
    url: str,
    target: Path,
    *,
    maximum_bytes: int = MAX_DOWNLOAD_BYTES,
    opener: Any = urllib.request.urlopen,
) -> tuple[int, str]:
    """Download atomically; never include ``url`` in exceptions or return values."""
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=".source.tif", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    size = 0
    try:
        with opener(url, timeout=300) as response, temporary.open("wb") as output:
            while True:
                block = response.read(DOWNLOAD_CHUNK_BYTES)
                if not block:
                    break
                size += len(block)
                if size > maximum_bytes:
                    raise ValueError("BOUNDED_DOWNLOAD_SIZE_EXCEEDED")
                output.write(block)
                digest.update(block)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


def _to_cog(
    source: Path,
    target: Path,
    *,
    expected_values: set[int],
    expected_scale: int,
    expected_bbox_wgs84: Sequence[float],
) -> tuple[int, str, dict[str, Any]]:
    """Validate and atomically encode a binary uint8 COG with nodata 255.

    Earth Engine's bounded ``getDownloadURL`` transport does not guarantee a
    useful GeoTIFF nodata tag.  Source nodata is recorded as provenance only;
    the dataset mask and binary class domain determine validity.  A local
    normalized intermediate is always written with the final 0/1/255 contract.
    """
    geometry_crs = canonicalize_earth_engine_crs(GEOMETRY_CRS)
    output_crs = canonicalize_earth_engine_crs(OUTPUT_CRS)
    try:
        import numpy as np
        import rasterio
        from rasterio.shutil import copy as rio_copy
        from rasterio.warp import transform_bounds
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("RASTERIO_REQUIRED_FOR_COG_VALIDATION") from exc
    allowed_values = expected_values | {BINARY_MASK_NODATA}
    temporary = target.with_name(f".{target.stem}.{os.getpid()}.cog.tif")
    normalized = target.with_name(
        f".{target.stem}.{os.getpid()}.normalized_source.tif"
    )
    source_nodata: float | int | None
    source_values: set[int] = set()
    source_valid_pixel_count = 0
    source_invalid_pixel_count = 0
    source_mask_flags: set[str] = set()
    source_valid_value_hash = hashlib.sha256()
    source_grid: dict[str, Any]
    with rasterio.open(source) as dataset:
        if dataset.crs is None:
            raise ValueError("RASTER_CRS_MISSING")
        if dataset.crs.to_string() != output_crs:
            raise ValueError("RASTER_CRS_MISMATCH")
        if dataset.count != 1:
            raise ValueError("RASTER_EXPECTED_ONE_BAND")
        if dataset.dtypes != (BINARY_MASK_DTYPE,):
            raise ValueError("RASTER_SOURCE_DTYPE_NOT_UINT8")
        source_nodata = dataset.nodata
        source_mask_flags = {
            getattr(flag, "name", str(flag)).lower()
            for flag in dataset.mask_flag_enums[0]
        }
        nodata_only_mask = source_mask_flags.issubset({"nodata"})
        for _index, window in dataset.block_windows(1):
            values = dataset.read(1, window=window, masked=False)
            source_values.update(int(value) for value in set(values.ravel()))
            mask = dataset.read_masks(1, window=window)
            mask_valid = mask != 0
            # A nodata-only GDAL mask derived from 0/other metadata cannot
            # distinguish valid binary non-water (0) from invalid pixels.
            # In that specific case the explicit binary sentinel 255 is the
            # only recoverable invalid class; preserve valid 0/1 samples.
            if nodata_only_mask and source_nodata not in (None, BINARY_MASK_NODATA):
                valid = values != BINARY_MASK_NODATA
                source_mask_resolution = "BINARY_DOMAIN_OVERRIDES_NODATA_ONLY_TAG"
            else:
                valid = mask_valid & (values != BINARY_MASK_NODATA)
                source_mask_resolution = "DATASET_MASK_AND_BINARY_DOMAIN"
            source_valid_pixel_count += int(valid.sum())
            source_invalid_pixel_count += int((~valid).sum())
            if valid.any():
                source_valid_value_hash.update(values[valid].tobytes(order="C"))
        if not source_values.issubset(allowed_values):
            raise ValueError("RASTER_SOURCE_CLASS_ENCODING_INVALID")
        resolution = (abs(dataset.transform.a), abs(dataset.transform.e))
        if any(abs(value - expected_scale) > 1e-6 for value in resolution):
            raise ValueError("RASTER_RESOLUTION_MISMATCH")
        if dataset.width <= 0 or dataset.height <= 0:
            raise ValueError("RASTER_EMPTY_GRID")
        expected_bounds = transform_bounds(
            geometry_crs, output_crs, *expected_bbox_wgs84, densify_pts=21
        )
        bounds_intersect_expected_aoi = not (
            dataset.bounds.right <= expected_bounds[0]
            or dataset.bounds.top <= expected_bounds[1]
            or dataset.bounds.left >= expected_bounds[2]
            or dataset.bounds.bottom >= expected_bounds[3]
        )
        if not bounds_intersect_expected_aoi:
            raise ValueError("RASTER_BOUNDS_DO_NOT_INTERSECT_AOI")
        tolerance = expected_scale * 2
        if (
            dataset.bounds.left < expected_bounds[0] - tolerance
            or dataset.bounds.bottom < expected_bounds[1] - tolerance
            or dataset.bounds.right > expected_bounds[2] + tolerance
            or dataset.bounds.top > expected_bounds[3] + tolerance
        ):
            raise ValueError("RASTER_BOUNDS_OUTSIDE_AOI")
        bounds_cover_expected_aoi = (
            dataset.bounds.left <= expected_bounds[0] + tolerance
            and dataset.bounds.bottom <= expected_bounds[1] + tolerance
            and dataset.bounds.right >= expected_bounds[2] - tolerance
            and dataset.bounds.top >= expected_bounds[3] - tolerance
        )
        if not bounds_cover_expected_aoi:
            raise ValueError("RASTER_BOUNDS_DO_NOT_COVER_APPROVED_AOI")
        source_grid = {
            "crs": dataset.crs.to_string(),
            "bounds": list(dataset.bounds),
            "transform": list(dataset.transform),
            "resolution": list(resolution),
            "width": dataset.width,
            "height": dataset.height,
        }
        source_mask_resolution = locals().get(
            "source_mask_resolution", "DATASET_MASK_AND_BINARY_DOMAIN"
        )

    nodata_metadata_normalized = source_nodata != BINARY_MASK_NODATA
    cog_source = normalized
    try:
        with rasterio.open(source) as source_dataset:
            profile = source_dataset.profile.copy()
            profile.update(driver="GTiff", nodata=BINARY_MASK_NODATA)
            with rasterio.open(normalized, "w", **profile) as target_dataset:
                nodata_only_mask = source_mask_flags.issubset({"nodata"})
                for _index, window in source_dataset.block_windows(1):
                    values = source_dataset.read(1, window=window, masked=False)
                    mask = source_dataset.read_masks(1, window=window)
                    if nodata_only_mask and source_nodata not in (
                        None, BINARY_MASK_NODATA
                    ):
                        valid = values != BINARY_MASK_NODATA
                    else:
                        valid = (mask != 0) & (values != BINARY_MASK_NODATA)
                    encoded = np.where(valid, values, BINARY_MASK_NODATA).astype(
                        BINARY_MASK_DTYPE
                    )
                    target_dataset.write(encoded, 1, window=window)
                target_dataset.update_tags(**source_dataset.tags())
                target_dataset.update_tags(
                    1,
                    source_nodata=str(source_nodata),
                    source_mask_flags=sorted(source_mask_flags),
                    source_mask_resolution=source_mask_resolution,
                )
            cog_source = normalized

        normalized_value_hash = hashlib.sha256()
        with rasterio.open(cog_source) as dataset:
            if dataset.nodata != BINARY_MASK_NODATA:
                raise ValueError("RASTER_NODATA_NORMALIZATION_FAILED")
            normalized_values: set[int] = set()
            for _index, window in dataset.block_windows(1):
                values = dataset.read(1, window=window, masked=False)
                normalized_values.update(int(value) for value in set(values.ravel()))
                normalized_value_hash.update(values.tobytes(order="C"))
                mask = dataset.read_masks(1, window=window)
                if bool(((mask == 0) != (values == BINARY_MASK_NODATA)).any()):
                    raise ValueError("RASTER_NORMALIZED_NODATA_MASK_INCONSISTENT")
            normalized_valid_value_hash = hashlib.sha256()
            normalized_valid_pixel_count = 0
            for _index, window in dataset.block_windows(1):
                values = dataset.read(1, window=window, masked=False)
                valid = values != BINARY_MASK_NODATA
                normalized_valid_pixel_count += int(valid.sum())
                if valid.any():
                    normalized_valid_value_hash.update(
                        values[valid].tobytes(order="C")
                    )
            if normalized_valid_value_hash.hexdigest() != source_valid_value_hash.hexdigest():
                raise ValueError("RASTER_NODATA_NORMALIZATION_CHANGED_VALID_PIXELS")
            if normalized_valid_pixel_count != source_valid_pixel_count:
                raise ValueError("RASTER_NODATA_NORMALIZATION_CHANGED_VALID_COUNT")
        rio_copy(
            cog_source, temporary, driver="COG", compress="DEFLATE",
            blocksize=512, overview_resampling="nearest",
        )
        with rasterio.open(temporary) as dataset:
            if dataset.driver != "GTiff" or not dataset.is_tiled:
                raise ValueError("RASTER_FINAL_COG_LAYOUT_INVALID")
            if dataset.count != 1 or dataset.dtypes != (BINARY_MASK_DTYPE,):
                raise ValueError("RASTER_FINAL_COG_DTYPE_INVALID")
            if dataset.nodata != BINARY_MASK_NODATA:
                raise ValueError("RASTER_FINAL_COG_NODATA_INVALID")
            final_resolution = (
                abs(dataset.transform.a),
                abs(dataset.transform.e),
            )
            if (
                dataset.crs is None
                or dataset.crs.to_string() != source_grid["crs"]
                or list(dataset.bounds) != source_grid["bounds"]
                or list(dataset.transform) != source_grid["transform"]
                or list(final_resolution) != source_grid["resolution"]
                or dataset.width != source_grid["width"]
                or dataset.height != source_grid["height"]
            ):
                raise ValueError("RASTER_FINAL_COG_GRID_INVALID")
            final_values: set[int] = set()
            valid_pixel_count = 0
            water_pixel_count = 0
            nodata_pixel_count = 0
            total_pixel_count = 0
            for _index, window in dataset.block_windows(1):
                values = dataset.read(1, window=window, masked=False)
                final_values.update(int(value) for value in set(values.ravel()))
                block_total = int(values.size)
                block_nodata = int((values == BINARY_MASK_NODATA).sum())
                total_pixel_count += block_total
                nodata_pixel_count += block_nodata
                valid_pixel_count += block_total - block_nodata
                water_pixel_count += int((values == 1).sum())
                mask = dataset.read_masks(1, window=window)
                if bool(((mask == 0) != (values == BINARY_MASK_NODATA)).any()):
                    raise ValueError("RASTER_FINAL_COG_NODATA_MASK_INCONSISTENT")
            if not final_values.issubset(allowed_values):
                raise ValueError("RASTER_FINAL_COG_CLASS_ENCODING_INVALID")
            if valid_pixel_count <= 0:
                raise ValueError("RASTER_ALL_NODATA_NO_VALID_PIXELS")
            if water_pixel_count > valid_pixel_count:
                raise ValueError("RASTER_WATER_PIXEL_COUNT_EXCEEDS_VALID_PIXELS")
            qc = {
                "overall_status": "PASS",
                "file_opens": True,
                "crs": dataset.crs.to_string(),
                "bounds": list(dataset.bounds),
                "transform": list(dataset.transform),
                "resolution": list(final_resolution),
                "width": dataset.width,
                "height": dataset.height,
                "band_count": dataset.count,
                "dtype": dataset.dtypes[0],
                "nodata": dataset.nodata,
                "class_values": sorted(final_values),
                "valid_classes": sorted(allowed_values),
                "total_pixel_count": total_pixel_count,
                "valid_pixel_count": valid_pixel_count,
                "water_pixel_count": water_pixel_count,
                "nodata_pixel_count": nodata_pixel_count,
                "valid_pixels_exist": valid_pixel_count > 0,
                "not_all_nodata": valid_pixel_count > 0,
                "water_pixel_count_le_valid_pixel_count": (
                    water_pixel_count <= valid_pixel_count
                ),
                "water_within_valid": water_pixel_count <= valid_pixel_count,
                "bounds_intersect_approved_aoi": bounds_intersect_expected_aoi,
                "bounds_cover_approved_aoi": bounds_cover_expected_aoi,
                "source_nodata": source_nodata,
                "source_mask_flags": sorted(source_mask_flags),
                "source_mask_resolution": source_mask_resolution,
                "source_valid_pixel_count": source_valid_pixel_count,
                "source_invalid_pixel_count": source_invalid_pixel_count,
                "final_nodata": BINARY_MASK_NODATA,
                "nodata_metadata_normalized": nodata_metadata_normalized,
                "pixel_values_changed_by_nodata_normalization": False,
                "nodata_mask_consistent": True,
                "driver": dataset.driver,
                "is_tiled": dataset.is_tiled,
            }
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        normalized.unlink(missing_ok=True)
    return target.stat().st_size, _sha256(target), qc


def _quarantine_partial_raster(
    source: Path,
    target: Path,
    error: BaseException,
) -> Path:
    """Preserve a completed invalid transport raster outside final outputs."""
    quarantine = target.parent.parent / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now().replace("-", "").replace(":", "")
    quarantined = quarantine / (
        f"{target.stem}.{timestamp}.{os.getpid()}.invalid_source.tif"
    )
    if quarantined.exists():
        raise FileExistsError("QUARANTINE_TARGET_ALREADY_EXISTS")
    os.replace(source, quarantined)
    relative = quarantined.resolve().relative_to(ROOT)
    _atomic_json(
        quarantined.with_suffix(quarantined.suffix + ".json"),
        {
            "status": "QUARANTINED_INVALID_PARTIAL_RASTER",
            "intended_final_output": str(target.resolve().relative_to(ROOT)),
            "quarantined_path": str(relative),
            "size_bytes": quarantined.stat().st_size,
            "sha256": _sha256(quarantined),
            "validation_error_type": type(error).__name__,
            "validation_error_message_sanitized": _sanitize_without_urls(error),
            "scientific_output_status": "INVALID_NOT_COMPLETED",
            "quarantined_at_utc": utc_now(),
        },
    )
    return quarantined


def _download_binary_cog(
    ee_image: Any,
    geometry: Any,
    scale: int,
    target: Path,
    bbox_wgs84: Sequence[float],
    *,
    explicitly_encoded: bool = False,
) -> dict[str, Any]:
    if target.exists():
        raise FileExistsError("OUTPUT_EXISTS_WITHOUT_VERIFIED_IDEMPOTENCY_RECORD")
    output_crs = canonicalize_earth_engine_crs(OUTPUT_CRS)
    prepared = (
        ee_image
        if explicitly_encoded
        else ee_image.unmask(
            value=BINARY_MASK_NODATA,
            sameFootprint=False,
        ).toUint8()
    )
    # The signed URL is intentionally held only in this local variable.  It is
    # neither printed nor written to task/error logs.
    url = prepared.getDownloadURL({
        "region": geometry,
        "scale": scale,
        "crs": output_crs,
        "format": "GEO_TIFF",
        "filePerBand": False,
    })
    raw = target.with_name(f".{target.stem}.{os.getpid()}.download.tif")
    try:
        downloaded_bytes, _download_sha = _download_stream(url, raw)
        final_bytes, checksum, qc = _to_cog(
            raw, target, expected_values={0, 1}, expected_scale=scale,
            expected_bbox_wgs84=bbox_wgs84,
        )
    except Exception as exc:
        if raw.is_file():
            quarantined = _quarantine_partial_raster(raw, target, exc)
            raise ValueError(
                f"{exc};PARTIAL_RASTER_QUARANTINED:"
                f"{quarantined.resolve().relative_to(ROOT)}"
            ) from exc
        raise
    else:
        raw.unlink(missing_ok=True)
    return {
        "downloaded_bytes": downloaded_bytes,
        "final_bytes": final_bytes,
        "checksum": checksum,
        "raster_qc": qc,
    }


def _download_qc_png(
    ee_image: Any,
    geometry: Any,
    target: Path,
    *,
    visualization: Mapping[str, Any] | None,
    dimensions: int = 1200,
    annotation_lines: Sequence[str] = (),
) -> dict[str, Any]:
    """Materialize one bounded visualization; never exports source bands."""
    if target.exists():
        try:
            from PIL import Image

            with Image.open(target) as existing:
                existing.verify()
            with Image.open(target) as existing:
                return {
                    "output_path": str(target.relative_to(ROOT)),
                    "checksum": _sha256(target),
                    "final_bytes": target.stat().st_size,
                    "width": existing.width,
                    "height": existing.height,
                    "idempotent_reuse": True,
                }
        except Exception as exc:
            raise ValueError("EXISTING_QC_PREVIEW_VALIDATION_FAILED") from exc
    rendered = (
        ee_image.visualize(**dict(visualization))
        if visualization is not None
        else ee_image
    )
    # Like bounded mask downloads, the signed thumbnail URL is held only in
    # memory and is never printed or persisted.
    url = rendered.getThumbURL({
        "region": geometry,
        "dimensions": dimensions,
        "format": "png",
    })
    _download_stream(url, target, maximum_bytes=25 * 1024 * 1024)
    try:
        from PIL import Image, ImageDraw

        with Image.open(target) as image:
            image.verify()
        with Image.open(target) as image:
            image = image.convert("RGB")
            if annotation_lines:
                margin = 12
                line_height = 18
                header_height = margin * 2 + line_height * len(annotation_lines)
                canvas = Image.new(
                    "RGB", (image.width, image.height + header_height), "white"
                )
                canvas.paste(image, (0, header_height))
                draw = ImageDraw.Draw(canvas)
                for index, line in enumerate(annotation_lines):
                    draw.text(
                        (margin, margin + index * line_height),
                        str(line), fill="black",
                    )
                canvas.save(target, format="PNG", optimize=True)
                image = canvas
            width, height = image.width, image.height
            if image.format != "PNG" or width <= 0 or height <= 0:
                # Pillow clears ``format`` after RGB conversion; validate the
                # on-disk file signature instead of relying on that property.
                if target.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
                    raise ValueError("QC_PREVIEW_INVALID_PNG")
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return {
        "output_path": str(target.relative_to(ROOT)),
        "checksum": _sha256(target),
        "final_bytes": target.stat().st_size,
        "width": width,
        "height": height,
        "idempotent_reuse": False,
    }


def _task_log_upsert(path: Path, row: Mapping[str, Any]) -> None:
    if row.get("status") not in ALLOWED_TASK_STATES:
        raise ValueError("INVALID_TASK_STATUS")
    rows: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
    key = str(row["internal_job_id"])
    rows = [item for item in rows if item.get("internal_job_id") != key]
    rows.append({field: row.get(field, "") for field in TASK_LOG_FIELDS})
    rows.sort(key=lambda item: str(item.get("internal_job_id", "")))
    _atomic_csv(path, rows, TASK_LOG_FIELDS)


def _completed_task_checksum(path: Path, internal_job_id: str) -> str | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if (
                row.get("internal_job_id") == internal_job_id
                and row.get("status") == "COMPLETED"
            ):
                checksum = str(row.get("output_checksum", "")).lower()
                if len(checksum) == 64 and all(ch in "0123456789abcdef" for ch in checksum):
                    return checksum
    return None


def first_output_local_state_preflight(
    output_root: Path,
    phase_task_list: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reject ambiguous local rerun state before Earth Engine is imported."""
    if len(phase_task_list) != 1:
        raise ValueError("FIRST_OUTPUT_LOCAL_STATE_REQUIRES_ONE_TASK")
    task = phase_task_list[0]
    if task.get("internal_job_id") != AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID:
        raise ValueError("FIRST_OUTPUT_LOCAL_STATE_JOB_ID_MISMATCH")
    target = output_root / "rasters" / str(task.get("filename", ""))
    if not _within(target, output_root):
        raise ValueError("FIRST_OUTPUT_LOCAL_STATE_PATH_OUTSIDE_PILOT_ROOT")
    if target.exists():
        raise FileExistsError("FIRST_OUTPUT_FINAL_RASTER_ALREADY_EXISTS")
    task_log = output_root / "logs" / "earth_engine_tasks.csv"
    matching_rows: list[dict[str, str]] = []
    if task_log.is_file():
        with task_log.open(encoding="utf-8", newline="") as source:
            matching_rows = [
                row for row in csv.DictReader(source)
                if row.get("internal_job_id") == AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID
            ]
    prohibited = sorted({
        str(row.get("status", ""))
        for row in matching_rows
        if row.get("status") in {"SUBMITTED", "RUNNING", "COMPLETED"}
    })
    if prohibited:
        raise ValueError(
            "FIRST_OUTPUT_ACTIVE_OR_COMPLETED_LOCAL_TASK_STATE:" + ",".join(prohibited)
        )
    return {
        "status": "PASS",
        "output_absent": True,
        "task_log_path": str(task_log),
        "matching_historical_row_count": len(matching_rows),
        "historical_statuses": sorted({
            str(row.get("status", "")) for row in matching_rows
        }),
        "active_or_completed_rows": 0,
        "earth_engine_imported": False,
        "earth_engine_initialized": False,
    }


def validate_first_output_materialization(
    *,
    task: Mapping[str, Any],
    result: Mapping[str, Any],
    target: Path,
    selected_inventory: Mapping[str, Any],
    area_qc: Mapping[str, Any],
    threshold: float,
    histogram_support: int,
) -> dict[str, Any]:
    """Apply the complete fail-fast gate before recording COMPLETED."""
    if task.get("internal_job_id") != AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID:
        raise ValueError("FIRST_OUTPUT_RUNTIME_JOB_ID_MISMATCH")
    if not target.is_file():
        raise ValueError("FIRST_OUTPUT_RASTER_MISSING_AFTER_MATERIALIZATION")
    checksum = result.get("checksum")
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("FIRST_OUTPUT_RASTER_CHECKSUM_INVALID")
    if _sha256(target) != checksum:
        raise ValueError("FIRST_OUTPUT_RASTER_CHECKSUM_MISMATCH")
    raster_qc = result.get("raster_qc")
    if not isinstance(raster_qc, Mapping):
        raise ValueError("HOST_CANARY_FIRST_RASTER_QC_MISSING")
    exact_checks = {
        "overall_status": "PASS",
        "file_opens": True,
        "crs": OUTPUT_CRS,
        "band_count": 1,
        "dtype": BINARY_MASK_DTYPE,
        "nodata": BINARY_MASK_NODATA,
        "valid_pixels_exist": True,
        "not_all_nodata": True,
        "water_pixel_count_le_valid_pixel_count": True,
        "bounds_intersect_approved_aoi": True,
        "bounds_cover_approved_aoi": True,
        "nodata_mask_consistent": True,
    }
    for key, expected in exact_checks.items():
        if raster_qc.get(key) != expected:
            raise ValueError(f"FIRST_OUTPUT_RASTER_QC_MISMATCH:{key}")
    resolution = raster_qc.get("resolution")
    if not isinstance(resolution, Sequence) or len(resolution) != 2 or any(
        abs(float(value) - 10.0) > 1e-6 for value in resolution
    ):
        raise ValueError("FIRST_OUTPUT_RASTER_QC_MISMATCH:resolution")
    classes = raster_qc.get("class_values")
    if not isinstance(classes, Sequence) or not set(classes).issubset(
        set(BINARY_MASK_VALID_CLASSES)
    ):
        raise ValueError("FIRST_OUTPUT_RASTER_QC_MISMATCH:class_values")
    try:
        valid_pixels = int(raster_qc.get("valid_pixel_count"))
        water_pixels = int(raster_qc.get("water_pixel_count"))
        total_pixels = int(raster_qc.get("total_pixel_count"))
    except (TypeError, ValueError) as exc:
        raise ValueError("FIRST_OUTPUT_RASTER_PIXEL_COUNTS_INVALID") from exc
    if valid_pixels <= 0 or water_pixels < 0 or water_pixels > valid_pixels:
        raise ValueError("FIRST_OUTPUT_RASTER_PIXEL_COUNTS_INVALID")
    if total_pixels <= 0 or valid_pixels > total_pixels:
        raise ValueError("FIRST_OUTPUT_RASTER_PIXEL_COUNTS_INVALID")
    if selected_inventory.get("source_scene_count") != task.get("source_scene_count"):
        # The static catalog count can include other orbits and is informative,
        # so only compare it when it exactly describes the selected collection.
        planned_count = task.get("source_scene_count")
        if planned_count is None or int(selected_inventory.get("source_scene_count", 0)) > int(
            planned_count
        ):
            raise ValueError("FIRST_OUTPUT_SOURCE_SCENE_COUNT_CONTRACT_INVALID")
    source_ids = selected_inventory.get("source_scene_ids")
    if not isinstance(source_ids, list) or not source_ids or any(
        not isinstance(value, str) or not value for value in source_ids
    ):
        raise ValueError("FIRST_OUTPUT_SOURCE_SCENE_IDS_MISSING")
    lineage_checks = {
        "instrumentMode": "IW",
        "resolution_meters": 10,
        "polarization": "VV",
    }
    for key, expected in lineage_checks.items():
        if selected_inventory.get(key) != expected:
            raise ValueError(f"FIRST_OUTPUT_S1_LINEAGE_MISMATCH:{key}")
    if selected_inventory.get("orbitProperties_pass") not in {
        "ASCENDING", "DESCENDING"
    }:
        raise ValueError("FIRST_OUTPUT_S1_LINEAGE_MISMATCH:orbitProperties_pass")
    try:
        if int(selected_inventory.get("relativeOrbitNumber_start")) <= 0:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "FIRST_OUTPUT_S1_LINEAGE_MISMATCH:relativeOrbitNumber_start"
        ) from exc
    if area_qc.get("overall_status") != "PASS":
        raise ValueError("FIRST_OUTPUT_AREA_QC_NOT_PASSED")
    required_area = {
        "area_method": AREA_METHOD,
        "analysis_crs": KHARTOUM_ANALYSIS_CRS,
        "analysis_scale_m": 10,
        "source_sensor": "Sentinel-1",
        "source_mask_method": "VV_OTSU_PER_AOI_PRIMARY_ORBIT",
        "water_area_le_valid_area": True,
        "processing_version": PROCESSING_VERSION,
    }
    for key, expected in required_area.items():
        if area_qc.get(key) != expected:
            raise ValueError(f"FIRST_OUTPUT_AREA_QC_MISMATCH:{key}")
    try:
        water_area = float(area_qc.get("water_surface_area_km2"))
        valid_area = float(area_qc.get("valid_area_km2"))
    except (TypeError, ValueError) as exc:
        raise ValueError("FIRST_OUTPUT_AREA_QC_VALUES_INVALID") from exc
    if valid_area <= 0 or water_area < 0 or water_area > valid_area + max(
        1e-9, valid_area * 1e-9
    ):
        raise ValueError("FIRST_OUTPUT_AREA_QC_VALUES_INVALID")
    if not math.isfinite(float(threshold)) or int(histogram_support) <= 0:
        raise ValueError("FIRST_OUTPUT_OTSU_METADATA_INVALID")
    return {
        "status": "PASSED",
        "basis": "NEW_RASTER_FULL_FIRST_OUTPUT_QC_PASSED",
        "internal_job_id": AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID,
        "first_internal_job_id": AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID,
        "output_path": str(target.relative_to(ROOT)),
        "output_checksum": checksum,
        "raster_qc": dict(raster_qc),
        "s1_source_lineage": dict(selected_inventory),
        "first_output_area_qc": dict(area_qc),
        "threshold": float(threshold),
        "histogram_support": int(histogram_support),
    }


def _sanitize_without_urls(error: BaseException | str) -> str:
    """Sanitize an error and redact the entire URL, including its hostname."""
    value = sanitize_error(error)
    value = re.sub(r"(?i)https?://\S+", "[REDACTED_URL]", value)
    return value[:500]


def classify_materialization_error(error: BaseException | str) -> str:
    """Classify local raster failures before delegating EE/network errors."""
    text = str(error).upper()
    if "MULTIYEAR_PHASE_PERIOD_NOT_AUTHORIZED" in text:
        return "MULTIYEAR_EXECUTION_CONTRACT_FAILED"
    if any(token in text for token in (
        "FIRST_OUTPUT_WATER_AREA_EXCEEDS_VALID_AREA",
        "FIRST_OUTPUT_VALID_AREA_EMPTY",
        "FIRST_OUTPUT_VALID_FRACTION_OUT_OF_RANGE",
        "FIRST_OUTPUT_AREA_METRIC",
        "FIRST_OUTPUT_AREA_QC",
    )):
        return "WATER_MASK_AREA_CONSISTENCY_FAILED"
    if any(token in text for token in (
        "S1_SOURCE_",
        "S1_SELECTED_",
        "S1_PRODUCT_SOURCE_INVENTORY",
        "FIRST_OUTPUT_S1_LINEAGE",
        "FIRST_OUTPUT_SOURCE_SCENE",
    )):
        return "SOURCE_LINEAGE_VALIDATION_FAILED"
    if any(token in text for token in (
        "RASTER_ALL_NODATA",
        "RASTER_WATER_PIXEL_COUNT_EXCEEDS_VALID_PIXELS",
        "FIRST_OUTPUT_RASTER_PIXEL_COUNTS_INVALID",
    )):
        return "RASTER_ENCODING_VALIDATION_FAILED"
    if any(token in text for token in (
        "RASTER_SOURCE_HAS_UNEXPECTED_MASKED_PIXELS",
        "RASTER_SOURCE_NODATA_MASK_INCONSISTENT",
        "RASTER_NORMALIZED_NODATA_MASK_INCONSISTENT",
        "RASTER_FINAL_COG_NODATA_MASK_INCONSISTENT",
    )):
        return "RASTER_ENCODING_VALIDATION_FAILED"
    if any(token in text for token in (
        "RASTER_NODATA",
        "RASTER_SOURCE_NODATA",
        "RASTER_NORMALIZED_NODATA",
        "RASTER_FINAL_COG_NODATA",
    )):
        return "RASTER_NODATA_CONTRACT_FAILED"
    if any(token in text for token in (
        "RASTER_SOURCE_DTYPE",
        "RASTER_SOURCE_CLASS",
        "RASTER_FINAL_COG_DTYPE",
        "RASTER_FINAL_COG_CLASS",
    )):
        return "RASTER_ENCODING_VALIDATION_FAILED"
    if any(token in text for token in (
        "RASTER_CRS",
        "RASTER_RESOLUTION",
        "RASTER_BOUNDS",
        "RASTER_EMPTY_GRID",
        "RASTER_EXPECTED_ONE_BAND",
        "RASTER_FINAL_COG_GRID",
    )):
        return "RASTER_GRID_VALIDATION_FAILED"
    if "RASTER_FINAL_COG" in text or "COG_VALIDATION" in text:
        return "COG_VALIDATION_FAILED"
    return classify_error(error)


def _execute(
    *,
    plan: Mapping[str, Any],
    study_config: Mapping[str, Any],
    ee_config: Mapping[str, Any],
    output_root: Path,
    project_id: str | None,
    execution_phase: str,
    requested_period: str,
    phase_task_list: Sequence[Mapping[str, Any]],
    phase_context: Mapping[str, Any],
    snapshot_manifest_path: Path,
    code_manifest_path: Path,
) -> dict[str, Any]:
    """Execute after guards; this is the only function that imports ``ee``."""
    # Validate every configured projection while still fully offline.  The AOI
    # is constructed with BBox below because numeric BBox coordinates have a
    # documented planar WGS84 contract and do not serialize a Python string
    # into Geometry.Rectangle's Projection-typed ``proj`` parameter.
    geometry_crs = canonicalize_earth_engine_crs(GEOMETRY_CRS)
    canonicalize_earth_engine_crs(OUTPUT_CRS)
    analysis_crs = canonicalize_earth_engine_crs(KHARTOUM_ANALYSIS_CRS)
    area_contract = khartoum_area_contract(ee_config)
    snapshot_manifest_value = _read_yaml(snapshot_manifest_path)
    snapshot_record = snapshot_manifest_value.get("snapshot")
    if not isinstance(snapshot_record, Mapping):
        raise ValueError("RUN_MANIFEST_SNAPSHOT_RECORD_MISSING")
    snapshot_sha = snapshot_record.get("sha256")
    if (
        snapshot_manifest_value.get("snapshot_id") != "RR_SNAPSHOT_20260718_A"
        or snapshot_sha
        != "00e048e881f209de50816a7363ad2e4a5132c70ce6e84fe769df60388d41889f"
    ):
        raise ValueError("RUN_MANIFEST_SNAPSHOT_PIN_MISMATCH")
    code_manifest_value = _read_yaml(code_manifest_path)
    code_payload_sha = code_manifest_value.get("manifest_payload_sha256")
    if not isinstance(code_payload_sha, str) or not re.fullmatch(
        r"[0-9a-f]{64}", code_payload_sha
    ):
        raise ValueError("RUN_MANIFEST_CODE_PAYLOAD_PIN_INVALID")
    pinned_inputs = {
        "snapshot": {
            "snapshot_id": snapshot_manifest_value["snapshot_id"],
            "path": snapshot_record.get("path"),
            "sha256": snapshot_sha,
            "manifest_path": str(snapshot_manifest_path.resolve().relative_to(ROOT)),
            "manifest_sha256": _sha256(snapshot_manifest_path),
        },
        "code_manifest": {
            "path": str(code_manifest_path.resolve().relative_to(ROOT)),
            "sha256": _sha256(code_manifest_path),
            "payload_sha256": code_payload_sha,
        },
    }
    planned_area_contract = plan.get("methods", {}).get("metrics_and_comparisons")
    if not isinstance(planned_area_contract, Mapping) or any(
        planned_area_contract.get(key) != area_contract.get(key)
        for key in (
            "area_method",
            "area_crs",
            "area_crs_scope",
            "sensor_scales_m",
            "comparison_scales_m",
            "max_pixels",
            "tile_scale",
        )
    ):
        raise ValueError("KHARTOUM_AREA_PLAN_RUNTIME_CONTRACT_MISMATCH")
    if geometry_crs != "EPSG:4326":
        raise ValueError("AOI_BBOX_REQUIRES_EPSG_4326")

    import ee  # type: ignore  # imported only after all local guards pass

    initialize_existing_earth_engine(ee, project_id)
    bbox = plan["scope"]["planning_bbox_wgs84"]
    geometry = ee.Geometry.BBox(*(float(value) for value in bbox))
    aoi_area_by_scale: dict[int, float] = {}

    def grid_aoi_area_km2(scale_m: int) -> float:
        if scale_m not in aoi_area_by_scale:
            aoi_area_by_scale[scale_m] = _aoi_area_km2(
                ee,
                geometry,
                analysis_scale_m=scale_m,
                max_pixels=int(area_contract["max_pixels"]),
                tile_scale=int(area_contract["tile_scale"]),
            )
        return aoi_area_by_scale[scale_m]
    output_root.mkdir(parents=True, exist_ok=True)
    task_log = output_root / "logs" / "earth_engine_tasks.csv"
    phase_slug = execution_phase.lower()
    manifest_path = output_root / "manifests" / f"khartoum_area_pilot_{phase_slug}_run.json"
    active_periods = phase_periods(execution_phase, requested_period)
    active_period_id = active_periods[0][0]
    metrics_path = output_root / "tables" / f"pilot_water_area_metrics_{active_period_id}.csv"
    comparison_path = output_root / "tables" / f"pilot_sensor_comparison_{active_period_id}.csv"
    full_sensor_analysis = execution_phase not in {
        PHASE_2026_FIRST_OUTPUT,
        PHASE_MULTIYEAR_SINGLE_OUTPUT,
    }

    started = time.perf_counter()
    run_started_at = utc_now()
    run_id = (
        "RR_KHARTOUM_"
        + execution_phase.replace("JUNE_", "").replace("_", "-")
        + "_"
        + run_started_at.replace("-", "").replace(":", "").replace("Z", "Z")
    )
    metadata_by_period: dict[str, list[dict[str, Any]]] = {}
    for label, start, end in active_periods:
        base = (
            ee.ImageCollection(S1_COLLECTION).filterBounds(geometry).filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        )
        metadata_by_period[label] = _s1_inventory(ee, base)
    pinned_orbit = phase_context.get("selected_s1_orbit")
    if pinned_orbit:
        selected_orbit = dict(pinned_orbit)
        matching_by_period = {
            label: sum(
                record.get("orbitProperties_pass") == selected_orbit["orbitProperties_pass"]
                and int(record.get("relativeOrbitNumber_start", -1))
                == selected_orbit["relativeOrbitNumber_start"]
                for record in records
            )
            for label, records in metadata_by_period.items()
        }
        if any(count <= 0 for count in matching_by_period.values()):
            raise ValueError("QC_PINNED_S1_ORBIT_UNAVAILABLE_IN_ACTIVE_PERIOD")
        selected_orbit.update({
            "scene_count": sum(matching_by_period.values()),
            "scene_count_by_period": matching_by_period,
        })
    else:
        selected_orbit = select_consistent_s1_orbit(metadata_by_period)

    selected_s1_inventory: dict[str, dict[str, Any]] = {}
    period_bounds = {
        label: (start, end) for label, start, end in active_periods
    }
    for label, records in metadata_by_period.items():
        matching_records: list[Mapping[str, Any]] = []
        for record in records:
            try:
                same_relative_orbit = int(
                    record.get("relativeOrbitNumber_start")
                ) == int(selected_orbit["relativeOrbitNumber_start"])
            except (TypeError, ValueError, KeyError):
                same_relative_orbit = False
            if (
                record.get("orbitProperties_pass")
                == selected_orbit["orbitProperties_pass"]
                and same_relative_orbit
            ):
                matching_records.append(record)
        start, end = period_bounds[label]
        selected_s1_inventory[label] = validate_selected_s1_inventory(
            matching_records,
            selected_orbit,
            start=start,
            end_exclusive=end,
        )

    jrc = _jrc_product(ee, geometry) if full_sensor_analysis else None
    jrc_scale_m = sensor_area_scale_m("JRC-GSW", area_contract)
    jrc_envelope_area = (
        _water_area_km2(
            ee,
            jrc["historical_envelope"],
            jrc["envelope_valid_mask"],
            geometry,
            analysis_scale_m=jrc_scale_m,
            max_pixels=int(area_contract["max_pixels"]),
            tile_scale=int(area_contract["tile_scale"]),
        )
        if jrc is not None else None
    )
    products: dict[str, dict[str, Any]] = {}
    first_output_area_qc: dict[str, dict[str, Any]] = {}
    metric_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for label, start, end in active_periods:
        s1 = _s1_product(ee, geometry, start, end, selected_orbit)
        if s1["source_scene_count"] != selected_s1_inventory[label][
            "source_scene_count"
        ]:
            raise ValueError("S1_PRODUCT_SOURCE_INVENTORY_COUNT_MISMATCH")
        if not full_sensor_analysis:
            products[label] = {"s1": s1}
            analysis_scale_m = sensor_area_scale_m("Sentinel-1", area_contract)
            area_kwargs = {
                "analysis_scale_m": analysis_scale_m,
                "max_pixels": int(area_contract["max_pixels"]),
                "tile_scale": int(area_contract["tile_scale"]),
            }
            valid_area = _valid_area_km2(
                ee, s1["valid_mask"], geometry, **area_kwargs
            )
            water_area = _water_area_km2(
                ee, s1["water_mask"], s1["valid_mask"], geometry, **area_kwargs
            )
            first_output_area_qc[label] = validate_first_output_area_qc(
                water_area_km2=water_area,
                valid_area_km2=valid_area,
                grid_aoi_area_km2=grid_aoi_area_km2(analysis_scale_m),
                source_scene_count=s1["source_scene_count"],
                source_mask_method="VV_OTSU_PER_AOI_PRIMARY_ORBIT",
                analysis_scale_m=analysis_scale_m,
            )
            continue
        s2 = _s2_product(ee, geometry, start, end)
        products[label] = {"s1": s1, "s2": s2}
        for sensor, method, mask, valid, threshold, scene_count in (
            ("Sentinel-1", "VV_OTSU_PER_AOI_PRIMARY_ORBIT", s1["water_mask"], s1["valid_mask"], s1["threshold"], s1["source_scene_count"]),
            ("Sentinel-2", "SCL_QA60_MNDWI_THRESHOLD_0", s2["mndwi_water_mask"], s2["valid_mask"], 0.0, s2["source_scene_count"]),
            ("Sentinel-2", "SCL_QA60_AWEI_SH_THRESHOLD_0", s2["awei_sh_water_mask"], s2["valid_mask"], 0.0, s2["source_scene_count"]),
        ):
            analysis_scale_m = sensor_area_scale_m(sensor, area_contract)
            area_kwargs = {
                "analysis_scale_m": analysis_scale_m,
                "max_pixels": int(area_contract["max_pixels"]),
                "tile_scale": int(area_contract["tile_scale"]),
            }
            valid_area = _valid_area_km2(ee, valid, geometry, **area_kwargs)
            water_area = _water_area_km2(
                ee, mask, valid, geometry, **area_kwargs
            )
            valid_fraction = _safe_ratio(
                valid_area, grid_aoi_area_km2(analysis_scale_m)
            )
            valid_envelope_mask = (
                jrc["historical_envelope"]  # type: ignore[index]
                .And(valid)
                .And(jrc["envelope_valid_mask"])
            )
            valid_envelope_area = _comparison_area_km2(
                ee,
                valid_envelope_mask,
                geometry,
                analysis_scale_m=jrc_scale_m,
                max_pixels=int(area_contract["max_pixels"]),
                tile_scale=int(area_contract["tile_scale"]),
            )
            metric_row = {
                "study_aoi_id": AOI_ID, "period": label, "sensor": sensor,
                "processing_method": method, "water_surface_area_km2": water_area,
                "valid_area_km2": valid_area,
                "valid_fraction": valid_fraction,
                "water_fraction": _safe_ratio(water_area, valid_area),
                "area_method": AREA_METHOD,
                "analysis_crs": analysis_crs,
                "analysis_scale_m": analysis_scale_m,
                "area_crs_scope": AREA_CRS_SCOPE,
                "source_sensor": sensor,
                "source_mask_method": method,
                "valid_historical_water_envelope_fraction": _safe_ratio(
                    valid_envelope_area, jrc_envelope_area
                ),
                "source_scene_count": scene_count, "source_date_start": start,
                "source_date_end_exclusive": end, "threshold": threshold,
                "quality_flags": "PILOT_METHOD_NOT_FINAL",
                "source_class": "SATELLITE_RETRIEVAL", "processing_version": PROCESSING_VERSION,
            }
            if sensor == "Sentinel-1":
                metric_row["orbit_or_tile"] = json.dumps(selected_orbit, sort_keys=True)
                metric_row["cloud_fraction"] = ""
            else:
                metric_row["orbit_or_tile"] = json.dumps(
                    s2["inventory"]["mgrs_tiles"], sort_keys=True
                )
                clouds = s2["inventory"].get("scene_cloud_percentages", [])
                metric_row["cloud_fraction"] = (
                    None if not clouds else sum(clouds) / (100.0 * len(clouds))
                )
                metric_row["invalid_aoi_fraction"] = (
                    None if valid_fraction is None else max(0.0, min(1.0, 1.0 - valid_fraction))
                )
            metric_rows.append(metric_row)
        comparison_defs = (
            ("S1_VV_OTSU", s1["water_mask"], s1["valid_mask"], "S2_MNDWI", s2["mndwi_water_mask"], s2["valid_mask"]),
            ("S1_VV_OTSU", s1["water_mask"], s1["valid_mask"], "S2_AWEI_SH", s2["awei_sh_water_mask"], s2["valid_mask"]),
            ("S2_MNDWI", s2["mndwi_water_mask"], s2["valid_mask"], "S2_AWEI_SH", s2["awei_sh_water_mask"], s2["valid_mask"]),
            ("S1_VV_OTSU", s1["water_mask"], s1["valid_mask"], "JRC_JUNE_REFERENCE", jrc["reference_mask"], jrc["valid_mask"]),
            ("S2_MNDWI", s2["mndwi_water_mask"], s2["valid_mask"], "JRC_JUNE_REFERENCE", jrc["reference_mask"], jrc["valid_mask"]),
            ("S2_AWEI_SH", s2["awei_sh_water_mask"], s2["valid_mask"], "JRC_JUNE_REFERENCE", jrc["reference_mask"], jrc["valid_mask"]),
            ("S1_VV_OTSU", s1["water_mask"], s1["valid_mask"], "JRC_MAXIMUM_ENVELOPE", jrc["historical_envelope"], jrc["envelope_valid_mask"]),
            ("S2_MNDWI", s2["mndwi_water_mask"], s2["valid_mask"], "JRC_MAXIMUM_ENVELOPE", jrc["historical_envelope"], jrc["envelope_valid_mask"]),
            ("S2_AWEI_SH", s2["awei_sh_water_mask"], s2["valid_mask"], "JRC_MAXIMUM_ENVELOPE", jrc["historical_envelope"], jrc["envelope_valid_mask"]),
        )
        for left_id, left_mask, left_valid, right_id, right_mask, right_valid in comparison_defs:
            pair_scale_m = comparison_scale_m(left_id, right_id, area_contract)
            values = comparison_metrics(
                ee,
                left_mask,
                left_valid,
                right_mask,
                right_valid,
                geometry,
                comparison_scale_m=pair_scale_m,
                max_pixels=int(area_contract["max_pixels"]),
                tile_scale=int(area_contract["tile_scale"]),
            )
            values["Jaccard_similarity"] = values["jaccard_index"]
            values["sensor_method_disagreement_area_km2"] = values[
                "disagreement_area_km2"
            ]
            if left_id == "S1_VV_OTSU" and right_id.startswith("S2_"):
                values["Sentinel1_only_water_area_km2"] = values[
                    "newly_inundated_area_km2"
                ]
                values["Sentinel2_only_water_area_km2"] = values[
                    "previously_water_currently_nonwater_area_km2"
                ]
            else:
                values["Sentinel1_only_water_area_km2"] = None
                values["Sentinel2_only_water_area_km2"] = None
            comparison_rows.append({
                "study_aoi_id": AOI_ID, "period": label,
                "candidate_method": left_id, "reference_method": right_id,
                **values,
                "area_method": AREA_METHOD,
                "analysis_crs": analysis_crs,
                "analysis_scale_m": pair_scale_m,
                "area_crs_scope": AREA_CRS_SCOPE,
                "comparison_crs": analysis_crs,
                "comparison_scale_m": pair_scale_m,
                "source_sensor": "|".join((
                    comparison_source_sensor(left_id),
                    comparison_source_sensor(right_id),
                )),
                "source_mask_method": "|".join((left_id, right_id)),
                "valid_fraction": _safe_ratio(
                    float(values["common_valid_area_km2"]),
                    grid_aoi_area_km2(pair_scale_m),
                ),
                "reference_role": "HISTORICAL_REFERENCE_NOT_GROUND_TRUTH" if right_id.startswith("JRC") else "PEER_SENSOR_METHOD",
                "processing_version": PROCESSING_VERSION,
            })

    image_lookup: dict[tuple[str, str, str], Any] = {}
    water_valid_lookup: dict[tuple[str, str, str], Any] = {}
    for label, _start, _end in active_periods:
        image_lookup.update({
            (label, "Sentinel-1", "water_mask"): products[label]["s1"]["water_mask"],
            (label, "Sentinel-1", "valid_mask"): products[label]["s1"]["valid_mask"],
        })
        water_valid_lookup[(label, "Sentinel-1", "water_mask")] = (
            products[label]["s1"]["valid_mask"]
        )
        if full_sensor_analysis:
            image_lookup.update({
            (label, "Sentinel-2", "water_mask:SCL_QA60_MNDWI_THRESHOLD_0"): products[label]["s2"]["mndwi_water_mask"],
            (label, "Sentinel-2", "water_mask:SCL_QA60_AWEI_SH_THRESHOLD_0"): products[label]["s2"]["awei_sh_water_mask"],
            (label, "Sentinel-2", "valid_mask"): products[label]["s2"]["valid_mask"],
            (label, "Sentinel-2", "disagreement_mask"): products[label]["s2"]["disagreement_mask"],
            })
            water_valid_lookup.update({
                (label, "Sentinel-2", "water_mask:SCL_QA60_MNDWI_THRESHOLD_0"):
                    products[label]["s2"]["valid_mask"],
                (label, "Sentinel-2", "water_mask:SCL_QA60_AWEI_SH_THRESHOLD_0"):
                    products[label]["s2"]["valid_mask"],
            })
    if full_sensor_analysis:
        image_lookup.update({
            ("1984_03_to_2021_12_june_only", "JRC-GSW", "water_mask:JRC_ALL_MONTH_MAXIMUM_WATER_1984_2021"): jrc["historical_envelope"],
            ("1984_03_to_2021_12_june_only", "JRC-GSW", "water_mask:JRC_JUNE_OCCURRENCE_GTE_0_5"): jrc["reference_mask"],
            ("1984_03_to_2021_12_june_only", "JRC-GSW", "valid_mask"): jrc["valid_mask"],
        })
        water_valid_lookup.update({
            (
                "1984_03_to_2021_12_june_only",
                "JRC-GSW",
                "water_mask:JRC_ALL_MONTH_MAXIMUM_WATER_1984_2021",
            ): jrc["envelope_valid_mask"],
            (
                "1984_03_to_2021_12_june_only",
                "JRC-GSW",
                "water_mask:JRC_JUNE_OCCURRENCE_GTE_0_5",
            ): jrc["valid_mask"],
        })

    downloads: list[dict[str, Any]] = []
    first_raster_gate_phase = execution_phase == PHASE_2026_FIRST_OUTPUT
    canary_runtime_gate: dict[str, Any] = {
        "required": first_raster_gate_phase,
        "status": (
            "PENDING_FIRST_RASTER_QC"
            if first_raster_gate_phase else "NOT_APPLICABLE"
        ),
        "first_internal_job_id": (
            phase_task_list[0]["internal_job_id"] if phase_task_list else None
        ),
    }
    for task_index, task in enumerate(phase_task_list):
        if (
            first_raster_gate_phase
            and task_index > 0
            and canary_runtime_gate["status"] != "PASSED"
        ):
            raise RuntimeError("HOST_CANARY_FIRST_RASTER_QC_NOT_PASSED")
        suffix_key = task["artifact_type"]
        if task["sensor"] == "Sentinel-2" and suffix_key == "water_mask":
            suffix_key = f"water_mask:{task['processing_method']}"
        if task["sensor"] == "JRC-GSW" and suffix_key == "water_mask":
            suffix_key = f"water_mask:{task['processing_method']}"
        image_key = (task["period"], task["sensor"], suffix_key)
        image = image_lookup[image_key]
        explicitly_encoded = task["artifact_type"] == "water_mask"
        if explicitly_encoded:
            image = _encode_water_mask_uint8(
                ee,
                image,
                water_valid_lookup[image_key],
            )
        target = output_root / "rasters" / task["filename"]
        if not _within(target, output_root):
            raise ValueError("OUTPUT_PATH_ESCAPES_PILOT_ROOT")
        if target.exists():
            if execution_phase == PHASE_2026_FIRST_OUTPUT:
                raise FileExistsError(
                    "FIRST_OUTPUT_FINAL_RASTER_ALREADY_EXISTS_NO_REUSE_ALLOWED"
                )
            recorded_checksum = _completed_task_checksum(task_log, task["internal_job_id"])
            if recorded_checksum is None or _sha256(target) != recorded_checksum:
                raise FileExistsError("OUTPUT_EXISTS_WITHOUT_VERIFIED_IDEMPOTENCY_RECORD")
            downloads.append({
                **task,
                "output_path": str(target.relative_to(ROOT)),
                "checksum": recorded_checksum,
                "idempotent_reuse": True,
            })
            if first_raster_gate_phase and task_index == 0:
                canary_runtime_gate.update({
                    "status": "PASSED",
                    "basis": "IDEMPOTENT_COMPLETED_TASK_CHECKSUM_MATCH",
                    "output_path": str(target.relative_to(ROOT)),
                    "output_checksum": recorded_checksum,
                })
            continue
        task_period = next(
            (
                (start, end)
                for label, start, end in PERIODS
                if label == task["period"]
            ),
            (JRC_START, JRC_END_EXCLUSIVE),
        )
        row = {
            "run_id": run_id,
            "task_id": f"DIRECT_DOWNLOAD_{task['internal_job_id']}",
            "internal_job_id": task["internal_job_id"], "study_aoi_id": AOI_ID,
            "reach_id": AOI_ID, "collection_id": task["collection_id"],
            "processing_method": task["processing_method"],
            "time_start": task_period[0], "time_end": task_period[1],
            "export_type": "DIRECT_BOUNDED_COG_DOWNLOAD",
            "destination": "LOCAL_PILOT_RASTERS", "submitted_at": utc_now(),
            "started_at": utc_now(), "completed_at": "", "status": "RUNNING",
            "retry_count": 0, "output_path": str(target.relative_to(ROOT)),
            "output_checksum": "", "error_type": "", "error_message_sanitized": "",
            "processing_version": PROCESSING_VERSION,
        }
        _task_log_upsert(task_log, row)
        try:
            result = _download_binary_cog(
                image,
                geometry,
                int(task["scale_m"]),
                target,
                bbox,
                explicitly_encoded=explicitly_encoded,
            )
            if first_raster_gate_phase and task_index == 0:
                try:
                    canary_runtime_gate = validate_first_output_materialization(
                        task=task,
                        result=result,
                        target=target,
                        selected_inventory=selected_s1_inventory[task["period"]],
                        area_qc=first_output_area_qc[task["period"]],
                        threshold=products[task["period"]]["s1"]["threshold"],
                        histogram_support=products[task["period"]]["s1"][
                            "histogram_support"
                        ],
                    )
                except Exception as validation_exc:
                    if target.is_file():
                        quarantined = _quarantine_partial_raster(
                            target, target, validation_exc
                        )
                        raise ValueError(
                            f"{validation_exc};FINAL_RASTER_QUARANTINED:"
                            f"{quarantined.resolve().relative_to(ROOT)}"
                        ) from validation_exc
                    raise
            row.update({
                "completed_at": utc_now(), "status": "COMPLETED",
                "output_checksum": result["checksum"],
            })
            downloads.append({
                **task,
                **result,
                "output_path": str(target.relative_to(ROOT)),
                "planned_catalog_scene_count": task.get("source_scene_count"),
                "source_scene_count": (
                    selected_s1_inventory[task["period"]]["source_scene_count"]
                    if task["sensor"] == "Sentinel-1"
                    else task.get("source_scene_count")
                ),
                "s1_source_lineage": (
                    selected_s1_inventory[task["period"]]
                    if task["sensor"] == "Sentinel-1" else None
                ),
                "first_output_area_qc": (
                    first_output_area_qc.get(task["period"])
                    if task["internal_job_id"]
                    == AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID else None
                ),
            })
        except Exception as exc:
            error_type = classify_materialization_error(exc)
            if error_type == "EARTH_ENGINE_QUOTA_OR_RATE_LIMIT":
                status = "QUOTA_BLOCKED"
            elif error_type in {
                "EARTH_ENGINE_AUTHENTICATION_FAILED",
                "EARTH_ENGINE_PERMISSION_DENIED",
            }:
                status = "AUTH_BLOCKED"
            elif (
                error_type.startswith("RASTER_")
                or error_type in {
                    "COG_VALIDATION_FAILED",
                    "WATER_MASK_AREA_CONSISTENCY_FAILED",
                    "SOURCE_LINEAGE_VALIDATION_FAILED",
                }
            ):
                status = "VALIDATION_FAILED"
            else:
                status = "FAILED"
            row.update({
                "completed_at": utc_now(), "status": status,
                "error_type": error_type,
                "error_message_sanitized": _sanitize_without_urls(exc),
            })
            _task_log_upsert(task_log, row)
            raise
        _task_log_upsert(task_log, row)

    # The June-2026 remainder manifest is a complete QC manifest: it carries
    # forward the already approved canary by path/checksum without submitting
    # or downloading it again.  The phase still plans exactly eight new files.
    if execution_phase == PHASE_2026_REMAINDER:
        first_task = phase_tasks(plan, PHASE_2026_FIRST_OUTPUT)[0]
        approved_path = Path(str(phase_context["approved_artifact_path"]))
        if not approved_path.is_absolute():
            approved_path = ROOT / approved_path
        approved_checksum = _sha256(approved_path)
        downloads.insert(0, {
            **first_task,
            "output_path": str(approved_path.resolve().relative_to(ROOT)),
            "checksum": approved_checksum,
            "idempotent_reuse": True,
            "carried_forward_from_phase": PHASE_2026_FIRST_OUTPUT,
        })

    # Small, bounded visualization requests support the mandatory human QC.
    # They are rendered server-side and contain no source bands or raw scenes.
    qc_previews: list[dict[str, Any]] = []
    figures_dir = output_root / "figures"
    preview_periods = (
        () if execution_phase == PHASE_2026_FIRST_OUTPUT else active_periods
    )
    for label, start, end in preview_periods:
        s1 = products[label]["s1"]
        s1_scale_m = sensor_area_scale_m("Sentinel-1", area_contract)
        s1_valid_area = _valid_area_km2(
            ee,
            s1["valid_mask"],
            geometry,
            analysis_scale_m=s1_scale_m,
            max_pixels=int(area_contract["max_pixels"]),
            tile_scale=int(area_contract["tile_scale"]),
        )
        s1_valid_fraction = _safe_ratio(
            s1_valid_area, grid_aoi_area_km2(s1_scale_m)
        )
        preview_specs: list[tuple[str, Any, Mapping[str, Any] | None, str, str]] = [
            (
                f"{AOI_ID}_{label}_sentinel1_vv_backscatter_preview.png",
                s1["backscatter"],
                {"min": -28, "max": 2, "palette": ["000000", "FFFFFF"]},
                "Sentinel-1", "VV_MEDIAN_BACKSCATTER_PREVIEW",
            ),
        ]
        if full_sensor_analysis:
            s2 = products[label]["s2"]
            s2_scale_m = sensor_area_scale_m("Sentinel-2", area_contract)
            s2_valid_area = _valid_area_km2(
                ee,
                s2["valid_mask"],
                geometry,
                analysis_scale_m=s2_scale_m,
                max_pixels=int(area_contract["max_pixels"]),
                tile_scale=int(area_contract["tile_scale"]),
            )
            s2_valid_fraction = _safe_ratio(
                s2_valid_area, grid_aoi_area_km2(s2_scale_m)
            )
            preview_specs.extend([
                (
                    f"{AOI_ID}_{label}_sentinel2_rgb_preview.png",
                    s2["rgb_composite"],
                    {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.3, "gamma": 1.1},
                    "Sentinel-2", "SR_HARMONIZED_RGB_QC",
                ),
                (
                    f"{AOI_ID}_{label}_sentinel2_mndwi_preview.png",
                    s2["mndwi"],
                    {"min": -1, "max": 1, "palette": ["8C510A", "F5F5F5", "01665E"]},
                    "Sentinel-2", "MNDWI_PREVIEW",
                ),
                (
                    f"{AOI_ID}_{label}_sentinel2_awei_sh_preview.png",
                    s2["awei_sh"],
                    {"min": -0.5, "max": 0.5, "palette": ["8C510A", "F5F5F5", "01665E"]},
                    "Sentinel-2", "AWEI_SH_PREVIEW",
                ),
            ])
        for filename, preview_image, visualization, sensor_label, method_id in preview_specs:
            target = figures_dir / filename
            displayed_valid_fraction = (
                s2_valid_fraction
                if full_sensor_analysis and sensor_label == "Sentinel-2"
                else s1_valid_fraction
            )
            displayed_valid_label = (
                "S2 valid fraction"
                if full_sensor_analysis and sensor_label == "Sentinel-2"
                else "S1 valid fraction"
            )
            result = _download_qc_png(
                preview_image,
                geometry,
                target,
                visualization=visualization,
                annotation_lines=(
                    f"AOI: {AOI_ID} | Period: {start} to {end} (end-exclusive)",
                    f"Sensor/source: {sensor_label} | Method: {method_id}",
                    (
                        f"{displayed_valid_label}: {displayed_valid_fraction:.6f}"
                        if displayed_valid_fraction is not None
                        else f"{displayed_valid_label}: unavailable"
                    ),
                    "Pilot output — not final river-width analysis.",
                ),
            )
            qc_previews.append({
                "period": label,
                "sensor": sensor_label,
                "method_id": method_id,
                **result,
            })
    metric_fields = list(metric_rows[0]) if metric_rows else []
    comparison_fields = list(comparison_rows[0]) if comparison_rows else []
    if metric_rows:
        _atomic_csv(metrics_path, metric_rows, metric_fields)
    if comparison_rows:
        _atomic_csv(comparison_path, comparison_rows, comparison_fields)
    next_gate = {
        PHASE_2026_HOST_CANARY: "STOP_FOR_JUNE_2026_QC_BEFORE_ANY_NEXT_PERIOD",
        PHASE_2026_FIRST_OUTPUT: "STOP_FOR_FIRST_OUTPUT_QC",
        PHASE_2026_REMAINDER: "STOP_FOR_JUNE_2026_QC_BEFORE_2025",
        PHASE_2025: "STOP_FOR_PILOT_QC_REVIEW",
        PHASE_MULTIYEAR_SINGLE_OUTPUT: "STOP_AFTER_SINGLE_MULTYEAR_OUTPUT",
    }[execution_phase]
    manifest = {
        "run_id": run_id,
        "started_at_utc": run_started_at,
        "status": "PILOT_EXECUTION_COMPLETE_PENDING_QC_REVIEW",
        "execution_phase": execution_phase,
        "study_aoi_id": AOI_ID,
        "periods": [item[0] for item in active_periods],
        "project_id": project_id,
        "authentication_mode": authentication_mode(),
        "processing_version": PROCESSING_VERSION,
        "pinned_inputs": pinned_inputs,
        "run_manifest_path": str(manifest_path.resolve().relative_to(ROOT)),
        "selected_s1_orbit": selected_orbit,
        "s1_inventory": {
            label: inventory["records"]
            for label, inventory in selected_s1_inventory.items()
        },
        "s1_source_lineage": selected_s1_inventory,
        "s1_candidate_inventory": metadata_by_period,
        "s1_threshold_metadata": {
            label: {
                "threshold": products[label]["s1"]["threshold"],
                "histogram_support": products[label]["s1"]["histogram_support"],
                "histogram_pixel_count": products[label]["s1"]["histogram_support"],
                "threshold_method": "OTSU_PER_AOI_PERIOD",
            }
            for label, *_ in active_periods
        },
        "processing_metadata": {
            "Sentinel-1": {
                "collection_id": S1_COLLECTION,
                "polarization": "VV",
                "threshold_method": "OTSU_PER_AOI_PERIOD",
                "morphology": "NONE",
                "orbit_mixing": False,
                "relative_orbit_mixing": False,
            },
            "Sentinel-2": {
                "collection_id": S2_COLLECTION,
                "cloud_mask_method": "SCL_CLEAR_4_5_6_7_AND_QA60_BITS_10_11_CLEAR",
                "cloud_mask_applied": True,
                "shadow_mask_applied": True,
                "snow_mask_applied": True,
                "mosaic_rule": "PIXELWISE_MEDIAN_AFTER_PIXEL_LEVEL_QA",
                "mndwi_threshold": 0.0,
                "awei_sh_threshold": 0.0,
            },
            "JRC-GSW": {
                "collection_id": JRC_COLLECTION,
                "role": "HISTORICAL_REFERENCE_NOT_GROUND_TRUTH",
                "june_reference_threshold": 0.5,
            },
        },
        "jrc_reference_metadata": (
            {
                "collection_id": JRC_COLLECTION,
                "reference_month": JRC_REFERENCE_MONTH,
                "reference_start": JRC_START,
                "reference_end_exclusive": JRC_END_EXCLUSIVE,
                "actual_june_month_count": jrc["source_scene_count"],
                "actual_all_month_count": jrc["full_source_scene_count"],
                "reference_threshold": jrc["threshold"],
                "role": "HISTORICAL_REFERENCE_NOT_GROUND_TRUTH",
            }
            if jrc is not None else None
        ),
        "s2_inventory": (
            {label: products[label]["s2"]["inventory"] for label, *_ in active_periods}
            if full_sensor_analysis else {}
        ),
        "downloads": downloads,
        "canary_runtime_gate": canary_runtime_gate,
        "first_output_area_qc": (
            first_output_area_qc.get(HOST_CANARY_PERIOD_ID, {})
            if execution_phase == PHASE_2026_FIRST_OUTPUT
            else first_output_area_qc
        ),
        "qc_previews": qc_previews,
        "phase_planned_download_count": len(phase_task_list),
        "earth_engine_export_tasks_submitted": 0,
        "bounded_direct_download_jobs_completed": sum(
            not bool(item.get("idempotent_reuse")) for item in downloads
        ),
        "idempotent_outputs_reused": sum(
            bool(item.get("idempotent_reuse")) for item in downloads
        ),
        "bounded_qc_thumbnail_requests_completed": sum(
            not bool(item.get("idempotent_reuse")) for item in qc_previews
        ),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "next_gate": next_gate,
        "warning": "Pilot output — not final river-width analysis.",
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def host_canary_cli_blockers(
    args: argparse.Namespace,
    active_tasks: Sequence[Mapping[str, Any]],
    active_previews: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Fail closed unless exactly the approved first raster is requested."""
    blockers: list[dict[str, str]] = []
    if getattr(args, "execution_phase", None) == PHASE_MULTIYEAR_SINGLE_OUTPUT:
        allowed = {"2021-06", "2022-06", "2023-06", "2024-06", "2025-06"}
        checks = (
            (getattr(args, "aoi", None) == AOI_ID, "MULTIYEAR_AOI_MUST_BE_KHARTOUM_CONFLUENCE"),
            (getattr(args, "period", None) in allowed, "MULTIYEAR_PERIOD_NOT_AUTHORIZED"),
            (getattr(args, "canary_only", False) is True, "MULTIYEAR_CANARY_ONLY_FLAG_REQUIRED"),
            (getattr(args, "no_next_period", False) is True, "MULTIYEAR_NO_NEXT_PERIOD_FLAG_REQUIRED"),
            (not bool(getattr(args, "raw_scene_export", False)), "RAW_SCENE_EXPORT_PROHIBITED"),
        )
    else:
        checks = (
        (getattr(args, "aoi", None) == AOI_ID, "HOST_CANARY_AOI_MUST_BE_KHARTOUM_CONFLUENCE"),
        (getattr(args, "period", None) == HOST_CANARY_PERIOD, "HOST_CANARY_PERIOD_MUST_BE_2026_06"),
        (getattr(args, "canary_only", False) is True, "HOST_CANARY_ONLY_FLAG_REQUIRED"),
        (getattr(args, "no_next_period", False) is True, "HOST_CANARY_NO_NEXT_PERIOD_FLAG_REQUIRED"),
        (
            getattr(args, "execution_phase", None) == PHASE_2026_FIRST_OUTPUT,
            "FIRST_OUTPUT_EXECUTION_PHASE_REQUIRED",
        ),
        (not bool(getattr(args, "raw_scene_export", False)), "RAW_SCENE_EXPORT_PROHIBITED"),
        )
    for passed, status in checks:
        if not passed:
            blockers.append({"gate": "host_canary_cli_contract", "status": status})
    concurrency = int(getattr(args, "max_concurrent_exports", 0))
    if concurrency != 1:
        blockers.append({
            "gate": "maximum_concurrent_exports",
            "status": "FIRST_OUTPUT_CONCURRENCY_MUST_EQUAL_ONE",
        })
    try:
        if len(active_tasks) != 1:
            raise ValueError("SINGLE_OUTPUT_PHASE_MUST_HAVE_EXACTLY_ONE_MATERIALIZATION")
        if active_previews:
            raise ValueError("FIRST_OUTPUT_PHASE_QC_PREVIEWS_NOT_AUTHORIZED")
        first = active_tasks[0]
        if getattr(args, "execution_phase", None) == PHASE_MULTIYEAR_SINGLE_OUTPUT:
            expected = {
                "study_aoi_id": AOI_ID, "sensor": "Sentinel-1", "collection_id": S1_COLLECTION,
                "processing_method": "VV_OTSU_PER_AOI_PRIMARY_ORBIT", "artifact_type": "water_mask",
                "crs": OUTPUT_CRS, "scale_m": 10, "dtype": BINARY_MASK_DTYPE,
                "nodata": BINARY_MASK_NODATA, "valid_classes": list(BINARY_MASK_VALID_CLASSES),
                "raw_scene_export": False,
            }
        else:
            expected = {
            "internal_job_id": AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID,
            "study_aoi_id": AOI_ID,
            "period": HOST_CANARY_PERIOD_ID,
            "sensor": "Sentinel-1",
            "collection_id": S1_COLLECTION,
            "processing_method": "VV_OTSU_PER_AOI_PRIMARY_ORBIT",
            "artifact_type": "water_mask",
            "filename": AUTHORIZED_FIRST_OUTPUT_FILENAME,
            "crs": OUTPUT_CRS,
            "scale_m": 10,
            "dtype": BINARY_MASK_DTYPE,
            "nodata": BINARY_MASK_NODATA,
            "valid_classes": list(BINARY_MASK_VALID_CLASSES),
            "encoding_method": WATER_MASK_ENCODING_METHOD,
            "host_sequence": 1,
            "canary_role": "FIRST_RASTER_FAIL_FAST_GATE",
            "raw_scene_export": False,
            }
        mismatches = [
            key for key, expected_value in expected.items()
            if first.get(key) != expected_value
        ]
        if mismatches:
            raise ValueError(
                "FIRST_OUTPUT_ARTIFACT_MISMATCH:" + ",".join(mismatches)
            )
    except ValueError as exc:
        blockers.append({"gate": "host_canary_task_plan", "status": str(exc)})
    return blockers


def _print_host_execution_plan(plan: Mapping[str, Any]) -> None:
    """Emit and flush the bounded plan before EE is imported by ``_execute``."""
    event = {
        "event": "HOST_CANARY_EXECUTION_PLAN",
        "status": "READY_TO_EXECUTE",
        "study_aoi_id": AOI_ID,
        "period": (
            str(plan.get("phase_periods", [HOST_CANARY_PERIOD_ID])[0]).replace("_", "-")
        ),
        "execution_phase": plan.get("active_execution_phase"),
        "task_count": plan.get("phase_planned_task_count"),
        "tasks": plan.get("phase_planned_tasks", []),
        "execution_strategy": plan.get("host_canary_execution_strategy"),
        "raw_scene_export": False,
        "next_period_enabled": False,
    }
    print(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
    sys.stdout.flush()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--preflight-only", action="store_true",
        help="Evaluate local approval/storage/snapshot gates; never import or initialize EE",
    )
    mode.add_argument("--execute", action="store_true")
    result.add_argument("--aoi", required=True)
    result.add_argument("--period", required=True)
    result.add_argument("--canary-only", action="store_true", required=True)
    result.add_argument("--no-next-period", action="store_true", required=True)
    result.add_argument(
        "--raw", "--raw-scene-export", dest="raw_scene_export",
        action="store_true",
        help="Prohibited fail-closed request; raw scenes are never exported",
    )
    result.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG)
    result.add_argument("--ee-config", type=Path, default=DEFAULT_EE_CONFIG)
    result.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    result.add_argument("--access-qc", type=Path, default=DEFAULT_ACCESS_QC)
    result.add_argument("--catalog-qc", type=Path, default=DEFAULT_CATALOG_QC)
    result.add_argument("--approval-record", type=Path, default=DEFAULT_APPROVAL)
    result.add_argument(
        "--execution-phase", choices=EXECUTION_PHASES,
        default=PHASE_2026_FIRST_OUTPUT,
        help="Host execution is locked to the authorized June-2026 first output",
    )
    result.add_argument(
        "--first-output-qc", type=Path, default=DEFAULT_FIRST_OUTPUT_QC,
        help="Checksum-bound QC approval required before remaining June-2026 outputs",
    )
    result.add_argument(
        "--june-2026-qc", type=Path, default=DEFAULT_JUNE_2026_QC,
        help="June-2026 phase approval required before any June-2025 processing",
    )
    result.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    result.add_argument(
        "--production-database", type=Path, default=DEFAULT_PRODUCTION_DATABASE,
        help="Live production database; informational only after snapshot pinning",
    )
    result.add_argument(
        "--snapshot-manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST,
        help="Mandatory pinned-snapshot manifest used by the execution gate",
    )
    result.add_argument(
        "--code-manifest", type=Path, default=DEFAULT_CODE_MANIFEST,
        help="Mandatory checksum-pinned local code manifest for --execute",
    )
    result.add_argument("--output", type=Path, help="Optional dry-run JSON; omitted means stdout only")
    result.add_argument("--max-concurrent-exports", type=int, default=1)
    return result


def run(args: argparse.Namespace) -> int:
    study_config = _read_yaml(args.config)
    ee_config = _read_yaml(args.ee_config)
    plan = build_offline_plan(study_config, ee_config, args.catalog)
    active_phase_tasks = phase_tasks(plan, args.execution_phase, args.period)
    active_phase_previews = phase_preview_plan(args.execution_phase)
    plan.update({
        "active_execution_phase": args.execution_phase,
        "phase_planned_task_count": len(active_phase_tasks),
        "phase_planned_tasks": active_phase_tasks,
        "phase_periods": [item[0] for item in phase_periods(args.execution_phase, args.period)],
        "automatic_phase_advance": False,
        "phase_planned_qc_previews": active_phase_previews,
        "phase_planned_qc_preview_count": len(active_phase_previews),
        "planned_mask_materialization_limit": len(active_phase_tasks),
        "host_canary_execution_strategy": {
            "mode": "SEQUENTIAL_FAIL_FAST",
            "effective_concurrency": 1,
            "requested_max_concurrent_exports": args.max_concurrent_exports,
            "first_output_gate": "S1_VV_OTSU_WATER_MASK_RASTER_QC",
            "remaining_outputs_start_only_after_first_output_qc": True,
            "next_period_enabled": False,
            "raw_scene_export": False,
            "requires_explicit_execute": True,
        },
    })
    cli_blockers = host_canary_cli_blockers(
        args, active_phase_tasks, active_phase_previews
    )
    plan["host_canary_cli_contract"] = {
        "passed": not cli_blockers,
        "required_command_flags": {
            "aoi": AOI_ID,
            "period": HOST_CANARY_PERIOD,
            "canary_only": True,
            "no_next_period": True,
            "execute_required_for_materialization": True,
        },
        "blockers": cli_blockers,
    }
    plan["execution_blockers"].extend(cli_blockers)
    if args.dry_run:
        if cli_blockers:
            plan["status"] = "HOST_CANARY_DRY_RUN_REJECTED"
            plan["execution_ready"] = False
        if args.output:
            _atomic_json(args.output, plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 2 if cli_blockers else 0

    if cli_blockers:
        plan.update({
            "status": "HOST_CANARY_CLI_REJECTED",
            "execution_ready": False,
            "earth_engine_imported": False,
            "earth_engine_initialized": False,
            "earth_engine_tasks_submitted": 0,
            "bounded_download_jobs_started": 0,
            "task_log_mutated": False,
        })
        if args.output:
            _atomic_json(args.output, plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 2

    output_root = args.output_root.resolve()
    if not _within(output_root, DEFAULT_OUTPUT_ROOT):
        plan["execution_blockers"].append({
            "gate": "output_root", "status": "OUTPUT_ROOT_OUTSIDE_APPROVED_PILOT_DIRECTORY"
        })
    try:
        if args.execution_phase == PHASE_MULTIYEAR_SINGLE_OUTPUT:
            local_state_preflight = {
                "status": "PASS",
                "scope": "MULTIYEAR_SINGLE_OUTPUT_EXCLUDES_2026_FIRST_OUTPUT_GATE",
                "earth_engine_imported": False,
                "earth_engine_initialized": False,
            }
        else:
            local_state_preflight = first_output_local_state_preflight(
                output_root, active_phase_tasks
            )
    except Exception as exc:
        local_state_preflight = {
            "status": "FAIL",
            "error_type": type(exc).__name__,
            "error_message_sanitized": _sanitize_without_urls(exc),
            "earth_engine_imported": False,
            "earth_engine_initialized": False,
        }
        plan["execution_blockers"].append({
            "gate": "first_output_local_state",
            "status": "FIRST_OUTPUT_LOCAL_STATE_NOT_CLEAN",
        })
    plan["first_output_local_state_preflight"] = local_state_preflight
    project_id = configured_project_id()
    plan["execution_blockers"] = _approval_gates(
        plan, args.approval_record, args.access_qc, args.catalog_qc, project_id
    )
    phase_blockers, phase_context = phase_gate(
        args.execution_phase,
        output_root=output_root,
        first_output_qc=args.first_output_qc,
        june_2026_qc=args.june_2026_qc,
    )
    plan["execution_blockers"].extend(phase_blockers)
    plan["phase_gate"] = phase_context
    storage = storage_preflight(
        ROOT / "outputs" / "river_recession",
        sum(int(item["estimated_file_size_bytes"]) for item in active_phase_tasks),
    )
    if not storage["passed"]:
        plan["execution_blockers"].append({"gate": "storage", "status": "INSUFFICIENT_STORAGE"})
    plan["storage_preflight"] = storage
    # Snapshot integrity is fail-closed before importing or initializing EE.
    # The changing live production database is lineage information only after
    # the manifest has pinned an independent logical snapshot.
    try:
        snapshot_preflight = evaluate_production_integrity(
            args.production_database,
            snapshot_manifest=args.snapshot_manifest,
        )
    except Exception as exc:
        snapshot_preflight = {
            "status": "PINNED_SNAPSHOT_INTEGRITY_CHECK_ERROR",
            "pilot_may_proceed": False,
            "error_type": type(exc).__name__,
            "error_message_sanitized": _sanitize_without_urls(exc),
            "production_database_write_attempted": False,
        }
    plan["snapshot_integrity_preflight"] = snapshot_preflight
    if snapshot_preflight.get("pilot_may_proceed") is not True:
        plan["execution_blockers"].append({
            "gate": "pinned_snapshot_integrity",
            "status": "PINNED_SNAPSHOT_INTEGRITY_FAILED",
        })
    # This local checksum gate runs before _execute imports or initializes ee.
    # It never regenerates the manifest automatically: intentional code or
    # configuration changes require a separately reviewed --write operation.
    if args.execute:
        try:
            if (
                args.config.resolve() != DEFAULT_STUDY_CONFIG.resolve()
                or args.ee_config.resolve() != DEFAULT_EE_CONFIG.resolve()
            ):
                raise CodeManifestError("UNPINNED_EXECUTION_CONFIG_PATH")
            code_manifest_preflight = verify_code_manifest(
                code_manifest_paths(
                    output=args.code_manifest,
                    snapshot_manifest=args.snapshot_manifest,
                )
            )
        except CodeManifestError as exc:
            code_manifest_preflight = {
                "status": "FAIL",
                "execution_gate": "CODE_MANIFEST_BLOCKED",
                "error": _sanitize_without_urls(exc),
                "earth_engine_imported": False,
                "earth_engine_initialized": False,
            }
        plan["code_manifest_preflight"] = code_manifest_preflight
        if code_manifest_preflight.get("status") != "PASS":
            plan["execution_blockers"].append({
                "gate": "khartoum_pilot_code_manifest",
                "status": "CODE_MANIFEST_VERIFICATION_FAILED",
            })
    if plan["execution_blockers"]:
        plan.update({
            "status": (
                "PILOT_PREFLIGHT_BLOCKED" if args.preflight_only
                else "PILOT_EXECUTION_BLOCKED"
            ),
            "execution_ready": False,
            "earth_engine_imported": False, "earth_engine_initialized": False,
            "earth_engine_tasks_submitted": 0,
            "bounded_download_jobs_started": 0,
        })
        if args.output:
            _atomic_json(args.output, plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 2

    plan["execution_ready"] = True
    plan["pending_runtime_gates"] = []
    if args.preflight_only:
        plan.update({
            "status": "PILOT_PREFLIGHT_PASSED_NO_TASKS",
            "earth_engine_imported": False,
            "earth_engine_initialized": False,
            "earth_engine_tasks_submitted": 0,
            "bounded_download_jobs_started": 0,
            "execution_task_count": 0,
            "task_log_mutated": False,
            "live_production_database_role": "INFORMATIONAL_ONLY",
        })
        if args.output:
            _atomic_json(args.output, plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    _print_host_execution_plan(plan)
    try:
        report = _execute(
            plan=plan, study_config=study_config, ee_config=ee_config,
            output_root=output_root, project_id=project_id,
            execution_phase=args.execution_phase,
            requested_period=args.period,
            phase_task_list=active_phase_tasks,
            phase_context=phase_context,
            snapshot_manifest_path=args.snapshot_manifest,
            code_manifest_path=args.code_manifest,
        )
        # A second post-run check proves that this isolated Pilot did not
        # coincide with a production baseline change.  It still never opens
        # SQLite and never writes the production file.
        snapshot_postflight = evaluate_production_integrity(
            args.production_database,
            snapshot_manifest=args.snapshot_manifest,
        )
        pre_sha = snapshot_preflight.get("snapshot", {}).get("sha256_second_pass")
        post_sha = snapshot_postflight.get("snapshot", {}).get("sha256_second_pass")
        report["snapshot_integrity_preflight"] = snapshot_preflight
        report["snapshot_integrity_postflight"] = snapshot_postflight
        report["production_database_modified_by_pilot"] = False
        snapshot_postflight_passed = (
            snapshot_postflight.get("pilot_may_proceed") is True
            and pre_sha == post_sha
        )
        if not snapshot_postflight_passed:
            report["status"] = "VALIDATION_FAILED_PINNED_SNAPSHOT_DRIFT"
        report_manifest = report.get("run_manifest_path")
        if not isinstance(report_manifest, str) or not report_manifest:
            raise ValueError("RUN_MANIFEST_PATH_MISSING_FROM_EXECUTION_REPORT")
        report_manifest_path = ROOT / report_manifest
        if not _within(report_manifest_path, output_root):
            raise ValueError("RUN_MANIFEST_PATH_OUTSIDE_PILOT_ROOT")
        _atomic_json(report_manifest_path, report)
        if not snapshot_postflight_passed:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 2
    except Exception as exc:
        report = {
            "status": "PILOT_EXECUTION_FAILED",
            "error_type": classify_materialization_error(exc),
            "error_message_sanitized": _sanitize_without_urls(exc),
            "signed_urls_logged": False,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
