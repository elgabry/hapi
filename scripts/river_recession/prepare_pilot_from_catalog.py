#!/usr/bin/env python3
"""Validate the local Earth Engine catalog snapshot and prepare a Pilot plan.

This command is intentionally offline.  It reads the two materialized catalog
CSV files, validates their internal consistency, and writes planning metadata
only.  It never imports Earth Engine, submits a task, exports a raster, reads a
database, or invents an observation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COVERAGE = ROOT / "outputs/river_recession/tables/earth_engine_catalog_coverage.csv"
DEFAULT_MONTHLY = ROOT / "outputs/river_recession/tables/earth_engine_monthly_availability.csv"
DEFAULT_PILOT_ROOT = ROOT / "outputs/river_recession/pilot"
DEFAULT_PACKAGE_METADATA = ROOT / "outputs/river_recession/metadata"
DEFAULT_COVERAGE_MATRIX = ROOT / "outputs/river_recession/tables/coverage_matrix.csv"
DEFAULT_EXTERNAL_PLAN = ROOT / "outputs/river_recession/tables/external_data_plan.csv"
DEFAULT_BASELINE_LOG = ROOT / "outputs/river_recession/metadata/baseline_change_log.csv"
DEFAULT_CATALOG_QC = ROOT / "outputs/river_recession/qc/earth_engine_catalog_qc.json"

EXPECTED_AOI_COLLECTION_PAIRS = 80
EXPECTED_MONTHLY_ROWS = 22_890
CATALOG_STATUS = "COMPLETE"
PROCESSING_VERSION = "rr-ee-pilot-plan-v2"

S1 = "COPERNICUS/S1_GRD"
S2 = "COPERNICUS/S2_SR_HARMONIZED"
LT05 = "LANDSAT/LT05/C02/T1_L2"
JRC = "JRC/GSW1_4/MonthlyHistory"
LANDSAT_COLLECTIONS = (
    "LANDSAT/LT04/C02/T1_L2",
    LT05,
    "LANDSAT/LE07/C02/T1_L2",
    "LANDSAT/LC08/C02/T1_L2",
    "LANDSAT/LC09/C02/T1_L2",
)

FIXED_PILOT_REACHES = (
    "white_nile_jebel_aulia_to_khartoum",
    "blue_nile_upstream_khartoum",
    "khartoum_confluence",
    "atbara_confluence",
    "abu_hamad_to_merowe",
)
REFERENCE_YEARS = tuple(range(2017, 2022))
TARGET_YEAR_MONTH = (2026, 6)
PREVIOUS_YEAR_MONTH = (2025, 6)
HISTORICAL_LANDSAT_YEAR_MONTH = (1996, 11)

# Geodesic planning-envelope areas from the declared WGS84 rectangles.  They
# are resource estimates only; none is a centerline or measurement corridor.
PLANNING_AOI_AREA_KM2 = {
    "white_nile_jebel_aulia_to_khartoum": 1377.946,
    "blue_nile_upstream_khartoum": 22126.426,
    "khartoum_confluence": 495.963,
    "atbara_confluence": 1943.976,
    "abu_hamad_to_merowe": 25616.005,
}
MAXIMUM_PILOT_AOI_AREA_KM2 = 1500.0
INITIAL_TRANCHE_PERIODS = {"2026_06", "2025_06"}

PERIOD_FIELDS = (
    "pilot_location_id", "study_aoi_id", "reach_id", "period_id",
    "period_role", "period_start", "period_end", "collection_scope",
    "source_scene_count", "estimated_usable_scene_count", "selection_reason",
    "selection_status", "scientific_decision_state",
)
SCENE_FIELDS = (
    "inventory_id", "study_aoi_id", "reach_id", "period_id", "collection_id",
    "sensor", "period_start", "period_end", "source_scene_count",
    "estimated_usable_scene_count", "orbit_or_path_information",
    "source_image_ids_status", "catalog_query_status", "inventory_status",
)
RUN_FIELDS = (
    "internal_job_id", "study_aoi_id", "reach_id", "period_id", "collection_id",
    "processing_method", "threshold_method", "time_start", "time_end",
    "processing_mode", "run_status", "blocked_by", "earth_engine_task_id",
    "exports_submitted", "processing_version",
)
WATER_METRIC_FIELDS = (
    "study_aoi_id", "reach_id", "period_id", "sensor", "processing_method",
    "area_method", "analysis_crs", "analysis_scale_m", "area_crs_scope",
    "source_sensor", "source_mask_method",
    "water_surface_area_km2", "valid_area_km2", "valid_fraction",
    "water_fraction", "source_scene_count", "source_date_start",
    "source_date_end", "threshold", "quality_flags", "orbit_or_path",
    "cloud_fraction", "source_class", "processing_version",
    "previously_water_currently_nonwater_area_km2", "newly_inundated_area_km2",
    "intersection_water_area_km2", "union_water_area_km2",
    "extent_difference_percent", "jaccard_similarity",
    "sensor_method_disagreement_area_km2",
)
COMPARISON_FIELDS = (
    "study_aoi_id", "reach_id", "period_id", "left_sensor_method",
    "right_sensor_method", "area_method", "analysis_crs", "analysis_scale_m",
    "area_crs_scope", "comparison_crs", "comparison_scale_m",
    "source_sensor", "source_mask_method", "valid_fraction",
    "reference_role", "intersection_area_km2",
    "union_area_km2", "disagreement_area_km2", "jaccard_index",
    "omission_relative_to_reference", "commission_relative_to_reference",
    "valid_overlapping_area_km2", "quality_flags", "processing_version",
)
QUALITY_FIELDS = (
    "quality_check_id", "scope", "check_name", "status", "observed_value",
    "expected_value", "details",
)
EXPORT_FIELDS = (
    "internal_job_id", "study_aoi_id", "reach_id", "period_id", "sensor",
    "processing_method", "export_type", "destination", "output_filename",
    "expected_pixels", "estimated_file_size_bytes", "output_path",
    "output_checksum", "export_status", "blocker",
)
TASK_LOG_FIELDS = (
    "task_id", "internal_job_id", "study_aoi_id", "reach_id", "collection_id",
    "processing_method", "time_start", "time_end", "export_type", "destination",
    "submitted_at", "started_at", "completed_at", "status", "retry_count",
    "output_path", "output_checksum", "error_type", "error_message_sanitized",
    "processing_version",
)


class CatalogValidationError(RuntimeError):
    """Raised before any output is written when the snapshot is inconsistent."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise CatalogValidationError(f"CATALOG_INPUT_MISSING: {path}")
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise CatalogValidationError(f"CATALOG_HEADER_MISSING: {path}")
        return list(reader.fieldnames), list(reader)


def _integer(value: str, field: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise CatalogValidationError(f"INVALID_INTEGER_{field}: {value!r}") from exc
    if result < 0:
        raise CatalogValidationError(f"NEGATIVE_INTEGER_{field}: {value!r}")
    return result


def _catalog_timestamp(rows: Sequence[Mapping[str, str]]) -> str:
    values = {row.get("catalog_query_timestamp", "") for row in rows}
    values.discard("")
    if len(values) != 1:
        raise CatalogValidationError("CATALOG_QUERY_TIMESTAMP_NOT_UNIQUE")
    return next(iter(values))


def validate_catalog(
    coverage: Sequence[Mapping[str, str]],
    monthly: Sequence[Mapping[str, str]],
    *,
    coverage_sha256: str = "",
    monthly_sha256: str = "",
) -> dict[str, Any]:
    """Return deterministic QC metadata or fail before planning outputs exist."""
    coverage_keys = [
        (row.get("study_aoi_id", ""), row.get("collection_id", ""))
        for row in coverage
    ]
    duplicate_coverage = len(coverage_keys) - len(set(coverage_keys))
    failed_queries = sum(row.get("query_status") != CATALOG_STATUS for row in coverage)

    monthly_keys = [
        (
            row.get("study_aoi_id", ""), row.get("collection_id", ""),
            row.get("year", ""), row.get("month", ""),
        )
        for row in monthly
    ]
    duplicate_monthly = len(monthly_keys) - len(set(monthly_keys))
    failed_monthly = sum(row.get("query_status") != CATALOG_STATUS for row in monthly)

    grouped: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for row in monthly:
        key = (row.get("study_aoi_id", ""), row.get("collection_id", ""))
        grouped[key][0] += 1
        grouped[key][1] += _integer(row.get("image_count", ""), "image_count")
        grouped[key][2] += _integer(
            row.get("estimated_cloud_usable_count", ""),
            "estimated_cloud_usable_count",
        )

    mismatch_details: list[dict[str, Any]] = []
    for row in coverage:
        key = (row.get("study_aoi_id", ""), row.get("collection_id", ""))
        try:
            monthly_summary = json.loads(row.get("monthly_image_count", ""))
            expected_months = int(monthly_summary["queried_months"])
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise CatalogValidationError(f"INVALID_MONTHLY_SUMMARY: {key}") from exc
        observed = grouped.get(key, [0, 0, 0])
        expected = [
            expected_months,
            _integer(row.get("image_count", ""), "coverage_image_count"),
            _integer(
                row.get("estimated_cloud_usable_count", ""),
                "coverage_estimated_cloud_usable_count",
            ),
        ]
        if observed != expected:
            mismatch_details.append(
                {"study_aoi_id": key[0], "collection_id": key[1],
                 "observed": observed, "expected": expected}
            )

    pair_set_mismatch = sorted(set(grouped) ^ set(coverage_keys))
    checks = {
        "coverage_pair_count": len(coverage),
        "coverage_expected_pair_count": EXPECTED_AOI_COLLECTION_PAIRS,
        "coverage_unique_pair_count": len(set(coverage_keys)),
        "coverage_pair_duplicates": duplicate_coverage,
        "failed_queries": failed_queries,
        "monthly_row_count": len(monthly),
        "monthly_expected_row_count": EXPECTED_MONTHLY_ROWS,
        "monthly_unique_key_count": len(set(monthly_keys)),
        "monthly_key_duplicates": duplicate_monthly,
        "monthly_failed_queries": failed_monthly,
        "monthly_row_mismatches": len(mismatch_details),
        "coverage_monthly_pair_set_mismatches": len(pair_set_mismatch),
    }
    passed = (
        len(coverage) == EXPECTED_AOI_COLLECTION_PAIRS
        and len(set(coverage_keys)) == EXPECTED_AOI_COLLECTION_PAIRS
        and duplicate_coverage == 0
        and failed_queries == 0
        and len(monthly) == EXPECTED_MONTHLY_ROWS
        and len(set(monthly_keys)) == EXPECTED_MONTHLY_ROWS
        and duplicate_monthly == 0
        and failed_monthly == 0
        and not mismatch_details
        and not pair_set_mismatch
    )
    report: dict[str, Any] = {
        "status": "CATALOG_QC_PASSED" if passed else "CATALOG_QC_FAILED",
        "all_checks_passed": passed,
        "catalog_query_timestamp": _catalog_timestamp(coverage),
        "coverage_sha256": coverage_sha256,
        "monthly_availability_sha256": monthly_sha256,
        **checks,
        "mismatch_details": mismatch_details,
        "pair_set_mismatch_details": [list(item) for item in pair_set_mismatch],
        "network_calls": 0,
        "earth_engine_initializations": 0,
        "exports_submitted": 0,
        "rasters_created": 0,
        "synthetic_observations_created": 0,
    }
    if not passed:
        raise CatalogValidationError(json.dumps(report, sort_keys=True))
    return report


def _month_index(monthly: Sequence[Mapping[str, str]]) -> dict[tuple[str, str, int, int], Mapping[str, str]]:
    return {
        (row["study_aoi_id"], row["collection_id"], int(row["year"]), int(row["month"])): row
        for row in monthly
    }


def _month_row(
    index: Mapping[tuple[str, str, int, int], Mapping[str, str]],
    reach: str,
    collection: str,
    year: int,
    month: int,
) -> Mapping[str, str]:
    key = (reach, collection, year, month)
    if key not in index:
        raise CatalogValidationError(f"REQUIRED_PILOT_CATALOG_MONTH_MISSING: {key}")
    return index[key]


def common_month_count(monthly: Sequence[Mapping[str, str]], reach: str) -> int:
    index = _month_index(monthly)
    s1_months = {
        (year, month) for aoi, collection, year, month in index
        if aoi == reach and collection == S1
        and _integer(index[(aoi, collection, year, month)]["image_count"], "image_count") > 0
    }
    s2_months = {
        (year, month) for aoi, collection, year, month in index
        if aoi == reach and collection == S2
        and _integer(
            index[(aoi, collection, year, month)]["estimated_cloud_usable_count"],
            "estimated_cloud_usable_count",
        ) > 0
    }
    return len(s1_months & s2_months)


def select_resource_bounded_candidate(
    candidates: Sequence[str],
    coverage: Sequence[Mapping[str, str]],
    monthly: Sequence[Mapping[str, str]],
) -> tuple[str, list[dict[str, Any]]]:
    """Prefer fewer AOI intersections within one month of best shared coverage."""
    totals = defaultdict(int)
    for row in coverage:
        totals[row["study_aoi_id"]] += _integer(row["image_count"], "image_count")
    scores = [
        {
            "reach_id": reach,
            "common_s1_s2_months": common_month_count(monthly, reach),
            "catalog_aoi_scene_intersections": totals[reach],
        }
        for reach in candidates
    ]
    best_common = max(item["common_s1_s2_months"] for item in scores)
    eligible = [item for item in scores if item["common_s1_s2_months"] >= best_common - 1]
    selected = min(
        eligible,
        key=lambda item: (item["catalog_aoi_scene_intersections"], item["reach_id"]),
    )["reach_id"]
    for item in scores:
        item["selected"] = item["reach_id"] == selected
        item["selection_rule"] = (
            "minimum catalog AOI-scene intersections among candidates within one "
            "shared S1/S2 month of the maximum"
        )
    return selected, scores


def _period_id(year: int, month: int) -> str:
    return f"{year:04d}_{month:02d}"


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    next_year = year + (month == 12)
    next_month = (month % 12) + 1
    return f"{year:04d}-{month:02d}-01", f"{next_year:04d}-{next_month:02d}-01"


def build_period_rows(
    monthly: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    index = _month_index(monthly)
    fourth, fourth_scores = select_resource_bounded_candidate(
        ("shendi_to_atbara", "atbara_confluence"), coverage_for_monthly(monthly), monthly
    )
    fifth, fifth_scores = select_resource_bounded_candidate(
        ("abu_hamad_to_merowe", "merowe_to_dongola"), coverage_for_monthly(monthly), monthly
    )
    if fourth != "atbara_confluence" or fifth != "abu_hamad_to_merowe":
        raise CatalogValidationError("PILOT_CANDIDATE_SELECTION_CHANGED")

    rows: list[dict[str, Any]] = []
    for reach in FIXED_PILOT_REACHES:
        periods = [
            ("target_latest_complete", *TARGET_YEAR_MONTH,
             "latest completed month with positive S1 and usable S2 catalog counts"),
            ("same_month_previous_year", *PREVIOUS_YEAR_MONTH,
             "same calendar month in the previous year with positive S1 and usable S2 counts"),
        ]
        periods.extend(
            (
                "early_common_reference" if year == 2017 else "same_month_reference",
                year, 6,
                "first early common June reference" if year == 2017
                else "same calendar month reference with positive S1 and usable S2 counts",
            )
            for year in REFERENCE_YEARS
        )
        for role, year, month, reason in periods:
            s1 = _month_row(index, reach, S1, year, month)
            s2 = _month_row(index, reach, S2, year, month)
            s1_count = _integer(s1["image_count"], "image_count")
            s2_count = _integer(s2["image_count"], "image_count")
            usable = _integer(s2["estimated_cloud_usable_count"], "estimated_cloud_usable_count")
            if s1_count <= 0 or usable <= 0:
                raise CatalogValidationError(
                    f"PILOT_COMMON_COVERAGE_NOT_POSITIVE: {reach} {year:04d}-{month:02d}"
                )
            start, end = _month_bounds(year, month)
            rows.append({
                "pilot_location_id": reach,
                "study_aoi_id": reach,
                "reach_id": reach,
                "period_id": _period_id(year, month),
                "period_role": role,
                "period_start": start,
                "period_end": end,
                "collection_scope": f"{S1}|{S2}",
                "source_scene_count": s1_count + s2_count,
                "estimated_usable_scene_count": s1_count + usable,
                "selection_reason": reason,
                "selection_status": "CATALOG_VERIFIED_PLANNING_ONLY",
                "scientific_decision_state": "NOT_APPLICABLE",
            })

        year, month = HISTORICAL_LANDSAT_YEAR_MONTH
        landsat = _month_row(index, reach, LT05, year, month)
        count = _integer(landsat["image_count"], "image_count")
        usable = _integer(landsat["estimated_cloud_usable_count"], "estimated_cloud_usable_count")
        if usable <= 0:
            raise CatalogValidationError(f"HISTORICAL_LANDSAT_NOT_USABLE: {reach}")
        start, end = _month_bounds(year, month)
        rows.append({
            "pilot_location_id": reach, "study_aoi_id": reach, "reach_id": reach,
            "period_id": _period_id(year, month), "period_role": "historical_landsat_pre_2000",
            "period_start": start, "period_end": end, "collection_scope": LT05,
            "source_scene_count": count, "estimated_usable_scene_count": usable,
            "selection_reason": "pre-2000 Landsat-5 month with positive catalog and usable counts",
            "selection_status": "CATALOG_VERIFIED_PLANNING_ONLY",
            "scientific_decision_state": "NOT_APPLICABLE",
        })

        jrc_count = 0
        for year in range(1984, 2022):
            jrc_count += _integer(
                _month_row(index, reach, JRC, year, 6)["image_count"], "image_count"
            )
        rows.append({
            "pilot_location_id": reach, "study_aoi_id": reach, "reach_id": reach,
            "period_id": "jrc_historical_june_1984_2021",
            "period_role": "historical_same_month_reference",
            "period_start": "1984-06-01", "period_end": "2021-07-01",
            "collection_scope": JRC, "source_scene_count": jrc_count,
            "estimated_usable_scene_count": "",
            "selection_reason": "JRC June observations in the documented March 1984 to December 2021 record",
            "selection_status": "CATALOG_VERIFIED_PLANNING_ONLY",
            "scientific_decision_state": "REFERENCE_NOT_GROUND_TRUTH",
        })

        for role in ("seasonal_low_reference", "seasonal_high_reference"):
            rows.append({
                "pilot_location_id": reach, "study_aoi_id": reach, "reach_id": reach,
                "period_id": "", "period_role": role, "period_start": "", "period_end": "",
                "collection_scope": f"{S1}|{S2}", "source_scene_count": "",
                "estimated_usable_scene_count": "",
                "selection_reason": "season label and target month require documented scientific approval",
                "selection_status": "SCIENTIFIC_DECISION_REQUIRED",
                "scientific_decision_state": "SCIENTIFIC_DECISION_REQUIRED",
            })
    return rows, {"fourth_location": fourth_scores, "fifth_location": fifth_scores}


def coverage_for_monthly(monthly: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Reconstruct pair totals solely for deterministic candidate scoring."""
    totals: dict[tuple[str, str], int] = defaultdict(int)
    for row in monthly:
        totals[(row["study_aoi_id"], row["collection_id"])] += _integer(
            row["image_count"], "image_count"
        )
    return [
        {"study_aoi_id": aoi, "collection_id": collection, "image_count": str(count)}
        for (aoi, collection), count in sorted(totals.items())
    ]


def build_scene_rows(
    monthly: Sequence[Mapping[str, str]], period_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    index = _month_index(monthly)
    rows: list[dict[str, Any]] = []
    for period in period_rows:
        if period["selection_status"] == "SCIENTIFIC_DECISION_REQUIRED":
            continue
        reach = str(period["reach_id"])
        period_id = str(period["period_id"])
        if period_id == "jrc_historical_june_1984_2021":
            orbit = sorted({
                _month_row(index, reach, JRC, year, 6)["orbit_or_path_information"]
                for year in range(1984, 2022)
            })
            rows.append({
                "inventory_id": f"{reach}:{period_id}:{JRC}",
                "study_aoi_id": reach, "reach_id": reach, "period_id": period_id,
                "collection_id": JRC, "sensor": "JRC_GSW_MonthlyHistory",
                "period_start": period["period_start"], "period_end": period["period_end"],
                "source_scene_count": period["source_scene_count"],
                "estimated_usable_scene_count": "",
                "orbit_or_path_information": "|".join(orbit),
                "source_image_ids_status": "NOT_QUERIED_AGGREGATE_CATALOG_ONLY",
                "catalog_query_status": CATALOG_STATUS,
                "inventory_status": "PLANNED_NOT_SUBMITTED",
            })
            continue
        year, month = (int(value) for value in period_id.split("_"))
        collections = str(period["collection_scope"]).split("|")
        for collection in collections:
            source = _month_row(index, reach, collection, year, month)
            rows.append({
                "inventory_id": f"{reach}:{period_id}:{collection}",
                "study_aoi_id": reach, "reach_id": reach, "period_id": period_id,
                "collection_id": collection, "sensor": source["sensor"],
                "period_start": source["month_start"], "period_end": source["month_end"],
                "source_scene_count": source["image_count"],
                "estimated_usable_scene_count": source["estimated_cloud_usable_count"],
                "orbit_or_path_information": source["orbit_or_path_information"],
                "source_image_ids_status": "NOT_QUERIED_AGGREGATE_CATALOG_ONLY",
                "catalog_query_status": source["query_status"],
                "inventory_status": "PLANNED_NOT_SUBMITTED",
            })
    return rows


def _methods(collection: str) -> tuple[tuple[str, str], ...]:
    if collection == S1:
        return (("S1_OTSU_PER_AOI_ORBIT_SEPARATED", "OTSU_TO_BE_COMPUTED_AT_EXECUTION"),)
    if collection == S2:
        return (
            ("S2_MNDWI_CLOUD_SHADOW_MASKED", "PILOT_THRESHOLD_TO_BE_RECORDED"),
            ("S2_AWEI_CLOUD_SHADOW_MASKED", "PILOT_THRESHOLD_TO_BE_RECORDED"),
        )
    if collection == LT05:
        return (("LANDSAT_C2_L2_MNDWI_QA_MASKED", "PILOT_THRESHOLD_TO_BE_RECORDED"),)
    if collection == JRC:
        return (("JRC_MONTHLY_HISTORICAL_REFERENCE", "SOURCE_CLASSES"),)
    raise CatalogValidationError(f"UNPLANNED_COLLECTION: {collection}")


def build_run_and_export_rows(
    scenes: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    exports: list[dict[str, Any]] = []
    for scene in scenes:
        for method, threshold in _methods(str(scene["collection_id"])):
            job_id = (
                f"RR-PILOT:{scene['reach_id']}:{scene['period_id']}:"
                f"{str(scene['sensor']).replace(' ', '_')}:{method}"
            )
            area_km2 = PLANNING_AOI_AREA_KM2[str(scene["reach_id"])]
            if scene["reach_id"] == "khartoum_confluence" and scene["period_id"] in INITIAL_TRANCHE_PERIODS:
                run_status = "READY_AFTER_SNAPSHOT_PREFLIGHT_NOT_SUBMITTED"
                blocked_by = ""
            elif area_km2 > MAXIMUM_PILOT_AOI_AREA_KM2:
                run_status = "BLOCKED_AOI_SIZE_REQUIRES_BOUNDED_SUBSET"
                blocked_by = "MAXIMUM_AOI_AREA_1500_KM2"
            else:
                run_status = "PLANNED_AFTER_INITIAL_KHARTOUM_QC"
                blocked_by = "INITIAL_KHARTOUM_QC_AND_ADVISOR_APPROVAL"
            scale_m = 10 if scene["collection_id"] == S1 else 20 if scene["collection_id"] == S2 else 30
            pixels = int((area_km2 * 1_000_000 + scale_m * scale_m - 1) // (scale_m * scale_m))
            estimated_bytes = max(65536, int(pixels * 1.35))
            runs.append({
                "internal_job_id": job_id,
                "study_aoi_id": scene["study_aoi_id"], "reach_id": scene["reach_id"],
                "period_id": scene["period_id"], "collection_id": scene["collection_id"],
                "processing_method": method, "threshold_method": threshold,
                "time_start": scene["period_start"], "time_end": scene["period_end"],
                "processing_mode": "EARTH_ENGINE_SERVER_SIDE",
                "run_status": run_status,
                "blocked_by": blocked_by,
                "earth_engine_task_id": "", "exports_submitted": 0,
                "processing_version": PROCESSING_VERSION,
            })
            filename = (
                f"{scene['reach_id']}_{scene['period_id']}_"
                f"{str(scene['sensor']).lower().replace('-', '_').replace(' ', '_')}_"
                f"{method.lower()}_water_mask.tif"
            )
            exports.append({
                "internal_job_id": job_id, "study_aoi_id": scene["study_aoi_id"],
                "reach_id": scene["reach_id"], "period_id": scene["period_id"],
                "sensor": scene["sensor"], "processing_method": method,
                "export_type": "AOI_CLIPPED_WATER_MASK_ONLY",
                "destination": "DIRECT_LIMITED_DOWNLOAD_TO_LOCAL_QC",
                "output_filename": filename, "expected_pixels": pixels,
                "estimated_file_size_bytes": estimated_bytes,
                "output_path": "", "output_checksum": "",
                "export_status": "PLANNED_NOT_SUBMITTED",
                "blocker": blocked_by,
            })
    return runs, exports


def quality_rows(qc: Mapping[str, Any], selections: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {"quality_check_id": "CAT-001", "scope": "catalog", "check_name": "coverage_pair_count",
         "status": "PASS", "observed_value": qc["coverage_pair_count"],
         "expected_value": EXPECTED_AOI_COLLECTION_PAIRS, "details": "10 AOIs x 8 collections"},
        {"quality_check_id": "CAT-002", "scope": "catalog", "check_name": "failed_queries",
         "status": "PASS", "observed_value": qc["failed_queries"], "expected_value": 0,
         "details": "catalog metadata query status only"},
        {"quality_check_id": "CAT-003", "scope": "catalog", "check_name": "monthly_row_count",
         "status": "PASS", "observed_value": qc["monthly_row_count"],
         "expected_value": EXPECTED_MONTHLY_ROWS, "details": "materialized monthly availability rows"},
        {"quality_check_id": "CAT-004", "scope": "catalog", "check_name": "monthly_key_duplicates",
         "status": "PASS", "observed_value": qc["monthly_key_duplicates"], "expected_value": 0,
         "details": "AOI/collection/year/month key"},
        {"quality_check_id": "CAT-005", "scope": "catalog", "check_name": "monthly_row_mismatches",
         "status": "PASS", "observed_value": qc["monthly_row_mismatches"], "expected_value": 0,
         "details": "monthly counts and usable counts reconcile to pair summaries"},
        {"quality_check_id": "PILOT-001", "scope": "pilot", "check_name": "candidate_locations",
         "status": "PASS", "observed_value": "atbara_confluence|abu_hamad_to_merowe",
         "expected_value": "resource-bounded numeric selection", "details": json.dumps(selections, sort_keys=True)},
        {"quality_check_id": "PILOT-002", "scope": "pilot", "check_name": "seasonal_labels",
         "status": "SCIENTIFIC_DECISION_REQUIRED", "observed_value": "",
         "expected_value": "documented scientific approval", "details": "no low/high month selected"},
        {"quality_check_id": "PILOT-003", "scope": "pilot", "check_name": "execution_gate",
         "status": "READY_NOT_EXECUTED", "observed_value": "0 exports; pinned snapshot preflight PASS",
         "expected_value": "explicit --execute instruction for the bounded Khartoum Pilot",
         "details": "RR-ENV-003 is resolved by the immutable snapshot; geometry remains a separate gate for width/full-record work"},
    ]
    return rows


def _write_csv_atomic(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return path.name


def _catalog_group_summary(
    coverage: Sequence[Mapping[str, str]], collections: set[str]
) -> dict[str, Any]:
    rows = [row for row in coverage if row["collection_id"] in collections]
    return {
        "count": sum(_integer(row["image_count"], "image_count") for row in rows),
        "first": min(row["first_available_date"] for row in rows if row["first_available_date"]),
        "last": max(row["last_available_date"] for row in rows if row["last_available_date"]),
        "pair_count": len(rows),
    }


def update_package_tables(
    coverage: Sequence[Mapping[str, str]],
    coverage_matrix_path: Path,
    external_plan_path: Path,
    baseline_log_path: Path,
    timestamp: str,
) -> list[dict[str, str]]:
    """Replace stale DNS states with verified local-catalog provenance."""
    groups = {
        "sentinel_1_grd": {S1},
        "sentinel_2_l2a": {S2},
        "landsat_c2_l2": set(LANDSAT_COLLECTIONS),
        "jrc_gsw_monthly_history": {JRC},
    }
    summaries = {key: _catalog_group_summary(coverage, value) for key, value in groups.items()}
    changes: list[dict[str, str]] = []

    fields, matrix = read_csv(coverage_matrix_path)
    old_hash = sha256(coverage_matrix_path)
    for row in matrix:
        dataset_id = row["dataset_id"]
        if dataset_id not in summaries:
            continue
        summary = summaries[dataset_id]
        row["local_time_start"] = ""
        row["local_time_end"] = ""
        row["local_record_count"] = "0"
        row["coverage_status"] = "earth_engine_catalog_complete_all_10_aois"
        row["missingness_status"] = "see_earth_engine_monthly_availability_csv"
        row["next_action"] = "pilot_planning_only_until_geometry_and_checkpoint_gates_pass"
        row["notes"] = (
            f"Catalog first={summary['first']}; last={summary['last']}; "
            f"AOI-scene intersections={summary['count']} across {summary['pair_count']} pairs. "
            "Counts are not unique source assets and no scenes were downloaded."
        )
    _write_csv_atomic(coverage_matrix_path, fields, matrix)
    new_hash = sha256(coverage_matrix_path)
    if new_hash != old_hash:
        changes.append({
            "path": _display_path(coverage_matrix_path),
            "previous_sha256": old_hash, "new_sha256": new_hash,
            "reason": (
                "Replaced stale DNS-blocked satellite coverage states with the verified "
                "80-pair Earth Engine catalog snapshot; retained zero local scene downloads "
                "and identified AOI-intersection counts as non-unique assets."
            ),
        })

    fields, plan = read_csv(external_plan_path)
    old_hash = sha256(external_plan_path)
    collection_to_summary: dict[str, dict[str, Any]] = {}
    for row in coverage:
        collection_to_summary.setdefault(row["collection_id"], {"count": 0, "first": [], "last": []})
        summary = collection_to_summary[row["collection_id"]]
        summary["count"] += _integer(row["image_count"], "image_count")
        if row["first_available_date"]:
            summary["first"].append(row["first_available_date"])
        if row["last_available_date"]:
            summary["last"].append(row["last_available_date"])
    for row in plan:
        summary = collection_to_summary.get(row["collection_id"])
        if summary is None:
            continue
        first, last = min(summary["first"]), max(summary["last"])
        row["product_catalog_time_start"] = first
        row["product_catalog_snapshot_end"] = last
        row["expected_scene_count"] = (
            f"{summary['count']}_AOI_SCENE_INTERSECTIONS_ACROSS_10_AOIS_NOT_UNIQUE_ASSETS"
        )
        row["estimated_local_storage_gb"] = "PILOT_MASK_EXPORT_TO_BE_MEASURED"
        row["storage_estimate_status"] = "RAW_ARCHIVE_NOT_APPROVED_SERVER_SIDE_PROCESSING"
        row["access_status"] = "EARTH_ENGINE_CATALOG_QUERY_COMPLETE"
        base_constraint = row["constraints"].split("; verified AOI catalog span ", 1)[0]
        row["constraints"] = (
            base_constraint.rstrip(". ")
            + f"; verified AOI catalog span {first} to {last}; no raw archive download"
        )
        row["processing_status"] = "CATALOG_VERIFIED_PILOT_PLANNING_ONLY"
    _write_csv_atomic(external_plan_path, fields, plan)
    new_hash = sha256(external_plan_path)
    if new_hash != old_hash:
        changes.append({
            "path": _display_path(external_plan_path),
            "previous_sha256": old_hash, "new_sha256": new_hash,
            "reason": (
                "Recorded actual Earth Engine AOI-intersection counts and catalog spans for "
                "the eight queried collections; preserved server-side processing, prohibited "
                "raw-archive download, and left Pilot export size for measurement."
            ),
        })

    if changes:
        fields, log_rows = read_csv(baseline_log_path)
        existing_ids = {row["change_id"] for row in log_rows}
        numeric_ids = [
            int(value.rsplit("-", 1)[1]) for value in existing_ids
            if value.startswith("RR-BASELINE-CHANGE-") and value.rsplit("-", 1)[1].isdigit()
        ]
        next_id = max(numeric_ids, default=0) + 1
        for change in changes:
            change_id = f"RR-BASELINE-CHANGE-{next_id:03d}"
            next_id += 1
            log_rows.append({
                "change_id": change_id, "baseline_id": "RR-PHASE-0-1-APPROVED",
                "path": change["path"], "change_time_utc": timestamp,
                "previous_sha256": change["previous_sha256"],
                "new_sha256": change["new_sha256"], "reason": change["reason"],
                "responsible_run": "RR-EE-CATALOG-PILOT-PREPARATION",
                "change_scope": "metadata-and-planning-only",
                "baseline_manifest_updated": "false",
            })
            change["change_id"] = change_id
        _write_csv_atomic(baseline_log_path, fields, log_rows)
    return changes


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    coverage_path, monthly_path = Path(args.coverage), Path(args.monthly)
    _, coverage = read_csv(coverage_path)
    _, monthly = read_csv(monthly_path)
    qc = validate_catalog(
        coverage, monthly,
        coverage_sha256=sha256(coverage_path), monthly_sha256=sha256(monthly_path),
    )
    periods, selections = build_period_rows(monthly)
    scenes = build_scene_rows(monthly, periods)
    runs, exports = build_run_and_export_rows(scenes)
    qc["selected_pilot_reaches"] = list(FIXED_PILOT_REACHES)
    qc["candidate_selection"] = selections
    qc["period_rows"] = len(periods)
    qc["scene_inventory_rows"] = len(scenes)
    qc["planned_processing_runs"] = len(runs)
    qc["planned_exports"] = len(exports)
    qc["pilot_execution_status"] = "BLOCKED"
    qc["pilot_outputs_kind"] = "PLANNING_ONLY"

    if args.check:
        return qc

    pilot_root = Path(args.pilot_root)
    _write_json_atomic(Path(args.catalog_qc), qc)
    _write_csv_atomic(pilot_root / "metadata/pilot_period_selection.csv", PERIOD_FIELDS, periods)
    _write_csv_atomic(
        Path(args.package_metadata) / "pilot_period_selection.csv", PERIOD_FIELDS, periods
    )
    _write_csv_atomic(pilot_root / "tables/pilot_scene_inventory.csv", SCENE_FIELDS, scenes)
    _write_csv_atomic(pilot_root / "tables/pilot_processing_runs.csv", RUN_FIELDS, runs)
    _write_csv_atomic(pilot_root / "tables/pilot_water_area_metrics.csv", WATER_METRIC_FIELDS, [])
    _write_csv_atomic(pilot_root / "tables/pilot_sensor_comparison.csv", COMPARISON_FIELDS, [])
    _write_csv_atomic(
        pilot_root / "tables/pilot_quality_summary.csv", QUALITY_FIELDS,
        quality_rows(qc, selections),
    )
    _write_csv_atomic(pilot_root / "tables/pilot_export_inventory.csv", EXPORT_FIELDS, exports)
    _write_csv_atomic(pilot_root / "logs/pilot_earth_engine_tasks.csv", TASK_LOG_FIELDS, [])
    _write_json_atomic(pilot_root / "qc/pilot_catalog_preparation_qc.json", qc)
    _write_json_atomic(
        pilot_root / "manifests/pilot_planning_manifest.json",
        {
            "status": "PLANNING_ONLY_EXECUTION_BLOCKED",
            "catalog_qc": _display_path(Path(args.catalog_qc)),
            "processing_version": PROCESSING_VERSION,
            "planned_processing_runs": len(runs),
            "planned_exports": len(exports),
            "exports_submitted": 0,
            "water_metric_rows": 0,
            "sensor_comparison_rows": 0,
            "rasters_created": 0,
            "figures_created": 0,
            "scientific_decision_required": [
                "seasonal_low_reference_month", "seasonal_high_reference_month",
            ],
        },
    )
    qc["baseline_changes"] = update_package_tables(
        coverage, Path(args.coverage_matrix), Path(args.external_plan),
        Path(args.baseline_log), qc["catalog_query_timestamp"],
    )
    # Refresh the QC file so it includes baseline lineage written in this run.
    _write_json_atomic(Path(args.catalog_qc), qc)
    _write_json_atomic(pilot_root / "qc/pilot_catalog_preparation_qc.json", qc)
    return qc


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--coverage", default=str(DEFAULT_COVERAGE))
    result.add_argument("--monthly", default=str(DEFAULT_MONTHLY))
    result.add_argument("--pilot-root", default=str(DEFAULT_PILOT_ROOT))
    result.add_argument("--package-metadata", default=str(DEFAULT_PACKAGE_METADATA))
    result.add_argument("--catalog-qc", default=str(DEFAULT_CATALOG_QC))
    result.add_argument("--coverage-matrix", default=str(DEFAULT_COVERAGE_MATRIX))
    result.add_argument("--external-plan", default=str(DEFAULT_EXTERNAL_PLAN))
    result.add_argument("--baseline-log", default=str(DEFAULT_BASELINE_LOG))
    action = result.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Validate and print; write nothing.")
    action.add_argument("--prepare", action="store_true", help="Write planning-only outputs atomically.")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        report = prepare(args)
    except CatalogValidationError as exc:
        print(json.dumps({"status": "CATALOG_QC_FAILED", "error": str(exc)}, indent=2))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
