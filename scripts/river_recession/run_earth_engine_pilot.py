#!/usr/bin/env python3
"""Build an export-free Earth Engine Pilot plan.

``--dry-run`` is deliberately offline: it does not import or initialize the
Earth Engine client, submit a task, poll a task, download a raster, or mutate a
task log. ``--execute`` is fail-closed until the authoritative geometry and an
explicit Pilot-export approval record are both present. Export implementation
is outside this checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STUDY_CONFIG = ROOT / "config" / "river_recession_study.yaml"
DEFAULT_EE_CONFIG = ROOT / "config" / "river_recession_earth_engine.yaml"
DEFAULT_PILOT_PLAN = ROOT / "outputs" / "river_recession" / "manifest" / "spatial_pilot_plan.yaml"
DEFAULT_DRY_RUN_OUTPUT = ROOT / "outputs" / "river_recession" / "qc" / "earth_engine_pilot_dry_run.json"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"CONFIGURATION_MISSING: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"CONFIGURATION_INVALID: {path}")
    return value


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _as_root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path) -> str:
    """Return repository-relative paths in persisted dry-run metadata."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return path.name


def _catalog_counts(path: Path) -> dict[tuple[str, str], int]:
    """Read already-materialized catalog counts without making a catalog call."""
    counts: dict[tuple[str, str], int] = {}
    if not path.is_file():
        return counts
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            if row.get("query_status") not in {
                "PASS", "COMPLETE", "SUCCESS", "QUERY_COMPLETE", "AVAILABLE"
            }:
                continue
            aoi = row.get("study_aoi_id", "")
            collection = row.get("collection_id", "")
            try:
                count = int(row.get("image_count", "0"))
            except ValueError:
                continue
            counts[(aoi, collection)] = count
    return counts


def _geometry_gate(ee_config: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    config = ee_config["geometry_gates"]
    hydrorivers_qc_path = _as_root_path(config["hydrorivers_qc"])
    centerline_path = _as_root_path(config["centerline"])
    centerline_manifest_path = _as_root_path(config["centerline_manifest"])
    cross_sections_path = _as_root_path(config["cross_sections"])
    approval_path = _as_root_path(config["pilot_geometry_approval"])

    hydrorivers_qc = _load_json(hydrorivers_qc_path)
    centerline_manifest = _load_json(centerline_manifest_path)
    approval = _load_json(approval_path)
    blockers: list[dict[str, str]] = []

    if not hydrorivers_qc or hydrorivers_qc.get("status") != "SOURCE_VALIDATED":
        blockers.append({"gate": "hydrorivers_source", "status": "HYDRORIVERS_SOURCE_NOT_VALIDATED"})
    elif hydrorivers_qc.get("summary", {}).get("centerline_processing_allowed") is not True:
        blockers.append({"gate": "hydrorivers_source", "status": "HYDRORIVERS_SOURCE_NOT_APPROVED"})

    if not centerline_path.is_file():
        blockers.append({"gate": "centerline", "status": "AUTHORITATIVE_CENTERLINE_MISSING"})
    if not centerline_manifest:
        blockers.append({"gate": "centerline_manifest", "status": "CENTERLINE_MANIFEST_MISSING_OR_INVALID"})
    elif centerline_manifest.get("status") != "AUTHORITATIVE_SOURCE_CENTERLINE_BUILT":
        blockers.append({"gate": "centerline_manifest", "status": "CENTERLINE_NOT_AUTHORITATIVE"})
    elif centerline_manifest.get("approved_for_cross_sections") is not True:
        blockers.append({"gate": "centerline_manifest", "status": "CENTERLINE_NOT_APPROVED_FOR_CROSS_SECTIONS"})
    elif centerline_path.is_file() and centerline_manifest.get("centerline_sha256") != _sha256(centerline_path):
        blockers.append({"gate": "centerline_manifest", "status": "CENTERLINE_CHECKSUM_MISMATCH"})

    if not cross_sections_path.is_file():
        blockers.append({"gate": "cross_sections", "status": "FIXED_CROSS_SECTIONS_MISSING"})
    required_status = config["required_approval_status"]
    if not approval:
        blockers.append({"gate": "pilot_geometry_approval", "status": "GEOMETRY_APPROVAL_MISSING"})
    elif approval.get("status") != required_status:
        blockers.append({"gate": "pilot_geometry_approval", "status": "GEOMETRY_NOT_APPROVED_FOR_PILOT"})
    else:
        expected_centerline = approval.get("centerline_sha256")
        expected_sections = approval.get("cross_sections_sha256")
        if centerline_path.is_file() and expected_centerline != _sha256(centerline_path):
            blockers.append({"gate": "pilot_geometry_approval", "status": "APPROVED_CENTERLINE_CHECKSUM_MISMATCH"})
        if cross_sections_path.is_file() and expected_sections != _sha256(cross_sections_path):
            blockers.append({"gate": "pilot_geometry_approval", "status": "APPROVED_CROSS_SECTIONS_CHECKSUM_MISMATCH"})

    return blockers, {
        "hydrorivers_qc": _display_path(hydrorivers_qc_path),
        "centerline": _display_path(centerline_path),
        "cross_sections": _display_path(cross_sections_path),
        "approval_record": _display_path(approval_path),
        "approved": not blockers,
    }


def _period_gate(pilot_plan: dict[str, Any]) -> list[dict[str, str]]:
    periods = pilot_plan.get("period_design", {})
    blockers: list[dict[str, str]] = []
    target = periods.get("target_month", {}).get("value")
    if not target:
        blockers.append({"gate": "target_month", "status": "TARGET_MONTH_REQUIRED"})
    references = periods.get("reference_same_month", {}).get("years", [])
    minimum = int(periods.get("reference_same_month", {}).get("minimum_year_count", 5))
    if len(references) < minimum:
        blockers.append({"gate": "reference_years", "status": f"AT_LEAST_{minimum}_REFERENCE_YEARS_REQUIRED"})
    for season in ("low_water_season", "high_water_season"):
        if not periods.get("seasonal_samples", {}).get(season, {}).get("period"):
            blockers.append({"gate": season, "status": "SCIENTIFIC_DECISION_REQUIRED"})
    return blockers


def _location_reaches(location: dict[str, Any]) -> list[str]:
    if location.get("reach_id"):
        return [location["reach_id"]]
    if location.get("reach_ids"):
        return list(location["reach_ids"])
    return list(location.get("candidate_reach_ids", []))


def build_dry_run_plan(
    study_config: dict[str, Any],
    ee_config: dict[str, Any],
    pilot_plan: dict[str, Any],
    requested_reaches: set[str] | None = None,
) -> dict[str, Any]:
    """Return a deterministic plan; this function performs no remote operation."""
    known_reaches = {item["reach_id"] for item in study_config.get("reaches", [])}
    requested_reaches = requested_reaches or set()
    unknown = requested_reaches - known_reaches
    if unknown:
        raise SystemExit("UNKNOWN_REACH_ID: " + ", ".join(sorted(unknown)))

    authorization = ee_config.get("authorization", {})
    gates: list[dict[str, str]] = []
    if authorization.get("earth_engine_access") != "APPROVED":
        gates.append({"gate": "earth_engine_access", "status": "EARTH_ENGINE_ACCESS_NOT_APPROVED"})
    if authorization.get("processing_mode") != "EARTH_ENGINE_SERVER_SIDE":
        gates.append({"gate": "processing_mode", "status": "EARTH_ENGINE_SERVER_SIDE_NOT_SELECTED"})
    if authorization.get("pilot_export_execution") != "APPROVED":
        gates.append({"gate": "pilot_export_execution", "status": "PILOT_EXPORT_NOT_APPROVED"})

    geometry_blockers, geometry = _geometry_gate(ee_config)
    gates.extend(geometry_blockers)
    gates.extend(_period_gate(pilot_plan))

    coverage_path = _as_root_path(ee_config["catalog_inputs"]["coverage_table"])
    counts = _catalog_counts(coverage_path)
    if not coverage_path.is_file():
        gates.append({"gate": "catalog_coverage", "status": "CATALOG_COVERAGE_NOT_AVAILABLE"})

    locations: list[dict[str, Any]] = []
    for location in pilot_plan.get("locations", []):
        reaches = _location_reaches(location)
        if requested_reaches and not requested_reaches.intersection(reaches):
            continue
        locations.append(
            {
                "pilot_location_id": location["pilot_location_id"],
                "reach_ids": reaches,
                "selection_status": location.get("selection_status", "UNKNOWN"),
                "aoi": "APPROVED_FIXED_GEOMETRY_BUFFER_REQUIRED",
                "area_km2": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI",
            }
        )

    templates: list[dict[str, Any]] = []
    planned_jobs: list[dict[str, Any]] = []
    for sensor, definition in ee_config.get("collections", {}).items():
        collection_counts = {
            location["pilot_location_id"]: {
                reach_id: sum(
                    counts.get((reach_id, collection_id), 0)
                    for collection_id in definition["collection_ids"]
                )
                for reach_id in location["reach_ids"]
            }
            for location in locations
        }
        templates.append(
            {
                "sensor": sensor,
                "collection_ids": definition["collection_ids"],
                "bands": definition["bands"],
                "scale_m": definition["scale_m"],
                "crs": "LOCAL_PROJECTED_CRS_REQUIRED_FROM_APPROVED_GEOMETRY",
                "period": "APPROVED_PILOT_WINDOWS_REQUIRED",
                "catalog_image_counts_by_location": collection_counts if counts else "CATALOG_COVERAGE_REQUIRED",
                "expected_pixels": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI",
                "estimated_export_bytes": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI_AND_MASK_ENCODING",
                "destination": ee_config["export_policy"]["destination"],
                "filename_pattern": f"{{reach_id}}_{{period}}_{sensor.lower().replace('-', '_')}_water_mask.tif",
                "processing_method": "EARTH_ENGINE_SERVER_SIDE_SENSOR_SPECIFIC_PILOT",
                "output_exists": "CHECK_REQUIRED_AFTER_JOB_ID_IS_MATERIALIZED",
            }
        )
        for location in locations:
            planned_jobs.append(
                {
                    "study_aoi_id": location["pilot_location_id"],
                    "reach_ids": location["reach_ids"],
                    "aoi": location["aoi"],
                    "aoi_area_km2": location["area_km2"],
                    "sensor": sensor,
                    "collection_ids": definition["collection_ids"],
                    "period": "APPROVED_PILOT_WINDOWS_REQUIRED",
                    "image_counts_by_reach": (
                        collection_counts[location["pilot_location_id"]]
                        if counts else "CATALOG_COVERAGE_REQUIRED"
                    ),
                    "bands": definition["bands"],
                    "scale_m": definition["scale_m"],
                    "crs": "LOCAL_PROJECTED_CRS_REQUIRED_FROM_APPROVED_GEOMETRY",
                    "expected_pixels": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI",
                    "estimated_export_bytes": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI_AND_MASK_ENCODING",
                    "destination": ee_config["export_policy"]["destination"],
                    "filename": (
                        f"{location['pilot_location_id'].lower().replace('-', '_')}_{{period}}_"
                        f"{sensor.lower().replace('-', '_')}_water_mask.tif"
                    ),
                    "processing_method": "EARTH_ENGINE_SERVER_SIDE_SENSOR_SPECIFIC_PILOT",
                    "output_exists": "CHECK_REQUIRED_AFTER_JOB_ID_IS_MATERIALIZED",
                    "submission_status": "PLANNED_NOT_SUBMITTED",
                }
            )

    return {
        "status": "DRY_RUN_COMPLETE",
        "study_id": ee_config["study_id"],
        "processing_version": ee_config["processing_version"],
        "processing_mode": authorization.get("processing_mode"),
        "earth_engine_initialized": False,
        "catalog_query_executed": False,
        "exports_submitted": 0,
        "rasters_downloaded": 0,
        "task_log_mutated": False,
        "execution_ready": not gates,
        "execution_blockers": gates,
        "geometry": geometry,
        "operational_limits": ee_config["operational_limits"],
        "pilot_locations": locations,
        "job_templates": templates,
        "planned_jobs": planned_jobs,
        "notes": [
            "Dry-run does not import or initialize the Earth Engine client.",
            "Planning envelopes are not export AOIs.",
            "No water mask may be exported before authoritative fixed geometry approval.",
            "No full raw-scene archive export is allowed.",
        ],
    }


def run(args: argparse.Namespace) -> int:
    study_config = _load_yaml(Path(args.config))
    ee_config = _load_yaml(Path(args.ee_config))
    pilot_plan = _load_yaml(Path(args.pilot_plan))
    plan = build_dry_run_plan(
        study_config,
        ee_config,
        pilot_plan,
        set(args.reach_id or []),
    )

    if args.dry_run:
        if args.output:
            _write_json_atomic(Path(args.output), plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    if not plan["execution_ready"]:
        plan["status"] = "PILOT_EXECUTION_BLOCKED"
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 2

    # Fail closed even if a future operator satisfies all declared gates. The
    # current checkpoint intentionally contains no export-submission code.
    plan["status"] = "PILOT_EXECUTION_IMPLEMENTATION_NOT_INSTALLED"
    plan["execution_ready"] = False
    plan["execution_blockers"] = [
        {"gate": "implementation", "status": "DRY_RUN_ONLY_CHECKPOINT"}
    ]
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 2


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(DEFAULT_STUDY_CONFIG))
    result.add_argument("--ee-config", default=str(DEFAULT_EE_CONFIG))
    result.add_argument("--pilot-plan", default=str(DEFAULT_PILOT_PLAN))
    result.add_argument(
        "--output",
        help="Optional atomic JSON output for --dry-run; does not modify the task log.",
    )
    result.add_argument("--reach-id", action="append", help="Limit the displayed plan; may be repeated.")
    action = result.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    return result


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
