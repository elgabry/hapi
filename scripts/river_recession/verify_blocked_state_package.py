#!/usr/bin/env python3
"""Verify the approved blocked-state package without external access.

Expected blockers are treated as controlled states, not as failed quality
checks.  The script does not validate HydroRIVERS itself and does not create
river geometry, water masks, or satellite catalog requests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from osgeo import ogr


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "outputs" / "river_recession"
DEFAULT_CSV = PACKAGE / "qc" / "blocked_state_package_qc.csv"
DEFAULT_JSON = PACKAGE / "qc" / "blocked_state_package_qc.json"
NOTICE = "Context dataset only — river-recession spatial analysis not yet performed."
FIELDS = ("check_id", "category", "status", "expected", "actual", "details")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def gpkg_count(path: Path, layer_name: str) -> int | None:
    dataset = ogr.Open(str(path), 0)
    if dataset is None:
        return None
    layer = dataset.GetLayerByName(layer_name)
    value = None if layer is None else int(layer.GetFeatureCount())
    dataset = None
    return value


def add(
    rows: list[dict[str, str]],
    check_id: str,
    category: str,
    passed: bool,
    expected: Any,
    actual: Any,
    details: str,
) -> None:
    rows.append(
        {
            "check_id": check_id,
            "category": category,
            "status": "PASS" if passed else "FAIL",
            "expected": json.dumps(expected, ensure_ascii=False, sort_keys=True)
            if not isinstance(expected, str)
            else expected,
            "actual": json.dumps(actual, ensure_ascii=False, sort_keys=True)
            if not isinstance(actual, str)
            else actual,
            "details": details,
        }
    )


def collect_checks() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    baseline_path = PACKAGE / "metadata" / "baseline_checksums.yaml"
    baseline = load_yaml(baseline_path)
    changes = read_csv(PACKAGE / "metadata" / "baseline_change_log.csv")
    changes_by_path: dict[str, list[dict[str, str]]] = {}
    for row in changes:
        changes_by_path.setdefault(row["path"], []).append(row)
    unchanged = 0
    controlled = 0
    unexpected: list[str] = []
    for item in baseline["files"]:
        relative = item["path"]
        path = ROOT / relative
        current = sha256(path) if path.is_file() else "MISSING"
        if current == item["sha256"]:
            unchanged += 1
            continue
        expected_hash = item["sha256"]
        valid_chain = True
        for change in changes_by_path.get(relative, []):
            if (
                change["previous_sha256"] != expected_hash
                or change["baseline_manifest_updated"].lower() != "false"
            ):
                valid_chain = False
                break
            expected_hash = change["new_sha256"]
        if valid_chain and expected_hash == current and expected_hash != item["sha256"]:
            controlled += 1
        else:
            unexpected.append(relative)
    add(
        rows,
        "RR-QC-BASE-001",
        "baseline",
        not unexpected and unchanged + controlled == len(baseline["files"]),
        {"baseline_files": len(baseline["files"]), "unexpected_changes": 0},
        {"unchanged": unchanged, "controlled_changes": controlled, "unexpected": unexpected},
        "The approved manifest remains immutable; requested planning and gap-register updates are accepted only through contiguous checksum change records.",
    )

    run_manifest = load_json(PACKAGE / "manifest" / "run_manifest.json")
    production = ROOT / run_manifest["source_database"]["path"]
    current_production_hash = sha256(production)
    before = run_manifest["source_database"]["sha256_before"]
    after = run_manifest["source_database"]["sha256_after"]
    integrity_qc = load_json(PACKAGE / "qc" / "production_database_integrity_qc.json")
    integrity_current = integrity_qc.get("database", {}).get("sha256_second_pass")
    add(
        rows,
        "RR-QC-DB-001",
        "database",
        before == after
        and current_production_hash != before
        and current_production_hash == integrity_current
        and integrity_qc.get("pilot_may_proceed") is False
        and integrity_qc.get("production_database_write_attempted") is False,
        {"approved_baseline": before, "current_match": False, "pilot_may_proceed": False},
        {"recorded_after": after, "current": current_production_hash, "integrity_qc_current": integrity_current, "pilot_may_proceed": integrity_qc.get("pilot_may_proceed")},
        "RR-ENV-003 is verified fail-closed: the current production database differs from the approved baseline; the check is binary read-only and no Pilot task may proceed.",
    )
    analysis = PACKAGE / "database" / "river_recession_analysis.sqlite"
    baseline_analysis_hash = next(
        item["sha256"] for item in baseline["files"] if item["path"].endswith("river_recession_analysis.sqlite")
    )
    add(
        rows,
        "RR-QC-DB-002",
        "database",
        sha256(analysis) == baseline_analysis_hash,
        baseline_analysis_hash,
        sha256(analysis),
        "Separate analysis database remains at its approved Phase 0–1 checksum.",
    )

    aoi = PACKAGE / "vectors" / "spatial_scope_preview.gpkg"
    cross_preview = PACKAGE / "cross_sections" / "cross_sections_preview.gpkg"
    preview_counts = {
        "study_aoi_preview": gpkg_count(aoi, "study_aoi_preview"),
        "river_centerline_preview": gpkg_count(aoi, "river_centerline_preview"),
        "candidate_reference_points": gpkg_count(cross_preview, "cross_section_candidates"),
        "actual_cross_sections_preview": gpkg_count(cross_preview, "cross_sections"),
    }
    add(
        rows,
        "RR-QC-GEO-001",
        "geometry",
        preview_counts
        == {
            "study_aoi_preview": 10,
            "river_centerline_preview": 0,
            "candidate_reference_points": 16,
            "actual_cross_sections_preview": 0,
        },
        {"study_aoi_preview": 10, "river_centerline_preview": 0, "candidate_reference_points": 16, "actual_cross_sections_preview": 0},
        preview_counts,
        "Planning envelopes and unverified candidate points are retained without synthetic line or section geometry.",
    )
    final_geometry_exists = {
        "river_centerline": (PACKAGE / "vectors" / "river_centerline.gpkg").exists(),
        "cross_sections": (PACKAGE / "cross_sections" / "cross_sections.gpkg").exists(),
    }
    add(
        rows,
        "RR-QC-GEO-002",
        "geometry",
        not any(final_geometry_exists.values()),
        {"river_centerline": False, "cross_sections": False},
        final_geometry_exists,
        "Final geometry must remain absent while RR-DATA-001 is blocked.",
    )

    blockers = load_yaml(PACKAGE / "metadata" / "blockers.yaml")
    blocker_states = {item["blocker_id"]: item["status"] for item in blockers["blockers"]}
    expected_blockers = {
        "RR-DATA-001": "BLOCKED",
        "RR-DATA-002": "PARTIALLY_RESOLVED",
        "RR-ENV-001": "BLOCKED",
        "RR-ENV-003": "BLOCKED",
    }
    add(
        rows,
        "RR-QC-BLOCK-001",
        "blocked_state",
        blocker_states == expected_blockers,
        expected_blockers,
        blocker_states,
        "Expected data blockers are explicitly recorded; this is a controlled package state.",
    )
    hydro_path = ROOT / "data" / "external" / "hydrosheds" / "hydrorivers_africa_v10"
    add(
        rows,
        "RR-QC-BLOCK-002",
        "blocked_state",
        not hydro_path.exists(),
        "official local package absent until user provision",
        "absent" if not hydro_path.exists() else "present_requires_validation",
        "No external request was made by this verification.",
    )

    coverage = read_csv(PACKAGE / "tables" / "coverage_matrix.csv")
    scene_rows = [
        row
        for row in coverage
        if row["dataset_id"] in {"landsat_c2_l2", "sentinel_1_grd", "sentinel_2_l2a", "jrc_gsw_monthly_history"}
    ]
    scene_counts = {row["dataset_id"]: int(row["local_record_count"] or 0) for row in scene_rows}
    add(
        rows,
        "RR-QC-SAT-001",
        "satellite",
        len(scene_counts) == 4 and sum(scene_counts.values()) == 0,
        "four planned collections; zero local study-reach assets",
        scene_counts,
        "No water mask or scene-derived observation is implied by catalog planning rows.",
    )
    raster_dirs = [PACKAGE / "rasters", PACKAGE / "pilot" / "rasters"]
    raster_files = [
        path for raster_dir in raster_dirs if raster_dir.exists()
        for path in raster_dir.rglob("*") if path.is_file()
    ]
    add(
        rows,
        "RR-QC-SAT-002",
        "satellite",
        len(raster_files) == 0,
        0,
        len(raster_files),
        "No synthetic or downloaded water-mask raster exists in the blocked package.",
    )

    figures_manifest = read_csv(PACKAGE / "figures" / "context_only" / "figures_manifest.csv")
    figure_paths_ok = all((ROOT / row["file_path"]).is_file() for row in figures_manifest)
    notices_ok = all(row["notice"] == NOTICE and row["status"] == "CONTEXT_ONLY" for row in figures_manifest)
    add(
        rows,
        "RR-QC-FIG-001",
        "context_figures",
        len(figures_manifest) == 10 and figure_paths_ok and notices_ok,
        {"count": 10, "notice": NOTICE, "status": "CONTEXT_ONLY"},
        {"count": len(figures_manifest), "files_exist": figure_paths_ok, "notices_and_status": notices_ok},
        "Figures are descriptive local context only and contain the mandatory visible notice.",
    )

    dictionary_manifest = load_json(PACKAGE / "metadata" / "data_dictionary_manifest.json")
    add(
        rows,
        "RR-QC-DICT-001",
        "metadata",
        dictionary_manifest.get("table_count") == 20
        and dictionary_manifest.get("column_count") == 185
        and dictionary_manifest.get("database_sha256") == sha256(analysis),
        {"tables": 20, "columns": 185, "database_checksum_match": True},
        {"tables": dictionary_manifest.get("table_count"), "columns": dictionary_manifest.get("column_count"), "database_checksum_match": dictionary_manifest.get("database_sha256") == sha256(analysis)},
        "Complete analysis-database schema dictionary is tied to the approved database checksum.",
    )
    altimetry_qc = load_json(PACKAGE / "qc" / "river_altimetry_metadata_qc.json")
    alt_ok = (
        altimetry_qc.get("observation_count") == 198
        and altimetry_qc.get("duplicate_observation_keys") == 0
        and altimetry_qc.get("blank_export_latitude_records") == 198
        and altimetry_qc.get("stations_with_documented_source_header_coordinates") == 4
        and altimetry_qc.get("reach_assignment") == "NOT_PERFORMED"
    )
    add(
        rows,
        "RR-QC-ALT-001",
        "metadata",
        alt_ok,
        {"records": 198, "duplicates": 0, "blank_export_coordinates": 198, "source_headers_with_coordinates": 4, "reach_assignment": "NOT_PERFORMED"},
        {key: altimetry_qc.get(key) for key in ("observation_count", "duplicate_observation_keys", "blank_export_latitude_records", "stations_with_documented_source_header_coordinates", "reach_assignment")},
        "Reference coordinates are inventoried from committed source headers but are not written to INWO, snapped, or mapped.",
    )

    acquisition = load_yaml(PACKAGE / "manifest" / "satellite_acquisition_plan.yaml")
    acquisition_ok = (
        acquisition.get("execution_authorized") is False
        and acquisition.get("catalog_query_authorized") is True
        and acquisition.get("status") == "CONNECTION_AND_CATALOG_VERIFIED_BOUNDED_AREA_PILOT_PREFLIGHT"
        and acquisition.get("processing_mode", {}).get("active_mode") == "EARTH_ENGINE_SERVER_SIDE"
        and acquisition.get("catalog_query", {}).get("status") == "COMPLETE_QC_PASSED"
        and acquisition.get("catalog_query", {}).get("monthly_row_count") == 22890
        and acquisition.get("resume", {}).get("automatic_retry") == "prohibited"
    )
    add(
        rows,
        "RR-QC-PLAN-001",
        "acquisition_plan",
        acquisition_ok,
        "server-side mode approved; connection and catalog passed; bounded Pilot preflight blocked by RR-ENV-003; automatic retry prohibited",
        {"status": acquisition.get("status"), "execution_authorized": acquisition.get("execution_authorized"), "catalog_query": acquisition.get("catalog_query", {}).get("status"), "automatic_retry": acquisition.get("resume", {}).get("automatic_retry")},
        "Catalog counts are verified metadata; they do not authorize raw downloads or bypass the production-integrity gate.",
    )
    ee_access = load_json(PACKAGE / "qc" / "earth_engine_access_qc.json")
    ee_access_ok = (
        ee_access.get("initialized") is True
        and ee_access.get("catalog_query_success") is True
        and ee_access.get("error_type") is None
        and ee_access.get("image_count") == 12
        and ee_access.get("project_id") == "gerd-498707"
    )
    add(
        rows,
        "RR-QC-EE-001",
        "earth_engine",
        ee_access_ok,
        {"initialized": True, "catalog_query_success": True, "error_type": None, "image_count": 12, "project_id": "gerd-498707"},
        {key: ee_access.get(key) for key in ("initialized", "catalog_query_success", "error_type", "image_count", "project_id")},
        "The bounded existing-account connection check passed; no credential value is recorded.",
    )
    pilot_dry_run = load_json(PACKAGE / "qc" / "earth_engine_pilot_dry_run.json")
    pilot_ok = (
        pilot_dry_run.get("status") == "DRY_RUN_COMPLETE"
        and pilot_dry_run.get("earth_engine_initialized") is False
        and pilot_dry_run.get("exports_submitted") == 0
        and pilot_dry_run.get("downloads_started") == 0
        and pilot_dry_run.get("execution_ready") is False
        and pilot_dry_run.get("configuration_ready") is True
        and len(pilot_dry_run.get("tasks", [])) == 15
    )
    add(
        rows,
        "RR-QC-EE-002",
        "earth_engine",
        pilot_ok,
        {"status": "DRY_RUN_COMPLETE", "planned_artifacts": 15, "exports": 0, "execution_ready": False},
        {"status": pilot_dry_run.get("status"), "planned_artifacts": len(pilot_dry_run.get("tasks", [])), "exports": pilot_dry_run.get("exports_submitted"), "execution_ready": pilot_dry_run.get("execution_ready")},
        "The Khartoum AOI-area dry-run is offline and bounded; runtime production-integrity preflight remains mandatory.",
    )
    access_attempts = read_csv(PACKAGE / "logs" / "external_access_attempts.csv")
    hydro_attempts = [row for row in access_attempts if row["dataset_id"] == "hydrorivers_v10_af"]
    add(
        rows,
        "RR-QC-NET-001",
        "external_access",
        len(hydro_attempts) == 1 and hydro_attempts[0]["status"] == "FAILED" and hydro_attempts[0]["bytes_downloaded"] == "0",
        {"bounded_attempt_count": 1, "bytes_downloaded": 0, "status": "FAILED"},
        {"bounded_attempt_count": len(hydro_attempts), "bytes_downloaded": sum(int(row["bytes_downloaded"] or 0) for row in hydro_attempts), "statuses": [row["status"] for row in hydro_attempts]},
        "The existing DNS failure is retained; verification performs no retry.",
    )
    return rows


def write_outputs(rows: list[dict[str, str]], csv_path: Path, json_path: Path) -> dict[str, Any]:
    failures = [row for row in rows if row["status"] != "PASS"]
    report = {
        "status": "PASS_BLOCKED_AS_EXPECTED" if not failures else "FAILED",
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "check_count": len(rows),
        "pass_count": len(rows) - len(failures),
        "failure_count": len(failures),
        "external_access_attempted": False,
        "heavy_processing_performed": False,
        "checks": rows,
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = collect_checks()
    failures = [row for row in rows if row["status"] != "PASS"]
    summary = {
        "status": "PASS_BLOCKED_AS_EXPECTED" if not failures else "FAILED",
        "check_count": len(rows),
        "failure_count": len(failures),
        "external_access_attempted": False,
        "heavy_processing_performed": False,
    }
    if args.dry_run:
        summary["status"] = "DRY_RUN_" + summary["status"]
        print(json.dumps(summary, indent=2))
        return 0 if not failures else 2
    if args.check:
        if not args.output_csv.is_file() or not args.output_json.is_file():
            raise SystemExit("CHECK_FAILED: blocked-state QC outputs are missing")
        stored_rows = read_csv(args.output_csv)
        if stored_rows != rows:
            raise SystemExit("CHECK_FAILED: blocked-state QC CSV differs from current package")
        stored = load_json(args.output_json)
        for key in ("status", "check_count", "failure_count", "external_access_attempted", "heavy_processing_performed"):
            if stored.get(key) != summary.get(key):
                raise SystemExit(f"CHECK_FAILED: blocked-state QC JSON differs at {key}")
        print(json.dumps(summary, indent=2))
        return 0 if not failures else 2
    report = write_outputs(rows, args.output_csv, args.output_json)
    print(json.dumps({key: report[key] for key in ("status", "check_count", "pass_count", "failure_count", "external_access_attempted", "heavy_processing_performed")}, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, KeyError, ValueError, OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"BLOCKED_STATE_QC_FAILED: {exc}", file=sys.stderr)
        raise SystemExit(2)
