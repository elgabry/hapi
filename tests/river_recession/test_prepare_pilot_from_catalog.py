from __future__ import annotations

import argparse
import builtins
import csv
import json
import shutil
from pathlib import Path

import pytest

from scripts.river_recession import prepare_pilot_from_catalog as preparation


def _catalog_rows():
    _, coverage = preparation.read_csv(preparation.DEFAULT_COVERAGE)
    _, monthly = preparation.read_csv(preparation.DEFAULT_MONTHLY)
    return coverage, monthly


def _args(tmp_path: Path, *, check: bool = False) -> argparse.Namespace:
    matrix = tmp_path / "coverage_matrix.csv"
    external = tmp_path / "external_data_plan.csv"
    baseline = tmp_path / "baseline_change_log.csv"
    shutil.copyfile(preparation.DEFAULT_COVERAGE_MATRIX, matrix)
    shutil.copyfile(preparation.DEFAULT_EXTERNAL_PLAN, external)
    shutil.copyfile(preparation.DEFAULT_BASELINE_LOG, baseline)
    return argparse.Namespace(
        coverage=str(preparation.DEFAULT_COVERAGE),
        monthly=str(preparation.DEFAULT_MONTHLY),
        pilot_root=str(tmp_path / "pilot"),
        package_metadata=str(tmp_path / "package_metadata"),
        catalog_qc=str(tmp_path / "catalog_qc.json"),
        coverage_matrix=str(matrix),
        external_plan=str(external),
        baseline_log=str(baseline),
        check=check,
        prepare=not check,
    )


def test_repository_catalog_has_the_approved_cardinality_and_reconciles():
    coverage, monthly = _catalog_rows()
    report = preparation.validate_catalog(coverage, monthly)

    assert report["status"] == "CATALOG_QC_PASSED"
    assert report["coverage_pair_count"] == 80
    assert report["coverage_unique_pair_count"] == 80
    assert report["failed_queries"] == 0
    assert report["monthly_row_count"] == 22_890
    assert report["monthly_unique_key_count"] == 22_890
    assert report["monthly_key_duplicates"] == 0
    assert report["monthly_row_mismatches"] == 0
    assert report["network_calls"] == 0
    assert report["exports_submitted"] == 0


def test_duplicate_month_key_fails_closed_before_planning():
    coverage, monthly = _catalog_rows()
    monthly.append(dict(monthly[0]))

    with pytest.raises(preparation.CatalogValidationError, match="CATALOG_QC_FAILED"):
        preparation.validate_catalog(coverage, monthly)


def test_numeric_candidate_selection_and_periods_are_fixed_from_catalog():
    coverage, monthly = _catalog_rows()
    fourth, fourth_scores = preparation.select_resource_bounded_candidate(
        ("shendi_to_atbara", "atbara_confluence"), coverage, monthly
    )
    fifth, fifth_scores = preparation.select_resource_bounded_candidate(
        ("abu_hamad_to_merowe", "merowe_to_dongola"), coverage, monthly
    )
    periods, recorded_scores = preparation.build_period_rows(monthly)

    assert fourth == "atbara_confluence"
    assert fifth == "abu_hamad_to_merowe"
    assert {row["common_s1_s2_months"] for row in fourth_scores} == {81}
    assert {row["catalog_aoi_scene_intersections"] for row in fourth_scores} == {5459, 9556}
    assert {row["common_s1_s2_months"] for row in fifth_scores} == {82, 83}
    assert {row["catalog_aoi_scene_intersections"] for row in fifth_scores} == {16988, 19797}
    assert recorded_scores["fourth_location"] == fourth_scores
    assert len(periods) == 55

    khartoum = [row for row in periods if row["reach_id"] == "khartoum_confluence"]
    assert any(row["period_role"] == "target_latest_complete" and row["period_id"] == "2026_06" for row in khartoum)
    assert any(row["period_role"] == "same_month_previous_year" and row["period_id"] == "2025_06" for row in khartoum)
    assert any(row["period_role"] == "early_common_reference" and row["period_id"] == "2017_06" for row in khartoum)
    assert any(row["period_role"] == "historical_landsat_pre_2000" and row["period_id"] == "1996_11" for row in khartoum)
    seasonal = [row for row in khartoum if row["period_role"].startswith("seasonal_")]
    assert len(seasonal) == 2
    assert all(row["period_start"] == "" and row["period_end"] == "" for row in seasonal)
    assert all(row["selection_status"] == "SCIENTIFIC_DECISION_REQUIRED" for row in seasonal)


def test_prepare_writes_planning_only_and_header_only_metric_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    args = _args(tmp_path)
    real_import = builtins.__import__

    def guarded_import(name: str, *import_args, **import_kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("offline preparation must not import Earth Engine")
        return real_import(name, *import_args, **import_kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    report = preparation.prepare(args)

    assert report["status"] == "CATALOG_QC_PASSED"
    assert report["pilot_execution_status"] == "BLOCKED"
    assert report["selected_pilot_reaches"] == list(preparation.FIXED_PILOT_REACHES)
    assert report["period_rows"] == 55
    assert report["scene_inventory_rows"] == 80
    assert report["planned_processing_runs"] == 115
    assert report["planned_exports"] == 115
    assert report["exports_submitted"] == 0

    pilot_root = Path(args.pilot_root)
    for name, fields in (
        ("pilot_water_area_metrics.csv", preparation.WATER_METRIC_FIELDS),
        ("pilot_sensor_comparison.csv", preparation.COMPARISON_FIELDS),
    ):
        with (pilot_root / "tables" / name).open(encoding="utf-8", newline="") as source:
            rows = list(csv.reader(source))
        assert rows == [list(fields)]

    runs = list(csv.DictReader(
        (pilot_root / "tables/pilot_processing_runs.csv").open(encoding="utf-8", newline="")
    ))
    assert len(runs) == 115
    assert {row["run_status"] for row in runs} == {
        "READY_AFTER_SNAPSHOT_PREFLIGHT_NOT_SUBMITTED",
        "BLOCKED_AOI_SIZE_REQUIRES_BOUNDED_SUBSET",
        "PLANNED_AFTER_INITIAL_KHARTOUM_QC",
    }
    initial = [
        row for row in runs
        if row["reach_id"] == "khartoum_confluence"
        and row["period_id"] in {"2026_06", "2025_06"}
    ]
    assert initial
    assert {row["blocked_by"] for row in initial} == {""}
    assert {row["exports_submitted"] for row in runs} == {"0"}
    manifest = json.loads(
        (pilot_root / "manifests/pilot_planning_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["rasters_created"] == 0
    assert manifest["figures_created"] == 0
    assert manifest["water_metric_rows"] == 0
    assert (Path(args.package_metadata) / "pilot_period_selection.csv").read_bytes() == (
        pilot_root / "metadata/pilot_period_selection.csv"
    ).read_bytes()
    with (pilot_root / "logs/pilot_earth_engine_tasks.csv").open(
        encoding="utf-8", newline=""
    ) as source:
        assert list(csv.reader(source)) == [list(preparation.TASK_LOG_FIELDS)]


def test_package_table_update_is_idempotent_and_logs_checksum_lineage(tmp_path: Path):
    args = _args(tmp_path)
    with Path(args.baseline_log).open(encoding="utf-8", newline="") as source:
        before_log_rows = list(csv.DictReader(source))
    before_run_count = sum(
        row["responsible_run"] == "RR-EE-CATALOG-PILOT-PREPARATION"
        for row in before_log_rows
    )
    matrix_path = Path(args.coverage_matrix)
    with matrix_path.open(encoding="utf-8", newline="") as source:
        fields = list(csv.DictReader(source).fieldnames or [])
    with matrix_path.open(encoding="utf-8", newline="") as source:
        matrix_rows = list(csv.DictReader(source))
    matrix_rows[0]["coverage_status"] = "stale_test_state"
    with matrix_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(matrix_rows)

    external_path = Path(args.external_plan)
    with external_path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        external_fields = list(reader.fieldnames or [])
        external_rows = list(reader)
    for row in external_rows:
        if row["collection_id"] == preparation.S1:
            row["access_status"] = "stale_test_state"
    with external_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=external_fields)
        writer.writeheader()
        writer.writerows(external_rows)

    first = preparation.prepare(args)
    second = preparation.prepare(args)

    assert len(first["baseline_changes"]) == 2
    assert second["baseline_changes"] == []
    with Path(args.baseline_log).open(encoding="utf-8", newline="") as source:
        log_rows = list(csv.DictReader(source))
    new_rows = [row for row in log_rows if row["responsible_run"] == "RR-EE-CATALOG-PILOT-PREPARATION"]
    assert len(new_rows) == before_run_count + 2
    assert all(row["previous_sha256"] != row["new_sha256"] for row in new_rows[-2:])

    with Path(args.coverage_matrix).open(encoding="utf-8", newline="") as source:
        matrix = list(csv.DictReader(source))
    satellite = [row for row in matrix if row["dataset_id"] in {
        "sentinel_1_grd", "sentinel_2_l2a", "landsat_c2_l2", "jrc_gsw_monthly_history"
    }]
    assert len(satellite) == 4
    assert {row["local_record_count"] for row in satellite} == {"0"}
    assert {row["coverage_status"] for row in satellite} == {
        "earth_engine_catalog_complete_all_10_aois"
    }
    assert all("not unique source assets" in row["notes"] for row in satellite)
