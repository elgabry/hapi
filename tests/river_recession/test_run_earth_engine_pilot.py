from __future__ import annotations

import builtins
import csv
import json
from pathlib import Path

import pytest
import yaml

from scripts.river_recession import run_earth_engine_pilot as pilot


def _write_yaml(path: Path, value: dict) -> Path:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return path


def _study(path: Path) -> Path:
    return _write_yaml(
        path,
        {"reaches": [{"reach_id": "white_nile_jebel_aulia_to_khartoum"}]},
    )


def _pilot(path: Path) -> Path:
    return _write_yaml(
        path,
        {
            "locations": [
                {
                    "pilot_location_id": "PILOT-WN-BEFORE-MOGREN",
                    "reach_id": "white_nile_jebel_aulia_to_khartoum",
                    "selection_status": "PENDING_APPROVED_CENTERLINE_AND_CROSS_SECTION",
                }
            ],
            "period_design": {
                "target_month": {"value": None},
                "reference_same_month": {"minimum_year_count": 5, "years": []},
                "seasonal_samples": {
                    "low_water_season": {"period": None},
                    "high_water_season": {"period": None},
                },
            },
        },
    )


def _ee_config(path: Path, tmp_path: Path) -> Path:
    return _write_yaml(
        path,
        {
            "study_id": "river_recession_sudan",
            "processing_version": "test-v1",
            "authorization": {
                "earth_engine_access": "APPROVED",
                "processing_mode": "EARTH_ENGINE_SERVER_SIDE",
                "pilot_export_execution": "NOT_APPROVED_IN_CURRENT_TASK",
            },
            "geometry_gates": {
                "hydrorivers_qc": str(tmp_path / "missing-hydrorivers.json"),
                "centerline": str(tmp_path / "missing-centerline.gpkg"),
                "centerline_manifest": str(tmp_path / "missing-centerline.json"),
                "cross_sections": str(tmp_path / "missing-sections.gpkg"),
                "pilot_geometry_approval": str(tmp_path / "missing-approval.json"),
                "required_approval_status": "APPROVED_FOR_PILOT",
            },
            "catalog_inputs": {"coverage_table": str(tmp_path / "missing-coverage.csv")},
            "collections": {
                "Sentinel-1_GRD": {
                    "collection_ids": ["COPERNICUS/S1_GRD"],
                    "bands": ["VV", "VH", "angle"],
                    "scale_m": 10,
                }
            },
            "export_policy": {"destination": "EXISTING_INWO_PATTERN_TO_BE_CONFIRMED"},
            "operational_limits": {
                "maximum_concurrent_exports": 2,
                "maximum_export_pixels": 50000000,
            },
        },
    )


def _args(study: Path, ee_config: Path, pilot_plan: Path, action: str):
    return pilot.parser().parse_args(
        [
            "--config",
            str(study),
            "--ee-config",
            str(ee_config),
            "--pilot-plan",
            str(pilot_plan),
            action,
        ]
    )


def test_dry_run_is_offline_and_does_not_import_earth_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    study = _study(tmp_path / "study.yaml")
    pilot_plan = _pilot(tmp_path / "pilot.yaml")
    ee_config = _ee_config(tmp_path / "ee.yaml", tmp_path)
    real_import = builtins.__import__

    def guarded_import(name: str, *args, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("Earth Engine must not be imported by --dry-run")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    result = pilot.run(_args(study, ee_config, pilot_plan, "--dry-run"))
    report = json.loads(capsys.readouterr().out)

    assert result == 0
    assert report["status"] == "DRY_RUN_COMPLETE"
    assert report["earth_engine_initialized"] is False
    assert report["exports_submitted"] == 0
    assert report["rasters_downloaded"] == 0
    assert report["task_log_mutated"] is False
    assert report["execution_ready"] is False
    assert report["planned_jobs"] == [
        {
            "study_aoi_id": "PILOT-WN-BEFORE-MOGREN",
            "reach_ids": ["white_nile_jebel_aulia_to_khartoum"],
            "aoi": "APPROVED_FIXED_GEOMETRY_BUFFER_REQUIRED",
            "aoi_area_km2": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI",
            "sensor": "Sentinel-1_GRD",
            "collection_ids": ["COPERNICUS/S1_GRD"],
            "period": "APPROVED_PILOT_WINDOWS_REQUIRED",
            "image_counts_by_reach": "CATALOG_COVERAGE_REQUIRED",
            "bands": ["VV", "VH", "angle"],
            "scale_m": 10,
            "crs": "LOCAL_PROJECTED_CRS_REQUIRED_FROM_APPROVED_GEOMETRY",
            "expected_pixels": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI",
            "estimated_export_bytes": "NOT_COMPUTABLE_WITHOUT_FINAL_AOI_AND_MASK_ENCODING",
            "destination": "EXISTING_INWO_PATTERN_TO_BE_CONFIRMED",
            "filename": "pilot_wn_before_mogren_{period}_sentinel_1_grd_water_mask.tif",
            "processing_method": "EARTH_ENGINE_SERVER_SIDE_SENSOR_SPECIFIC_PILOT",
            "output_exists": "CHECK_REQUIRED_AFTER_JOB_ID_IS_MATERIALIZED",
            "submission_status": "PLANNED_NOT_SUBMITTED",
        }
    ]
    assert "AUTHORITATIVE_CENTERLINE_MISSING" in {
        item["status"] for item in report["execution_blockers"]
    }


def test_execute_is_blocked_before_any_earth_engine_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    study = _study(tmp_path / "study.yaml")
    pilot_plan = _pilot(tmp_path / "pilot.yaml")
    ee_config = _ee_config(tmp_path / "ee.yaml", tmp_path)
    real_import = builtins.__import__

    def guarded_import(name: str, *args, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("Blocked execution must not import Earth Engine")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    result = pilot.run(_args(study, ee_config, pilot_plan, "--execute"))
    report = json.loads(capsys.readouterr().out)

    assert result == 2
    assert report["status"] == "PILOT_EXECUTION_BLOCKED"
    assert report["exports_submitted"] == 0
    assert report["earth_engine_initialized"] is False


def test_dry_run_reads_existing_catalog_counts_without_remote_query(tmp_path: Path):
    study = _study(tmp_path / "study.yaml")
    pilot_plan = _pilot(tmp_path / "pilot.yaml")
    ee_config_path = _ee_config(tmp_path / "ee.yaml", tmp_path)
    ee_config = yaml.safe_load(ee_config_path.read_text(encoding="utf-8"))
    coverage = tmp_path / "coverage.csv"
    with coverage.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=["study_aoi_id", "collection_id", "image_count", "query_status"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "study_aoi_id": "white_nile_jebel_aulia_to_khartoum",
                "collection_id": "COPERNICUS/S1_GRD",
                "image_count": "7",
                "query_status": "COMPLETE",
            }
        )
    ee_config["catalog_inputs"]["coverage_table"] = str(coverage)
    _write_yaml(ee_config_path, ee_config)

    report = pilot.build_dry_run_plan(
        yaml.safe_load(study.read_text(encoding="utf-8")),
        ee_config,
        yaml.safe_load(pilot_plan.read_text(encoding="utf-8")),
    )

    assert report["catalog_query_executed"] is False
    assert report["job_templates"][0]["catalog_image_counts_by_location"] == {
        "PILOT-WN-BEFORE-MOGREN": {
            "white_nile_jebel_aulia_to_khartoum": 7
        }
    }


def test_unknown_reach_is_rejected(tmp_path: Path):
    study = yaml.safe_load(_study(tmp_path / "study.yaml").read_text(encoding="utf-8"))
    pilot_plan = yaml.safe_load(_pilot(tmp_path / "pilot.yaml").read_text(encoding="utf-8"))
    ee_config = yaml.safe_load(
        _ee_config(tmp_path / "ee.yaml", tmp_path).read_text(encoding="utf-8")
    )

    with pytest.raises(SystemExit, match="UNKNOWN_REACH_ID"):
        pilot.build_dry_run_plan(study, ee_config, pilot_plan, {"not_a_reach"})


def test_repository_task_log_has_required_header_only():
    task_log = pilot.ROOT / "outputs" / "river_recession" / "logs" / "earth_engine_tasks.csv"
    rows = list(csv.reader(task_log.open(encoding="utf-8", newline="")))
    assert rows == [[
        "task_id", "internal_job_id", "study_aoi_id", "reach_id", "collection_id",
        "processing_method", "time_start", "time_end", "export_type", "destination",
        "submitted_at", "started_at", "completed_at", "status", "retry_count",
        "output_path", "output_checksum", "error_type", "error_message_sanitized",
        "processing_version",
    ]]
