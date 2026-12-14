from __future__ import annotations

import builtins
import ast
import csv
import hashlib
import io
import inspect
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from scripts.river_recession import execute_khartoum_area_pilot as khpilot


def _study(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump({
            "reaches": [{
                "reach_id": "khartoum_confluence",
                "planning_bbox_wgs84": [32.44, 15.54, 32.66, 15.73],
            }]
        }),
        encoding="utf-8",
    )
    return path


def _ee_config(path: Path, tmp_path: Path, execution: str = "NOT_APPROVED") -> Path:
    path.write_text(
        yaml.safe_dump({
            "authorization": {
                "earth_engine_access": "APPROVED",
                "processing_mode": "EARTH_ENGINE_SERVER_SIDE",
                "pilot_export_execution": execution,
            },
            "operational_limits": {
                "maximum_aoi_area_km2": 1500,
                "maximum_export_pixels": 50_000_000,
            },
            "khartoum_area_only_pilot": {
                "study_aoi_id": "khartoum_confluence",
                "area_method": "EE_PIXEL_AREA_SUM",
                "area_crs": "EPSG:32636",
                "area_crs_scope": "KHARTOUM_PILOT_ONLY",
                "area_reduction": {
                    "sensor_scales_m": {
                        "Sentinel-1": 10,
                        "Sentinel-2": 20,
                        "JRC-GSW": 30,
                    },
                    "comparison_scales_m": {"S1_S2": 20, "WITH_JRC": 30},
                    "tile_scale": 4,
                },
            },
            "geometry_gates": {
                "hydrorivers_qc": str(tmp_path / "missing-hydrorivers.json"),
                "centerline": str(tmp_path / "missing-centerline.gpkg"),
                "centerline_manifest": str(tmp_path / "missing-centerline-manifest.json"),
                "cross_sections": str(tmp_path / "missing-cross-sections.gpkg"),
                "pilot_geometry_approval": str(tmp_path / "missing-geometry-approval.json"),
                "required_approval_status": "APPROVED_FOR_PILOT",
            },
        }),
        encoding="utf-8",
    )
    return path


def _catalog(path: Path) -> Path:
    fields = [
        "study_aoi_id", "collection_id", "year", "month", "image_count",
        "query_status",
    ]
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for year, s1_count, s2_count in ((2026, 2, 9), (2025, 3, 9)):
            writer.writerow({
                "study_aoi_id": khpilot.AOI_ID,
                "collection_id": khpilot.S1_COLLECTION,
                "year": year, "month": 6, "image_count": s1_count,
                "query_status": "COMPLETE",
            })
            writer.writerow({
                "study_aoi_id": khpilot.AOI_ID,
                "collection_id": khpilot.S2_COLLECTION,
                "year": year, "month": 6, "image_count": s2_count,
                "query_status": "COMPLETE",
            })
        for year in range(1984, 2022):
            writer.writerow({
                "study_aoi_id": khpilot.AOI_ID,
                "collection_id": khpilot.JRC_COLLECTION,
                "year": year, "month": 6, "image_count": 1,
                "query_status": "COMPLETE",
            })
    return path


def _args(tmp_path: Path, action: str):
    return khpilot.parser().parse_args([
        "--aoi", khpilot.AOI_ID,
        "--period", khpilot.HOST_CANARY_PERIOD,
        "--canary-only",
        "--no-next-period",
        "--config", str(_study(tmp_path / "study.yaml")),
        "--ee-config", str(_ee_config(tmp_path / "ee.yaml", tmp_path)),
        "--catalog", str(_catalog(tmp_path / "catalog.csv")),
        "--access-qc", str(tmp_path / "missing-access-qc.json"),
        "--catalog-qc", str(tmp_path / "missing-catalog-qc.json"),
        "--approval-record", str(tmp_path / "missing-approval.json"),
        "--production-database", str(tmp_path / "production.sqlite"),
        "--output-root", str(khpilot.DEFAULT_OUTPUT_ROOT),
        action,
    ])


def test_offline_plan_is_bounded_and_contains_only_mask_exports(tmp_path: Path):
    study = yaml.safe_load(_study(tmp_path / "study.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load(_ee_config(tmp_path / "ee.yaml", tmp_path).read_text(encoding="utf-8"))
    catalog = _catalog(tmp_path / "catalog.csv")

    plan = khpilot.build_offline_plan(study, config, catalog)

    assert plan["task_count"] == 15
    assert plan["earth_engine_imported"] is False
    assert plan["exports_submitted"] == 0
    assert plan["scope"]["periods"] == [
        {"period_id": "2026_06", "start": "2026-06-01", "end_exclusive": "2026-07-01"},
        {"period_id": "2025_06", "start": "2025-06-01", "end_exclusive": "2025-07-01"},
    ]
    assert all(task["raw_scene_export"] is False for task in plan["tasks"])
    assert all(task["bands_exported"] in (
        ["water_mask"], ["valid_mask"], ["disagreement_mask"]
    ) for task in plan["tasks"])
    assert max(task["expected_pixels"] for task in plan["tasks"]) < khpilot.MAX_EXPORT_PIXELS
    assert plan["methods"]["sentinel_2"]["processing_scale_m"] == 20
    assert "B12" in plan["methods"]["sentinel_2"]["AWEI_sh"]
    area = plan["methods"]["metrics_and_comparisons"]
    assert area["area_method"] == "EE_PIXEL_AREA_SUM"
    assert area["area_crs"] == "EPSG:32636"
    assert area["area_crs_scope"] == "KHARTOUM_PILOT_ONLY"
    assert area["sensor_scales_m"] == {
        "Sentinel-1": 10, "Sentinel-2": 20, "JRC-GSW": 30,
    }
    assert area["comparison_scales_m"] == {"S1_S2": 20, "WITH_JRC": 30}
    assert area["tile_scale"] == 4


def test_execution_phases_never_mix_2026_and_2025(tmp_path: Path):
    study = yaml.safe_load(_study(tmp_path / "study.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load(_ee_config(tmp_path / "ee.yaml", tmp_path).read_text(encoding="utf-8"))
    plan = khpilot.build_offline_plan(study, config, _catalog(tmp_path / "catalog.csv"))

    first = khpilot.phase_tasks(plan, khpilot.PHASE_2026_FIRST_OUTPUT)
    remainder = khpilot.phase_tasks(plan, khpilot.PHASE_2026_REMAINDER)
    previous = khpilot.phase_tasks(plan, khpilot.PHASE_2025)
    host = khpilot.phase_tasks(plan, khpilot.PHASE_2026_HOST_CANARY)

    assert len(first) == 1
    assert first[0]["internal_job_id"] == "c421c1b6cbc724257238cdc2"
    assert first[0]["period"] == "2026_06"
    assert first[0]["sensor"] == "Sentinel-1"
    assert first[0]["collection_id"] == "COPERNICUS/S1_GRD"
    assert first[0]["processing_method"] == "VV_OTSU_PER_AOI_PRIMARY_ORBIT"
    assert first[0]["artifact_type"] == "water_mask"
    assert first[0]["filename"] == (
        "khartoum_confluence_2026_06_sentinel1_vv_otsu_primary_orbit_water_mask.tif"
    )
    assert first[0]["crs"] == "EPSG:32636"
    assert first[0]["scale_m"] == 10
    assert first[0]["dtype"] == "uint8"
    assert first[0]["nodata"] == 255
    assert first[0]["valid_classes"] == [0, 1, 255]
    assert first[0]["encoding_method"] == (
        "EE_EXPLICIT_VALID_DOMAIN_UINT8_0_1_NODATA_255"
    )
    assert first[0]["host_sequence"] == 1
    assert first[0]["canary_role"] == "FIRST_RASTER_FAIL_FAST_GATE"
    assert khpilot.phase_preview_plan(khpilot.PHASE_2026_FIRST_OUTPUT) == []
    assert len(remainder) == 8
    assert {item["period"] for item in remainder} == {
        "2026_06", "1984_03_to_2021_12_june_only"
    }
    assert len(previous) == 6
    assert {item["period"] for item in previous} == {"2025_06"}
    assert {item["internal_job_id"] for item in first}.isdisjoint(
        {item["internal_job_id"] for item in remainder}
    )
    assert len(host) == 9
    assert host[0]["internal_job_id"] == first[0]["internal_job_id"]
    assert host[0]["canary_role"] == "FIRST_RASTER_FAIL_FAST_GATE"
    assert [item["host_sequence"] for item in host] == list(range(1, 10))
    assert {item["sensor"] for item in host} == {
        "Sentinel-1", "Sentinel-2", "JRC-GSW"
    }
    assert not any(item["period"] == "2025_06" for item in host)
    assert not any(item["raw_scene_export"] for item in host)


def test_multiyear_phase_is_single_s1_june_output_and_rejects_invalid_periods(tmp_path: Path):
    study = yaml.safe_load(_study(tmp_path / "study.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load(_ee_config(tmp_path / "ee.yaml", tmp_path).read_text(encoding="utf-8"))
    plan = khpilot.build_offline_plan(study, config, _catalog(tmp_path / "catalog.csv"))
    assert khpilot.PHASE_MULTIYEAR_SINGLE_OUTPUT in khpilot.EXECUTION_PHASES
    for year in (2025, 2024, 2023, 2022, 2021):
        tasks = khpilot.phase_tasks(plan, khpilot.PHASE_MULTIYEAR_SINGLE_OUTPUT, f"{year}-06")
        assert len(tasks) == 1
        task = tasks[0]
        assert task["period"] == f"{year}_06"
        assert task["sensor"] == "Sentinel-1"
        assert task["collection_id"] == khpilot.S1_COLLECTION
        assert task["artifact_type"] == "water_mask"
        assert task["crs"] == "EPSG:32636"
        assert task["scale_m"] == 10
        assert task["dtype"] == "uint8"
        assert task["nodata"] == 255
    for period in ("2026-06", "2025-07", "2024-05"):
        with pytest.raises(ValueError, match="MULTIYEAR_PHASE_PERIOD_NOT_AUTHORIZED"):
            khpilot.phase_tasks(plan, khpilot.PHASE_MULTIYEAR_SINGLE_OUTPUT, period)
    with pytest.raises(SystemExit):
        typo_phase = "JUNE_MULTI" + "YEAR_SINGLE_OUTPUT"
        khpilot.parser().parse_args(["--aoi", khpilot.AOI_ID, "--period", "2025-06",
                                     "--execution-phase", typo_phase])


def test_default_execute_phase_is_exactly_june_2026_first_output():
    args = khpilot.parser().parse_args([
        "--aoi", khpilot.AOI_ID,
        "--period", khpilot.HOST_CANARY_PERIOD,
        "--canary-only", "--no-next-period", "--dry-run",
    ])
    assert args.execution_phase == khpilot.PHASE_2026_FIRST_OUTPUT


def test_production_configuration_authorizes_exact_first_output_offline():
    study = yaml.safe_load(
        khpilot.DEFAULT_STUDY_CONFIG.read_text(encoding="utf-8")
    )
    config = yaml.safe_load(
        khpilot.DEFAULT_EE_CONFIG.read_text(encoding="utf-8")
    )

    assert config["authorization"]["pilot_export_execution"] == (
        "JUNE_2026_FIRST_OUTPUT_HOST_CANARY_AUTHORIZED"
    )
    plan = khpilot.build_offline_plan(study, config, khpilot.DEFAULT_CATALOG)
    assert "PILOT_EXPORT_NOT_APPROVED" not in {
        item["status"] for item in plan["execution_blockers"]
    }


def test_each_planned_task_download_is_inside_the_task_loop():
    """Guard against moving materialization outside its bounded task loop."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(khpilot._execute)))
    task_loops = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and any(
            isinstance(target, ast.Name) and target.id == "task"
            for target in ast.walk(node.target)
        )
    ]
    assert len(task_loops) == 1
    calls = [
        node for node in ast.walk(task_loops[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_download_binary_cog"
    ]
    assert len(calls) == 1


def test_dry_run_never_imports_ee_or_mutates_task_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    args = _args(tmp_path, "--dry-run")
    real_import = builtins.__import__

    def guarded_import(name: str, *values, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("dry-run must not import Earth Engine")
        return real_import(name, *values, **kwargs)

    def forbidden_network(*_args, **_kwargs):
        raise AssertionError("dry-run must not make a network request")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(khpilot.urllib.request, "urlopen", forbidden_network)
    assert khpilot.run(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "DRY_RUN_COMPLETE"
    assert report["active_execution_phase"] == khpilot.PHASE_2026_FIRST_OUTPUT
    assert report["phase_planned_task_count"] == 1
    assert report["planned_mask_materialization_limit"] == 1
    assert report["phase_planned_qc_previews"] == []
    assert report["phase_planned_qc_preview_count"] == 0
    assert report["automatic_phase_advance"] is False
    assert report["host_canary_execution_strategy"]["effective_concurrency"] == 1
    assert report["host_canary_execution_strategy"]["next_period_enabled"] is False
    assert report["task_log_mutated"] is False
    assert report["downloads_started"] == 0


def test_execute_checks_production_integrity_before_any_ee_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    args = _args(tmp_path, "--execute")
    (tmp_path / "production.sqlite").write_bytes(b"drifted production bytes")
    calls: list[Path] = []

    def failed_integrity(path: Path, *, snapshot_manifest: Path):
        calls.append(path)
        assert snapshot_manifest == khpilot.DEFAULT_SNAPSHOT_MANIFEST
        return {
            "status": "PINNED_SNAPSHOT_INTEGRITY_FAILED",
            "pilot_may_proceed": False,
            "production_database_write_attempted": False,
        }

    monkeypatch.setattr(khpilot, "evaluate_production_integrity", failed_integrity)
    real_import = builtins.__import__

    def guarded_import(name: str, *values, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("blocked execution must not import Earth Engine")
        return real_import(name, *values, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert khpilot.run(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert calls == [tmp_path / "production.sqlite"]
    assert report["status"] == "PILOT_EXECUTION_BLOCKED"
    assert report["earth_engine_imported"] is False
    assert "PINNED_SNAPSHOT_INTEGRITY_FAILED" in {
        item["status"] for item in report["execution_blockers"]
    }


def test_preflight_only_passes_without_importing_or_initializing_ee(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    args = _args(tmp_path, "--preflight-only")
    snapshot_manifest = tmp_path / "pinned.yaml"
    args.snapshot_manifest = snapshot_manifest
    calls: list[tuple[Path, Path]] = []

    monkeypatch.setattr(khpilot, "_approval_gates", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(khpilot, "storage_preflight", lambda *_args, **_kwargs: {
        "passed": True, "status": "PASS", "estimated_new_bytes": 1,
    })

    def passed_snapshot(path: Path, *, snapshot_manifest: Path):
        calls.append((path, snapshot_manifest))
        return {
            "status": "PASS", "pilot_may_proceed": True,
            "reference_mode": "PINNED_SNAPSHOT",
            "snapshot": {"sha256_second_pass": "a" * 64},
            "live_database": {
                "status": "LIVE_DATABASE_DRIFTED_AFTER_SNAPSHOT_INFORMATIONAL",
                "affects_pilot_gate": False,
            },
        }

    monkeypatch.setattr(khpilot, "evaluate_production_integrity", passed_snapshot)
    real_import = builtins.__import__

    def guarded_import(name: str, *values, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("preflight-only must not import Earth Engine")
        return real_import(name, *values, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert khpilot.run(args) == 0
    report = json.loads(capsys.readouterr().out)

    assert calls == [(tmp_path / "production.sqlite", snapshot_manifest)]
    assert report["status"] == "PILOT_PREFLIGHT_PASSED_NO_TASKS"
    assert report["earth_engine_imported"] is False
    assert report["earth_engine_initialized"] is False
    assert report["earth_engine_tasks_submitted"] == 0
    assert report["bounded_download_jobs_started"] == 0
    assert report["execution_task_count"] == 0
    assert report["task_log_mutated"] is False
    assert report["snapshot_integrity_preflight"]["live_database"][
        "affects_pilot_gate"
    ] is False


def test_preflight_only_snapshot_failure_blocks_before_ee_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    args = _args(tmp_path, "--preflight-only")
    monkeypatch.setattr(khpilot, "_approval_gates", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(khpilot, "storage_preflight", lambda *_args, **_kwargs: {
        "passed": True, "status": "PASS", "estimated_new_bytes": 1,
    })
    monkeypatch.setattr(
        khpilot, "evaluate_production_integrity",
        lambda *_args, **_kwargs: {
            "status": "PINNED_SNAPSHOT_INTEGRITY_FAILED",
            "pilot_may_proceed": False,
        },
    )
    real_import = builtins.__import__

    def guarded_import(name: str, *values, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("blocked preflight must not import Earth Engine")
        return real_import(name, *values, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert khpilot.run(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PILOT_PREFLIGHT_BLOCKED"
    assert report["earth_engine_tasks_submitted"] == 0
    assert report["bounded_download_jobs_started"] == 0


@pytest.mark.parametrize(
    "unauthorized_phase",
    [
        khpilot.PHASE_2026_HOST_CANARY,
        khpilot.PHASE_2026_REMAINDER,
        khpilot.PHASE_2025,
    ],
)
def test_host_canary_cli_rejects_every_phase_except_first_output_before_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unauthorized_phase: str,
):
    args = _args(tmp_path, "--preflight-only")
    args.execution_phase = unauthorized_phase
    args.june_2026_qc = tmp_path / "missing-2026-qc.json"

    def forbidden_preflight(*_args, **_kwargs):
        raise AssertionError("an unauthorized phase must stop before local preflight")

    monkeypatch.setattr(khpilot, "evaluate_production_integrity", forbidden_preflight)
    assert khpilot.run(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "HOST_CANARY_CLI_REJECTED"
    assert "FIRST_OUTPUT_EXECUTION_PHASE_REQUIRED" in {
        item["status"] for item in report["execution_blockers"]
    }
    assert report["earth_engine_imported"] is False
    assert report["task_log_mutated"] is False


def test_phase_gate_accepts_only_checksum_bound_passed_qc(tmp_path: Path):
    output_root = tmp_path / "pilot"
    artifact = output_root / "rasters" / "first.tif"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"verified-first-output")
    approval = tmp_path / "first-qc.json"
    approval.write_text(json.dumps({
        "status": "APPROVED_AFTER_FIRST_OUTPUT_QC",
        "study_aoi_id": khpilot.AOI_ID,
        "processing_version": khpilot.PROCESSING_VERSION,
        "selected_s1_orbit": {
            "orbitProperties_pass": "DESCENDING",
            "relativeOrbitNumber_start": 21,
        },
        "approved_artifact_path": str(artifact),
        "approved_artifact_checksum": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "qc_checks": {
            "raster_integrity": "PASS", "water_mask_integrity": "PASS",
            "threshold_review": "PASS",
        },
    }), encoding="utf-8")

    blockers, context = khpilot.phase_gate(
        khpilot.PHASE_2026_REMAINDER,
        output_root=output_root,
        first_output_qc=approval,
        june_2026_qc=tmp_path / "unused.json",
    )
    assert blockers == []
    assert context["selected_s1_orbit"] == {
        "orbitProperties_pass": "DESCENDING",
        "relativeOrbitNumber_start": 21,
        "selection_rule": "PINNED_BY_PRIOR_PHASE_QC",
    }


def test_preflight_mode_is_mutually_exclusive_with_execute():
    with pytest.raises(SystemExit):
        khpilot.parser().parse_args([
            "--aoi", khpilot.AOI_ID,
            "--period", khpilot.HOST_CANARY_PERIOD,
            "--canary-only", "--no-next-period",
            "--preflight-only", "--execute",
        ])


def test_otsu_threshold_and_histogram_support():
    threshold, support = khpilot.otsu_threshold({
        "histogram": [20, 15, 1, 1, 12, 22],
        "bucketMeans": [-24, -22, -20, -18, -12, -10],
    })
    assert -20 <= threshold <= -12
    assert support == 71


def test_otsu_rejects_empty_histogram():
    with pytest.raises(ValueError, match="OTSU_HISTOGRAM_INSUFFICIENT"):
        khpilot.otsu_threshold({"histogram": [], "bucketMeans": []})


def test_s1_orbit_selection_requires_same_group_in_both_months():
    records = {
        "2026_06": [
            {"orbitProperties_pass": "DESCENDING", "relativeOrbitNumber_start": 21},
            {"orbitProperties_pass": "DESCENDING", "relativeOrbitNumber_start": 21},
            {"orbitProperties_pass": "ASCENDING", "relativeOrbitNumber_start": 72},
        ],
        "2025_06": [
            {"orbitProperties_pass": "DESCENDING", "relativeOrbitNumber_start": 21},
            {"orbitProperties_pass": "ASCENDING", "relativeOrbitNumber_start": 72},
        ],
    }
    selected = khpilot.select_consistent_s1_orbit(records)
    assert selected["orbitProperties_pass"] == "DESCENDING"
    assert selected["relativeOrbitNumber_start"] == 21
    assert selected["scene_count_by_period"] == {"2025_06": 1, "2026_06": 2}

    with pytest.raises(ValueError, match="NO_CONSISTENT_S1_ORBIT"):
        khpilot.select_consistent_s1_orbit({
            "2026_06": [records["2026_06"][0]],
            "2025_06": [records["2025_06"][1]],
        })


class _Response:
    def __init__(self, payload: bytes):
        self._stream = io.BytesIO(payload)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size: int) -> bytes:
        return self._stream.read(size)


def test_bounded_download_is_atomic_and_returns_no_url(tmp_path: Path):
    payload = b"bounded-geotiff-placeholder"
    target = tmp_path / "mask.tif"

    def opener(_url: str, timeout: int):
        assert timeout == 300
        return _Response(payload)

    size, checksum = khpilot._download_stream(
        "https://signed.invalid/secret-token", target,
        maximum_bytes=len(payload), opener=opener,
    )
    assert target.read_bytes() == payload
    assert size == len(payload)
    assert checksum == hashlib.sha256(payload).hexdigest()
    assert "signed.invalid" not in checksum
    assert list(tmp_path.glob(".*.source.tif")) == []


def test_bounded_download_removes_partial_file_on_limit(tmp_path: Path):
    target = tmp_path / "mask.tif"

    def opener(_url: str, timeout: int):
        return _Response(b"too-large")

    with pytest.raises(ValueError, match="BOUNDED_DOWNLOAD_SIZE_EXCEEDED"):
        khpilot._download_stream("https://signed.invalid/value", target, maximum_bytes=3, opener=opener)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


class _EncodingExpression:
    """Pure-Python symbolic image used to verify the EE call contract."""

    def __init__(self, expression):
        self.expression = expression

    def unmask(self, value):
        return _EncodingExpression(("unmask", self.expression, value))

    def eq(self, value):
        return _EncodingExpression(("eq", self.expression, value))

    def And(self, other):
        return _EncodingExpression(("And", self.expression, other.expression))

    def where(self, condition, value):
        return _EncodingExpression(
            ("where", self.expression, condition.expression, value)
        )

    def toUint8(self):
        return _EncodingExpression(("toUint8", self.expression))

    def rename(self, name):
        return _EncodingExpression(("rename", self.expression, name))


class _EncodingImageFactory:
    def __call__(self, value):
        return _EncodingExpression(("Image", value))


class _EncodingEE:
    Image = _EncodingImageFactory()


def test_water_mask_encoder_is_explicit_uint8_zero_one_255_without_ee_import():
    valid_mask = _EncodingExpression("valid_mask")
    water_mask = _EncodingExpression("water_mask")

    encoded = khpilot._encode_water_mask_uint8(
        _EncodingEE(), water_mask, valid_mask
    )

    valid = ("eq", ("unmask", "valid_mask", 0), 1)
    water = ("eq", ("unmask", "water_mask", 0), 1)
    assert encoded.expression == (
        "rename",
        (
            "toUint8",
            (
                "where",
                ("where", ("Image", 255), valid, 0),
                ("And", valid, water),
                1,
            ),
        ),
        "water_mask",
    )


def test_bounded_mask_request_does_not_rely_on_transport_nodata_options():
    source = inspect.getsource(khpilot._download_binary_cog)
    assert '"format": "GEO_TIFF"' in source
    assert "formatOptions" not in source
    assert "noData" not in source
    assert "getDownloadURL" in source


def _write_binary_mask_source(
    path: Path,
    *,
    nodata: int | None,
    values=None,
    hidden_mask=None,
):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    bbox = [32.44, 15.54, 32.66, 15.73]
    projected = transform_bounds("EPSG:4326", "EPSG:32636", *bbox, densify_pts=21)
    array = np.array(
        values if values is not None else [[0, 1, 255], [1, 0, 255]],
        dtype="uint8",
    )
    left = projected[0] + 100
    top = projected[3] - 100
    transform = from_origin(left, top, 10, 10)
    bbox = list(transform_bounds(
        "EPSG:32636",
        "EPSG:4326",
        left,
        top - array.shape[0] * 10,
        left + array.shape[1] * 10,
        top,
        densify_pts=21,
    ))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:32636",
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(array, 1)
        if hidden_mask is not None:
            dataset.write_mask(np.asarray(hidden_mask, dtype="uint8"))
    return array, bbox


def test_cog_materialization_pins_nodata_255_without_changing_pixels(tmp_path: Path):
    import numpy as np
    import rasterio

    source = tmp_path / "source.tif"
    target = tmp_path / "water_mask.tif"
    expected, bbox = _write_binary_mask_source(source, nodata=None)

    size, checksum, qc = khpilot._to_cog(
        source,
        target,
        expected_values={0, 1},
        expected_scale=10,
        expected_bbox_wgs84=bbox,
    )

    assert size == target.stat().st_size
    assert checksum == hashlib.sha256(target.read_bytes()).hexdigest()
    assert qc["dtype"] == "uint8"
    assert qc["nodata"] == 255
    assert qc["class_values"] == [0, 1, 255]
    assert qc["valid_classes"] == [0, 1, 255]
    assert qc["source_nodata"] is None
    assert qc["nodata_metadata_normalized"] is True
    assert qc["pixel_values_changed_by_nodata_normalization"] is False
    assert qc["nodata_mask_consistent"] is True
    assert qc["overall_status"] == "PASS"
    assert qc["file_opens"] is True
    assert qc["band_count"] == 1
    assert qc["total_pixel_count"] == 6
    assert qc["valid_pixel_count"] == 4
    assert qc["water_pixel_count"] == 2
    assert qc["nodata_pixel_count"] == 2
    assert qc["valid_pixels_exist"] is True
    assert qc["not_all_nodata"] is True
    assert qc["water_pixel_count_le_valid_pixel_count"] is True
    assert qc["water_within_valid"] is True
    assert qc["bounds_intersect_approved_aoi"] is True
    assert qc["bounds_cover_approved_aoi"] is True
    with rasterio.open(source) as dataset:
        assert dataset.nodata is None
        np.testing.assert_array_equal(dataset.read(1, masked=False), expected)
    with rasterio.open(target) as dataset:
        assert dataset.nodata == 255
        assert dataset.dtypes == ("uint8",)
        np.testing.assert_array_equal(dataset.read(1, masked=False), expected)
        assert set(dataset.read(1, masked=False).ravel()) == {0, 1, 255}
        assert np.array_equal(dataset.read_masks(1) == 0, expected == 255)
    assert not list(tmp_path.glob("*.normalized_source.tif"))


def test_cog_materialization_rejects_all_nodata_raster(tmp_path: Path):
    source = tmp_path / "source.tif"
    target = tmp_path / "water_mask.tif"
    _values, bbox = _write_binary_mask_source(
        source,
        nodata=255,
        values=[[255, 255], [255, 255]],
    )

    with pytest.raises(ValueError, match="RASTER_ALL_NODATA_NO_VALID_PIXELS"):
        khpilot._to_cog(
            source,
            target,
            expected_values={0, 1},
            expected_scale=10,
            expected_bbox_wgs84=bbox,
        )
    assert not target.exists()


def test_cog_materialization_accepts_all_nonwater_as_valid(tmp_path: Path):
    source = tmp_path / "source.tif"
    target = tmp_path / "water_mask.tif"
    _values, bbox = _write_binary_mask_source(
        source,
        nodata=None,
        values=[[0, 0], [0, 0]],
    )

    _size, _checksum, qc = khpilot._to_cog(
        source,
        target,
        expected_values={0, 1},
        expected_scale=10,
        expected_bbox_wgs84=bbox,
    )

    assert qc["valid_pixel_count"] == 4
    assert qc["water_pixel_count"] == 0
    assert qc["nodata_pixel_count"] == 0
    assert qc["not_all_nodata"] is True


def test_cog_materialization_normalizes_source_nodata_zero_without_losing_nonwater(
    tmp_path: Path,
):
    import rasterio

    source = tmp_path / "source.tif"
    target = tmp_path / "water_mask.tif"
    _values, bbox = _write_binary_mask_source(
        source, nodata=0, values=[[0, 1], [0, 255]]
    )

    _size, _checksum, qc = khpilot._to_cog(
        source, target, expected_values={0, 1}, expected_scale=10,
        expected_bbox_wgs84=bbox,
    )
    assert qc["source_nodata"] == 0.0
    assert qc["source_valid_pixel_count"] == 3
    assert qc["source_invalid_pixel_count"] == 1
    with rasterio.open(target) as dataset:
        assert dataset.nodata == 255
        assert dataset.read(1, masked=False).tolist() == [[0, 1], [0, 255]]


def test_cog_materialization_uses_dataset_mask_for_invalid_pixels(tmp_path: Path):
    import rasterio

    source = tmp_path / "source.tif"
    target = tmp_path / "water_mask.tif"
    _values, bbox = _write_binary_mask_source(
        source, nodata=None, values=[[0, 1], [0, 1]], hidden_mask=[[0, 255], [255, 255]]
    )

    _size, _checksum, qc = khpilot._to_cog(
        source, target, expected_values={0, 1}, expected_scale=10,
        expected_bbox_wgs84=bbox,
    )
    assert qc["source_valid_pixel_count"] == 3
    with rasterio.open(target) as dataset:
        assert dataset.read(1, masked=False).tolist() == [[255, 1], [0, 1]]
        assert dataset.nodata == 255


def test_cog_materialization_preserves_hidden_invalid_mask(tmp_path: Path):
    source = tmp_path / "source.tif"
    target = tmp_path / "water_mask.tif"
    _values, bbox = _write_binary_mask_source(
        source,
        nodata=None,
        hidden_mask=[[255, 255, 0], [255, 255, 255]],
    )

    _size, _checksum, qc = khpilot._to_cog(
        source, target, expected_values={0, 1}, expected_scale=10,
        expected_bbox_wgs84=bbox,
    )
    assert qc["source_invalid_pixel_count"] == 2
    assert target.exists()


def test_cog_materialization_rejects_unapproved_uint8_class(tmp_path: Path):
    source = tmp_path / "source.tif"
    target = tmp_path / "water_mask.tif"
    _values, bbox = _write_binary_mask_source(
        source,
        nodata=None,
        values=[[0, 1, 2], [255, 0, 1]],
    )

    with pytest.raises(ValueError, match="RASTER_SOURCE_CLASS_ENCODING_INVALID"):
        khpilot._to_cog(
            source,
            target,
            expected_values={0, 1},
            expected_scale=10,
            expected_bbox_wgs84=bbox,
        )
    assert not target.exists()


@pytest.mark.parametrize(
    ("message", "classification"),
    [
        ("RASTER_NODATA_MUST_BE_255", "RASTER_NODATA_CONTRACT_FAILED"),
        (
            "RASTER_SOURCE_CLASS_ENCODING_INVALID",
            "RASTER_ENCODING_VALIDATION_FAILED",
        ),
        (
            "RASTER_SOURCE_HAS_UNEXPECTED_MASKED_PIXELS",
            "RASTER_ENCODING_VALIDATION_FAILED",
        ),
        (
            "RASTER_FINAL_COG_NODATA_MASK_INCONSISTENT",
            "RASTER_ENCODING_VALIDATION_FAILED",
        ),
    ],
)
def test_materialization_errors_are_not_misclassified_as_catalog_failures(
    message: str,
    classification: str,
):
    result = khpilot.classify_materialization_error(ValueError(message))
    assert result == classification
    assert result != "EARTH_ENGINE_CATALOG_QUERY_FAILED"


def test_invalid_completed_transport_raster_is_preserved_in_quarantine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "repo"
    raw = root / "outputs" / "river_recession" / "pilot" / "rasters" / "raw.tif"
    target = raw.with_name("water_mask.tif")
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"invalid-but-preserved-evidence")
    monkeypatch.setattr(khpilot, "ROOT", root)

    quarantined = khpilot._quarantine_partial_raster(
        raw, target, ValueError("RASTER_NODATA_MUST_BE_255")
    )

    assert not raw.exists()
    assert quarantined.is_file()
    assert quarantined.read_bytes() == b"invalid-but-preserved-evidence"
    evidence = json.loads(
        quarantined.with_suffix(quarantined.suffix + ".json").read_text(
            encoding="utf-8"
        )
    )
    assert evidence["status"] == "QUARANTINED_INVALID_PARTIAL_RASTER"
    assert evidence["scientific_output_status"] == "INVALID_NOT_COMPLETED"
    assert evidence["sha256"] == hashlib.sha256(quarantined.read_bytes()).hexdigest()


def test_task_log_upsert_is_idempotent(tmp_path: Path):
    path = tmp_path / "earth_engine_tasks.csv"
    row = {field: "" for field in khpilot.TASK_LOG_FIELDS}
    row.update({
        "task_id": "DIRECT_DOWNLOAD_abc", "internal_job_id": "abc",
        "status": "RUNNING", "processing_version": khpilot.PROCESSING_VERSION,
    })
    khpilot._task_log_upsert(path, row)
    row["status"] = "COMPLETED"
    row["output_checksum"] = "a" * 64
    khpilot._task_log_upsert(path, row)
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    assert len(rows) == 1
    assert rows[0]["status"] == "COMPLETED"
    assert khpilot._completed_task_checksum(path, "abc") == "a" * 64


def _valid_s1_record(identifier: str = "S1_SCENE_A") -> dict[str, object]:
    return {
        "system:index": identifier,
        "system:time_start": int(
            datetime(2026, 6, 15, tzinfo=timezone.utc).timestamp() * 1000
        ),
        "orbitProperties_pass": "DESCENDING",
        "relativeOrbitNumber_start": 79,
        "instrumentMode": "IW",
        "resolution_meters": 10,
        "transmitterReceiverPolarisation": ["VV", "VH"],
    }


def test_selected_s1_inventory_requires_complete_single_orbit_lineage():
    result = khpilot.validate_selected_s1_inventory(
        [_valid_s1_record()],
        {
            "orbitProperties_pass": "DESCENDING",
            "relativeOrbitNumber_start": 79,
        },
        start="2026-06-01",
        end_exclusive="2026-07-01",
    )

    assert result["source_scene_ids"] == ["S1_SCENE_A"]
    assert result["source_scene_count"] == 1
    assert result["orbitProperties_pass"] == "DESCENDING"
    assert result["relativeOrbitNumber_start"] == 79
    assert result["instrumentMode"] == "IW"
    assert result["polarization"] == "VV"
    assert result["resolution_meters"] == 10


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("system:index", "", "S1_SOURCE_SCENE_ID_MISSING"),
        ("orbitProperties_pass", "ASCENDING", "S1_SOURCE_ORBIT_PASS_MISMATCH"),
        ("relativeOrbitNumber_start", 80, "S1_SOURCE_RELATIVE_ORBIT_MISMATCH"),
        ("instrumentMode", "EW", "S1_SOURCE_INSTRUMENT_MODE_MISMATCH"),
        ("resolution_meters", 20, "S1_SOURCE_RESOLUTION_MISMATCH"),
        (
            "transmitterReceiverPolarisation",
            ["VH"],
            "S1_SOURCE_VV_POLARIZATION_MISSING",
        ),
    ],
)
def test_selected_s1_inventory_fails_closed_on_lineage_mismatch(
    field: str,
    value: object,
    error: str,
):
    record = _valid_s1_record()
    record[field] = value
    with pytest.raises(ValueError, match=error):
        khpilot.validate_selected_s1_inventory(
            [record],
            {
                "orbitProperties_pass": "DESCENDING",
                "relativeOrbitNumber_start": 79,
            },
            start="2026-06-01",
            end_exclusive="2026-07-01",
        )


def test_first_output_area_qc_requires_positive_valid_area_and_water_le_valid():
    result = khpilot.validate_first_output_area_qc(
        water_area_km2=1.25,
        valid_area_km2=2.5,
        grid_aoi_area_km2=5.0,
        source_scene_count=1,
        source_mask_method="VV_OTSU_PER_AOI_PRIMARY_ORBIT",
        analysis_scale_m=10,
    )
    assert result["overall_status"] == "PASS"
    assert result["area_method"] == "EE_PIXEL_AREA_SUM"
    assert result["analysis_crs"] == "EPSG:32636"
    assert result["analysis_scale_m"] == 10
    assert result["water_area_le_valid_area"] is True
    assert result["valid_fraction"] == 0.5

    with pytest.raises(
        ValueError, match="FIRST_OUTPUT_WATER_AREA_EXCEEDS_VALID_AREA"
    ):
        khpilot.validate_first_output_area_qc(
            water_area_km2=2.6,
            valid_area_km2=2.5,
            grid_aoi_area_km2=5.0,
            source_scene_count=1,
            source_mask_method="VV_OTSU_PER_AOI_PRIMARY_ORBIT",
            analysis_scale_m=10,
        )


def test_first_output_local_state_preflight_rejects_output_and_active_rows(
    tmp_path: Path,
):
    root = tmp_path / "pilot"
    task = {
        "internal_job_id": khpilot.AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID,
        "filename": khpilot.AUTHORIZED_FIRST_OUTPUT_FILENAME,
    }
    result = khpilot.first_output_local_state_preflight(root, [task])
    assert result["status"] == "PASS"
    target = root / "rasters" / khpilot.AUTHORIZED_FIRST_OUTPUT_FILENAME
    target.parent.mkdir(parents=True)
    target.write_bytes(b"partial")
    with pytest.raises(
        FileExistsError, match="FIRST_OUTPUT_FINAL_RASTER_ALREADY_EXISTS"
    ):
        khpilot.first_output_local_state_preflight(root, [task])
    target.unlink()

    log = root / "logs" / "earth_engine_tasks.csv"
    row = {field: "" for field in khpilot.TASK_LOG_FIELDS}
    row.update({
        "internal_job_id": khpilot.AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID,
        "status": "RUNNING",
    })
    khpilot._atomic_csv(log, [row], khpilot.TASK_LOG_FIELDS)
    with pytest.raises(
        ValueError, match="FIRST_OUTPUT_ACTIVE_OR_COMPLETED_LOCAL_TASK_STATE"
    ):
        khpilot.first_output_local_state_preflight(root, [task])


def test_first_output_materialization_gate_verifies_file_qc_lineage_and_area(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "repo"
    target = (
        root / "outputs" / "river_recession" / "pilot" / "rasters"
        / khpilot.AUTHORIZED_FIRST_OUTPUT_FILENAME
    )
    target.parent.mkdir(parents=True)
    target.write_bytes(b"verified-raster")
    monkeypatch.setattr(khpilot, "ROOT", root)
    checksum = hashlib.sha256(target.read_bytes()).hexdigest()
    result = {
        "checksum": checksum,
        "raster_qc": {
            "overall_status": "PASS",
            "file_opens": True,
            "crs": "EPSG:32636",
            "resolution": [10.0, 10.0],
            "band_count": 1,
            "dtype": "uint8",
            "nodata": 255,
            "class_values": [0, 1, 255],
            "valid_pixels_exist": True,
            "not_all_nodata": True,
            "water_pixel_count_le_valid_pixel_count": True,
            "water_within_valid": True,
            "bounds_intersect_approved_aoi": True,
            "bounds_cover_approved_aoi": True,
            "nodata_mask_consistent": True,
            "total_pixel_count": 100,
            "valid_pixel_count": 80,
            "water_pixel_count": 20,
        },
    }
    task = {
        "internal_job_id": khpilot.AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID,
        "source_scene_count": 2,
    }
    lineage = {
        "source_scene_count": 1,
        "source_scene_ids": ["S1_SCENE_A"],
        "instrumentMode": "IW",
        "resolution_meters": 10,
        "polarization": "VV",
        "orbitProperties_pass": "DESCENDING",
        "relativeOrbitNumber_start": 79,
    }
    area = khpilot.validate_first_output_area_qc(
        water_area_km2=1.0,
        valid_area_km2=2.0,
        grid_aoi_area_km2=4.0,
        source_scene_count=1,
        source_mask_method="VV_OTSU_PER_AOI_PRIMARY_ORBIT",
        analysis_scale_m=10,
    )

    gate = khpilot.validate_first_output_materialization(
        task=task,
        result=result,
        target=target,
        selected_inventory=lineage,
        area_qc=area,
        threshold=-17.5,
        histogram_support=1000,
    )

    assert gate["status"] == "PASSED"
    assert gate["output_checksum"] == checksum
    assert gate["s1_source_lineage"]["source_scene_ids"] == ["S1_SCENE_A"]
    assert gate["first_output_area_qc"]["water_area_le_valid_area"] is True


@pytest.mark.parametrize("invalid_concurrency", [0, 2, 3])
def test_first_output_concurrency_must_equal_one_offline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    invalid_concurrency: int,
):
    args = _args(tmp_path, "--dry-run")
    args.max_concurrent_exports = invalid_concurrency
    assert khpilot.run(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "HOST_CANARY_DRY_RUN_REJECTED"
    assert "FIRST_OUTPUT_CONCURRENCY_MUST_EQUAL_ONE" in {
        item["status"] for item in report["execution_blockers"]
    }


def test_host_canary_cli_requires_explicit_scope_flags_and_mode():
    with pytest.raises(SystemExit):
        khpilot.parser().parse_args(["--execute"])
    with pytest.raises(SystemExit):
        khpilot.parser().parse_args([
            "--aoi", khpilot.AOI_ID,
            "--period", khpilot.HOST_CANARY_PERIOD,
            "--canary-only", "--no-next-period",
        ])


@pytest.mark.parametrize(
    ("attribute", "value", "expected_status"),
    [
        ("aoi", "blue_nile_upstream_khartoum", "HOST_CANARY_AOI_MUST_BE_KHARTOUM_CONFLUENCE"),
        ("period", "2025-06", "HOST_CANARY_PERIOD_MUST_BE_2026_06"),
        ("canary_only", False, "HOST_CANARY_ONLY_FLAG_REQUIRED"),
        ("no_next_period", False, "HOST_CANARY_NO_NEXT_PERIOD_FLAG_REQUIRED"),
        ("raw_scene_export", True, "RAW_SCENE_EXPORT_PROHIBITED"),
    ],
)
def test_host_canary_cli_rejects_scope_or_raw_before_local_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    attribute: str,
    value: object,
    expected_status: str,
):
    args = _args(tmp_path, "--execute")
    setattr(args, attribute, value)

    def forbidden_integrity(*_args, **_kwargs):
        raise AssertionError("invalid host command must stop before snapshot preflight")

    monkeypatch.setattr(khpilot, "evaluate_production_integrity", forbidden_integrity)
    assert khpilot.run(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "HOST_CANARY_CLI_REJECTED"
    assert expected_status in {
        item["status"] for item in report["execution_blockers"]
    }
    assert report["earth_engine_imported"] is False
    assert report["task_log_mutated"] is False


def test_valid_host_canary_contract_is_one_exact_idempotent_output(tmp_path: Path):
    args = _args(tmp_path, "--dry-run")
    study = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.ee_config.read_text(encoding="utf-8"))
    plan = khpilot.build_offline_plan(study, config, args.catalog)
    first = khpilot.phase_tasks(plan, khpilot.PHASE_2026_FIRST_OUTPUT)
    second = khpilot.phase_tasks(plan, khpilot.PHASE_2026_FIRST_OUTPUT)
    previews = khpilot.phase_preview_plan(khpilot.PHASE_2026_FIRST_OUTPUT)

    assert khpilot.host_canary_cli_blockers(args, first, previews) == []
    assert [item["internal_job_id"] for item in first] == [
        item["internal_job_id"] for item in second
    ]
    assert len(first) == 1
    assert previews == []
    assert first[0]["internal_job_id"] == khpilot.AUTHORIZED_FIRST_OUTPUT_INTERNAL_JOB_ID
    assert first[0]["internal_job_id"] == "c421c1b6cbc724257238cdc2"
    assert first[0]["filename"] == khpilot.AUTHORIZED_FIRST_OUTPUT_FILENAME
    assert first[0]["processing_method"] == "VV_OTSU_PER_AOI_PRIMARY_ORBIT"
    assert first[0]["raw_scene_export"] is False


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("internal_job_id", "different-job"),
        ("study_aoi_id", "blue_nile_upstream_khartoum"),
        ("period", "2025_06"),
        ("sensor", "Sentinel-2"),
        ("collection_id", "COPERNICUS/S2_SR_HARMONIZED"),
        ("processing_method", "VV_FIXED_THRESHOLD"),
        ("artifact_type", "valid_mask"),
        ("filename", "unexpected.tif"),
        ("crs", "EPSG:4326"),
        ("scale_m", 20),
        ("dtype", "float32"),
        ("nodata", 0),
        ("valid_classes", [0, 1]),
        ("encoding_method", "MASKED_ZERO_FILL"),
        ("host_sequence", 2),
        ("canary_role", "AFTER_CANARY_QC"),
        ("raw_scene_export", True),
    ],
)
def test_first_output_contract_rejects_every_authorized_artifact_field_mismatch(
    tmp_path: Path,
    field: str,
    invalid_value: object,
):
    args = _args(tmp_path, "--dry-run")
    study = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.ee_config.read_text(encoding="utf-8"))
    plan = khpilot.build_offline_plan(study, config, args.catalog)
    task = khpilot.phase_tasks(plan, khpilot.PHASE_2026_FIRST_OUTPUT)[0]
    task[field] = invalid_value

    blockers = khpilot.host_canary_cli_blockers(args, [task], [])

    assert f"FIRST_OUTPUT_ARTIFACT_MISMATCH:{field}" in {
        item["status"] for item in blockers
    }


def test_first_output_contract_rejects_multiple_materializations_or_any_preview(
    tmp_path: Path,
):
    args = _args(tmp_path, "--dry-run")
    study = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.ee_config.read_text(encoding="utf-8"))
    plan = khpilot.build_offline_plan(study, config, args.catalog)
    first = khpilot.phase_tasks(plan, khpilot.PHASE_2026_FIRST_OUTPUT)

    multiple = khpilot.host_canary_cli_blockers(args, [*first, dict(first[0])], [])
    preview = khpilot.host_canary_cli_blockers(
        args,
        first,
        [{"filename": "not-authorized.png"}],
    )

    assert "FIRST_OUTPUT_PHASE_MUST_HAVE_EXACTLY_ONE_MATERIALIZATION" in {
        item["status"] for item in multiple
    }
    assert "FIRST_OUTPUT_PHASE_QC_PREVIEWS_NOT_AUTHORIZED" in {
        item["status"] for item in preview
    }


def test_execute_prints_host_plan_before_calling_executor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    study = yaml.safe_load(_study(tmp_path / "study.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load(
        _ee_config(tmp_path / "ee.yaml", tmp_path, execution="APPROVED").read_text(
            encoding="utf-8"
        )
    )
    plan = khpilot.build_offline_plan(study, config, _catalog(tmp_path / "catalog.csv"))
    args = khpilot.parser().parse_args([
        "--aoi", khpilot.AOI_ID,
        "--period", khpilot.HOST_CANARY_PERIOD,
        "--canary-only", "--no-next-period", "--execute",
    ])
    snapshot_result = {
        "status": "PASS",
        "pilot_may_proceed": True,
        "snapshot": {"sha256_second_pass": "a" * 64},
    }
    monkeypatch.setattr(khpilot, "_read_yaml", lambda path: study if path == args.config else config)
    monkeypatch.setattr(khpilot, "build_offline_plan", lambda *_args: dict(plan))
    monkeypatch.setattr(khpilot, "_approval_gates", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(khpilot, "storage_preflight", lambda *_args, **_kwargs: {
        "passed": True, "status": "PASS", "estimated_new_bytes": 1,
    })
    monkeypatch.setattr(
        khpilot, "evaluate_production_integrity", lambda *_args, **_kwargs: snapshot_result
    )
    monkeypatch.setattr(
        khpilot, "verify_code_manifest", lambda *_args, **_kwargs: {"status": "PASS"}
    )
    monkeypatch.setattr(khpilot, "configured_project_id", lambda: "gerd-498707")
    manifest_writes: list[tuple[Path, dict[str, object]]] = []
    monkeypatch.setattr(
        khpilot,
        "_atomic_json",
        lambda path, payload: manifest_writes.append((path, dict(payload))),
    )
    called: list[bool] = []

    def fake_execute(**_kwargs):
        already_printed = capsys.readouterr().out
        event = json.loads(already_printed.strip())
        assert event["event"] == "HOST_CANARY_EXECUTION_PLAN"
        assert event["execution_phase"] == khpilot.PHASE_2026_FIRST_OUTPUT
        assert event["task_count"] == 1
        assert len(event["tasks"]) == 1
        assert event["tasks"][0]["internal_job_id"] == "c421c1b6cbc724257238cdc2"
        assert event["tasks"][0]["canary_role"] == "FIRST_RASTER_FAIL_FAST_GATE"
        assert _kwargs["execution_phase"] == khpilot.PHASE_2026_FIRST_OUTPUT
        assert len(_kwargs["phase_task_list"]) == 1
        called.append(True)
        return {
            "status": "PILOT_EXECUTION_COMPLETE_PENDING_QC_REVIEW",
            "run_manifest_path": str(
                (
                    khpilot.DEFAULT_OUTPUT_ROOT
                    / "manifests" / "test_first_output_run.json"
                ).relative_to(khpilot.ROOT)
            ),
        }

    monkeypatch.setattr(khpilot, "_execute", fake_execute)
    assert khpilot.run(args) == 0
    assert called == [True]
    assert len(manifest_writes) == 1
    assert manifest_writes[0][1]["production_database_modified_by_pilot"] is False
    assert "snapshot_integrity_postflight" in manifest_writes[0][1]


class _AreaScalar:
    def __init__(self, value: float):
        self.value = value

    def getInfo(self):
        return self.value


class _AreaReduction:
    def __init__(self, value: float):
        self.value = value

    def get(self, _band_name: str):
        return _AreaScalar(self.value)


class _AreaImage:
    def __init__(self, owner):
        self.owner = owner
        self.masks = []
        self.band_name = None

    def updateMask(self, mask):
        self.masks.append(mask)
        return self

    def rename(self, band_name: str):
        self.band_name = band_name
        return self

    def reduceRegion(self, *args, **kwargs):
        self.owner.reduce_calls.append({"args": args, "kwargs": kwargs, "image": self})
        return _AreaReduction(1_000_000.0)


class _AreaImageFacade:
    def __init__(self, owner):
        self.owner = owner

    def pixelArea(self):
        image = _AreaImage(self.owner)
        self.owner.area_images.append(image)
        return image


class _AreaReducer:
    @staticmethod
    def sum():
        return "sum"


class _AreaEE:
    def __init__(self):
        self.area_images = []
        self.reduce_calls = []
        self.Image = _AreaImageFacade(self)
        self.Reducer = _AreaReducer()


class _BinaryMask:
    def __init__(self, label: str):
        self.label = label

    def And(self, other):
        return _BinaryMask(f"({self.label}&{other.label})")

    def Or(self, other):
        return _BinaryMask(f"({self.label}|{other.label})")

    def Not(self):
        return _BinaryMask(f"!{self.label}")

    def neq(self, other):
        return _BinaryMask(f"({self.label}!={other.label})")


def _area_kwargs(scale_m: int) -> dict[str, int]:
    return {"analysis_scale_m": scale_m, "max_pixels": 50_000_000, "tile_scale": 4}


def test_area_images_use_pixel_area_and_the_explicit_water_and_valid_masks():
    ee = _AreaEE()
    water_mask = _BinaryMask("water")
    valid_mask = _BinaryMask("valid")
    geometry = object()

    water = khpilot._water_area_km2(
        ee, water_mask, valid_mask, geometry, **_area_kwargs(10)
    )
    valid = khpilot._valid_area_km2(
        ee, valid_mask, geometry, **_area_kwargs(10)
    )

    assert water == 1.0
    assert valid == 1.0
    assert ee.area_images[0].masks == [valid_mask, water_mask]
    assert ee.area_images[0].band_name == "water_area_m2"
    assert ee.area_images[1].masks == [valid_mask]
    assert ee.area_images[1].band_name == "valid_area_m2"
    for call in ee.reduce_calls:
        assert call["args"] == ()
        assert call["kwargs"] == {
            "reducer": "sum",
            "geometry": geometry,
            "crs": "EPSG:32636",
            "scale": 10,
            "maxPixels": 50_000_000,
            "tileScale": 4,
        }


def test_sensor_and_pairwise_area_scales_are_explicit_and_conservative(tmp_path: Path):
    config = yaml.safe_load(
        _ee_config(tmp_path / "ee.yaml", tmp_path).read_text(encoding="utf-8")
    )
    contract = khpilot.khartoum_area_contract(config)

    assert khpilot.KHARTOUM_ANALYSIS_CRS == "EPSG:32636"
    assert khpilot.AREA_METHOD == "EE_PIXEL_AREA_SUM"
    assert khpilot.AREA_CRS_SCOPE == "KHARTOUM_PILOT_ONLY"
    assert khpilot.sensor_area_scale_m("Sentinel-1", contract) == 10
    assert khpilot.sensor_area_scale_m("Sentinel-2", contract) == 20
    assert khpilot.sensor_area_scale_m("JRC-GSW", contract) == 30
    assert khpilot.comparison_scale_m("S1_VV_OTSU", "S2_MNDWI", contract) == 20
    assert khpilot.comparison_scale_m("S2_MNDWI", "S2_AWEI_SH", contract) == 20
    assert khpilot.comparison_scale_m("S1_VV_OTSU", "JRC_JUNE_REFERENCE", contract) == 30
    assert khpilot.comparison_scale_m("S2_MNDWI", "JRC_MAXIMUM_ENVELOPE", contract) == 30


@pytest.mark.parametrize("scale_m", [10, 20, 30])
def test_area_reduction_scale_is_passed_by_keyword(scale_m: int):
    ee = _AreaEE()
    khpilot._water_area_km2(
        ee,
        _BinaryMask("water"),
        _BinaryMask("valid"),
        object(),
        **_area_kwargs(scale_m),
    )

    call = ee.reduce_calls[0]
    assert call["args"] == ()
    assert call["kwargs"]["crs"] == "EPSG:32636"
    assert call["kwargs"]["scale"] == scale_m


@pytest.mark.parametrize("comparison_scale", [20, 30])
def test_pairwise_comparison_uses_one_grid_for_every_area(comparison_scale: int):
    ee = _AreaEE()
    result = khpilot.comparison_metrics(
        ee,
        _BinaryMask("candidate"),
        _BinaryMask("candidate_valid"),
        _BinaryMask("reference"),
        _BinaryMask("reference_valid"),
        object(),
        comparison_scale_m=comparison_scale,
        max_pixels=50_000_000,
        tile_scale=4,
    )

    assert result["common_valid_area_km2"] == 1.0
    assert len(ee.reduce_calls) == 8
    assert all(call["args"] == () for call in ee.reduce_calls)
    assert {call["kwargs"]["crs"] for call in ee.reduce_calls} == {"EPSG:32636"}
    assert {call["kwargs"]["scale"] for call in ee.reduce_calls} == {comparison_scale}


def test_production_area_source_has_no_epsg_6933_or_reproject_and_uses_keyword_grid():
    source = Path(khpilot.__file__).read_text(encoding="utf-8")
    assert "EPSG:6933" not in source
    assert ".reproject(" not in source

    tree = ast.parse(source)
    area_reductions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "reduceRegion"
        and any(
            isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef))
            and parent.name == "_reduce_area_image_km2"
            for parent in ast.walk(tree)
            if node in list(ast.walk(parent))
        )
    ]
    assert len(area_reductions) == 1
    call = area_reductions[0]
    assert call.args == []
    assert {keyword.arg for keyword in call.keywords} >= {
        "reducer", "geometry", "crs", "scale", "maxPixels", "tileScale",
    }
