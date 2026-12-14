from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
WRAPPER = (
    REPOSITORY_ROOT
    / "scripts"
    / "river_recession"
    / "run_khartoum_2026_canary_host.sh"
)
SCRIPT = WRAPPER.read_text(encoding="utf-8")
MANIFEST_MANAGER = (
    REPOSITORY_ROOT
    / "scripts"
    / "river_recession"
    / "manage_khartoum_pilot_code_manifest.py"
)
SNAPSHOT_QC = (
    REPOSITORY_ROOT
    / "outputs"
    / "river_recession"
    / "qc"
    / "production_database_integrity_qc.json"
)
SNAPSHOT_MANIFEST = (
    REPOSITORY_ROOT
    / "outputs"
    / "river_recession"
    / "manifest"
    / "inwo_snapshot_manifest.yaml"
)
HANDOFF = (
    REPOSITORY_ROOT
    / "outputs"
    / "river_recession"
    / "pilot"
    / "metadata"
    / "khartoum_2026_host_execution_handoff.yaml"
)
CODE_MANIFEST = (
    REPOSITORY_ROOT
    / "outputs"
    / "river_recession"
    / "pilot"
    / "metadata"
    / "khartoum_pilot_code_manifest.yaml"
)
SMOKE_QC = (
    REPOSITORY_ROOT
    / "outputs"
    / "river_recession"
    / "pilot"
    / "qc"
    / "earth_engine_projection_smoke_qc.json"
)

AUTHORIZED_STATUS = "JUNE_2026_FIRST_OUTPUT_HOST_CANARY_AUTHORIZED"
AUTHORIZED_JOB_ID = "c421c1b6cbc724257238cdc2"
AUTHORIZED_OUTPUT_PATH = (
    "outputs/river_recession/pilot/rasters/"
    "khartoum_confluence_2026_06_sentinel1_vv_otsu_primary_orbit_"
    "water_mask.tif"
)
AUTHORIZED_ARTIFACT = {
    "internal_job_id": AUTHORIZED_JOB_ID,
    "study_aoi_id": "khartoum_confluence",
    "period": "2026_06",
    "sensor": "Sentinel-1",
    "collection_id": "COPERNICUS/S1_GRD",
    "processing_method": "VV_OTSU_PER_AOI_PRIMARY_ORBIT",
    "artifact_type": "water_mask",
    "filename": (
        "khartoum_confluence_2026_06_sentinel1_vv_otsu_primary_orbit_"
        "water_mask.tif"
    ),
    "crs": "EPSG:32636",
    "scale_m": 10,
    "dtype": "uint8",
    "nodata": 255,
    "valid_classes": [0, 1, 255],
    "encoding_method": "EE_EXPLICIT_VALID_DOMAIN_UINT8_0_1_NODATA_255",
    "canary_role": "FIRST_RASTER_FAIL_FAST_GATE",
}


def _snapshot_validator_source() -> str:
    match = re.search(
        r"validate_snapshot_qc\(\) \{.*?<<'PY'\n(?P<source>.*?)\nPY\n\}",
        SCRIPT,
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group("source")


def _handoff_validator_source() -> str:
    match = re.search(
        r"validate_handoff\(\) \{.*?<<'PY'\n(?P<source>.*?)\nPY\n\}",
        SCRIPT,
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group("source")


def _rerun_state_validator_source() -> str:
    match = re.search(
        r"validate_local_rerun_state\(\) \{.*?<<'PY'\n(?P<source>.*?)\nPY\n\}",
        SCRIPT,
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group("source")


def _execution_validator_source() -> str:
    match = re.search(
        r"validate_execution_result\(\) \{.*?<<'PY'\n(?P<source>.*?)\nPY\n\}",
        SCRIPT,
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group("source")


def _post_validation_quarantine_source() -> str:
    match = re.search(
        r"quarantine_post_execution_validation_failure\(\) \{.*?"
        r"<<'PY'\n(?P<source>.*?)\nPY\n\}",
        SCRIPT,
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group("source")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _authorized_handoff_value() -> dict[str, object]:
    value = yaml.safe_load(HANDOFF.read_text(encoding="utf-8"))
    smoke = json.loads(SMOKE_QC.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    assert isinstance(smoke, dict)

    value["status"] = AUTHORIZED_STATUS
    value["authorization_basis"] = [
        "ONLINE_PROJECTION_SMOKE_TEST_PASS",
        "NODATA_CONTRACT_REPAIR_VERIFIED",
        "RASTER_SUCCESS_GATES_COMPLETE",
        "EXPLICIT_HUMAN_APPROVAL",
    ]
    history = value["authorization_history"]
    assert isinstance(history, dict)
    history["current_status"] = AUTHORIZED_STATUS
    execution = value["execution"]
    assert isinstance(execution, dict)
    execution["rerun_authorized_after_projection_repair"] = True
    execution["rerun_authorized_after_nodata_repair"] = True
    execution["maximum_network_attempts"] = 1
    execution["automatic_network_retries"] = 0
    execution["automatic_task_retries"] = 0

    commands = value["commands"]
    assert isinstance(commands, dict)
    commands["canary_rerun"] = "AUTHORIZED_FOR_JUNE_2026_FIRST_OUTPUT_ONLY"

    scope = value["approved_attempt_scope"]
    assert isinstance(scope, dict)
    scope.update({
        "authorization_state": "AUTHORIZED_FOR_EXACTLY_ONE_FIRST_OUTPUT",
        "aoi": "khartoum_confluence",
        "period": "2026-06",
        "period_start": "2026-06-01",
        "period_end_exclusive": "2026-07-01",
        "approved_collections": ["COPERNICUS/S1_GRD"],
        "execution_phase": "JUNE_2026_FIRST_OUTPUT",
        "approved_output_count": 1,
        "authorized_artifact": copy.deepcopy(AUTHORIZED_ARTIFACT),
        "authorized_cog_output_count": 1,
        "authorized_qc_preview_count": 0,
        "authorized_batch_export_task_count": 0,
        "maximum_concurrent_exports": 1,
        "effective_materialization_concurrency": 1,
        "materialization_mode": "LOCAL_BOUNDED_COG",
        "automatic_retry": False,
        "automatic_phase_advance": False,
        "remaining_outputs_start_only_after_first_output_qc": True,
        "next_period_enabled": False,
        "june_2026_remainder_execution": "NOT_AUTHORIZED",
        "june_2025_execution": "NOT_AUTHORIZED",
        "other_aoi_execution": "NOT_AUTHORIZED",
        "sentinel_1_valid_mask": "NOT_AUTHORIZED",
        "sentinel_2_outputs": "NOT_AUTHORIZED",
        "jrc_outputs": "NOT_AUTHORIZED",
        "landsat_processing": "NOT_AUTHORIZED",
        "full_record_processing": "NOT_AUTHORIZED",
        "raw_scene_exports": "PROHIBITED",
        "final_river_width_analysis": "NOT_AUTHORIZED",
        "future_plan_not_authorized": {
            "june_2026_total_planned_cogs": 9,
            "june_2026_total_planned_previews": 4,
        },
    })

    pins = value["pinned_inputs"]
    assert isinstance(pins, dict)
    code_pin = pins["code_manifest"]
    wrapper_pin = pins["host_wrapper"]
    assert isinstance(code_pin, dict)
    assert isinstance(wrapper_pin, dict)
    code_pin["sha256"] = _sha256(CODE_MANIFEST.read_bytes())
    wrapper_pin["sha256"] = _sha256(WRAPPER.read_bytes())

    smoke_pin = value["projection_server_smoke_test"]
    assert isinstance(smoke_pin, dict)
    smoke_pin.update({
        "output": (
            "outputs/river_recession/pilot/qc/"
            "earth_engine_projection_smoke_qc.json"
        ),
        "sha256": _sha256(SMOKE_QC.read_bytes()),
        "checked_at": smoke["checked_at"],
        "overall_status": "PASS",
        "project_id": "gerd-498707",
        "area_reduction_crs": "EPSG:32636",
        "signed_url_logged": False,
        "batch_tasks_submitted": 0,
        "canary_rerun_authorized": True,
    })
    nodata = value["nodata_contract_repair"]
    assert isinstance(nodata, dict)
    nodata["status"] = "REPAIRED_AND_FIRST_OUTPUT_RERUN_AUTHORIZED"
    nodata["canary_rerun_authorized_after_repair"] = True
    return value


def _run_handoff_validator(
    tmp_path: Path,
    *,
    handoff_value: dict[str, object] | None = None,
    smoke_value: dict[str, object] | None = None,
    smoke_bytes: bytes | None = None,
    repin_smoke: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run the embedded authorization gate only; never execute the wrapper."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    handoff_value = copy.deepcopy(handoff_value or _authorized_handoff_value())
    if smoke_bytes is None:
        if smoke_value is None:
            smoke_bytes = SMOKE_QC.read_bytes()
        else:
            smoke_bytes = (
                json.dumps(smoke_value, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
    smoke_path = tmp_path / "projection_smoke.json"
    smoke_path.write_bytes(smoke_bytes)
    if repin_smoke:
        smoke_pin = handoff_value["projection_server_smoke_test"]
        assert isinstance(smoke_pin, dict)
        smoke_pin["sha256"] = _sha256(smoke_bytes)

    handoff_path = tmp_path / "handoff.yaml"
    handoff_path.write_text(
        yaml.safe_dump(handoff_value, sort_keys=False), encoding="utf-8"
    )

    # Python imports this automatically. Any attempted Earth Engine import or
    # network resolution/connect call creates evidence and fails the test.
    import_guard = tmp_path / "import_guard"
    import_guard.mkdir()
    ee_marker = tmp_path / "earth_engine_imported"
    network_marker = tmp_path / "network_attempted"
    (import_guard / "ee.py").write_text(
        "from pathlib import Path\n"
        "import os\n"
        "Path(os.environ['EE_IMPORT_MARKER']).write_text('imported')\n"
        "raise RuntimeError('EARTH_ENGINE_IMPORT_PROHIBITED_IN_OFFLINE_TEST')\n",
        encoding="utf-8",
    )
    (import_guard / "sitecustomize.py").write_text(
        "from pathlib import Path\n"
        "import os\n"
        "import socket\n"
        "def blocked(*args, **kwargs):\n"
        "    Path(os.environ['NETWORK_MARKER']).write_text('attempted')\n"
        "    raise RuntimeError('NETWORK_PROHIBITED_IN_OFFLINE_TEST')\n"
        "socket.getaddrinfo = blocked\n"
        "socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(import_guard)
    environment["EE_IMPORT_MARKER"] = str(ee_marker)
    environment["NETWORK_MARKER"] = str(network_marker)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _handoff_validator_source(),
            str(handoff_path),
            str(CODE_MANIFEST),
            str(WRAPPER),
            str(smoke_path),
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert not ee_marker.exists(), "handoff validation imported Earth Engine"
    assert not network_marker.exists(), "handoff validation attempted network access"
    return result


def _run_snapshot_validator(
    tmp_path: Path,
    *,
    qc_value: dict[str, object] | None = None,
    manifest_value: dict[str, object] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run only the embedded offline validator, never the host wrapper."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    if qc_value is None:
        qc_value = json.loads(SNAPSHOT_QC.read_text(encoding="utf-8"))
    if manifest_value is None:
        manifest_value = yaml.safe_load(SNAPSHOT_MANIFEST.read_text(encoding="utf-8"))
    qc_path = tmp_path / "snapshot_qc.json"
    manifest_path = tmp_path / "snapshot_manifest.yaml"
    qc_path.write_text(json.dumps(qc_value), encoding="utf-8")
    manifest_path.write_text(yaml.safe_dump(manifest_value), encoding="utf-8")

    # If the validator ever starts importing Earth Engine, this local import
    # guard records it and fails before any initialization or network action.
    import_guard = tmp_path / "import_guard"
    import_guard.mkdir()
    import_marker = tmp_path / "earth_engine_imported"
    (import_guard / "ee.py").write_text(
        "from pathlib import Path\n"
        "import os\n"
        "Path(os.environ['EE_IMPORT_MARKER']).write_text('imported')\n"
        "raise RuntimeError('EARTH_ENGINE_IMPORT_PROHIBITED_IN_OFFLINE_TEST')\n",
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(import_guard)
    environment["EE_IMPORT_MARKER"] = str(import_marker)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _snapshot_validator_source(),
            str(qc_path),
            str(manifest_path),
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert not import_marker.exists(), "snapshot validation imported Earth Engine"
    return result


def _current_snapshot_values() -> tuple[dict[str, object], dict[str, object]]:
    qc_value = json.loads(SNAPSHOT_QC.read_text(encoding="utf-8"))
    manifest_value = yaml.safe_load(SNAPSHOT_MANIFEST.read_text(encoding="utf-8"))
    assert isinstance(qc_value, dict)
    assert isinstance(manifest_value, dict)
    return qc_value, manifest_value


def _offline_guard_environment(tmp_path: Path) -> tuple[dict[str, str], Path, Path]:
    import_guard = tmp_path / "offline_import_guard"
    import_guard.mkdir(exist_ok=True)
    ee_marker = tmp_path / "earth_engine_imported"
    network_marker = tmp_path / "network_attempted"
    (import_guard / "ee.py").write_text(
        "from pathlib import Path\n"
        "import os\n"
        "Path(os.environ['EE_IMPORT_MARKER']).write_text('imported')\n"
        "raise RuntimeError('EARTH_ENGINE_IMPORT_PROHIBITED_IN_OFFLINE_TEST')\n",
        encoding="utf-8",
    )
    (import_guard / "sitecustomize.py").write_text(
        "from pathlib import Path\n"
        "import os\n"
        "import socket\n"
        "def blocked(*args, **kwargs):\n"
        "    Path(os.environ['NETWORK_MARKER']).write_text('attempted')\n"
        "    raise RuntimeError('NETWORK_PROHIBITED_IN_OFFLINE_TEST')\n"
        "socket.getaddrinfo = blocked\n"
        "socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(import_guard)
    environment["EE_IMPORT_MARKER"] = str(ee_marker)
    environment["NETWORK_MARKER"] = str(network_marker)
    return environment, ee_marker, network_marker


def _run_rerun_state_validator(
    tmp_path: Path,
    *,
    output_exists: bool = False,
    task_statuses: tuple[str, ...] = ("FAILED",),
) -> subprocess.CompletedProcess[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    output_path = tmp_path / "authorized_water_mask.tif"
    if output_exists:
        output_path.write_bytes(b"existing-output")
    task_log = tmp_path / "earth_engine_tasks.csv"
    task_log.write_text(
        "internal_job_id,status\n"
        + "".join(
            f"{AUTHORIZED_JOB_ID},{status}\n" for status in task_statuses
        ),
        encoding="utf-8",
    )
    environment, ee_marker, network_marker = _offline_guard_environment(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _rerun_state_validator_source(),
            str(output_path),
            str(task_log),
            AUTHORIZED_JOB_ID,
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert not ee_marker.exists(), "rerun-state gate imported Earth Engine"
    assert not network_marker.exists(), "rerun-state gate attempted network access"
    return result


def _execution_fixture(
    tmp_path: Path,
    *,
    all_nodata: bool = False,
) -> tuple[Path, Path, dict[str, object]]:
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    repository_root = tmp_path / "repository"
    output_path = repository_root / AUTHORIZED_OUTPUT_PATH
    output_path.parent.mkdir(parents=True)
    values = np.full((32, 32), 255 if all_nodata else 0, dtype=np.uint8)
    if not all_nodata:
        values[0, 0] = 1
        values[-1, -1] = 255
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        width=32,
        height=32,
        count=1,
        dtype="uint8",
        crs="EPSG:32636",
        transform=from_origin(450000, 1730000, 10, 10),
        nodata=255,
        tiled=True,
        blockxsize=16,
        blockysize=16,
        compress="DEFLATE",
    ) as dataset:
        dataset.write(values, 1)
    checksum = _sha256(output_path.read_bytes())
    class_values = sorted(int(item) for item in set(values.ravel()))
    valid_count = int((values != 255).sum())
    water_count = int((values == 1).sum())
    nodata_count = int((values == 255).sum())
    raster_qc = {
        "overall_status": "PASS",
        "file_opens": True,
        "crs": "EPSG:32636",
        "resolution": [10.0, 10.0],
        "band_count": 1,
        "dtype": "uint8",
        "nodata": 255,
        "class_values": class_values,
        "valid_classes": [0, 1, 255],
        "valid_pixel_count": valid_count,
        "water_pixel_count": water_count,
        "nodata_pixel_count": nodata_count,
        "valid_pixels_exist": valid_count > 0,
        "not_all_nodata": valid_count > 0,
        "water_pixel_count_le_valid_pixel_count": water_count <= valid_count,
        "water_within_valid": water_count <= valid_count,
        "bounds_intersect_approved_aoi": True,
        "bounds_cover_approved_aoi": True,
        "driver": "GTiff",
        "is_tiled": True,
    }
    area_qc = {
        "overall_status": "PASS",
        "area_method": "EE_PIXEL_AREA_SUM",
        "analysis_crs": "EPSG:32636",
        "analysis_scale_m": 10,
        "valid_area_km2": 0.0255,
        "water_surface_area_km2": 0.0001,
        "water_area_le_valid_area": True,
        "processing_version": "rr_khartoum_area_pilot_v4",
    }
    download = {
        **copy.deepcopy(AUTHORIZED_ARTIFACT),
        "period": "2026_06",
        "output_path": AUTHORIZED_OUTPUT_PATH,
        "checksum": checksum,
        "final_bytes": output_path.stat().st_size,
        "raster_qc": raster_qc,
        "first_output_area_qc": area_qc,
        "processing_version": "rr_khartoum_area_pilot_v4",
    }
    orbit = {
        "orbitProperties_pass": "ASCENDING",
        "relativeOrbitNumber_start": 72,
        "scene_count": 1,
        "scene_count_by_period": {"2026_06": 1},
    }
    record = {
        "system:index": "S1A_IW_GRDH_1SDV_TEST",
        "system:time_start": int(
            datetime(2026, 6, 15, tzinfo=timezone.utc).timestamp() * 1000
        ),
        "orbitProperties_pass": "ASCENDING",
        "relativeOrbitNumber_start": 72,
        "instrumentMode": "IW",
        "resolution_meters": 10,
        "transmitterReceiverPolarisation": ["VV", "VH"],
    }
    report: dict[str, object] = {
        "status": "PILOT_EXECUTION_COMPLETE_PENDING_QC_REVIEW",
        "processing_version": "rr_khartoum_area_pilot_v4",
        "execution_phase": "JUNE_2026_FIRST_OUTPUT",
        "study_aoi_id": "khartoum_confluence",
        "periods": ["2026_06"],
        "downloads": [download],
        "qc_previews": [],
        "earth_engine_export_tasks_submitted": 0,
        "production_database_modified_by_pilot": False,
        "next_gate": "STOP_FOR_FIRST_OUTPUT_QC",
        "selected_s1_orbit": orbit,
        "s1_inventory": {"2026_06": [record]},
        "first_output_area_qc": area_qc,
        "canary_runtime_gate": {
            "status": "PASSED",
            "first_internal_job_id": AUTHORIZED_JOB_ID,
            "output_path": AUTHORIZED_OUTPUT_PATH,
            "output_checksum": checksum,
            "raster_qc": raster_qc,
            "first_output_area_qc": area_qc,
        },
    }
    plan = {
        "event": "HOST_CANARY_EXECUTION_PLAN",
        "status": "READY_TO_EXECUTE",
        "study_aoi_id": "khartoum_confluence",
        "period": "2026-06",
        "execution_phase": "JUNE_2026_FIRST_OUTPUT",
        "task_count": 1,
        "tasks": [copy.deepcopy(AUTHORIZED_ARTIFACT)],
        "raw_scene_export": False,
        "next_period_enabled": False,
    }
    raw_path = tmp_path / "execution.jsonstream"
    raw_path.write_text(
        json.dumps(plan, separators=(",", ":"))
        + "\n"
        + json.dumps(report, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    return raw_path, repository_root, report


def _run_execution_validator(
    tmp_path: Path,
    *,
    mutate_report=None,
    all_nodata: bool = False,
) -> subprocess.CompletedProcess[str]:
    raw_path, repository_root, report = _execution_fixture(
        tmp_path, all_nodata=all_nodata
    )
    if mutate_report is not None:
        mutate_report(report)
        documents = [json.loads(line) for line in raw_path.read_text().splitlines()]
        raw_path.write_text(
            json.dumps(documents[0], separators=(",", ":"))
            + "\n"
            + json.dumps(report, separators=(",", ":"))
            + "\n",
            encoding="utf-8",
        )
    summary = tmp_path / "execution_summary.json"
    environment, ee_marker, network_marker = _offline_guard_environment(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _execution_validator_source(),
            str(raw_path),
            str(summary),
            str(repository_root),
            AUTHORIZED_OUTPUT_PATH,
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert not ee_marker.exists(), "execution validation imported Earth Engine"
    assert not network_marker.exists(), "execution validation attempted network access"
    return result


def _run_post_validation_quarantine(
    tmp_path: Path,
    *,
    source_exists: bool,
    validation_status: int = 1,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "rasters" / "authorized_water_mask.tif"
    if source_exists:
        source.parent.mkdir(parents=True)
        source.write_bytes(b"invalid-final-raster-evidence")
    quarantine = tmp_path / "quarantine"
    environment, ee_marker, network_marker = _offline_guard_environment(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _post_validation_quarantine_source(),
            str(source),
            str(quarantine),
            AUTHORIZED_JOB_ID,
            str(validation_status),
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert not ee_marker.exists(), "quarantine imported Earth Engine"
    assert not network_marker.exists(), "quarantine attempted network access"
    return result, source, quarantine


def _assert_validator_error(
    result: subprocess.CompletedProcess[str], expected_error: str
) -> None:
    assert result.returncode != 0
    assert expected_error in result.stderr


def _set_nested(
    value: dict[str, object], path: tuple[str, ...], replacement: object
) -> None:
    current: dict[str, object] = value
    for key in path[:-1]:
        child = current[key]
        assert isinstance(child, dict)
        current = child
    current[path[-1]] = replacement


def test_wrapper_has_valid_bash_syntax() -> None:
    """Parse the wrapper without executing any of its commands."""
    result = subprocess.run(
        ["bash", "-n", str(WRAPPER)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert WRAPPER.stat().st_mode & stat.S_IXUSR


def test_embedded_python_validators_have_valid_syntax() -> None:
    blocks = re.findall(r"<<'PY'[^\n]*\n(.*?)\nPY(?:\n|$)", SCRIPT, flags=re.DOTALL)
    assert len(blocks) == 10
    for index, block in enumerate(blocks, start=1):
        compile(block, f"{WRAPPER.name}:python-heredoc-{index}", "exec")


def test_local_rerun_state_gate_accepts_only_absent_output_and_failed_history(
    tmp_path: Path,
) -> None:
    result = _run_rerun_state_validator(tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "status": "PASS",
        "internal_job_id": AUTHORIZED_JOB_ID,
        "final_output_absent": True,
        "blocking_task_rows": 0,
        "previous_task_status": "FAILED",
    }


def test_local_rerun_state_gate_rejects_an_existing_final_output(
    tmp_path: Path,
) -> None:
    result = _run_rerun_state_validator(tmp_path, output_exists=True)
    _assert_validator_error(result, "FIRST_OUTPUT_ALREADY_EXISTS")


@pytest.mark.parametrize("status", ["SUBMITTED", "RUNNING", "COMPLETED"])
def test_local_rerun_state_gate_rejects_blocking_task_states(
    tmp_path: Path, status: str,
) -> None:
    result = _run_rerun_state_validator(tmp_path, task_statuses=(status,))
    _assert_validator_error(
        result, f"FIRST_OUTPUT_TASK_STATE_BLOCKS_RERUN:{status}"
    )


def test_local_rerun_state_gate_rejects_duplicate_job_rows(tmp_path: Path) -> None:
    result = _run_rerun_state_validator(
        tmp_path, task_statuses=("FAILED", "VALIDATION_FAILED")
    )
    _assert_validator_error(result, "FIRST_OUTPUT_TASK_LOG_DUPLICATE_JOB_ROWS")


def test_local_rerun_state_gate_runs_before_any_earth_engine_step() -> None:
    rerun_gate = SCRIPT.index('run_logged "local_rerun_state_gate"')
    ee_import = SCRIPT.index('run_logged "python_import_check"')
    live_check = SCRIPT.index('run_logged "earth_engine_access_check"')
    assert rerun_gate < ee_import < live_check


def test_execution_result_validator_accepts_exact_first_output_offline(
    tmp_path: Path,
) -> None:
    result = _run_execution_validator(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "PASS"
    assert report["download_count"] == 1
    assert report["source_scene_count"] == 1
    assert report["raster_qc"]["valid_pixel_count"] > 0
    assert report["raster_qc"]["water_pixel_count"] <= report["raster_qc"]["valid_pixel_count"]


def test_execution_result_validator_rejects_all_nodata_raster(
    tmp_path: Path,
) -> None:
    result = _run_execution_validator(tmp_path, all_nodata=True)
    _assert_validator_error(result, "raster_valid_pixels")


@pytest.mark.parametrize(
    ("mutation", "failed_check"),
    [
        (
            lambda value: value["downloads"][0]["raster_qc"].update(
                {"dtype": "float32"}
            ),
            "raster_dtype",
        ),
        (
            lambda value: value["downloads"][0]["raster_qc"].update(
                {"overall_status": "FAIL"}
            ),
            "raster_overall_status",
        ),
        (
            lambda value: value["downloads"][0]["raster_qc"].update(
                {"valid_pixels_exist": False}
            ),
            "raster_valid_pixels",
        ),
        (
            lambda value: value["downloads"][0]["raster_qc"].update(
                {"water_pixel_count_le_valid_pixel_count": False}
            ),
            "raster_water_within_valid",
        ),
        (
            lambda value: value["downloads"][0].update({"checksum": "0" * 64}),
            "checksum",
        ),
        (
            lambda value: value.update({"s1_inventory": {"2026_06": []}}),
            "source_scene_lineage",
        ),
        (
            lambda value: value["selected_s1_orbit"].update(
                {"relativeOrbitNumber_start": 0}
            ),
            "orbit",
        ),
        (
            lambda value: value["first_output_area_qc"].update(
                {"valid_area_km2": 0.0}
            ),
            "valid_area",
        ),
        (
            lambda value: value["first_output_area_qc"].update(
                {"overall_status": "FAIL"}
            ),
            "area_overall_status",
        ),
        (
            lambda value: value["first_output_area_qc"].update(
                {"water_surface_area_km2": 1.0, "valid_area_km2": 0.5}
            ),
            "water_area",
        ),
        (
            lambda value: value["canary_runtime_gate"].update(
                {"status": "PENDING_FIRST_RASTER_QC"}
            ),
            "runtime_gate_status",
        ),
        (
            lambda value: value.update(
                {"processing_version": "rr_khartoum_area_pilot_v3"}
            ),
            "processing_version",
        ),
        (
            lambda value: value["downloads"][0].update(
                {"output_path": "outputs/river_recession/pilot/rasters/other.tif"}
            ),
            "authorized_path",
        ),
    ],
)
def test_execution_result_validator_fails_closed_on_gate_mismatch(
    tmp_path: Path, mutation, failed_check: str,
) -> None:
    result = _run_execution_validator(tmp_path, mutate_report=mutation)
    _assert_validator_error(result, failed_check)


def test_post_execution_validation_failure_quarantines_existing_output_offline(
    tmp_path: Path,
) -> None:
    result, source, quarantine = _run_post_validation_quarantine(
        tmp_path, source_exists=True, validation_status=7
    )
    assert result.returncode == 0, result.stderr
    assert not source.exists()
    rasters = list(quarantine.glob("*.post_execution_validation_failed.tif"))
    evidence_files = list(
        quarantine.glob("*.post_execution_validation_failed.tif.json")
    )
    assert len(rasters) == 1
    assert len(evidence_files) == 1
    assert rasters[0].read_bytes() == b"invalid-final-raster-evidence"
    evidence = json.loads(evidence_files[0].read_text(encoding="utf-8"))
    assert evidence["status"] == "QUARANTINED_POST_EXECUTION_VALIDATION_FAILURE"
    assert evidence["internal_job_id"] == AUTHORIZED_JOB_ID
    assert evidence["validation_error_type"] == "POST_EXECUTION_VALIDATION_FAILED"
    assert evidence["validation_error_message_sanitized"] == (
        "validate_execution_result returned nonzero exit status 7"
    )
    assert evidence["validation_exit_status"] == 7
    assert evidence["scientific_output_status"] == "INVALID_NOT_COMPLETED"
    assert evidence["automatic_retry_attempted"] is False
    assert evidence["sha256"] == _sha256(rasters[0].read_bytes())


def test_post_execution_validation_failure_creates_no_quarantine_without_output(
    tmp_path: Path,
) -> None:
    result, source, quarantine = _run_post_validation_quarantine(
        tmp_path, source_exists=False, validation_status=3
    )
    assert result.returncode == 0, result.stderr
    assert not source.exists()
    assert not quarantine.exists()
    assert json.loads(result.stdout) == {
        "status": "NO_FINAL_OUTPUT_TO_QUARANTINE",
        "internal_job_id": AUTHORIZED_JOB_ID,
        "validation_exit_status": 3,
    }


def test_wrapper_preserves_validation_exit_status_after_quarantine() -> None:
    validation_block = SCRIPT.split(
        "validation_status=0\nif run_logged",
        1,
    )[1]
    assert "validation_status=$?" in validation_block
    assert 'quarantine_post_execution_validation_failure "$validation_status"' in validation_block
    assert 'exit "$validation_status"' in validation_block
    assert "automatic retry" not in validation_block.lower()


def test_failed_executor_quarantines_any_final_and_preserves_executor_status() -> None:
    failure_block = SCRIPT.split(
        'if [[ "$execution_status" -ne 0 ]]; then',
        1,
    )[1].split("\nfi", 1)[0]
    assert (
        'quarantine_post_execution_validation_failure "$execution_status"'
        in failure_block
    )
    assert 'exit "$execution_status"' in failure_block
    assert "without retry" in failure_block


def test_snapshot_validator_uses_qc_and_authoritative_manifest() -> None:
    function = _snapshot_validator_source()
    assert '"$PYTHON" - "$SNAPSHOT_QC" "$SNAPSHOT_MANIFEST"' in SCRIPT
    validator = function
    assert "yaml.safe_load" in validator
    assert "import ee" not in validator
    assert "ee.Initialize" not in validator
    assert "ee.Authenticate" not in validator


def test_projection_contract_gate_runs_before_earth_engine_import_check() -> None:
    projection = SCRIPT.index('run_logged "projection_contract_check"')
    projection_validation = SCRIPT.index(
        'run_logged "projection_contract_validation"'
    )
    ee_import = SCRIPT.index('run_logged "python_import_check"')
    network = SCRIPT.index('run_logged "earth_engine_access_check"')
    assert projection < projection_validation < ee_import < network
    assert '"no_ee_import": value.get("earth_engine_imported") is False' in SCRIPT
    assert '"no_network": value.get("network_requests_attempted") == 0' in SCRIPT


def test_current_snapshot_qc_and_manifest_pass_offline(tmp_path: Path) -> None:
    result = _run_snapshot_validator(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report == {"status": "PASS", "reference_mode": "PINNED_SNAPSHOT"}


def test_missing_qc_snapshot_id_uses_authoritative_manifest_id(tmp_path: Path) -> None:
    qc_value, manifest_value = _current_snapshot_values()
    snapshot = qc_value["snapshot"]
    assert isinstance(snapshot, dict)
    snapshot.pop("snapshot_id", None)
    assert "snapshot_id" not in snapshot

    result = _run_snapshot_validator(
        tmp_path, qc_value=qc_value, manifest_value=manifest_value
    )
    assert result.returncode == 0, result.stderr


def test_wrong_manifest_snapshot_id_fails_closed(tmp_path: Path) -> None:
    qc_value, manifest_value = _current_snapshot_values()
    manifest_value["snapshot_id"] = "RR_SNAPSHOT_UNAPPROVED"

    result = _run_snapshot_validator(
        tmp_path, qc_value=qc_value, manifest_value=manifest_value
    )
    _assert_validator_error(result, "PINNED_SNAPSHOT_ID_MISMATCH")


def test_wrong_qc_snapshot_sha_fails_closed(tmp_path: Path) -> None:
    qc_value, manifest_value = _current_snapshot_values()
    snapshot = qc_value["snapshot"]
    assert isinstance(snapshot, dict)
    snapshot["sha256_second_pass"] = "0" * 64

    result = _run_snapshot_validator(
        tmp_path, qc_value=qc_value, manifest_value=manifest_value
    )
    _assert_validator_error(result, "PINNED_SNAPSHOT_CHECKSUM_MISMATCH")


def test_manifest_qc_snapshot_sha_mismatch_fails_closed(tmp_path: Path) -> None:
    qc_value, manifest_value = _current_snapshot_values()
    manifest_snapshot = manifest_value["snapshot"]
    assert isinstance(manifest_snapshot, dict)
    manifest_snapshot["sha256"] = "f" * 64

    result = _run_snapshot_validator(
        tmp_path, qc_value=qc_value, manifest_value=manifest_value
    )
    _assert_validator_error(
        result, "PINNED_SNAPSHOT_MANIFEST_QC_CHECKSUM_MISMATCH"
    )


def test_manifest_qc_snapshot_path_mismatch_fails_closed(tmp_path: Path) -> None:
    qc_value, manifest_value = _current_snapshot_values()
    manifest_snapshot = manifest_value["snapshot"]
    assert isinstance(manifest_snapshot, dict)
    manifest_snapshot["path"] = "outputs/river_recession/snapshots/wrong.sqlite"

    result = _run_snapshot_validator(
        tmp_path, qc_value=qc_value, manifest_value=manifest_value
    )
    _assert_validator_error(result, "PINNED_SNAPSHOT_PATH_MISMATCH")


def test_snapshot_gate_and_qc_status_remain_fail_closed(tmp_path: Path) -> None:
    qc_value, manifest_value = _current_snapshot_values()
    gate_closed = copy.deepcopy(qc_value)
    gate_closed["pilot_may_proceed"] = False
    result = _run_snapshot_validator(
        tmp_path / "gate", qc_value=gate_closed, manifest_value=manifest_value
    )
    _assert_validator_error(result, "PINNED_SNAPSHOT_GATE_NOT_PASSED")

    bad_status = copy.deepcopy(qc_value)
    bad_status["status"] = "FAILED"
    result = _run_snapshot_validator(
        tmp_path / "status", qc_value=bad_status, manifest_value=manifest_value
    )
    _assert_validator_error(result, "PINNED_SNAPSHOT_QC_STATUS_INVALID")

    bad_reference = copy.deepcopy(qc_value)
    bad_reference["reference_mode"] = "LIVE_PRODUCTION"
    result = _run_snapshot_validator(
        tmp_path / "reference",
        qc_value=bad_reference,
        manifest_value=manifest_value,
    )
    _assert_validator_error(result, "PINNED_SNAPSHOT_QC_STATUS_INVALID")


def test_exact_first_output_handoff_authorization_passes_offline(
    tmp_path: Path,
) -> None:
    result = _run_handoff_validator(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "PASS"
    assert all(report["checks"].values())


def test_old_pre_authorization_handoff_status_is_rejected(tmp_path: Path) -> None:
    value = _authorized_handoff_value()
    value["status"] = "AREA_CRS_REPAIR_PINNED_HOST_SMOKE_READY_CANARY_NOT_AUTHORIZED"
    result = _run_handoff_validator(tmp_path, handoff_value=value)
    _assert_validator_error(result, "HOST_HANDOFF_VALIDATION_FAILED:status")


def test_current_handoff_is_exactly_first_output_authorized(
    tmp_path: Path,
) -> None:
    value = yaml.safe_load(HANDOFF.read_text(encoding="utf-8"))
    assert value["status"] == AUTHORIZED_STATUS
    result = _run_handoff_validator(tmp_path, handoff_value=value)
    assert result.returncode == 0, result.stderr
    assert all(json.loads(result.stdout)["checks"].values())


def test_failed_projection_smoke_blocks_first_output(tmp_path: Path) -> None:
    smoke = json.loads(SMOKE_QC.read_text(encoding="utf-8"))
    smoke["overall_status"] = "FAIL"
    result = _run_handoff_validator(
        tmp_path, smoke_value=smoke, repin_smoke=True
    )
    _assert_validator_error(result, "smoke_status")


def test_projection_smoke_checksum_drift_blocks_first_output(
    tmp_path: Path,
) -> None:
    # Whitespace changes the evidence checksum without changing parsed values.
    changed_bytes = SMOKE_QC.read_bytes() + b" "
    result = _run_handoff_validator(tmp_path, smoke_bytes=changed_bytes)
    _assert_validator_error(result, "smoke_sha")


@pytest.mark.parametrize(
    ("path", "replacement", "failed_check"),
    [
        (("approved_attempt_scope", "approved_output_count"), 2, "approved_output_count"),
        (("execution", "rerun_authorized_after_nodata_repair"), False, "nodata_rerun_authorized"),
        (("execution", "automatic_task_retries"), 1, "no_task_retry"),
        (("approved_attempt_scope", "materialization_mode"), "EARTH_ENGINE_ASSET", "materialization_mode"),
        (("approved_attempt_scope", "automatic_retry"), True, "no_automatic_retry"),
        (
            (
                "approved_attempt_scope",
                "authorized_artifact",
                "internal_job_id",
            ),
            "different-job",
            "artifact",
        ),
        (
            ("approved_attempt_scope", "effective_materialization_concurrency"),
            2,
            "concurrency",
        ),
        (("approved_attempt_scope", "aoi"), "atbara_confluence", "aoi"),
        (
            ("approved_attempt_scope", "authorized_artifact", "sensor"),
            "Sentinel-2",
            "artifact",
        ),
        (
            ("approved_attempt_scope", "authorized_artifact", "crs"),
            "EPSG:4326",
            "artifact",
        ),
        (
            ("approved_attempt_scope", "authorized_artifact", "scale_m"),
            20,
            "artifact",
        ),
        (
            ("approved_attempt_scope", "authorized_artifact", "dtype"),
            "float32",
            "artifact",
        ),
        (
            ("approved_attempt_scope", "authorized_artifact", "nodata"),
            0,
            "artifact",
        ),
        (
            ("approved_attempt_scope", "authorized_artifact", "valid_classes"),
            [0, 1],
            "artifact",
        ),
        (
            ("approved_attempt_scope", "authorized_artifact", "encoding_method"),
            "MASKED_ZERO_FILL",
            "artifact",
        ),
        (
            ("approved_attempt_scope", "june_2025_execution"),
            "AUTHORIZED",
            "no_2025",
        ),
        (
            ("approved_attempt_scope", "automatic_phase_advance"),
            True,
            "no_auto_advance",
        ),
    ],
)
def test_handoff_scope_mutations_fail_closed_offline(
    tmp_path: Path,
    path: tuple[str, ...],
    replacement: object,
    failed_check: str,
) -> None:
    value = _authorized_handoff_value()
    _set_nested(value, path, replacement)
    result = _run_handoff_validator(tmp_path, handoff_value=value)
    _assert_validator_error(result, failed_check)


def test_wrapper_is_fail_closed_and_requires_explicit_canary_consent() -> None:
    assert SCRIPT.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in SCRIPT
    assert "umask 077" in SCRIPT
    assert '"$#" -ne 1 || "$1" != "--execute-canary"' in SCRIPT
    assert 'exit 64' in SCRIPT
    assert "set -x" not in SCRIPT


def test_wrapper_scope_is_exactly_the_approved_host_canary() -> None:
    assert 'EXPECTED_PROJECT_ID="gerd-498707"' in SCRIPT
    assert 'EXPECTED_AOI="khartoum_confluence"' in SCRIPT
    assert 'EXPECTED_PERIOD="2026-06"' in SCRIPT
    assert 'EXPECTED_PHASE="JUNE_2026_FIRST_OUTPUT"' in SCRIPT
    assert f'EXPECTED_INTERNAL_JOB_ID="{AUTHORIZED_JOB_ID}"' in SCRIPT
    assert 'EXPECTED_SNAPSHOT_ID="RR_SNAPSHOT_20260718_A"' in SCRIPT
    assert (
        'EXPECTED_SNAPSHOT_SHA256="'
        '00e048e881f209de50816a7363ad2e4a5132c70ce6e84fe769df60388d41889f"'
        in SCRIPT
    )
    assert SCRIPT.count('--canary-only') == 3  # feature gate, dry-run, execution
    assert SCRIPT.count('--no-next-period') == 3
    assert SCRIPT.count('--max-concurrent-exports 1') == 2
    assert not re.search(r"--execution-phase\s+(?:\"?\$?EXPECTED_)?JUNE_2025", SCRIPT)
    assert not re.search(
        r"--execution-phase\s+(?:\"?\$?EXPECTED_)?JUNE_2026_REMAINDER",
        SCRIPT,
    )


def test_wrapper_feature_gate_precedes_the_only_live_connection_check() -> None:
    feature_gate = SCRIPT.index('executor_help=')
    connection_check = SCRIPT.index('run_logged "earth_engine_access_check"')
    assert feature_gate < connection_check
    assert SCRIPT.count('run_logged "earth_engine_access_check"') == 1
    assert '--collection-id "COPERNICUS/S1_GRD"' in SCRIPT
    assert '--from-date "2026-06-01"' in SCRIPT
    assert '--to-date "2026-07-01"' in SCRIPT


def test_wrapper_has_no_retry_or_ad_hoc_network_commands() -> None:
    assert not re.search(r"(?m)^\s*(?:while|until)\b.*;\s*do\s*$", SCRIPT)
    assert not re.search(r"(?m)^\s*sleep\b", SCRIPT)
    assert not re.search(r"(?m)^\s*(?:curl|wget)\b", SCRIPT)
    assert "ee.Authenticate" not in SCRIPT
    assert "printenv" not in SCRIPT
    assert not re.search(r"(?m)^\s*env\b", SCRIPT)


def test_wrapper_preserves_external_command_exit_codes() -> None:
    assert 'return "$status"' in SCRIPT
    assert 'exit "$execution_status"' in SCRIPT
    assert 'fail "$label returned exit status $status"' not in SCRIPT


def test_dry_run_is_validated_and_printed_before_single_execution() -> None:
    dry_run = SCRIPT.index('run_logged "host_canary_dry_run"')
    plan_validation = SCRIPT.index('run_logged "validated_plan"')
    ee_import = SCRIPT.index('run_logged "python_import_check"')
    live_check = SCRIPT.index('run_logged "earth_engine_access_check"')
    execution = SCRIPT.index(
        'log_line "Executing exactly one authorized June-2026 Sentinel-1 first output'
    )
    assert dry_run < plan_validation < ee_import < live_check < execution
    assert SCRIPT.count("--- VALIDATED HOST CANARY PLAN ---") == 1
    assert len(re.findall(r"(?m)^\s+--execute \\\s*$", SCRIPT)) == 1
    assert '--period "$EXPECTED_PERIOD"' in SCRIPT
    assert '--execution-phase "$EXPECTED_PHASE"' in SCRIPT


def test_checksum_and_snapshot_gates_surround_execution() -> None:
    assert '"$SCRIPT_PATH"' in SCRIPT.split("readonly -a CRITICAL_INPUTS=(", 1)[1]
    assert 'write_checksums "$CHECKSUMS_BEFORE"' in SCRIPT
    assert 'write_checksums "$CHECKSUMS_PREFLIGHT"' in SCRIPT
    assert 'write_checksums "$CHECKSUMS_AFTER"' in SCRIPT
    assert SCRIPT.count('cmp -s -- "$CHECKSUMS_BEFORE"') == 2
    assert 'run_logged "approval_validation"' in SCRIPT
    assert 'run_logged "host_handoff_validation"' in SCRIPT
    assert 'run_logged "python_import_check"' in SCRIPT
    assert 'run_logged "code_manifest_check"' in SCRIPT
    assert 'run_logged "snapshot_integrity_check"' in SCRIPT
    critical_inputs = SCRIPT.split("readonly -a CRITICAL_INPUTS=(", 1)[1]
    assert '"$SMOKE_QC"' in critical_inputs
    assert '"$HANDOFF"' in critical_inputs
    assert SCRIPT.index('run_logged "snapshot_qc_validation"') < SCRIPT.index(
        'run_logged "earth_engine_access_check"'
    )
    assert SCRIPT.index('run_logged "snapshot_qc_validation"') < SCRIPT.index(
        'run_logged "python_import_check"'
    ) < SCRIPT.index('run_logged "earth_engine_access_check"')


def test_wrapper_is_in_the_code_manifest_input_set() -> None:
    manager = MANIFEST_MANAGER.read_text(encoding="utf-8")
    assert '"run_khartoum_2026_canary_host.sh"' in manager
    assert '("host_manual_execution_wrapper", host_wrapper)' in manager


def test_logging_is_run_scoped_and_sanitized() -> None:
    assert 'host_runs/$RUN_ID' in SCRIPT
    assert 'chmod 700 -- "$RUN_DIR"' in SCRIPT
    assert 'chmod 600 -- "$HOST_LOG"' in SCRIPT
    assert "[REDACTED]" in SCRIPT
    assert "[REDACTED_URL]" in SCRIPT
    assert "[REDACTED_CREDENTIAL_PATH]" in SCRIPT
    assert "[REDACTED_TOKEN]" in SCRIPT
    assert 'trap cleanup EXIT HUP INT TERM' in SCRIPT
    assert '> "$execution_stdout" 2> "$execution_stderr"' in SCRIPT
    assert 'sanitize_file "host_canary_execution_stdout"' in SCRIPT
    assert 'sanitize_file "host_canary_execution_stderr"' in SCRIPT


def test_execution_stops_at_qc_without_automatic_next_period() -> None:
    execution_block = SCRIPT.split('execution_stdout="$(mktemp', 1)[1]
    assert '--canary-only' in execution_block
    assert '--no-next-period' in execution_block
    assert '--max-concurrent-exports 1' in execution_block
    assert '--execution-phase "$EXPECTED_PHASE"' in execution_block
    assert 'write_checksums "$CHECKSUMS_AFTER"' in execution_block
    assert "first output stopped for QC" in execution_block
    assert "no remainder or June-2025 action was invoked" in execution_block


def test_execution_validator_requires_plan_event_then_final_report() -> None:
    assert "decoder = json.JSONDecoder()" in SCRIPT
    assert "if len(documents) != 2:" in SCRIPT
    assert 'execution_plan.get("event") == "HOST_CANARY_EXECUTION_PLAN"' in SCRIPT
    assert 'execution_plan.get("task_count") == 1' in SCRIPT
    assert (
        'execution_plan.get("execution_phase") == "JUNE_2026_FIRST_OUTPUT"'
        in SCRIPT
    )
    assert AUTHORIZED_JOB_ID in SCRIPT
    assert 'execution_plan.get("next_period_enabled") is False' in SCRIPT
    assert (
        'value.get("next_gate") == '
        '"STOP_FOR_FIRST_OUTPUT_QC"'
        in SCRIPT
    )
    assert 'value.get("qc_previews") == []' in SCRIPT
