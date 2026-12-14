from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.update import manzala_scheduler
from core.update.manzala_health import build_manzala_health
from core.update.manzala_scheduler import (
    CommandResult,
    SchedulerPaths,
    atomic_write_json,
    classify_failure,
    retain_scheduler_logs,
    run_scheduler_cycle,
)

ROOT = Path(__file__).resolve().parents[1]


def _paths(tmp_path: Path) -> SchedulerPaths:
    root = tmp_path / "repo"
    python = root / ".venv" / "bin" / "python"
    database = root / "data" / "inwo_observatory.sqlite"
    config = root / "config" / "northern_lakes.yaml"
    for path in (python, database, config):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return SchedulerPaths(
        root=root,
        python=python,
        database=database,
        lakes_config=config,
        status=root / "outputs" / "data_health" / "manzala_scheduler_status.json",
        log_path=root / "outputs" / "logs" / "daily" / "manzala_daily_test.log",
    )


def _environment(tmp_path: Path) -> dict[str, str]:
    secret = tmp_path / "client.json"
    token = tmp_path / "token.json"
    secret.write_text("{}")
    token.write_text("{}")
    return {
        "PATH": os.environ["PATH"],
        "GEE_PROJECT_ID": "gerd-498707",
        "INWO_DRIVE_CLIENT_SECRET": str(secret),
        "INWO_DRIVE_TOKEN": str(token),
    }


def _lake(*, enabled: bool = True):
    status = "DAILY_INCREMENTAL_ENABLED" if enabled else "DISABLED"
    return SimpleNamespace(
        lake_id="manzala",
        update={
            "production_activation_status": status,
            "production_activation": {
                "status": status,
                "cutover_date": "2026-08-01",
                "process_pre_cutover_backlog": False,
            },
        },
        daily_processing_enabled=enabled,
    )


def _success(*, overall: str = "HEALTHY_WITH_EXPECTED_SOURCE_LAGS") -> CommandResult:
    document = {
        "daily_run_id": "daily-test",
        "status": "SUCCESS",
        "datasets": [
            {
                "dataset_id": "lake_imerg_rainfall",
                "status": "SKIPPED_UNCHANGED",
                "inserted": 0,
                "revised": 0,
                "outputs_recomputed": 0,
                "backlog_pending": 4,
            }
        ],
        "health": {"overall_status": overall},
        "publication": {"publication_status": "PUBLISHED"},
    }
    return CommandResult(0, json.dumps(document), document)


def _valid_verification() -> CommandResult:
    document = {
        "valid": True,
        "integrity_check": "ok",
        "quick_check": "ok",
        "foreign_key_errors": [],
        "pending_migrations": [],
        "production_schema_version": 8,
        "target_schema_version": 8,
    }
    return CommandResult(0, json.dumps(document), document)


class Results:
    def __init__(self, *items: CommandResult):
        self.items = list(items)
        self.commands = []

    def __call__(self, command, *, cwd, environment):
        self.commands.append((tuple(command), cwd, dict(environment)))
        return self.items.pop(0)


def test_scoped_scheduler_accepts_expected_provider_lag_and_backlog(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    environment = _environment(tmp_path)
    monkeypatch.setattr(manzala_scheduler, "load_lakes", lambda *args, **kwargs: (_lake(),))
    runner = Results(_success(), _valid_verification())

    assert run_scheduler_cycle(paths, environment=environment, command_runner=runner) == 0
    assert runner.commands[0][0] == (
        str(paths.python),
        "scripts/update_inwo_daily.py",
        "--run",
        "--lake",
        "manzala",
    )
    assert "--include-backlog" not in runner.commands[0][0]
    assert runner.commands[1][0][-3:] == ("--verify", "--lake", "manzala")
    status = json.loads(paths.status.read_text())
    assert status["run_status"] == "SUCCESS"
    assert status["overall_status"] == "HEALTHY_WITH_EXPECTED_SOURCE_LAGS"
    assert status["publication_status"] == "PUBLISHED"
    assert status["verification_valid"] is True
    assert status["exit_code"] == 0


def test_transient_failures_retry_at_15_and_60_minutes(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    environment = _environment(tmp_path)
    monkeypatch.setattr(manzala_scheduler, "load_lakes", lambda *args, **kwargs: (_lake(),))
    failed = CommandResult(2, "HTTP 503 Service Unavailable", {"status": "FAILED"})
    runner = Results(failed, failed, _success(), _valid_verification())
    sleeps = []

    assert run_scheduler_cycle(
        paths,
        environment=environment,
        command_runner=runner,
        sleeper=sleeps.append,
    ) == 0
    assert sleeps == [900, 3600]
    assert len(runner.commands) == 4
    assert json.loads(paths.status.read_text())["attempt"] == 3


def test_retry_stops_after_three_attempts(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    environment = _environment(tmp_path)
    monkeypatch.setattr(manzala_scheduler, "load_lakes", lambda *args, **kwargs: (_lake(),))
    failed = CommandResult(2, "HTTP 503 Service Unavailable", {"status": "FAILED"})
    runner = Results(failed, failed, failed)
    sleeps = []

    assert run_scheduler_cycle(
        paths,
        environment=environment,
        command_runner=runner,
        sleeper=sleeps.append,
    ) == 2
    assert sleeps == [900, 3600]
    assert json.loads(paths.status.read_text())["run_status"] == "FAILED"


def test_scientific_contract_failure_is_not_retried(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    environment = _environment(tmp_path)
    monkeypatch.setattr(manzala_scheduler, "load_lakes", lambda *args, **kwargs: (_lake(),))
    failed = CommandResult(
        2,
        "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION",
        {"status": "FAILED", "error": "scientific contract invalid"},
    )
    runner = Results(failed)

    assert run_scheduler_cycle(paths, environment=environment, command_runner=runner) == 2
    assert len(runner.commands) == 1
    assert json.loads(paths.status.read_text())["run_status"] == "MANUAL_INTERVENTION_REQUIRED"


def test_post_run_verification_failure_exits_nonzero(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    environment = _environment(tmp_path)
    monkeypatch.setattr(manzala_scheduler, "load_lakes", lambda *args, **kwargs: (_lake(),))
    invalid = _valid_verification().document
    invalid["foreign_key_errors"] = [{"table": "bad"}]
    runner = Results(_success(), CommandResult(0, json.dumps(invalid), invalid))

    assert run_scheduler_cycle(paths, environment=environment, command_runner=runner) == 2
    status = json.loads(paths.status.read_text())
    assert status["run_status"] == "POST_RUN_VERIFICATION_FAILED"
    assert status["verification_valid"] is False


def test_production_disabled_gate_skips_all_commands(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    environment = _environment(tmp_path)
    monkeypatch.setattr(manzala_scheduler, "load_lakes", lambda *args, **kwargs: (_lake(enabled=False),))
    runner = Results()

    assert run_scheduler_cycle(paths, environment=environment, command_runner=runner) == 0
    assert runner.commands == []
    assert json.loads(paths.status.read_text())["run_status"] == "SKIPPED_PRODUCTION_DISABLED"


def test_missing_drive_path_fails_preflight_without_printing_credentials(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    environment = _environment(tmp_path)
    Path(environment["INWO_DRIVE_TOKEN"]).unlink()
    monkeypatch.setattr(manzala_scheduler, "load_lakes", lambda *args, **kwargs: (_lake(),))
    runner = Results()

    assert run_scheduler_cycle(paths, environment=environment, command_runner=runner) == 2
    status_text = paths.status.read_text()
    assert runner.commands == []
    assert "token.json" not in status_text
    assert "INWO_DRIVE_TOKEN" in status_text


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("HTTP 429 from Earth Engine", "RETRYABLE"),
        ("Temporary failure in name resolution", "RETRYABLE"),
        ("provider timed out", "RETRYABLE"),
        ("boundary checksum mismatch", "MANUAL_INTERVENTION_REQUIRED"),
        ("raster validation failed", "MANUAL_INTERVENTION_REQUIRED"),
    ],
)
def test_retryable_and_nonretryable_classification(message, expected):
    assert classify_failure(message) == expected


def test_status_json_write_is_atomic(tmp_path):
    path = tmp_path / "status.json"
    atomic_write_json(path, {"status": "HEALTHY"})
    assert json.loads(path.read_text()) == {"status": "HEALTHY"}
    assert list(tmp_path.glob(".*.tmp")) == []


def test_log_retention_keeps_at_least_30_and_removes_only_old_logs(tmp_path):
    now = datetime.now(timezone.utc).timestamp()
    logs = []
    for index in range(35):
        path = tmp_path / f"manzala_daily_{index:02d}.log"
        path.write_text("log")
        age_days = 100 if index < 5 else index
        os.utime(path, (now - age_days * 86400, now - age_days * 86400))
        logs.append(path)
    unrelated = tmp_path / "scientific.tif"
    unrelated.write_text("data")

    removed = retain_scheduler_logs(tmp_path, keep_minimum=30, retention_days=90)
    assert len(removed) == 5
    assert len(list(tmp_path.glob("manzala_daily_*.log"))) == 30
    assert unrelated.exists()


def test_wrapper_flock_prevents_concurrent_execution(tmp_path):
    lock = tmp_path / "scheduler.lock"
    log_dir = tmp_path / "logs"
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_manzala_daily_production.sh")],
            cwd=ROOT,
            env={
                **os.environ,
                "INWO_MANZALA_LOCK_PATH": str(lock),
                "INWO_MANZALA_LOG_DIR": str(log_dir),
            },
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    assert result.returncode == 0
    assert "ALREADY_RUNNING" in result.stdout


def test_wrapper_and_units_are_strictly_manzala_scoped():
    wrapper = (ROOT / "scripts" / "run_manzala_daily_production.sh").read_text()
    controller = (ROOT / "core" / "update" / "manzala_scheduler.py").read_text()
    service = (ROOT / "deploy" / "systemd" / "inwo-manzala-daily.service").read_text()
    timer = (ROOT / "deploy" / "systemd" / "inwo-manzala-daily.timer").read_text()
    assert "set -Eeuo pipefail" in wrapper
    assert "--run\", \"--lake\", \"manzala" in controller
    assert "--include-backlog" not in controller
    assert "Restart=always" not in service
    assert "EnvironmentFile=/home/elgabry/software/GERD2/config/inwo-production.env" in service
    assert "OnCalendar=*-*-* 06:00:00" in timer
    assert "Persistent=true" in timer


def test_basin_service_excludes_lake_scope_and_uses_repository_environment():
    service = (ROOT / "deploy" / "systemd" / "inwo-incremental-update.service").read_text()
    installer = (ROOT / "scripts" / "install_inwo_incremental_systemd.sh").read_text()

    assert ".venv/bin/python scripts/update_inwo_daily.py --run --scope basin" in service
    assert "User=elgabry" in service
    assert "systemd-analyze verify" in installer
    assert 'systemctl enable "${TIMER_NAME}"' in installer


def _health_database(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """CREATE TABLE daily_update_run(
                 daily_run_id TEXT,started_at TEXT,completed_at TEXT,status TEXT,scheduler TEXT
               );
               CREATE TABLE dataset_update_run(daily_run_id TEXT,dataset_id TEXT);
               CREATE TABLE lake_observation(
                 lake_id TEXT,source_dataset TEXT,observation_time TEXT,is_current INTEGER
               );
               CREATE TABLE lake_processing_run(
                 lake_id TEXT,dataset_id TEXT,period_start TEXT,status TEXT,
                 completed_at TEXT,daily_run_id TEXT
               );
               INSERT INTO daily_update_run VALUES(
                 'daily-test','2026-08-10T06:00:00Z','2026-08-10T06:10:00Z','SUCCESS','systemd'
               );
               INSERT INTO dataset_update_run VALUES('daily-test','lake_sentinel1_water_extent');
               INSERT INTO lake_observation VALUES(
                 'manzala','COPERNICUS/S1_GRD','2026-08-01T00:00:00Z',1
               );
               INSERT INTO lake_observation VALUES(
                 'manzala','COPERNICUS/S2_SR_HARMONIZED','2026-08-01T00:00:00Z',1
               );
               INSERT INTO lake_processing_run VALUES(
                 'manzala','sentinel1','2026-08','COMPLETED','2026-08-10T06:05:00Z','daily-test'
               );"""
        )


def _write_health_files(tmp_path: Path, *, overall: str, imerg: str, backlog: int = 0):
    daily = tmp_path / "daily.json"
    scheduler = tmp_path / "scheduler.json"
    verification = {
        "valid": True,
        "integrity_check": "ok",
        "quick_check": "ok",
        "foreign_key_errors": [],
    }
    daily.write_text(json.dumps({
        "daily_run_id": "daily-test",
        "daily_run_status": "SUCCESS",
        "overall_status": overall,
        "verification": verification,
        "stale_datasets": [],
        "datasets": [
            {"dataset_id": "lake_era5_context", "freshness_status": "CURRENT"},
            {"dataset_id": "lake_imerg_rainfall", "freshness_status": imerg},
            {"dataset_id": "lake_jrc_reference", "freshness_status": "CURRENT"},
            {
                "dataset_id": "lake_sentinel1_water_extent",
                "freshness_status": "CURRENT",
                "backlog_pending_records": backlog,
            },
        ],
    }))
    scheduler.write_text(json.dumps({
        "run_status": "SUCCESS",
        "completed_at": "2026-08-10T06:10:00Z",
        "daily_run_id": "daily-test",
    }))
    return daily, scheduler


def test_health_expected_lag_and_backlog_exit_success(tmp_path):
    database = tmp_path / "db.sqlite"
    _health_database(database)
    daily, scheduler = _write_health_files(
        tmp_path,
        overall="HEALTHY_WITH_EXPECTED_SOURCE_LAGS",
        imerg="EXPECTED_PROVIDER_LAG",
        backlog=17,
    )
    report, exit_code = build_manzala_health(
        daily_health_path=daily,
        scheduler_status_path=scheduler,
        database=database,
        now=datetime(2026, 8, 10, 7, tzinfo=timezone.utc),
        next_run_provider=lambda: "Tue 2026-08-11 06:00:00 EEST",
    )
    assert exit_code == 0
    assert report["status"] == "HEALTHY_WITH_EXPECTED_SOURCE_LAGS"
    assert report["backlog_total"] == 17
    assert report["scheduler_next_run"] is not None


def test_health_stale_source_returns_warning(tmp_path):
    database = tmp_path / "db.sqlite"
    _health_database(database)
    daily, scheduler = _write_health_files(tmp_path, overall="STALE_DATA", imerg="CURRENT")
    document = json.loads(daily.read_text())
    document["stale_datasets"] = ["lake_sentinel2_condition"]
    daily.write_text(json.dumps(document))
    report, exit_code = build_manzala_health(
        daily_health_path=daily,
        scheduler_status_path=scheduler,
        database=database,
        now=datetime(2026, 8, 10, 7, tzinfo=timezone.utc),
        next_run_provider=lambda: None,
    )
    assert (report["status"], exit_code) == ("STALE", 1)
