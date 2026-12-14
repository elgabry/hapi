"""Read-only operational health summary for scheduled Lake Manzala updates."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

HEALTHY_STATES = {"HEALTHY", "HEALTHY_WITH_EXPECTED_SOURCE_LAGS", "BACKLOG_PENDING"}
FAILURE_STATES = {"FAILED", "POST_RUN_VERIFICATION_FAILED", "MANUAL_INTERVENTION_REQUIRED"}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _scheduler_next_run() -> str | None:
    try:
        result = subprocess.run(
            [
                "systemctl",
                "show",
                "inwo-manzala-daily.timer",
                "--property=NextElapseUSecRealtime",
                "--value",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None


def _database_state(database: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "last_successful_run": None,
        "latest_s1_observation": None,
        "latest_s2_observation": None,
        "latest_processing_runs": {},
    }
    if not database.is_file():
        return result
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """SELECT r.daily_run_id,r.started_at,r.completed_at,r.status,r.scheduler
               FROM daily_update_run r
               WHERE r.status IN ('SUCCESS','SUCCESS_WITH_WARNINGS')
                 AND EXISTS (
                   SELECT 1 FROM dataset_update_run d
                   WHERE d.daily_run_id=r.daily_run_id AND d.dataset_id LIKE 'lake_%'
                 )
               ORDER BY r.completed_at DESC LIMIT 1"""
        ).fetchone()
        result["last_successful_run"] = dict(row) if row else None
        for key, source in (
            ("latest_s1_observation", "COPERNICUS/S1_GRD"),
            ("latest_s2_observation", "COPERNICUS/S2_SR_HARMONIZED"),
        ):
            value = conn.execute(
                """SELECT MAX(observation_time) FROM lake_observation
                   WHERE lake_id='manzala' AND source_dataset=? AND is_current=1""",
                (source,),
            ).fetchone()[0]
            result[key] = value
        rows = conn.execute(
            """SELECT p.dataset_id,p.period_start,p.status,p.completed_at,p.daily_run_id
               FROM lake_processing_run p
               JOIN (
                 SELECT dataset_id,MAX(completed_at) completed_at
                 FROM lake_processing_run WHERE lake_id='manzala' GROUP BY dataset_id
               ) latest ON latest.dataset_id=p.dataset_id AND latest.completed_at=p.completed_at
               WHERE p.lake_id='manzala' ORDER BY p.dataset_id"""
        ).fetchall()
        result["latest_processing_runs"] = {row["dataset_id"]: dict(row) for row in rows}
    return result


def build_manzala_health(
    *,
    daily_health_path: Path,
    scheduler_status_path: Path,
    database: Path,
    now: datetime | None = None,
    next_run_provider: Callable[[], str | None] = _scheduler_next_run,
    stale_hours: float | None = None,
) -> tuple[dict[str, Any], int]:
    """Return the summarized state and its documented process exit code."""
    now = now or datetime.now(timezone.utc)
    stale_limit = float(stale_hours or os.getenv("INWO_MANZALA_SCHEDULER_STALE_HOURS", "36"))
    daily = _read_json(daily_health_path)
    scheduler = _read_json(scheduler_status_path)
    database_state = _database_state(database)
    datasets = {
        item.get("dataset_id"): item
        for item in (daily or {}).get("datasets", [])
        if isinstance(item, dict) and item.get("dataset_id")
    }
    backlog = {
        dataset_id: int(item.get("backlog_pending_records") or 0)
        for dataset_id, item in datasets.items()
        if int(item.get("backlog_pending_records") or 0) > 0
    }
    scheduler_state = str((scheduler or {}).get("run_status") or "")
    daily_overall = str((daily or {}).get("overall_status") or "")
    verification = (daily or {}).get("verification") or {}
    state = "HEALTHY"
    exit_code = 0

    if scheduler_state in {"RUNNING", "RETRY_WAIT"}:
        running_since = _parse_time((scheduler or {}).get("started_at"))
        if running_since and (now - running_since.astimezone(timezone.utc)).total_seconds() > stale_limit * 3600:
            state, exit_code = "STALE", 1
        else:
            state = "RUNNING"
    elif scheduler_state == "MANUAL_INTERVENTION_REQUIRED":
        state, exit_code = "MANUAL_INTERVENTION_REQUIRED", 2
    elif scheduler_state in FAILURE_STATES:
        state, exit_code = "FAILED", 2
    elif daily is None or scheduler is None:
        state, exit_code = "STALE", 1
    elif verification.get("valid") is not True:
        state, exit_code = "FAILED", 2
    elif daily_overall in {"PIPELINE_FAILED", "PARTIAL_FAILURE"}:
        state, exit_code = "FAILED", 2
    elif daily_overall == "STALE_DATA" or (daily or {}).get("stale_datasets"):
        state, exit_code = "STALE", 1
    else:
        completed = _parse_time((scheduler or {}).get("completed_at"))
        if completed and (now - completed.astimezone(timezone.utc)).total_seconds() > stale_limit * 3600:
            state, exit_code = "STALE", 1
        elif any(item.get("freshness_status") == "EXPECTED_PROVIDER_LAG" for item in datasets.values()):
            state = "HEALTHY_WITH_EXPECTED_SOURCE_LAGS"
        elif backlog:
            state = "BACKLOG_PENDING"

    report = {
        "status": state,
        "checked_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scheduler_status": scheduler,
        "daily_run_id": (daily or {}).get("daily_run_id"),
        "daily_run_status": (daily or {}).get("daily_run_status"),
        "overall_data_health": daily_overall or None,
        "last_successful_run": database_state["last_successful_run"],
        "latest_s1_observation": database_state["latest_s1_observation"],
        "latest_s2_observation": database_state["latest_s2_observation"],
        "era5_freshness": (datasets.get("lake_era5_context") or {}).get("freshness_status"),
        "imerg_state": (datasets.get("lake_imerg_rainfall") or {}).get("freshness_status"),
        "jrc_state": (datasets.get("lake_jrc_reference") or {}).get("freshness_status"),
        "backlog_counts": backlog,
        "backlog_total": sum(backlog.values()),
        "database_verification_valid": verification.get("valid"),
        "database_integrity_check": verification.get("integrity_check"),
        "database_quick_check": verification.get("quick_check"),
        "database_foreign_key_errors": verification.get("foreign_key_errors"),
        "scheduler_next_run": next_run_provider(),
        "latest_processing_runs": database_state["latest_processing_runs"],
    }
    return report, exit_code
