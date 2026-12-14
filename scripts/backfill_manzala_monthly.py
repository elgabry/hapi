#!/usr/bin/env python
"""Backfill governed Lake Manzala monthly observations to the present.

The default historical contract publishes scalar observations only. It avoids
roughly one thousand redundant GeoTIFF downloads while preserving provider
scene identities, coverage QC, processing versions, and explicit no-data
months in ``lake_processing_run``.

Examples::

    python scripts/backfill_manzala_monthly.py --plan
    python scripts/backfill_manzala_monthly.py --run --max-months 12
    python scripts/backfill_manzala_monthly.py --dataset sentinel2 --plan
    python scripts/backfill_manzala_monthly.py --dataset sentinel2 --run
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analytics.lakes.processor import (  # noqa: E402
    PROCESSING_VERSIONS,
    prepare_processing_context,
    process_month,
)
from core.lakes.config import load_lakes  # noqa: E402

DEFAULT_DATABASE = ROOT / "data" / "inwo_observatory.sqlite"
DEFAULT_PROGRESS = ROOT / "outputs" / "data_health" / "manzala_historical_backfill.json"
SENTINEL2_PROGRESS = ROOT / "outputs" / "data_health" / "manzala_sentinel2_historical_backfill.json"
TERMINAL_STATUSES = {
    "COMPLETED",
    "NO_VALID_OBSERVATION",
    "SKIPPED_UNCHANGED",
    "UPSTREAM_DATA_NOT_AVAILABLE",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="report coverage and pending months without Earth Engine")
    mode.add_argument("--run", action="store_true", help="process pending months using Earth Engine")
    parser.add_argument("--dataset", choices=("landsat", "sentinel2"), default="landsat")
    parser.add_argument("--start-month", help="first month YYYY-MM; default is the governed dataset start")
    parser.add_argument(
        "--end-month",
        help="last month YYYY-MM; default is the current month (future 2026 months are not fabricated)",
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--progress", type=Path)
    parser.add_argument("--max-months", type=int, help="bounded number of pending months to attempt in this run")
    parser.add_argument(
        "--materialize-rasters",
        action="store_true",
        help="also download two rasters per month; scalar-only is the governed historical default",
    )
    parser.add_argument("--stop-on-error", action="store_true", help="stop at the first failed month")
    return parser


def _validate_month(value: str, option: str) -> str:
    try:
        parsed = datetime.strptime(value, "%Y-%m")
    except ValueError as exc:
        raise ValueError(f"{option} must be YYYY-MM") from exc
    normalized = parsed.strftime("%Y-%m")
    if normalized != value:
        raise ValueError(f"{option} must be zero-padded YYYY-MM")
    return normalized


def _shift_month(month: str, delta: int) -> str:
    year, number = map(int, month.split("-"))
    absolute = year * 12 + number - 1 + delta
    return f"{absolute // 12:04d}-{absolute % 12 + 1:02d}"


def _months(start: str, end: str) -> list[str]:
    result = []
    current = start
    while current <= end:
        result.append(current)
        current = _shift_month(current, 1)
    return result


def _load_progress(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"months": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"months": {}}
    if not isinstance(payload.get("months"), dict):
        payload["months"] = {}
    return payload


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _database_terminal_months(database: Path, geometry_checksum: str, dataset: str) -> set[str]:
    if not database.is_file():
        return set()
    variables = {
        "landsat": ("landsat_open_water_area_km2", "wst_mean_c"),
        "sentinel2": ("ndci", "aquatic_vegetation_candidate_area_km2"),
    }[dataset]
    with sqlite3.connect(database) as conn:
        observation_months = {
            str(row[0])
            for row in conn.execute(
                """SELECT substr(observation_time,1,7)
                   FROM lake_observation
                   WHERE lake_id='manzala' AND zone_id='WHOLE_LAKE' AND is_current=1
                     AND variable IN (?,?)
                     AND processing_version=? AND geometry_checksum=?
                   GROUP BY substr(observation_time,1,7)
                   HAVING COUNT(DISTINCT variable)=2""",
                (*variables, PROCESSING_VERSIONS[dataset], geometry_checksum),
            )
        }
        run_rows = conn.execute(
            """SELECT period_start,status,output_json FROM lake_processing_run
               WHERE lake_id='manzala' AND dataset_id=?
                 AND status IN ('UPSTREAM_DATA_NOT_AVAILABLE','NO_VALID_OBSERVATION')""",
            (dataset,),
        ).fetchall()
    for month, _status, output_json in run_rows:
        try:
            output = json.loads(output_json or "{}")
        except ValueError:
            continue
        if output.get("boundary_checksum") == geometry_checksum:
            observation_months.add(str(month)[:7])
    return observation_months


def _plan(args: argparse.Namespace) -> tuple[Any, dict[str, Any], list[str]]:
    lake = next((item for item in load_lakes() if item.lake_id == "manzala"), None)
    if lake is None:
        raise ValueError("Lake Manzala is not configured")
    if not lake.processing_ready:
        raise ValueError("Lake Manzala provisional monitoring boundary is not processing-ready")
    policy_key = "historical_monthly" if args.dataset == "landsat" else "historical_sentinel2_monthly"
    policy = lake.update.get(policy_key) or {}
    configured_start = str(policy.get("start_month") or lake.monitoring_start[args.dataset][:7])
    start = _validate_month(args.start_month or configured_start, "--start-month")
    end = _validate_month(
        args.end_month or datetime.now(timezone.utc).strftime("%Y-%m"),
        "--end-month",
    )
    current = datetime.now(timezone.utc).strftime("%Y-%m")
    if start < configured_start:
        raise ValueError(f"--start-month cannot precede the governed {args.dataset} start {configured_start}")
    if end > current:
        raise ValueError(f"--end-month cannot be later than the current month {current}")
    if start > end:
        raise ValueError("--start-month must not be after --end-month")
    if args.max_months is not None and args.max_months <= 0:
        raise ValueError("--max-months must be positive")

    args.progress = args.progress or (DEFAULT_PROGRESS if args.dataset == "landsat" else SENTINEL2_PROGRESS)
    progress = _load_progress(args.progress)
    completed_from_progress = {
        month
        for month, item in progress["months"].items()
        if isinstance(item, dict) and item.get("status") in TERMINAL_STATUSES
    }
    completed = completed_from_progress | _database_terminal_months(
        args.database,
        lake.geometry.approved_geometry_checksum or "",
        args.dataset,
    )
    requested = _months(start, end)
    pending = [month for month in requested if month not in completed]
    report = {
        "status": "PLAN_READY" if args.plan else "RUN_READY",
        "lake_id": lake.lake_id,
        "dataset": args.dataset,
        "start_month": start,
        "end_month": end,
        "expected_months": len(requested),
        "terminal_months": len(requested) - len(pending),
        "pending_months": len(pending),
        "first_pending_month": pending[0] if pending else None,
        "last_pending_month": pending[-1] if pending else None,
        "materialize_rasters": bool(args.materialize_rasters),
        "gap_policy": "EXPLICIT_NULL_NO_INTERPOLATION",
        "selection_method": (
            "BEST_AVAILABLE_VALID_OBSERVATION_BY_MONTH"
            if args.dataset == "landsat"
            else "MONTHLY_SENTINEL2_SOURCE_LEVEL_SWITCH_WITH_SEPARATE_PROVENANCE"
        ),
        "database": str(args.database),
        "progress_path": str(args.progress),
    }
    return lake, report, pending


def main() -> int:
    args = _parser().parse_args()
    try:
        lake, report, pending = _plan(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(json.dumps({"status": "VALIDATION_FAILED", "error": str(exc)}, indent=2))
        return 2
    if args.plan:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if not args.database.is_file():
        print(json.dumps({"status": "VALIDATION_FAILED", "error": f"database not found: {args.database}"}, indent=2))
        return 2

    attempted = pending[: args.max_months] if args.max_months else pending
    progress = _load_progress(args.progress)
    progress.update({key: value for key, value in report.items() if key != "status"})
    progress["run_started_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    progress["months"] = progress.get("months") or {}
    try:
        context = prepare_processing_context(lake)
    except Exception as exc:
        failure = {
            **report,
            "status": "PROVIDER_ACCESS_FAILED",
            "error": str(exc),
            "attempted_months": 0,
            "remaining_after_run": len(pending),
        }
        progress["latest_summary"] = failure
        progress["run_completed_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_progress(args.progress, progress)
        print(json.dumps(failure, indent=2, sort_keys=True))
        return 2
    failures = []
    for index, month in enumerate(attempted, start=1):
        try:
            result = process_month(
                lake,
                dataset=args.dataset,
                month=month,
                database=args.database,
                # This maintenance backfill is independent of the daily basin
                # scheduler, so it must not reference a nonexistent daily run.
                daily_run_id=None,
                materialize_rasters=bool(args.materialize_rasters),
                processing_context=context,
            )
            progress["months"][month] = {
                **result,
                "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        except Exception as exc:  # each month is an independent, resumable transaction
            failures.append({"month": month, "error": str(exc)})
            progress["months"][month] = {
                "status": "FAILED",
                "error": str(exc),
                "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        progress["last_attempted_month"] = month
        progress["attempted_in_current_run"] = index
        progress["failures_in_current_run"] = failures
        _write_progress(args.progress, progress)
        if failures and args.stop_on_error:
            break

    terminal = {
        month
        for month, item in progress["months"].items()
        if isinstance(item, dict) and item.get("status") in TERMINAL_STATUSES
    }
    final = {
        **report,
        "status": "PARTIAL_FAILURE" if failures else "COMPLETED",
        "attempted_months": len(attempted),
        "completed_months_in_progress": len(terminal),
        "failures": failures,
        "remaining_after_run": max(0, len(pending) - len(attempted) + len(failures)),
    }
    progress["run_completed_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    progress["latest_summary"] = final
    _write_progress(args.progress, progress)
    print(json.dumps(final, indent=2, sort_keys=True))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
