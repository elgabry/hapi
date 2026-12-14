#!/usr/bin/env python
"""Unified production-safe incremental update for all configured INWO domains.

Examples:
  python scripts/update_inwo_daily.py --dry-run
  python scripts/update_inwo_daily.py --check-sources
  python scripts/update_inwo_daily.py --run
  python scripts/update_inwo_daily.py --resume daily-20260730T032500Z-ab12cd34
  python scripts/update_inwo_daily.py --run --dataset dahiti_altimetry --reservoir GERD
  python scripts/update_inwo_daily.py --dry-run --lake manzala
  python scripts/update_inwo_daily.py --run --lake manzala
  python scripts/update_inwo_daily.py --run --lake manzala --from-date 2026-06-01 --to-date 2026-06-30 --include-backlog
  python scripts/update_inwo_daily.py --verify
"""
from __future__ import annotations

import argparse
import calendar
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.update.orchestrator import DailyUpdateOrchestrator  # noqa: E402
from core.update.registry import load_update_registry  # noqa: E402
from src.utils.pipeline_lock import PipelineLockError  # noqa: E402

DB = ROOT / "data" / "inwo_observatory.sqlite"
REGISTRY = ROOT / "config" / "update_registry.yaml"


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="read-only exact update plan")
    modes.add_argument(
        "--check-sources", action="store_true", help="read-only provider availability check"
    )
    modes.add_argument("--run", action="store_true", help="run enabled incremental updates")
    modes.add_argument("--resume", metavar="DAILY_RUN_ID", help="resume an interrupted run")
    modes.add_argument("--verify", action="store_true", help="read-only integrity verification")
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="limit to one registry dataset (repeatable)",
    )
    parser.add_argument(
        "--reservoir",
        action="append",
        dest="reservoirs",
        help="limit reservoir-scoped tasks (repeatable)",
    )
    parser.add_argument(
        "--lake",
        action="append",
        dest="lakes",
        help="limit execution to registry adapters for one lake (repeatable)",
    )
    parser.add_argument(
        "--scope",
        choices=("all", "basin"),
        default=None,
        help="default: basin, or all for an explicit observatory-wide maintenance run",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="check and plan changes without writing source or derived products",
    )
    parser.add_argument(
        "--no-api-reload",
        action="store_true",
        help="accepted safe control; SQLite API readers normally require no reload",
    )
    parser.add_argument("--max-ee-tasks", type=int, default=2)
    parser.add_argument("--from-date", help="lower provider check bound, YYYY-MM-DD")
    parser.add_argument("--to-date", help="upper provider check bound, YYYY-MM-DD")
    parser.add_argument(
        "--include-backlog",
        action="store_true",
        help="include pre-cutover lake identities; requires --lake and bounded dates",
    )
    parser.add_argument("--database", type=Path, default=DB, help=argparse.SUPPRESS)
    parser.add_argument("--registry", type=Path, default=REGISTRY, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.max_ee_tasks < 1:
        raise SystemExit("--max-ee-tasks must be at least 1")
    if args.reservoirs and args.lakes:
        raise SystemExit("--reservoir and --lake are mutually exclusive scopes")
    if args.lakes and args.scope not in {None, "all"}:
        raise SystemExit("--lake cannot be combined with --scope basin")
    if args.include_backlog and not args.lakes:
        raise SystemExit("--include-backlog requires an explicit --lake scope")
    if args.include_backlog and (not args.from_date or not args.to_date):
        raise SystemExit("--include-backlog requires --from-date and --to-date")
    if args.include_backlog and args.verify:
        raise SystemExit("--include-backlog does not apply to --verify")
    if args.include_backlog:
        try:
            backlog_start = date.fromisoformat(args.from_date)
            backlog_end = date.fromisoformat(args.to_date)
        except ValueError as exc:
            raise SystemExit("--include-backlog dates must use YYYY-MM-DD") from exc
        if backlog_start > backlog_end:
            raise SystemExit("--include-backlog requires --from-date <= --to-date")
        if backlog_start.day != 1 or backlog_end.day != calendar.monthrange(
            backlog_end.year,
            backlog_end.month,
        )[1]:
            raise SystemExit(
                "--include-backlog uses monthly processors; bounds must span whole months"
            )
    registry = load_update_registry(args.registry)
    scheduler = os.getenv("INWO_SCHEDULER", "manual")
    orchestrator = DailyUpdateOrchestrator(
        root=ROOT,
        database=args.database,
        registry=registry,
        python=sys.executable,
        git_commit=_git_commit(),
        scheduler=scheduler,
    )
    reservoirs = {item.upper() for item in args.reservoirs} if args.reservoirs else None
    lakes = {item.lower() for item in args.lakes} if args.lakes else None
    update_scope = args.scope or ("all" if lakes else "basin")
    try:
        if args.verify:
            result = orchestrator.verify(lake_ids=lakes)
        elif args.dry_run or args.check_sources:
            result = orchestrator.discover(
                dataset_ids=args.datasets,
                reservoir_ids=reservoirs,
                lake_ids=lakes,
                from_date=args.from_date,
                to_date=args.to_date,
                include_backlog=args.include_backlog,
                max_ee_tasks=args.max_ee_tasks,
                update_scope=update_scope,
            )
            result["mode"] = "dry-run" if args.dry_run else "check-sources"
        else:
            result = orchestrator.run(
                dataset_ids=args.datasets,
                reservoir_ids=reservoirs,
                lake_ids=lakes,
                resume_run_id=args.resume,
                no_publish=args.no_publish,
                no_api_reload=args.no_api_reload,
                max_ee_tasks=args.max_ee_tasks,
                from_date=args.from_date,
                to_date=args.to_date,
                include_backlog=args.include_backlog,
                update_scope=update_scope,
            )
    except PipelineLockError as exc:
        print(json.dumps({"status": "LOCKED", "error": str(exc)}, indent=2))
        return 3
    except Exception as exc:
        print(
            json.dumps(
                {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"},
                indent=2,
            )
        )
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 2 if result.get("status") in {"FAILED", "PARTIAL_FAILURE"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
