#!/usr/bin/env python
"""Process one reservoir/month of governed Sentinel-1 water-extent evidence."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analytics.reservoir_sar import (  # noqa: E402
    analyze_month,
    load_reservoir_context,
    month_bounds,
    publish_result,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reservoir", required=True)
    parser.add_argument("--month", required=True, help="calendar month YYYY-MM")
    parser.add_argument(
        "--database",
        type=Path,
        default=ROOT / "data" / "inwo_observatory.sqlite",
    )
    parser.add_argument("--daily-run-id")
    parser.add_argument("--upstream-input-hash")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        month_bounds(args.month)
        context = load_reservoir_context(ROOT, args.reservoir)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "VALIDATION_FAILED", "error": str(exc)}))
        return 2
    if args.check:
        print(
            json.dumps(
                {
                    "status": "READY",
                    "reservoir_id": args.reservoir,
                    "month": args.month,
                    "boundary_authorization": context["boundary_authorization"],
                    "eligible_for_level_estimation": False,
                },
                sort_keys=True,
            )
        )
        return 0
    try:
        import ee

        project = os.getenv("GEE_PROJECT_ID")
        ee.Initialize(project=project) if project else ee.Initialize()
        result = analyze_month(ee, context, args.month)
        publication = publish_result(
            args.database,
            result,
            daily_run_id=args.daily_run_id,
            upstream_input_hash=args.upstream_input_hash,
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "reservoir_id": args.reservoir,
                    "month": args.month,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                sort_keys=True,
            )
        )
        return 2
    print(json.dumps({**result, "publication": publication}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
