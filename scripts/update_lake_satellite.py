#!/usr/bin/env python
"""Execute one bounded northern-lake source/month after scientific approval.

The production daily orchestrator invokes this command only for source scenes
inside an approved lake boundary. Until boundary, zones, and analytical
methods are approved, it exits before importing Earth Engine or writing data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analytics.lakes.processor import process_month  # noqa: E402
from core.lakes.config import load_lake_zones, load_lakes  # noqa: E402

SUPPORTED_DATASETS = {"sentinel1", "sentinel2", "landsat", "era5", "imerg", "jrc"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", required=True)
    parser.add_argument("--dataset", choices=sorted(SUPPORTED_DATASETS), required=True)
    parser.add_argument("--month", required=True, help="calendar month YYYY-MM")
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "inwo_observatory.sqlite")
    parser.add_argument("--daily-run-id")
    parser.add_argument(
        "--upstream-input-hash",
        help="deterministic identity of the daily orchestrator's changed source-scene set",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate configuration without Earth Engine")
    mode.add_argument("--run", action="store_true", help="execute the bounded approved processor")
    return parser


def preflight(lake_id: str, dataset: str, month: str) -> dict:
    if len(month) != 7 or month[4] != "-" or not month.replace("-", "").isdigit():
        raise ValueError("--month must be YYYY-MM")
    lakes = {item.lake_id: item for item in load_lakes()}
    if lake_id not in lakes:
        raise ValueError(f"unknown lake {lake_id!r}")
    lake = lakes[lake_id]
    zones = load_lake_zones().get(lake_id, ())
    return {
        "lake_id": lake_id,
        "dataset": dataset,
        "month": month,
        "query_aoi_status": lake.geometry.query_aoi_status,
        "boundary_status": lake.geometry.boundary_status,
        "provisional_boundary_available": lake.geometry.provisional_available,
        "authoritative_boundary_status": lake.geometry.authoritative_status,
        "approved_zone_count": len(zones),
        "named_zones_block_whole_lake_mvp": False,
        "processing_ready": lake.processing_ready,
        "scientific_decisions_still_open": list(lake.scientific_decisions_required),
    }


def main() -> int:
    args = _parser().parse_args()
    try:
        report = preflight(args.lake, args.dataset, args.month)
    except ValueError as exc:
        print(json.dumps({"status": "VALIDATION_FAILED", "error": str(exc)}, indent=2))
        return 2
    if not report["processing_ready"]:
        print(json.dumps({"status": "PROVISIONAL_BOUNDARY_GENERATION_PENDING", **report}, indent=2))
        return 4
    if args.check:
        print(json.dumps({"status": "READY", **report}, indent=2))
        return 0
    try:
        result = process_month(
            next(item for item in load_lakes() if item.lake_id == args.lake),
            dataset=args.dataset,
            month=args.month,
            database=args.database,
            daily_run_id=args.daily_run_id,
            upstream_input_hash=args.upstream_input_hash,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc), **report}, indent=2))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
