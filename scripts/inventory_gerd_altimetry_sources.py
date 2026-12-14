#!/usr/bin/env python3
"""Inventory GERD DAHITI, ATL13 v7, and SWOT LakeSP_D in read-only shadow mode."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.reservoir_governance import load_datum_registry
from core.ingestion.altimetry_incremental import classify_records
from core.ingestion.reservoir_altimetry_collectors import ATL13V7Collector, Dahiti27208Collector

DEFAULT_DB = ROOT / "data/inwo_observatory.sqlite"
DEFAULT_OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd/altimetry_source_inventory.json"


def build_inventory(database: Path) -> dict:
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    dahiti_path = ROOT / "data/altimetry/dahiti_gerd_27208.csv"
    dahiti_collector = Dahiti27208Collector()
    dahiti_records = dahiti_collector.records_from_frame(pd.read_csv(dahiti_path))
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        new, revised, unchanged = classify_records(connection, dahiti_records)

    atl13_paths = sorted((ROOT / "data/altimetry/icesat2_raw").glob("*.h5"))
    atl13 = ATL13V7Collector(registry).inventory(atl13_paths)
    swot_files = sorted((ROOT / "data/altimetry/swot_lakesp_d").glob("**/*.shp"))
    passed = [item for item in atl13 if item.quality_flags["source_qc_pass"]]
    return {
        "status": "GERD_ALTIMETRY_SOURCE_INVENTORY_COMPLETE_SHADOW_ONLY",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "database_mode": "READ_ONLY",
        "dahiti": {
            "target_id": 27208,
            "record_count": len(dahiti_records),
            "time_start": dahiti_records[0].observation_date if dahiti_records else None,
            "time_end": dahiti_records[-1].observation_date if dahiti_records else None,
            "new": len(new),
            "revised": len(revised),
            "unchanged": unchanged,
            "datum_status": "REFERENCE_PENDING_DATUM_VALIDATION",
        },
        "atl13_v007": {
            "collection_product_id": "C3565574351-NSIDC_CPRD",
            "granule_count": len(atl13_paths),
            "crossing_record_count": len(atl13),
            "source_qc_pass_count": len(passed),
            "eligible_for_verification_count": sum(item.eligible_for_verification for item in atl13),
            "time_start": min((item.identity.acquisition_time for item in atl13), default=None),
            "time_end": max((item.identity.acquisition_time for item in atl13), default=None),
            "datum": "EGM2008_MEAN_TIDE",
            "datum_status": "REFERENCE_PENDING_DATUM_VALIDATION",
        },
        "swot_lakesp_d": {
            "collection_product_id": "C3233944983-POCLOUD",
            "short_name": "SWOT_L2_HR_LakeSP_D",
            "local_feature_file_count": len(swot_files),
            "collector_status": (
                "LOCAL_FILES_READY_FOR_SHADOW_PARSE" if swot_files else "NO_LOCAL_GRANULES_DISCOVERED_YET"
            ),
            "activation_status": "COLLECTOR_DEVELOPMENT_SHADOW_ONLY",
            "datum_status": "REFERENCE_PENDING_DATUM_VALIDATION",
        },
        "production_state_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = build_inventory(args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({**report, "output_path": str(args.output.resolve())}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
