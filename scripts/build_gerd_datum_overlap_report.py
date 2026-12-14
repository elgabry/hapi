#!/usr/bin/env python3
"""Compare raw GERD datum evidence without inferring an unauthorized offset."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.reservoir_governance import load_datum_registry  # noqa: E402
from core.ingestion.reservoir_altimetry_collectors import ATL13V7Collector  # noqa: E402
from core.ingestion.reservoir_source_lineage import assess_lineage_independence  # noqa: E402

DEFAULT_OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd"


def build_report(output_directory: Path, maximum_separation_hours: float = 720.0) -> dict:
    dahiti = pd.read_csv(ROOT / "data/altimetry/dahiti_gerd_27208.csv", parse_dates=["date"])
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    atl13 = ATL13V7Collector(registry).inventory((ROOT / "data/altimetry/icesat2_raw").glob("*.h5"))
    rows: list[dict] = []
    for item in atl13:
        when = pd.Timestamp(item.identity.acquisition_time)
        offsets = (dahiti["date"] - when.tz_localize(None)).abs()
        if offsets.empty:
            continue
        position = int(offsets.argmin())
        reference = dahiti.iloc[position]
        hours = float(offsets.iloc[position].total_seconds() / 3600)
        if hours > maximum_separation_hours:
            continue
        rows.append(
            {
                "source_a": "DAHITI",
                "source_b": "ATL13-v007",
                "source_a_time": reference["date"].isoformat(),
                "source_b_time": item.identity.acquisition_time,
                "time_difference_hours": hours,
                "source_a_raw_height_m": float(reference["level_m"]),
                "source_b_raw_height_m": item.level_m,
                "source_a_raw_datum": "DAHITI_PROVIDER_REFERENCE_UNSPECIFIED",
                "source_b_raw_datum": item.vertical_datum,
                "source_a_transformed_height_m": None,
                "source_b_transformed_height_m": None,
                "transformation_version": None,
                "raw_difference_m_not_datum_harmonized": float(reference["level_m"] - item.level_m),
                "combined_uncertainty_m": (
                    math.sqrt(float(reference["uncertainty_m"]) ** 2 + item.uncertainty_m**2)
                    if pd.notna(reference.get("uncertainty_m")) and item.uncertainty_m is not None
                    else None
                ),
                "lineage_independence": assess_lineage_independence(
                    {"contributing_missions": None},
                    {"mission": "ICESAT-2"},
                ),
                "comparison_status": "DATUM_TRANSFORMATION_NOT_AUTHORIZED",
            }
        )
    output_directory.mkdir(parents=True, exist_ok=True)
    table_path = output_directory / "datum_overlap_comparisons.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False)
    report = {
        "report_version": "gerd-datum-overlap-v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "DAHITI_PROVIDER_DATUM_CONFIRMATION_REQUIRED",
        "maximum_temporal_separation_hours_for_investigation_only": maximum_separation_hours,
        "comparison_count": len(rows),
        "transformation_estimated_from_offset": False,
        "swot_comparison_status": "NO_QUALIFIED_LOCAL_SWOT_EVIDENCE",
        "warning": "Raw offsets are diagnostic only and cannot authorize a datum transformation.",
        "table_path": str(table_path.resolve()),
    }
    report_path = output_directory / "datum_overlap_report.json"
    temporary = report_path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    return {**report, "report_path": str(report_path.resolve())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--maximum-separation-hours", type=float, default=720.0)
    args = parser.parse_args()
    print(json.dumps(build_report(args.output_directory, args.maximum_separation_hours), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
