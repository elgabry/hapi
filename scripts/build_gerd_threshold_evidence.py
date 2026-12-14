#!/usr/bin/env python3
"""Build review-only GERD threshold evidence from accepted local observations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PAIRS = ROOT / "calibration/hypsometry_v6_pairs.csv"
DEFAULT_OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd"


def _summary(values: pd.Series) -> dict[str, float | int | None]:
    finite = np.asarray(pd.to_numeric(values, errors="coerce"), dtype="float64")
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"count": 0, "median": None, "mad": None, "p95_abs": None, "maximum_abs": None}
    median = float(np.median(finite))
    return {
        "count": int(finite.size),
        "median": median,
        "mad": float(np.median(np.abs(finite - median))),
        "p95_abs": float(np.percentile(np.abs(finite), 95)),
        "maximum_abs": float(np.max(np.abs(finite))),
    }


def build_report(pairs_path: Path, output_directory: Path) -> dict:
    frame = pd.read_csv(pairs_path, parse_dates=["date"])
    accepted = frame[(frame["qc_flag"] == "ok") & (frame["quality_flag"] != "sensor_collapse_recovered")].copy()
    accepted["sar_optical_area_difference_km2"] = accepted["sar_area_km2"] - accepted["optical_area_km2"]
    accepted["sar_optical_area_difference_percent"] = (
        100
        * accepted["sar_optical_area_difference_km2"].abs()
        / accepted[["sar_area_km2", "optical_area_km2"]].mean(axis=1).replace(0, np.nan)
    )
    accepted["imagery_reference_level_residual_m"] = accepted["water_level_m"] - accepted["level_consensus_m"]
    ordered = accepted.sort_values("date")
    elapsed_days = ordered["date"].diff().dt.total_seconds() / 86400
    accepted.loc[ordered.index, "level_change_m_per_day"] = ordered["water_level_m"].diff() / elapsed_days
    accepted.loc[ordered.index, "storage_change_km3_per_day"] = ordered["storage_km3"].diff() / elapsed_days
    metrics = {
        "sentinel1_vs_optical_area_difference_percent": _summary(accepted["sar_optical_area_difference_percent"]),
        "imagery_vs_reference_level_residual_m": _summary(accepted["imagery_reference_level_residual_m"]),
        "level_change_m_per_day": _summary(accepted["level_change_m_per_day"]),
        "storage_change_km3_per_day": _summary(accepted["storage_change_km3_per_day"]),
        "sensor_ratio": _summary(accepted["sensor_ratio"]),
        "valid_coverage": {
            "count": 0,
            "status": "NOT_PERSISTED_IN_LEGACY_CALIBRATION_PAIRS",
        },
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    table_path = output_directory / "threshold_evidence_table.csv"
    columns = [
        "date",
        "sar_area_km2",
        "optical_area_km2",
        "corrected_area_km2",
        "water_level_m",
        "level_consensus_m",
        "storage_km3",
        "sensor_ratio",
        "sar_optical_area_difference_km2",
        "sar_optical_area_difference_percent",
        "imagery_reference_level_residual_m",
        "level_change_m_per_day",
        "storage_change_km3_per_day",
        "sources",
        "qc_flag",
    ]
    accepted.to_csv(table_path, columns=columns, index=False, quoting=csv.QUOTE_MINIMAL)
    report = {
        "report_version": "gerd-threshold-evidence-v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "SCIENTIFIC_THRESHOLD_DECISION_REQUIRED",
        "source": str(pairs_path.resolve()),
        "selection": "legacy qc_flag=ok and sensor_collapse_recovered rows excluded for exploratory audit",
        "candidate_evidence_row_count": int(len(accepted)),
        "fully_governed_accepted_row_count": 0,
        "rejected_or_excluded_row_count": int(len(frame) - len(accepted)),
        "metrics": metrics,
        "metrics_eligibility": {
            "cross_sensor_area": "PENDING_APPROVED_ANALYTICAL_BOUNDARY",
            "imagery_reference_level": "PENDING_DAHITI_DATUM_VALIDATION",
            "change_rate": "PENDING_PHASE_AND_DATUM_REVIEW",
            "valid_coverage": "MISSING_SCENE_LEVEL_COVERAGE_EVIDENCE",
        },
        "caveats": [
            "Legacy monthly pairs are evidence, not approved production thresholds.",
            "DAHITI datum is pending, so reference residuals cannot authorize confirmation tolerances.",
            "Valid-coverage thresholds require scene-level governed evidence.",
            "Robust summaries do not self-approve a threshold.",
        ],
    }
    report_path = output_directory / "threshold_evidence_report.json"
    _atomic_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    decision = {
        "decision_version": "gerd-threshold-policy-v1-candidate",
        "approval_state": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "evidence_report": str(report_path.resolve()),
        "minimum_valid_coverage": None,
        "sensor_collapse_threshold": None,
        "material_area_revision_percent": None,
        "material_level_revision_m": None,
        "material_storage_revision_percent": None,
        "source_disagreement_level_m": None,
        "altimetry_confirmation_tolerance_m": None,
        "reference_validation_tolerance_m": None,
        "maximum_temporal_separation_hours": None,
        "rate_of_change_warning": None,
        "rate_of_change_rejection": None,
        "reviewer": None,
        "approved_at": None,
    }
    decision_path = output_directory / "scientific_threshold_decision.template.yaml"
    _atomic_text(decision_path, yaml.safe_dump(decision, sort_keys=False))
    return {
        **report,
        "report_path": str(report_path.resolve()),
        "table_path": str(table_path.resolve()),
        "decision_template": str(decision_path.resolve()),
    }


def _atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build_report(args.pairs, args.output_directory), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
