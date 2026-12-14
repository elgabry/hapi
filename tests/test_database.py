"""Database abstraction layer tests (incremental accumulation semantics).

Record values come from the committed calibration pairs file — real
measured data, never synthetic (repository rule).
"""

import os
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.utils.database import GerdDatabaseManager, RECORD_COLUMNS


@pytest.fixture()
def real_record():
    """A monthly record built from a real measured calibration pair."""
    pairs = pd.read_csv("calibration/hypsometry_v6_pairs.csv",
                        parse_dates=["date"])
    row = pairs[pairs["qc_flag"] == "ok"].iloc[0]
    return {
        "date": str(row["date"].date()),
        "year": int(row["date"].year),
        "month": int(row["date"].month),
        "raw_area_km2": float(row["raw_area_km2"]),
        "sar_area_km2": float(row["sar_area_km2"]),
        "optical_area_km2": float(row["optical_area_km2"]),
        "baseline_applied": False,
        "corrected_area_km2": float(row["raw_area_km2"]),
        "water_level_m": float(row["level_consensus_m"]),
        "is_pre_filling": False,
        "estimation_method": "hypsometric_inversion",
        "fusion_method": "minimum",
        "storage_curve": "calibrated",
        "curve_version": "v6",
        "quality_flag": "ok",
        "sensors_used": "SAR,Optical",
    }


@pytest.fixture()
def db(tmp_path):
    return GerdDatabaseManager(str(tmp_path / "test.db"))


def test_roundtrip(db, real_record):
    db.write_month_record(real_record)
    got = db.get_month(real_record["year"], real_record["month"],
                       "minimum", "calibrated", "v6")
    assert got is not None
    assert got["water_level_m"] == pytest.approx(real_record["water_level_m"])
    assert got["baseline_applied"] is False
    assert got["quality_flag"] == "ok"
    assert set(RECORD_COLUMNS) <= set(got.keys())


def test_month_exists_keyed_on_engine_params(db, real_record):
    db.write_month_record(real_record)
    y, m = real_record["year"], real_record["month"]
    assert db.month_exists(y, m, "minimum", "calibrated", "v6")
    # Different engine parameters must NOT be served from this record
    assert not db.month_exists(y, m, "union", "calibrated", "v6")
    assert not db.month_exists(y, m, "minimum", "dem", None)
    assert not db.month_exists(y, m, "minimum", "calibrated", "v5")


def test_current_month_record_is_preliminary_and_remains_refreshable(db, real_record):
    now = datetime.now(timezone.utc)
    current = dict(
        real_record,
        date=now.date().isoformat(),
        year=now.year,
        month=now.month,
    )
    db.write_month_record(current)

    stored = db.get_month(now.year, now.month, "minimum", "calibrated", "v6")
    assert stored["period_status"] == "PRELIMINARY"
    assert not db.month_exists(now.year, now.month, "minimum", "calibrated", "v6")


def test_closed_month_record_defaults_to_final(db, real_record):
    db.write_month_record(real_record)
    stored = db.get_month(
        real_record["year"], real_record["month"], "minimum", "calibrated", "v6"
    )

    assert stored["period_status"] == "FINAL"


def test_no_data_gaps_are_retryable(db, real_record):
    gap = dict(real_record, quality_flag="no_data",
               estimation_method="error", water_level_m=None)
    db.write_month_record(gap)
    y, m = gap["year"], gap["month"]
    # Stored (visible via get_month) but not skippable (month_exists False)
    assert db.get_month(y, m, "minimum", "calibrated", "v6") is not None
    assert not db.month_exists(y, m, "minimum", "calibrated", "v6")
    # A later successful measurement upserts over the gap
    db.write_month_record(real_record)
    assert db.month_exists(y, m, "minimum", "calibrated", "v6")


def test_upsert_no_duplicates(db, real_record):
    db.write_month_record(real_record)
    db.write_month_record(dict(real_record, water_level_m=600.0))
    df = db.fetch_all_records("minimum", "calibrated", "v6")
    assert len(df) == 1
    assert df["water_level_m"].iloc[0] == pytest.approx(600.0)


def test_export_csv_matches_legacy_schema(db, real_record, tmp_path):
    db.write_month_record(real_record)
    out = tmp_path / "legacy.csv"
    n = db.export_csv(str(out), "minimum", "calibrated", "v6")
    assert n == 1
    df = pd.read_csv(out, parse_dates=["date"])
    for col in ("date", "year", "month", "raw_area_km2", "water_level_m",
                "storage_km3", "quality_flag", "estimation_method",
                "level_uncertainty_m", "storage_uncertainty_km3"):
        assert col in df.columns, f"legacy column {col} missing"


def test_available_configs(db, real_record):
    db.write_month_record(real_record)
    db.write_month_record(dict(real_record, fusion_method="union"))
    configs = db.available_configs()
    assert ("minimum", "calibrated", "v6", 1) in configs
    assert ("union", "calibrated", "v6", 1) in configs
