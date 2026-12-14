"""Month-to-date PARTIAL climate months (INWO daily-poll, no-synthetic-infill).

GEE-free regression tests for the partial (month-to-date) climate feature:
  - the pure temporal-completeness helper (data-driven, NO wall-clock);
  - the ERA5 daily-partial value math (flux -> mean daily RATE over elapsed days);
  - the CSV round-trip carrying is_partial/day counts, INCLUDING backward
    compatibility with pre-feature CSVs and finalisation-in-place;
  - schema migration v13 (columns + CHECK + idempotency);
  - IMERG-Late provenance distinctness.
"""
from __future__ import annotations

import csv
import importlib.util
import sqlite3
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "core" / "db" / "schema.sql"

from core.ingestion import climate as C
from core.ingestion import climate_store as CS
from core.ingestion import era5 as E
from core.ingestion import imerg as IM
from core.ingestion import imerg_late as IML
from core.db import migrations as M


# ===========================================================================
# 1. partial_state: temporal completeness is data-driven (no wall-clock).
# ===========================================================================
def test_partial_state_full_month_is_complete():
    days = [f"2026-01-{d:02d}" for d in range(1, 32)]      # all 31 January days
    is_partial, n, dim, through = C.partial_state("2026-01", days)
    assert (is_partial, n, dim, through) == (False, 31, 31, "2026-01-31")


def test_partial_state_month_to_date_is_partial():
    days = [f"2026-09-{d:02d}" for d in range(1, 16)]       # first 15 of 30
    is_partial, n, dim, through = C.partial_state("2026-09", days)
    assert is_partial is True
    assert (n, dim, through) == (15, 30, "2026-09-15")


def test_partial_state_accepts_day_of_month_ints_and_dedups():
    is_partial, n, dim, through = C.partial_state("2026-09", [1, 1, 2, 3])
    assert (is_partial, n, dim, through) == (True, 3, 30, "2026-09-03")


def test_partial_state_ignores_foreign_month_days():
    # days that belong to another month never inflate the count
    days = ["2026-09-01", "2026-08-31", "2026-10-01"]
    is_partial, n, dim, through = C.partial_state("2026-09", days)
    assert (n, through) == (1, "2026-09-01")


def test_partial_state_leap_february():
    assert C.partial_state("2024-02", [f"2024-02-{d:02d}" for d in range(1, 30)])[1:3] == (29, 29)
    assert C.partial_state("2023-02", [f"2023-02-{d:02d}" for d in range(1, 29)])[2] == 28


# ===========================================================================
# 2. ERA5 partial_value: month-to-date flux is a mean daily RATE over elapsed
#    days (NOT a full month with future days zero-filled).
# ===========================================================================
def _era5_var(name):
    return next(v for v in E.VARIABLES if v.name == name)


def test_partial_value_flux_radiation_is_mean_daily_wm2():
    # region mean of the DAILY_AGGR temporal-mean = mean DAILY accumulation.
    # 200 W/m2 mean daily -> mean_daily_J = 200 * 86400.
    var = _era5_var("surface_solar_radiation_down")
    means = {"surface_solar_radiation_downwards_sum": 200.0 * 86400.0}
    # month length must NOT change the answer (it cancels)
    assert abs(E.partial_value(var, means, "2026-09") - 200.0) < 1e-6
    assert abs(E.partial_value(var, means, "2026-02") - 200.0) < 1e-6


def test_partial_value_flux_precip_is_mean_daily_mm():
    # 5 mm/day mean daily -> mean_daily_m = 0.005 m
    var = _era5_var("precip_reanalysis")
    means = {"total_precipitation_sum": 0.005}
    assert abs(E.partial_value(var, means, "2026-09") - 5.0) < 1e-9
    assert abs(E.partial_value(var, means, "2026-01") - 5.0) < 1e-9


def test_partial_value_state_passthrough_no_month_scale():
    var = _era5_var("air_temperature_2m")
    means = {"temperature_2m": 300.0}                       # K
    assert abs(E.partial_value(var, means, "2026-09") - (300.0 - 273.15)) < 1e-9


# ===========================================================================
# 3. CSV round-trip: partial fields survive; backward compat; finalisation.
# ===========================================================================
def _fixture_db(dataset_id="era5_land_monthly"):
    """In-memory DB from the tracked schema + one registry row (isolated)."""
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(":memory:")
    for s in ddl.split(";"):
        s = s.strip()
        if s.upper().startswith("CREATE TABLE"):
            conn.execute(s + ";")
    conn.execute(
        "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
        "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
        "storage_kind) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (dataset_id, "T", "ECMWF", "hydroclimate_monthly", "mixed",
         "REANALYSIS", "era5_land_0p1deg", "monthly", 0, 0, "tabular"))
    return conn


def test_partial_fields_survive_csv_roundtrip(tmp_path):
    complete = C.ClimateMonth(
        region_id="nile_basin", region_kind="basin", variable="air_temperature_2m",
        month="2026-08", value=24.5, unit="degC", source_class="REANALYSIS",
        dataset_id="era5_land_monthly", dataset_version="ERA5_LAND_MONTHLY_AGGR",
        provider="ECMWF", revision_state="preliminary", coverage=1.0)
    partial = C.ClimateMonth(
        region_id="nile_basin", region_kind="basin", variable="air_temperature_2m",
        month="2026-09", value=25.9, unit="degC", source_class="REANALYSIS",
        dataset_id="era5_land_monthly", dataset_version="ERA5_LAND_DAILY_AGGR",
        provider="ECMWF", revision_state="preliminary", coverage=1.0,
        is_partial=True, days_observed=15, days_in_month=30,
        observed_through="2026-09-15")
    CS.write_climate_csvs(tmp_path, "era5_land_monthly",
                          series_rows=[CS.series_row(complete), CS.series_row(partial)],
                          gap_rows=[])
    conn = _fixture_db()
    CS.reingest_climate_csv(conn, tmp_path, "era5_land_monthly",
                            git_commit="beef", processing_version="t")
    rows = {r[0]: tuple(r) for r in conn.execute(
        "SELECT month, is_partial, days_observed, days_in_month, observed_through "
        "FROM climate_monthly").fetchall()}
    assert rows["2026-08"] == ("2026-08", 0, None, None, None)
    assert rows["2026-09"] == ("2026-09", 1, 15, 30, "2026-09-15")


def test_pre_feature_csv_without_partial_columns_defaults_complete(tmp_path):
    """An OLD committed CSV lacking the partial columns re-ingests as complete
    (is_partial=0, day counts NULL) -- never fabricating days."""
    p = tmp_path / "era5_land_monthly_monthly.csv"
    old_cols = ["region_id", "region_kind", "dataset_id", "dataset_version",
                "month", "variable", "value", "unit", "source_class", "coverage",
                "uncertainty", "revision_state", "provider"]
    with p.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(old_cols)
        w.writerow(["nile_basin", "basin", "era5_land_monthly", "ERA5_LAND_MONTHLY_AGGR",
                    "2024-01", "air_temperature_2m", "24.5", "degC", "REANALYSIS",
                    "1.0", "", "final", "ECMWF"])
    conn = _fixture_db()
    counts = CS.reingest_climate_csv(conn, tmp_path, "era5_land_monthly",
                                     git_commit="beef", processing_version="t")
    assert counts["climate_monthly"] == 1
    row = conn.execute(
        "SELECT is_partial, days_observed, days_in_month, observed_through "
        "FROM climate_monthly").fetchone()
    assert row == (0, None, None, None)


def test_finalisation_replaces_partial_in_month_window(tmp_path):
    """Re-polling a month with a completed value replaces the earlier partial
    row in place (month-window replacement), so no stale partial lingers."""
    partial = C.ClimateMonth(
        region_id="nile_basin", region_kind="basin", variable="air_temperature_2m",
        month="2026-09", value=25.9, unit="degC", source_class="REANALYSIS",
        dataset_id="era5_land_monthly", dataset_version="ERA5_LAND_DAILY_AGGR",
        provider="ECMWF", revision_state="preliminary", coverage=1.0,
        is_partial=True, days_observed=15, days_in_month=30,
        observed_through="2026-09-15")
    CS.write_climate_csvs(tmp_path, "era5_land_monthly",
                          series_rows=[CS.series_row(partial)], gap_rows=[])
    # month completes: same month, now full/final, MONTHLY_AGGR provenance
    final = C.ClimateMonth(
        region_id="nile_basin", region_kind="basin", variable="air_temperature_2m",
        month="2026-09", value=26.2, unit="degC", source_class="REANALYSIS",
        dataset_id="era5_land_monthly", dataset_version="ERA5_LAND_MONTHLY_AGGR",
        provider="ECMWF", revision_state="final", coverage=1.0)
    CS.write_climate_csvs(tmp_path, "era5_land_monthly",
                          series_rows=[CS.series_row(final)], gap_rows=[],
                          replace_start="2026-09", replace_end="2026-09",
                          replace_region_ids=["nile_basin"])
    reread = list(csv.DictReader((tmp_path / "era5_land_monthly_monthly.csv").open()))
    sept = [r for r in reread if r["month"] == "2026-09"]
    assert len(sept) == 1
    assert sept[0]["is_partial"] == "0"
    assert sept[0]["revision_state"] == "final"
    assert sept[0]["dataset_version"] == "ERA5_LAND_MONTHLY_AGGR"


# ===========================================================================
# 4. Schema migration v13.
# ===========================================================================
def test_migration_v13_adds_partial_columns(tmp_path):
    db = tmp_path / "obs.sqlite"
    status, _ = M.migrate_database(db, backup=False)
    assert status.current_version == M.CURRENT_SCHEMA_VERSION >= 13
    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(climate_monthly)")}
    assert {"is_partial", "days_observed", "days_in_month",
            "observed_through"}.issubset(cols)
    # v13 also seeds the IMERG-Late registry row so an in-place migration is
    # ready for the near-real-time daily poll (no rebuild required).
    assert conn.execute(
        "SELECT 1 FROM dataset_registry WHERE dataset_id='imerg_late_precip_monthly'"
    ).fetchone() is not None
    # CHECK constraint on is_partial holds
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO climate_monthly(region_id,region_kind,dataset_id,"
            "dataset_version,date,month,variable,value,unit,source_class,coverage,"
            "provider,is_partial) VALUES('x','basin','d','v','2026-09-01','2026-09',"
            "'t',1.0,'degC','REANALYSIS',1.0,'p',2)")
    conn.close()
    # idempotent re-migrate
    status2, _ = M.migrate_database(db, backup=False)
    assert status2.current_version == M.CURRENT_SCHEMA_VERSION


# ===========================================================================
# 5. IMERG-Late provenance is DISTINCT from the Final monthly (never conflated).
# ===========================================================================
def _insert_climate(conn, region_id, region_kind, dataset_id, version, month,
                    variable, value, is_partial, revision_state="final"):
    conn.execute(
        "INSERT INTO climate_monthly(region_id,region_kind,dataset_id,dataset_version,"
        "date,month,variable,value,unit,source_class,coverage,provider,is_partial,"
        "revision_state) "
        "VALUES(?,?,?,?,?,?,?,?,'degC','REANALYSIS',1.0,'ECMWF',?,?)",
        (region_id, region_kind, dataset_id, version, f"{month}-01", month,
         variable, value, is_partial, revision_state))


def test_earliest_unconsolidated_month_is_the_repoll_floor(tmp_path):
    """The updater must re-poll from the EARLIEST provisional month — a month-
    to-date partial OR a fully-elapsed month still stored as the preliminary
    product — not MAX(month). Keying on is_partial alone froze day-complete
    months as the near-real-time product forever (confirmed live: CHIRPS months
    stuck 'preliminary' ~6 months); the elapsed-days flip is not consolidation."""
    spec = importlib.util.spec_from_file_location(
        "updater_probe", ROOT / "scripts" / "update_inwo_incremental.py")
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    conn = sqlite3.connect(db)
    floor = "2025-11"
    _insert_climate(conn, "nile_basin", "basin", "era5_land_monthly",
                    "ERA5_LAND_MONTHLY_AGGR", "2026-06", "air_temperature_2m",
                    20.0, 0, revision_state="final")
    # 2026-07: fully elapsed (is_partial flipped to 0) but STILL the preliminary
    # ERA5T daily product — the exact freeze case; must re-enter the window.
    _insert_climate(conn, "nile_basin", "basin", "era5_land_monthly",
                    "ERA5_LAND_DAILY_AGGR", "2026-07", "air_temperature_2m",
                    21.0, 0, revision_state="preliminary")
    for mk in ("2026-08", "2026-09"):                   # accumulated partials
        _insert_climate(conn, "nile_basin", "basin", "era5_land_monthly",
                        "ERA5_LAND_DAILY_AGGR", mk, "air_temperature_2m",
                        21.0, 1, revision_state="preliminary")
    conn.commit()
    # floor is the EARLIEST provisional month (the flipped-but-preliminary
    # 2026-07), NOT the earliest is_partial=1 month and NOT MAX(month)
    assert U._earliest_unconsolidated_month(
        conn, "era5_land_monthly", include_preliminary=True,
        floor_month=floor) == "2026-07"
    assert U._latest_month(conn, "era5_land_monthly") == "2026-09"
    # nothing provisional -> None (updater falls back to last stored month)
    assert U._earliest_unconsolidated_month(
        conn, "chirps_precip_monthly", include_preliminary=True,
        floor_month=floor) is None
    # IMERG Late never consolidates in-dataset: its complete 'preliminary'
    # months are its final form and must NOT re-enter the window...
    _insert_climate(conn, "nile_basin", "basin", "imerg_late_precip_monthly",
                    "IMERG_V07_LATE", "2026-07", "precip", 5.0, 0,
                    revision_state="preliminary")
    # ...but its month-to-date partial does.
    _insert_climate(conn, "nile_basin", "basin", "imerg_late_precip_monthly",
                    "IMERG_V07_LATE", "2026-09", "precip", 2.0, 1,
                    revision_state="preliminary")
    conn.commit()
    assert U._earliest_unconsolidated_month(
        conn, "imerg_late_precip_monthly", include_preliminary=False,
        floor_month=floor) == "2026-09"
    # The horizon bounds the look-back: a stray preliminary month older than
    # the floor never grows the nightly window.
    _insert_climate(conn, "nile_basin", "basin", "era5_land_monthly",
                    "ERA5_LAND_DAILY_AGGR", "2020-01", "air_temperature_2m",
                    19.0, 0, revision_state="preliminary")
    conn.commit()
    assert U._earliest_unconsolidated_month(
        conn, "era5_land_monthly", include_preliminary=True,
        floor_month=floor) == "2026-07"
    conn.close()


def test_incremental_evaporation_excludes_partial_forcing(tmp_path):
    """The incremental evaporation path must NOT derive a full-month value from a
    month-to-date PARTIAL forcing (parity with the batch build_evaporation)."""
    from core.analytics import evaporation_incremental as EI
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    conn = sqlite3.connect(db)
    for month, is_partial, version in [("2026-08", 0, "ERA5_LAND_MONTHLY_AGGR"),
                                       ("2026-09", 1, "ERA5_LAND_DAILY_AGGR")]:
        for var in EI.FORCING_VARIABLES:
            _insert_climate(conn, "GERD", "reservoir", "era5_land_monthly",
                            version, month, var, 5.0, is_partial)
    conn.commit()
    assert EI._inputs(conn, "GERD", "2026-08") is not None      # complete -> usable
    assert EI._inputs(conn, "GERD", "2026-09") is None          # partial -> excluded
    conn.close()


def test_imerg_late_provenance_distinct_from_final():
    assert IML.DATASET_ID != IM.DATASET_ID
    assert IML.DATASET_VERSION != IM.DATASET_VERSION
    assert IML.DATASET_ID == "imerg_late_precip_monthly"
    assert IML.SOURCE_CLASS == "SATELLITE_RETRIEVAL"
    assert IML.PRECIPITATION.unit == "mm/month"
    assert IML.PRECIPITATION.is_flux is True
    # Late half-hourly collection, distinct from the Final monthly collection
    assert IML.COLLECTION_ID != IM.COLLECTION_ID


def test_imerg_late_registered_and_wired():
    reg = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())["datasets"]
    assert "imerg_late_precip_monthly" in reg
    assert reg["imerg_late_precip_monthly"]["source_class"] == "SATELLITE_RETRIEVAL"
    # build_precip exposes it as a product
    spec = importlib.util.spec_from_file_location(
        "build_precip_probe", ROOT / "scripts" / "build_precip.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    assert "imerg_late" in bp.PRODUCTS
    # the climate API can serve it
    from core.api import climate as CL
    assert "imerg_late" in CL.PRECIP_PRODUCTS
