"""Daily ERA5-Land climate forcing layer (per-observation Phase 4, schema v19).

GEE-free: migration, the /climate .../daily API contract (windowing + graceful
degradation), and the gzipped-CSV no-network round-trip.
"""
from __future__ import annotations

import gzip
import sqlite3
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from starlette.testclient import TestClient

import core.api.climate as climate
import core.db.migrations as M

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Migration v19
# --------------------------------------------------------------------------- #
def test_migration_v19_creates_table_registry_and_is_idempotent(tmp_path):
    db = tmp_path / "obs.sqlite"
    status, _ = M.migrate_database(db, backup=False)
    assert status.current_version == M.CURRENT_SCHEMA_VERSION >= 19
    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(climate_daily)")}
    assert {"region_id", "dataset_id", "date", "variable", "value", "unit",
            "coverage", "revision_state"} <= cols
    assert conn.execute("SELECT 1 FROM schema_migrations WHERE version=19 AND name=?",
                        (M.CLIMATE_DAILY_MIGRATION,)).fetchone()
    # the FK target was seeded so daily rows can be inserted
    assert conn.execute(
        "SELECT 1 FROM dataset_registry WHERE dataset_id='era5_land_daily'").fetchone()
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(
        "INSERT INTO climate_daily(region_id,region_kind,dataset_id,dataset_version,"
        "date,variable,value,unit,source_class,coverage,revision_state,provider) "
        "VALUES('GERD','reservoir','era5_land_daily','ERA5_LAND_DAILY_AGGR',"
        "'2024-06-01','air_temperature_2m',28.1,'degC','REANALYSIS',1.0,'final','ECMWF')")
    conn.commit()
    conn.close()
    status2, _ = M.migrate_database(db, backup=False)
    assert status2.current_version == M.CURRENT_SCHEMA_VERSION


def test_daily_revision_state_mirrors_monthly_era5t_window():
    """reduce_region_days must flag the trailing ERA5T window 'preliminary' (the
    daily tail IS revised on consolidation), using the SAME machinery as the
    monthly path -- not a blanket 'final'. Pure (GEE-free) check of the flag."""
    import core.ingestion.era5 as E
    last_month = "2026-11"
    # a day deep in the record is final; days within the trailing window are not
    assert E.revision_state_for_month("2020-06", last_month) == "final"
    assert E.revision_state_for_month("2026-11", last_month) == "preliminary"
    assert E.revision_state_for_month("2026-09", last_month) == "preliminary"
    # the emitter must reference this, not a hardcoded REVISION_FINAL
    src = Path(E.__file__).read_text()
    body = src.split("def reduce_region_days")[1].split("\n    def ")[0]
    assert "revision_state_for_month(" in body
    assert "REVISION_FINAL" not in body     # no blanket-final stamp


def test_schema_sql_carries_climate_daily():
    text = (ROOT / "core" / "db" / "schema.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE climate_daily" in text
    assert "ix_climate_daily_region_date" in text


def test_slim_truncates_daily_to_recent_years_not_whole():
    """climate_daily (a ~3M-row giant) must NOT ship whole on the slim tier, but
    the recent window the UI shows IS served -- so it is truncated to the last N
    years, not emptied. Build a slim snapshot and check the cutoff is applied."""
    import importlib
    P = importlib.import_module("scripts.publish_light_db")
    # not emptied...
    assert "climate_daily" not in P.SLIM_EMPTY_TABLES
    # ...truncated instead
    assert "climate_daily" in P.SLIM_TRUNCATE_RECENT
    col, years = P.SLIM_TRUNCATE_RECENT["climate_daily"]
    assert col == "date" and years >= 2            # must cover the panel's 2y default

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.sqlite"
        M.migrate_database(src, backup=False)
        conn = sqlite3.connect(src)
        # 10 years of daily, one row/year on Jan-01
        conn.executemany(
            "INSERT INTO climate_daily(region_id,region_kind,dataset_id,dataset_version,"
            "date,variable,value,unit,source_class,coverage,revision_state,provider) "
            "VALUES('GERD','reservoir','era5_land_daily','ERA5_LAND_DAILY_AGGR',"
            "?, 'air_temperature_2m',25.0,'degC','REANALYSIS',1.0,'final','ECMWF')",
            [(f"{y}-01-01",) for y in range(2016, 2026)])
        conn.commit(); conn.close()
        out = Path(td) / "slim.sqlite"
        P.slim_snapshot(src, out)
        got = sqlite3.connect(out)
        dates = [r[0] for r in got.execute(
            "SELECT date FROM climate_daily ORDER BY date").fetchall()]
        got.close()
        # MAX=2025-01-01, cutoff=2020-01-01: keep 2020..2025 (6 rows), drop 2016..2019
        assert dates == [f"{y}-01-01" for y in range(2020, 2026)]


# --------------------------------------------------------------------------- #
# /climate .../daily API contract
# --------------------------------------------------------------------------- #
def _seed_daily(conn, region, var, dates_values, unit="degC"):
    conn.executemany(
        "INSERT INTO climate_daily(region_id,region_kind,dataset_id,dataset_version,"
        "date,variable,value,unit,source_class,coverage,revision_state,provider) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        [(region, "reservoir", "era5_land_daily", "ERA5_LAND_DAILY_AGGR",
          d, var, v, unit, "REANALYSIS", 1.0, "final", "ECMWF")
         for d, v in dates_values])


@pytest.fixture
def climate_api(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    conn = sqlite3.connect(db)
    # climate_monthly must be non-empty (the router's _require_climate gate is
    # only on the monthly endpoints, but daily reuses _conn/_region_meta).
    conn.execute(
        "INSERT INTO climate_monthly(region_id,region_kind,dataset_id,dataset_version,"
        "date,month,variable,value,unit,source_class,coverage,provider) "
        "VALUES('GERD','reservoir','era5_land_monthly','v','2024-06-01','2024-06',"
        "'air_temperature_2m',28.0,'degC','REANALYSIS',1.0,'ECMWF')")
    # three years of daily air temp for GERD (span the default 2-year window)
    days = []
    for y in (2022, 2023, 2024):
        for mo in range(1, 13):
            days.append((f"{y}-{mo:02d}-15", 25.0 + mo))
    _seed_daily(conn, "GERD", "air_temperature_2m", days)
    conn.commit(); conn.close()
    cfg = tmp_path / "regions.yaml"   # climate region config is loaded via _region_config
    monkeypatch.setattr(climate, "DB_PATH", db)
    # _region_meta reads _region_config(); monkeypatch it to a minimal 2-region map
    monkeypatch.setattr(climate, "_region_config", lambda: {
        "GERD": {"name": "GERD", "kind": "reservoir"},
        "TANA": {"name": "Tana", "kind": "reservoir"}})
    app = FastAPI(); app.include_router(climate.router)
    return TestClient(app)


def test_daily_default_window_is_recent_two_years(climate_api):
    d = climate_api.get(
        "/api/v1/climate/region/GERD/daily?variable=air_temperature_2m").json()
    assert d["available"] is True and d["unit"] == "degC"
    # default window ends at the latest day and spans ~2 years back
    assert d["to_date"] == "2024-12-15"
    assert d["from_date"] == "2022-12-15"
    assert all(p["date"] >= "2022-12-15" for p in d["series"])
    assert d["n"] >= 24          # 2 years x 12 monthly-spaced sample days


def test_daily_explicit_window(climate_api):
    d = climate_api.get(
        "/api/v1/climate/region/GERD/daily?variable=air_temperature_2m"
        "&from=2023-01-01&to=2023-12-31").json()
    assert [p["date"][:4] for p in d["series"]] == ["2023"] * d["n"]
    assert d["n"] == 12


def test_daily_unavailable_region_degrades_gracefully(climate_api):
    d = climate_api.get(
        "/api/v1/climate/region/TANA/daily?variable=air_temperature_2m").json()
    assert d["available"] is False and d["n"] == 0 and d["series"] == []


def test_daily_bad_date_is_422(climate_api):
    assert climate_api.get(
        "/api/v1/climate/region/GERD/daily?variable=air_temperature_2m"
        "&from=2023").status_code == 422


# --------------------------------------------------------------------------- #
# Gzipped-CSV no-network round-trip (the committed-artifact contract)
# --------------------------------------------------------------------------- #
def test_daily_gzip_csv_roundtrip(tmp_path):
    """A committed gz CSV re-ingests into climate_daily byte-for-byte (the
    build_observatory_db no-GEE restore path)."""
    import pandas as pd
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    cols = ["region_id", "region_kind", "dataset_id", "dataset_version", "date",
            "variable", "value", "unit", "source_class", "coverage", "uncertainty",
            "revision_state", "provider"]
    rows = [("GERD", "reservoir", "era5_land_daily", "ERA5_LAND_DAILY_AGGR",
             "2024-06-01", "air_temperature_2m", 28.12, "degC", "REANALYSIS",
             1.0, None, "final", "ECMWF"),
            ("GERD", "reservoir", "era5_land_daily", "ERA5_LAND_DAILY_AGGR",
             "2024-06-01", "net_radiation", 123.4, "W/m2", "REANALYSIS",
             1.0, None, "final", "ECMWF")]
    gz = tmp_path / "GERD_era5_daily.csv.gz"
    with gzip.open(gz, "wt", newline="") as fh:
        pd.DataFrame(rows, columns=cols).to_csv(fh, index=False)
    # mirror the build_observatory_db re-ingest
    d = pd.read_csv(gz, compression="gzip")
    conn = sqlite3.connect(db)
    conn.executemany(
        "INSERT OR IGNORE INTO climate_daily(region_id,region_kind,dataset_id,"
        "dataset_version,date,variable,value,unit,source_class,coverage,uncertainty,"
        "revision_state,provider) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(r["region_id"], r["region_kind"], r["dataset_id"], r["dataset_version"],
          r["date"], r["variable"], r["value"], r["unit"], r["source_class"],
          r["coverage"], (r["uncertainty"] if pd.notna(r["uncertainty"]) else None),
          r["revision_state"], r["provider"]) for _, r in d.iterrows()])
    conn.commit()
    got = conn.execute("SELECT variable,value,unit FROM climate_daily ORDER BY variable").fetchall()
    conn.close()
    assert got == [("air_temperature_2m", 28.12, "degC"), ("net_radiation", 123.4, "W/m2")]
