"""Per-scene Sentinel-2 water-quality layer (per-observation Phase 3, schema v18).

GEE-free: migration, builder client-side row assembly (coverage floor + flags),
upsert idempotency, and the /quality API resolution contract including graceful
degradation on a pre-v18 database.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from starlette.testclient import TestClient

import core.api.quality as quality
import core.db.migrations as M

ROOT = Path(__file__).resolve().parents[1]

BUILDER = None


def _builder():
    global BUILDER
    if BUILDER is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "wq_builder_probe", ROOT / "scripts" / "build_water_quality.py")
        BUILDER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(BUILDER)
    return BUILDER


def test_migration_v18_creates_table_and_is_idempotent(tmp_path):
    db = tmp_path / "obs.sqlite"
    status, _ = M.migrate_database(db, backup=False)
    assert status.current_version == M.CURRENT_SCHEMA_VERSION >= 18
    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(water_quality_observation)")}
    assert {"reservoir_id", "scene_id", "acquisition_time", "month", "water_km2",
            "ndci_mean", "bloom_scr_frac", "valid_fraction", "quality_flags"} <= cols
    assert conn.execute("SELECT 1 FROM schema_migrations WHERE version=18 AND name=?",
                        (M.S2_PER_SCENE_MIGRATION,)).fetchone()
    conn.close()
    status2, _ = M.migrate_database(db, backup=False)
    assert status2.current_version == M.CURRENT_SCHEMA_VERSION


def _feature(scene_id, t_ms, water_m2, ndci=0.05, bloom_m2=0.0, platform="Sentinel-2A"):
    return {"properties": {
        "scene_id": scene_id, "t": t_ms, "tile": "36PXT", "platform": platform,
        "cloudy_scene_pct": 12.5, "water_m2": water_m2, "ndci_mean": ndci,
        "fai_mean": -0.01, "red_mean": 0.06, "bloom_m2": bloom_m2,
        "bloom_scr_m2": bloom_m2 / 2, "turbid_m2": water_m2 * 0.2}}


def test_scene_rows_coverage_floor_and_flags():
    B = _builder()
    month_water = 1000.0                                      # km2 composite
    rows = B._scene_rows([
        _feature("S2A_FULL", 1764633600000, 900e6),           # 90% -> WQ_OK
        _feature("S2B_HALFCLOUD", 1765065600000, 300e6,       # 30% -> LOW_COVERAGE
                 platform="Sentinel-2B"),
        _feature("S2A_ALLCLOUD", 1765152000000, 2e6),         # 0.2% -> NO ROW
        {"properties": {"scene_id": "S2A_NO_T", "t": None, "water_m2": 5e8}},
    ], month_water)
    assert [r["scene_id"] for r in rows] == ["S2A_FULL", "S2B_HALFCLOUD"]
    full, low = rows
    assert full["quality_flags"] == "WQ_OK" and full["valid_fraction"] == 0.9
    assert low["quality_flags"] == "WQ_LOW_COVERAGE"
    assert low["platform"] == "Sentinel-2B"
    assert full["bloom_frac"] == 0.0 and full["turbid_frac"] == pytest.approx(0.2)
    assert full["month"] == full["acquisition_time"][:7]


def test_scene_rows_unknown_denominator_flagged_not_ok():
    B = _builder()
    rows = B._scene_rows([_feature("S2A_X", 1764633600000, 5e8)], 0.0)
    assert rows[0]["valid_fraction"] is None
    assert rows[0]["quality_flags"] == "WQ_COVERAGE_UNKNOWN"


def test_upsert_observations_idempotent(tmp_path):
    B = _builder()
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    conn = sqlite3.connect(db)
    row = B._scene_rows([_feature("S2A_X", 1764633600000, 900e6)], 1000.0)[0]
    B._upsert_observations(conn, "GERD", [row])
    B._upsert_observations(conn, "GERD", [dict(row, ndci_mean=0.2)])
    got = conn.execute("SELECT COUNT(*), MAX(ndci_mean) FROM water_quality_observation").fetchone()
    assert got == (1, 0.2)
    conn.close()


@pytest.fixture
def quality_api(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO water_quality(reservoir_id,date,n_scenes,water_km2,"
                 "ndci_mean,bloom_frac,bloom_scr_frac,turbid_frac,source) "
                 "VALUES('GERD','2026-08-01',6,1400.0,0.03,0.01,0.004,0.3,'Sentinel-2 SR')")
    conn.executemany(
        "INSERT INTO water_quality_observation(reservoir_id,scene_id,acquisition_time,"
        "month,platform,water_km2,ndci_mean,bloom_frac,bloom_scr_frac,turbid_frac,"
        "valid_fraction,quality_flags) VALUES('GERD',?,?,?,?,?,?,?,?,?,?,?)",
        [("S2A_1", "2026-08-03T08:20:00Z", "2026-08", "Sentinel-2A",
          1350.0, 0.031, 0.012, 0.005, 0.29, 0.96, "WQ_OK"),
         ("S2B_2", "2026-08-13T08:20:00Z", "2026-08", "Sentinel-2B",
          410.0, 0.05, 0.02, 0.01, 0.31, 0.29, "WQ_LOW_COVERAGE")])
    conn.execute("INSERT INTO water_quality(reservoir_id,date,n_scenes,water_km2,"
                 "ndci_mean,source) VALUES('EMPTY','2026-08-01',2,10.0,0.01,'Sentinel-2 SR')")
    conn.commit(); conn.close()
    reg = tmp_path / "reservoirs.yaml"
    reg.write_text(yaml.safe_dump({"reservoirs": {
        "GERD": {"display_name": "GERD", "river": "Blue Nile",
                 "quality": {"ndci_bloom": 0.10, "turbidity_screen": True}},
        "EMPTY": {"display_name": "Empty"}}}))
    monkeypatch.setattr(quality, "DB_PATH", db)
    monkeypatch.setattr(quality, "YAML_PATH", reg)
    app = FastAPI(); app.include_router(quality.router)
    return TestClient(app)


def test_quality_monthly_default_unchanged(quality_api):
    d = quality_api.get("/api/v1/reservoir/GERD/quality").json()
    assert d["resolution"] == "monthly" and d["observations_available"] is True
    assert d["n"] == 1 and d["series"][0]["date"] == "2026-08-01"
    assert d["series"][0]["scene_id"] is None          # monthly rows carry no scene


def test_quality_observations_mode(quality_api):
    d = quality_api.get("/api/v1/reservoir/GERD/quality?resolution=observations").json()
    assert d["resolution"] == "observations" and d["n"] == 2
    ok, low = d["series"]
    assert ok["date"] == "2026-08-03T08:20:00Z" and ok["low_coverage"] is False
    assert low["low_coverage"] is True and low["valid_fraction"] == 0.29
    assert ok["source"] == "Sentinel-2A"
    # verdict/summary stay monthly-derived regardless of resolution
    assert d["latest"]["date"] == "2026-08-01"


def test_quality_degrades_gracefully_without_observations(quality_api):
    d = quality_api.get("/api/v1/reservoir/EMPTY/quality?resolution=observations").json()
    assert d["observations_available"] is False and d["resolution"] == "monthly"
    assert quality_api.get(
        "/api/v1/reservoir/GERD/quality?resolution=daily").status_code == 422
