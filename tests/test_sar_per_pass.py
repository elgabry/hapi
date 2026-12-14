"""Per-pass Sentinel-1 water-area layer (per-observation Phase 2, schema v17).

GEE-free: covers the migration (idempotent, additive), the builder's
client-side row assembly (coverage flags, threshold provenance, platform
parsing, keyed CSV merge), the DB upsert, and the /sar-area API contract
including graceful degradation on a pre-v17 (or empty) database.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from starlette.testclient import TestClient

import core.api.sar as sar
import core.db.migrations as M

ROOT = Path(__file__).resolve().parents[1]

BUILDER = None


def _builder():
    """Import the builder lazily WITHOUT initializing Earth Engine."""
    global BUILDER
    if BUILDER is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sar_builder_probe", ROOT / "scripts" / "build_water_area_sar.py")
        BUILDER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(BUILDER)
    return BUILDER


# --------------------------------------------------------------------------- #
# Migration v17
# --------------------------------------------------------------------------- #
def test_migration_v17_creates_table_and_is_idempotent(tmp_path):
    db = tmp_path / "obs.sqlite"
    status, _ = M.migrate_database(db, backup=False)
    assert status.current_version == M.CURRENT_SCHEMA_VERSION >= 17
    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(water_area_sar_observation)")}
    assert {"reservoir_id", "scene_id", "acquisition_time", "month", "water_km2",
            "coverage_fraction", "quality_flags", "threshold_source"} <= cols
    assert conn.execute(
        "SELECT 1 FROM schema_migrations WHERE version=17 AND name=?",
        (M.SAR_PER_PASS_MIGRATION,)).fetchone()
    conn.close()
    status2, _ = M.migrate_database(db, backup=False)      # idempotent re-run
    assert status2.current_version == M.CURRENT_SCHEMA_VERSION


def test_schema_sql_carries_the_observation_table():
    text = (ROOT / "core" / "db" / "schema.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE water_area_sar_observation" in text
    assert "ix_sar_obs_reservoir_time" in text


# --------------------------------------------------------------------------- #
# Builder client-side units (no GEE)
# --------------------------------------------------------------------------- #
def _feature(scene_id, t_ms, area_m2, observed_m2, orbit="ASCENDING", rel=50):
    return {"properties": {"scene_id": scene_id, "t": t_ms, "area_m2": area_m2,
                           "observed_m2": observed_m2, "orbit_pass": orbit,
                           "relative_orbit": rel}}


def test_scene_rows_coverage_flags_and_threshold_provenance():
    B = _builder()
    prior = 1_000_000_000.0                                    # 1000 km2 valid prior
    features = [
        _feature("S1A_IW_GRDH_X1", 1764633600000, 500e6, 999e6),   # full coverage
        _feature("S1C_IW_GRDH_X2", 1765065600000, 240e6, 480e6),   # half footprint
        {"properties": {"scene_id": "S1A_NO_RETRIEVAL", "t": None,
                        "area_m2": None, "observed_m2": None}},    # absent stays absent
    ]
    rows = B._scene_rows(features, prior, -16.1, -23.4, "otsu", "otsu")
    assert len(rows) == 2                                      # no fabricated third row
    full, partial = rows
    assert full["quality_flags"] == "SAR_OK"
    assert full["platform"] == "Sentinel-1A"
    assert full["water_km2"] == 500.0
    assert full["threshold_source"] == "monthly_otsu"
    assert full["month"] == full["acquisition_time"][:7]
    assert partial["quality_flags"] == "SAR_PARTIAL_COVERAGE"  # 48% < 95%
    assert partial["platform"] == "Sentinel-1C"
    assert partial["coverage_fraction"] == pytest.approx(0.48)
    # fallback thresholds are flagged, with mixed provenance recorded
    rows2 = B._scene_rows(features[:1], prior, -15.0, -23.4, "fallback", "otsu")
    assert rows2[0]["threshold_source"] == "monthly_mixed"
    assert "SAR_FALLBACK_THRESHOLD" in rows2[0]["quality_flags"]


def test_scene_rows_zero_prior_yields_unknown_coverage_not_fake():
    B = _builder()
    rows = B._scene_rows([_feature("S1A_X", 1764633600000, 1e6, 1e6)],
                         0.0, -16.0, -23.0, "otsu", "otsu")
    assert rows[0]["coverage_fraction"] is None                # never a fabricated 1.0
    # An unknown fraction must never read as a clean whole-reservoir pass.
    assert rows[0]["quality_flags"] == "SAR_COVERAGE_UNKNOWN"


def test_scene_rows_zero_overlap_scene_emits_no_row():
    """A footprint that clips the bbox AWAY from the valid prior returns sum=0
    (GEE's identity, not null) for both bands: the pass saw none of the
    reservoir and must yield NO row -- not a spurious water_km2=0.0 one."""
    B = _builder()
    rows = B._scene_rows(
        [_feature("S1A_ZERO_OVERLAP", 1764633600000, 0.0, 0.0),
         _feature("S1A_SLIVER", 1764720000000, 0.2e6, 5e6)],   # 0.5% coverage
        1_000_000_000.0, -16.0, -23.0, "otsu", "otsu")
    assert rows == []                                          # both below the floor


def test_merged_rows_keyed_by_scene_id(tmp_path):
    B = _builder()
    path = tmp_path / "obs.csv"
    first = [{"scene_id": "A", "acquisition_time": "2026-08-01T03:00:00Z", "water_km2": 1.0},
             {"scene_id": "B", "acquisition_time": "2026-08-13T03:00:00Z", "water_km2": 2.0}]
    import pandas as pd
    pd.DataFrame(B._merged_rows(path, first, key="scene_id")).to_csv(path, index=False)
    update = [{"scene_id": "B", "acquisition_time": "2026-08-13T03:00:00Z", "water_km2": 2.5}]
    merged = B._merged_rows(path, update, key="scene_id")
    assert len(merged) == 2                                    # upsert, not append
    assert {r["scene_id"]: r["water_km2"] for r in merged} == {"A": 1.0, "B": 2.5}


def test_upsert_observations_is_idempotent(tmp_path):
    B = _builder()
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    conn = sqlite3.connect(db)
    row = {"scene_id": "S1A_X", "acquisition_time": "2026-08-01T03:00:00Z",
           "month": "2026-08", "platform": "Sentinel-1A", "orbit_pass": "ASCENDING",
           "relative_orbit": 50, "water_km2": 123.4, "coverage_fraction": 0.99,
           "vv_threshold_db": -16.1, "vh_threshold_db": -23.4,
           "threshold_source": "monthly_otsu", "quality_flags": "SAR_OK"}
    B._upsert_observations(conn, "GERD", [row])
    B._upsert_observations(conn, "GERD", [dict(row, water_km2=125.0)])
    rows = conn.execute("SELECT water_km2 FROM water_area_sar_observation").fetchall()
    assert len(rows) == 1 and rows[0][0] == 125.0
    conn.close()


# --------------------------------------------------------------------------- #
# /sar-area API contract
# --------------------------------------------------------------------------- #
@pytest.fixture
def sar_api(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    M.migrate_database(db, backup=False)
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO water_area_sar(reservoir_id,date,n_scenes,water_km2,"
                 "vv_threshold_method,vv_otsu_quality) VALUES('GERD','2026-08-01',6,700.0,'otsu',0.9)")
    conn.executemany(
        "INSERT INTO water_area_sar_observation(reservoir_id,scene_id,acquisition_time,"
        "month,platform,orbit_pass,water_km2,coverage_fraction,threshold_source,quality_flags) "
        "VALUES('GERD',?,?,?,?,?,?,?,?,?)",
        [("S1A_1", "2026-08-03T03:21:00Z", "2026-08", "Sentinel-1A", "ASCENDING",
          690.0, 0.99, "monthly_otsu", "SAR_OK"),
         ("S1C_2", "2026-08-15T15:40:00Z", "2026-08", "Sentinel-1C", "DESCENDING",
          310.0, 0.44, "monthly_otsu", "SAR_PARTIAL_COVERAGE")])
    conn.commit(); conn.close()
    registry = tmp_path / "reservoirs.yaml"
    registry.write_text(yaml.safe_dump({"reservoirs": {
        "GERD": {"display_name": "GERD"}, "EMPTY": {"display_name": "Empty"}}}))
    monkeypatch.setattr(sar, "DB_PATH", db)
    monkeypatch.setattr(sar, "RESERVOIRS_PATH", registry)
    app = FastAPI(); app.include_router(sar.router)
    return TestClient(app)


def test_sar_area_monthly_default(sar_api):
    d = sar_api.get("/api/v1/reservoir/GERD/sar-area").json()
    assert d["resolution"] == "monthly" and d["observations_available"] is True
    assert d["n"] == 1 and d["series"][0]["water_km2"] == 700.0
    assert d["unit"] == "km2" and "no water level" in d["governance_note"]


def test_sar_area_observations_mode_and_partial_flagging(sar_api):
    d = sar_api.get("/api/v1/reservoir/GERD/sar-area?resolution=observations").json()
    assert d["resolution"] == "observations" and d["n"] == 2
    full, partial = d["series"]
    assert full["partial_coverage"] is False
    assert partial["partial_coverage"] is True        # 44% footprint: not whole-reservoir
    assert partial["coverage_fraction"] == 0.44
    assert full["date"] == "2026-08-03T03:21:00Z"     # real acquisition instant


def test_sar_area_degrades_gracefully_without_observations(sar_api):
    d = sar_api.get("/api/v1/reservoir/EMPTY/sar-area?resolution=observations").json()
    assert d["observations_available"] is False
    assert d["resolution"] == "monthly"               # falls back, never 500s
    assert sar_api.get("/api/v1/reservoir/NOPE/sar-area").status_code == 404
    assert sar_api.get(
        "/api/v1/reservoir/GERD/sar-area?resolution=daily").status_code == 422
