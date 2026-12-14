"""Climate API (INWO-M2-CLIMATE-001) -- serialization-only, GEE-free.

The router reads persisted ``climate_monthly`` rows and shapes JSON; it recomputes
NO science. These tests:

  - build an ISOLATED fixture DB from the tracked schema.sql (never production),
    seed ERA5-Land REANALYSIS + CHIRPS (primary) + IMERG (comparison) rows with a
    genuine gap month, point the router at it via INWO_DB, and exercise the
    endpoints in-process with starlette.testclient.TestClient (no uvicorn);
  - assert source_class discipline: ERA5-Land=REANALYSIS (never OBSERVATION),
    precipitation=SATELLITE_RETRIEVAL; VPD/net_radiation labelled DERIVED;
  - assert product identity: chirps default & primary; imerg switches & self-IDs;
    the two are never conflated;
  - assert the no-data ENVELOPE: a gap month is value=null + status='no_data',
    NEVER 0, never interpolated;
  - assert the reservoir-AOI caveat, honest 404 (unknown region/variable) and
    503 (empty climate_monthly / DB absent);
  - a real-DB smoke test that SKIPS when the built DB lacks climate rows.
"""
import importlib
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"
REAL_DB = ROOT / "data" / "inwo_observatory.sqlite"


# --------------------------------------------------------------------------- #
# Isolated fixture DB seeded from the tracked schema
# --------------------------------------------------------------------------- #
def _fixture_db(path: Path):
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(path)
    for s in ddl.split(";"):
        if s.strip().upper().startswith(("CREATE TABLE", "CREATE INDEX")):
            conn.execute(s + ";")
    return conn


def _row(region, kind, dataset_id, version, month, variable, value, unit,
         source_class, provider, coverage=1.0, uncertainty=None,
         revision_state="final"):
    return (region, kind, dataset_id, version, f"{month}-01", month, variable,
            value, unit, source_class, coverage, uncertainty, revision_state,
            provider, None)


def _seed(conn):
    rows = []
    # ERA5-Land REANALYSIS: air_temperature_2m for basin, with a GAP at 2020-02.
    for mk, v, rev in [("2020-01", 20.0, "final"), ("2020-03", 22.0, "final"),
                       ("2020-04", 23.0, "preliminary")]:
        rows.append(_row("nile_basin", "basin", "era5_land_monthly",
                         "ERA5_LAND_MONTHLY_AGGR", mk, "air_temperature_2m", v,
                         "degC", "REANALYSIS", "ECMWF", revision_state=rev))
    # a DERIVED ERA5 variable (VPD) to prove the 'derived' label
    rows.append(_row("nile_basin", "basin", "era5_land_monthly",
                     "ERA5_LAND_MONTHLY_AGGR", "2020-01", "vapour_pressure_deficit",
                     1.2, "kPa", "REANALYSIS", "ECMWF"))
    # a reservoir region (for the AOI caveat)
    rows.append(_row("GERD", "reservoir", "era5_land_monthly",
                     "ERA5_LAND_MONTHLY_AGGR", "2020-01", "air_temperature_2m",
                     25.0, "degC", "REANALYSIS", "ECMWF"))
    # CHIRPS v2 (former primary; still served via ?product=chirps)
    for mk, v in [("2020-01", 12.0), ("2020-02", 30.0)]:
        rows.append(_row("nile_basin", "basin", "chirps_precip_monthly",
                         "CHIRPS_DAILY_V2P0", mk, "precipitation", v, "mm/month",
                         "SATELLITE_RETRIEVAL", "UCSB-CHG"))
    # CHIRPS v3 (PRIMARY since 2026-11-12; ~wetter)
    for mk, v in [("2020-01", 13.0), ("2020-02", 33.0)]:
        rows.append(_row("nile_basin", "basin", "chirps3_precip_monthly",
                         "CHIRPS_DAILY_V3P0_RNL", mk, "precipitation", v, "mm/month",
                         "SATELLITE_RETRIEVAL", "UCSB-CHC"))
    # IMERG (comparison) precipitation -- carries uncertainty (randomError)
    for mk, v, u in [("2020-01", 15.0, 5.0), ("2020-02", 33.0, 8.0)]:
        rows.append(_row("nile_basin", "basin", "imerg_precip_monthly",
                         "IMERG_MONTHLY_V07_FINAL", mk, "precipitation", v,
                         "mm/month", "SATELLITE_RETRIEVAL", "NASA GPM",
                         uncertainty=u))
    conn.executemany(
        "INSERT INTO climate_monthly(region_id,region_kind,dataset_id,"
        "dataset_version,date,month,variable,value,unit,source_class,coverage,"
        "uncertainty,revision_state,provider,lineage_id) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()


def _client(db_path, monkeypatch):
    monkeypatch.setenv("INWO_DB", str(db_path))
    import core.api.climate as climate_mod
    importlib.reload(climate_mod)
    from fastapi import FastAPI
    from starlette.testclient import TestClient
    app = FastAPI()
    app.include_router(climate_mod.router)
    return TestClient(app)


# --------------------------------------------------------------------------- #
# /variables
# --------------------------------------------------------------------------- #
def test_variables_source_class_and_derived_and_precip_products(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get("/api/v1/climate/variables")
    assert r.status_code == 200, r.text
    by = {v["variable"]: v for v in r.json()}

    # ERA5 is REANALYSIS, NEVER an observation.
    assert by["air_temperature_2m"]["source_class"] == "REANALYSIS"
    assert by["air_temperature_2m"]["source_class"] != "OBSERVATION"
    assert by["air_temperature_2m"]["derived"] is False

    # VPD is DERIVED from ERA5 (still REANALYSIS).
    assert by["vapour_pressure_deficit"]["derived"] is True
    assert by["vapour_pressure_deficit"]["source_class"] == "REANALYSIS"

    # precipitation is SATELLITE_RETRIEVAL and lists the products with CHIRPS v3
    # PRIMARY (flipped 2026-11-12); v2 still listed but no longer primary.
    p = by["precipitation"]
    assert p["source_class"] == "SATELLITE_RETRIEVAL"
    prods = {x["product"]: x for x in p["products"]}
    assert prods["chirps3"]["is_primary"] is True
    assert prods["chirps"]["is_primary"] is False
    assert prods["imerg"]["is_primary"] is False
    assert prods["chirps3"]["dataset_id"] == "chirps3_precip_monthly"
    assert prods["chirps"]["dataset_id"] == "chirps_precip_monthly"


# --------------------------------------------------------------------------- #
# /regions
# --------------------------------------------------------------------------- #
def test_regions_have_data_flags(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get("/api/v1/climate/regions")
    assert r.status_code == 200, r.text
    by = {x["region_id"]: x for x in r.json()}
    # all config regions present (count derived from config, never hardcoded);
    # the seeded ones have data, others do not.
    from core.api import climate as _CL
    assert len(by) == len(_CL._region_config()) >= 10
    assert by["nile_basin"]["has_data"] is True and by["nile_basin"]["n_variables"] >= 2
    assert by["GERD"]["has_data"] is True
    assert by["white_nile"]["has_data"] is False and by["white_nile"]["n_variables"] == 0
    assert by["nile_basin"]["latest_month"] == "2020-04"


# --------------------------------------------------------------------------- #
# REANALYSIS series + no-data envelope
# --------------------------------------------------------------------------- #
def test_reanalysis_series_envelope_gap_null_never_zero(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get(
        "/api/v1/climate/region/nile_basin/series?variable=air_temperature_2m")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["source_class"] == "REANALYSIS"
    assert j["source_class"] != "OBSERVATION"
    assert j["unit"] == "degC" and j["provider"] == "ECMWF"

    by = {p["month"]: p for p in j["series"]}
    assert by["2020-01"]["status"] == "ok" and by["2020-01"]["value"] == 20.0
    # the gap month is EXPLICIT null + no_data, never 0, never interpolated
    assert "2020-02" in by
    assert by["2020-02"]["value"] is None
    assert by["2020-02"]["status"] == "no_data"
    assert by["2020-02"]["value"] != 0
    # n_months counts observed only; source_health folds coverage + revision split
    assert j["n_months"] == 3
    assert j["source_health"]["n_no_data"] == 1
    assert j["source_health"]["n_preliminary"] == 1
    assert j["source_health"]["n_final"] == 2
    assert j["revision_state_distribution"] == {"final": 2, "preliminary": 1}


# --------------------------------------------------------------------------- #
# precipitation product identity (chirps3 default/primary since the v3 flip,
# imerg switch, v2 still reachable via ?product=chirps)
# --------------------------------------------------------------------------- #
def test_precip_default_is_chirps3_primary(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    client = _client(tmp_path / "obs.sqlite", monkeypatch)
    r = client.get("/api/v1/climate/region/nile_basin/series?variable=precipitation")
    j = r.json()
    assert r.status_code == 200
    assert j["source_class"] == "SATELLITE_RETRIEVAL"
    assert j["product"] == "chirps3"
    assert j["product_is_primary"] is True
    assert j["dataset_id"] == "chirps3_precip_monthly"
    assert j["provider"] == "UCSB-CHC"
    # v2 remains reachable (former primary, still producing)
    v2 = client.get("/api/v1/climate/region/nile_basin/series?"
                    "variable=precipitation&product=chirps").json()
    assert v2["dataset_id"] == "chirps_precip_monthly"
    assert v2["product_is_primary"] is False


def test_precip_imerg_switches_and_self_identifies(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get(
        "/api/v1/climate/region/nile_basin/series?variable=precipitation&product=imerg")
    j = r.json()
    assert r.status_code == 200
    assert j["product"] == "imerg"
    assert j["product_is_primary"] is False
    assert j["dataset_id"] == "imerg_precip_monthly"
    assert j["provider"] == "NASA GPM"
    # IMERG carries the randomError uncertainty; CHIRPS does not.
    unc = [p["uncertainty"] for p in j["series"] if p["status"] == "ok"]
    assert all(u is not None for u in unc) and any(u > 0 for u in unc)


def test_chirps_and_imerg_are_not_conflated(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    cl = _client(tmp_path / "obs.sqlite", monkeypatch)
    ch = cl.get("/api/v1/climate/region/nile_basin/series?variable=precipitation&product=chirps").json()
    im = cl.get("/api/v1/climate/region/nile_basin/series?variable=precipitation&product=imerg").json()
    assert ch["dataset_id"] != im["dataset_id"]
    # distinct product values (never merged into one series)
    cv = {p["month"]: p["value"] for p in ch["series"]}
    iv = {p["month"]: p["value"] for p in im["series"]}
    assert cv["2020-01"] == 12.0 and iv["2020-01"] == 15.0


def test_unknown_product_is_422(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get(
        "/api/v1/climate/region/nile_basin/series?variable=precipitation&product=bogus")
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# reservoir AOI caveat
# --------------------------------------------------------------------------- #
def test_reservoir_series_carries_aoi_caveat(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get(
        "/api/v1/climate/region/GERD/series?variable=air_temperature_2m")
    j = r.json()
    assert r.status_code == 200
    assert j["region_kind"] == "reservoir"
    cav = j["caveat"].lower()
    assert "bounding-box" in cav or "bbox" in cav
    assert "not a reservoir-resolved" in cav or "do not resolve" in cav or "not resolve" in cav
    assert "reanalysis" in j["note"].lower()


# --------------------------------------------------------------------------- #
# honest error states
# --------------------------------------------------------------------------- #
def test_unknown_region_is_404(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get(
        "/api/v1/climate/region/atlantis/series?variable=air_temperature_2m")
    assert r.status_code == 404


def test_unknown_variable_is_404(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); _seed(conn); conn.close()
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get(
        "/api/v1/climate/region/nile_basin/series?variable=unicorn_flux")
    assert r.status_code == 404


def test_empty_climate_is_503(tmp_path, monkeypatch):
    conn = _fixture_db(tmp_path / "obs.sqlite"); conn.close()   # schema only, no rows
    r = _client(tmp_path / "obs.sqlite", monkeypatch).get("/api/v1/climate/variables")
    assert r.status_code == 503
    assert "build_observatory_db" in r.json()["detail"]


def test_missing_db_is_503(tmp_path, monkeypatch):
    r = _client(tmp_path / "does_not_exist.sqlite", monkeypatch).get(
        "/api/v1/climate/regions")
    assert r.status_code == 503


def test_no_filesystem_path_leak(tmp_path, monkeypatch):
    """503 detail must name the build command, not an internal path."""
    r = _client(tmp_path / "nope.sqlite", monkeypatch).get("/api/v1/climate/variables")
    assert str(tmp_path) not in r.json()["detail"]


# --------------------------------------------------------------------------- #
# real-DB smoke test (skips if the built DB lacks climate rows)
# --------------------------------------------------------------------------- #
def _real_db_has_climate() -> bool:
    if not REAL_DB.exists():
        return False
    c = sqlite3.connect(REAL_DB)
    try:
        t = c.execute("SELECT name FROM sqlite_master WHERE type='table' AND "
                      "name='climate_monthly'").fetchone()
        if not t:
            return False
        return c.execute("SELECT 1 FROM climate_monthly LIMIT 1").fetchone() is not None
    finally:
        c.close()


@pytest.mark.skipif(not _real_db_has_climate(),
                    reason="built DB lacks climate_monthly rows (run build_observatory_db.py)")
def test_real_db_smoke(monkeypatch):
    cl = _client(REAL_DB, monkeypatch)
    assert cl.get("/api/v1/climate/variables").status_code == 200
    assert cl.get("/api/v1/climate/regions").status_code == 200
    j = cl.get("/api/v1/climate/region/nile_basin/series?variable=air_temperature_2m").json()
    assert j["source_class"] == "REANALYSIS"
    p = cl.get("/api/v1/climate/region/nile_basin/series?variable=precipitation&product=chirps").json()
    assert p["source_class"] == "SATELLITE_RETRIEVAL" and p["product"] == "chirps"
