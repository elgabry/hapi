"""Hapi LIGHT public web app + light-DB publish (GEE-free, computation-free).

Guards the Tier-2 contract: the public app (core/api/app_light.py) serves
database + visualisation ONLY -- it must import no Earth Engine and no raster
binary stack, mount only the DB-backed routers, block the GEE/raster tabs, and
advertise itself as light. And publish_light_db.py must produce a faithful full
snapshot with a verifiable manifest.
"""
from __future__ import annotations

import importlib.util
import sqlite3
import subprocess
import sys
from pathlib import Path

from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def _all_route_paths(app) -> list[str]:
    """Route paths across Starlette generations.

    Old Starlette flattens include_router() into prefixed Route objects directly
    in app.routes; new Starlette (>=1.10) keeps a lazy ``_IncludedRouter`` node
    (no .path) whose ``original_router`` holds the real prefixed routes -- the
    app SERVES identically, only this introspection changed. Traverse both so
    the mounted/not-mounted assertions stay meaningful on either version."""
    paths: list[str] = []
    for route in app.routes:
        included = getattr(route, "original_router", None)
        if included is not None:
            paths.extend(getattr(r, "path", "") for r in included.routes)
        else:
            paths.append(getattr(route, "path", ""))
    return [p for p in paths if p]


def test_light_app_imports_without_gee_or_raster_stack():
    """A FRESH interpreter importing app_light must not pull ee/rasterio/GDAL/
    pandas/geopandas/shapely (the on-prem-only stack). numpy is allowed (GRACE
    series import). Checked in a subprocess so test ordering can't mask it."""
    code = (
        "import sys, core.api.app_light\n"
        "banned=[m for m in ('ee','rasterio','osgeo','pandas','geopandas',"
        "'shapely','scipy','matplotlib','geemap') if m in sys.modules]\n"
        "print('BANNED:'+','.join(banned))\n"
        "sys.exit(1 if banned else 0)"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, f"light app pulled on-prem-only deps: {r.stdout}{r.stderr}"
    assert "BANNED:" in r.stdout and r.stdout.strip().endswith("BANNED:")


def test_only_db_backed_routers_mounted():
    import core.api.app_light as AL
    paths = _all_route_paths(AL.app)
    joined = " ".join(paths)
    # present: DB-backed series routers
    assert "/api/v1/climate" in joined
    assert "/api/v1/grace" in joined                     # GRACE regional/mascon SERIES
    assert "/api/v1/map" in joined                       # GRACE choropleth + reservoir points
    assert "/api/v1/hapi" in joined                       # continental umbrella portal (all basins)
    assert any(p == "/api/v1/deployment" for p in paths)
    # absent: GEE live tiles, raster COG tiles, lakes, reservoir-state analytics
    assert "/api/v1/gis" not in joined, "GEE gis_tiles router must NOT be mounted"
    assert "/api/v1/tiles/grace" not in joined, "GRACE raster tile router must NOT be mounted"
    assert "/api/v1/lakes" not in joined, "lakes (rasterio) router must NOT be mounted"
    # reservoir_state (v2 analytics) shares the /api/v1/reservoir root with the
    # light quantity router, so assert its DISTINCTIVE endpoints are absent.
    assert "/scientific-inputs" not in joined, "reservoir_state must NOT be mounted"
    assert "/state/current" not in joined, "reservoir_state must NOT be mounted"


def test_light_tabs_injected_and_gee_tabs_blocked():
    import core.api.app_light as AL
    c = TestClient(AL.app)
    # a light tab carries the flag + hides the blocked nav links
    r = c.get("/quantity.html")
    assert r.status_code == 200
    assert "window.HAPI_LIGHT = true" in r.text
    assert "'/gis.html'" in r.text and "'/northern_lakes.html'" in r.text
    # "/" is now the continental Hapi portal (all basins); the Nile dashboard is
    # at /index.html and still carries the light inject.
    assert c.get("/").status_code == 200
    assert "/api/v1/hapi/basins" in c.get("/").text          # the portal landing
    assert "window.HAPI_LIGHT = true" in c.get("/index.html").text
    # the Map tab (GRACE choropleth + alarms) is served in the light build
    assert c.get("/map.html").status_code == 200
    # the portal (hapi.html) is DB-only -> now SERVED in the light build
    assert c.get("/hapi.html").status_code == 200
    # GEE / raster tabs stay blocked (not served from the static dir).
    # basin_storage.html is raster/tile-driven (GRACE TWSA map) -> blocked too.
    for tab in ("/gis.html", "/northern_lakes.html", "/basin_storage.html"):
        assert c.get(tab).status_code == 404, f"{tab} must be blocked in the light build"


def test_gee_and_raster_endpoints_absent():
    import core.api.app_light as AL
    c = TestClient(AL.app)
    assert c.get("/api/v1/gis/tiles").status_code == 404
    assert c.get("/api/v1/tiles/grace/twsa/2026-08/0/0/0.png").status_code == 404


def test_deployment_endpoint_advertises_light():
    import core.api.app_light as AL
    d = TestClient(AL.app).get("/api/v1/deployment").json()
    assert d["mode"] == "light"
    assert d["read_only"] is True
    assert d["earth_engine"] is False
    assert d["computation"] is False


def _load_publish():
    spec = importlib.util.spec_from_file_location(
        "publish_light_db", ROOT / "scripts" / "publish_light_db.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_publish_light_db_full_snapshot_and_manifest(tmp_path):
    pub = _load_publish()
    src = tmp_path / "src.sqlite"
    out = tmp_path / "light.sqlite"
    con = sqlite3.connect(src)
    con.execute("CREATE TABLE climate_monthly(month TEXT, value REAL)")
    con.executemany("INSERT INTO climate_monthly VALUES(?,?)",
                    [("2026-08", 1.0), ("2026-09", 2.0)])
    con.execute("CREATE TABLE daily_update_run(x TEXT)")   # an ops table
    con.execute("INSERT INTO daily_update_run VALUES('internal')")
    con.commit()
    con.close()

    pub.snapshot(src, out)
    assert out.exists()
    man = pub.build_manifest(src, out)
    # FULL copy: every table rides along (user chose full copy)
    assert man["table_count"] == 2
    assert man["coverage"]["climate_monthly"] == "2026-09"   # real probe, not fabricated
    assert man["coverage"]["water_quality"] is None          # absent table -> null, never faked
    assert len(man["sha256"]) == 64 and man["size_bytes"] > 0
    # the snapshot is an independent, readable, faithful copy
    d = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
    tables = {r[0] for r in d.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"climate_monthly", "daily_update_run"} <= tables
    assert d.execute("SELECT COUNT(*) FROM climate_monthly").fetchone()[0] == 2
    d.close()


def test_slim_snapshot_keeps_served_tables_empties_giants(tmp_path):
    """--slim keeps every light-served table at full fidelity but leaves the
    giants + ops ledgers present-but-empty (schema retained -> no endpoint 500)."""
    pub = _load_publish()
    src = tmp_path / "src.sqlite"
    out = tmp_path / "slim.sqlite"
    con = sqlite3.connect(src)
    con.execute("CREATE TABLE climate_monthly(month TEXT, value REAL)")            # served -> kept
    con.executemany("INSERT INTO climate_monthly VALUES(?,?)", [("2026-08", 1.0), ("2026-09", 2.0)])
    con.execute("CREATE INDEX ix_cm ON climate_monthly(month)")
    con.execute("CREATE TABLE grace_regional(month TEXT, twsa_cm REAL)")           # served -> kept
    con.execute("INSERT INTO grace_regional VALUES('2026-08', 5.0)")
    con.execute("CREATE TABLE grace_mascon_monthly(m TEXT)")                       # Map choropleth -> KEPT
    con.executemany("INSERT INTO grace_mascon_monthly VALUES(?)", [("x",)] * 50)
    con.execute("CREATE TABLE source_record(x TEXT)")                              # giant -> emptied
    con.executemany("INSERT INTO source_record VALUES(?)", [("blob",)] * 100)
    con.commit()
    con.close()

    emptied = pub.slim_snapshot(src, out)
    assert set(emptied) == {"source_record"}
    d = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
    tables = {r[0] for r in d.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    # every table's SCHEMA survives (so no endpoint 500s), incl. the emptied ones
    assert {"climate_monthly", "grace_regional", "grace_mascon_monthly",
            "source_record"} <= tables
    # served tables keep their rows (incl. mascon monthly for the Map choropleth)
    assert d.execute("SELECT COUNT(*) FROM climate_monthly").fetchone()[0] == 2
    assert d.execute("SELECT COUNT(*) FROM grace_regional").fetchone()[0] == 1
    assert d.execute("SELECT COUNT(*) FROM grace_mascon_monthly").fetchone()[0] == 50
    assert d.execute("SELECT COUNT(*) FROM source_record").fetchone()[0] == 0
    # index on a kept table is preserved
    assert d.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='ix_cm'").fetchone()
    d.close()
    # the giant ops tables are emptied; the mascon table is NOT (Map needs it)
    assert {"source_record", "processed_scene", "seismicity"} <= pub.SLIM_EMPTY_TABLES
    assert "grace_mascon_monthly" not in pub.SLIM_EMPTY_TABLES
