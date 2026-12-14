"""Product-aware GRACE raster/tile API (INWO-GRACE-RASTER-001b) -- GEE-free.

Covers the packet's binding contracts, all in-process via
starlette.testclient.TestClient (no uvicorn, per CLAUDE.md):

  * the SILENT-SWITCH FIX: default series/metrics serve the CRI PRIMARY (the
    product with grace_source_snapshot.is_primary=1), NOT the lexicographic
    MAX(dataset_version) (which is the standard product); ?product=standard
    switches and self-identifies; every payload distinguishes
    display_grid_degrees (0.5) from effective_support_degrees (~3.0);
  * the sanctioned SUPERSESSION is applied REPRODUCIBLY by the build helper
    (GEE regional lineage superseded_by CRI + a revision_event), and the GEE
    series stays QUERYABLE;
  * raster availability spans 2002-04..latest with missing months observed=false
    and NO asset (never fabricated);
  * per-month raster metadata (observed + missing) and mascon time series;
  * identify returns a MASCON-supported value (mascon_id present), not a point
    claim; out-of-basin + invalid month handled;
  * the TILE pipeline: a pixel equals the source COG cell under NEAREST sampling
    (no interpolation), transparent for a missing month (no previous-month bleed)
    and outside the raster; cacheable. The tile-vs-COG test builds a TINY local
    test raster (test scaffolding, NOT observatory data) and SKIPS if rasterio is
    unavailable -- production COGs are gitignored and absent in CI.
  * no internal filesystem path leaks in any response.

Fixture DBs are built from the tracked schema.sql (never the production DB) and
seeded with the product-identified rows the build writes, then the router is
pointed at them via INWO_DB.
"""
import importlib
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"

from core.analytics import grace_podaac_regional as PR


# --------------------------------------------------------------------------- #
# Fixture DB (schema + a minimal product-identified GRACE observatory)
# --------------------------------------------------------------------------- #
def _fixture_db(path: Path) -> sqlite3.Connection:
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(path)
    for s in ddl.split(";"):
        if s.strip().upper().startswith(("CREATE TABLE", "CREATE INDEX")):
            conn.execute(s + ";")
    # dataset_registry rows: the GEE legacy series + both PO.DAAC products.
    for did, title, src in (
        ("grace_regional_twsa", "GEE regional", "SATELLITE_RETRIEVAL"),
        ("grace_jpl_rl063m04_cri", "PO.DAAC CRI", "SATELLITE_RETRIEVAL"),
        ("grace_jpl_rl063m04_standard", "PO.DAAC standard", "SATELLITE_RETRIEVAL"),
    ):
        conn.execute(
            "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
            "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
            "storage_kind,derived_from) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (did, title, "JPL", "lwe_thickness", "cm_ewh", src, "mascon", "monthly",
             1, 1, "tabular", '["grace_twsa"]'))
    return conn


def _lineage(conn, dataset_id, version, method, revision_state="final",
             superseded_by=None) -> int:
    run_id = f"{version}:{method[:6]}"
    conn.execute(
        "INSERT OR REPLACE INTO ingestion_run(run_id,dataset_id,dataset_version,"
        "processing_version,param_hash,status,attempt,git_commit,n_expected,"
        "n_written) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (run_id, dataset_id, version, "pv", "ph", "completed", 1, "cafe", 1, 1))
    cur = conn.execute(
        "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
        "unit,time_start,time_end,spatial_support,source_class,processing_method,"
        "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
        "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (dataset_id, version, "JPL", "lwe_thickness", "cm_ewh", "2002-04-01",
         "2026-05-01", "mascon", "SATELLITE_RETRIEVAL", method, "pv",
         "2004-01/2009-12", "{}", 1.0, None, revision_state, run_id, "ck", "cafe",
         superseded_by))
    return cur.lastrowid


def _seed_regional(conn, version, region, months, lineage_id):
    for i, m in enumerate(months):
        conn.execute(
            "INSERT INTO grace_regional(region_id,dataset_version,date,month,"
            "twsa_cm,uncertainty_cm,coverage,spatial_support,source_class,"
            "baseline_period,effective_support_note,lineage_id) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (region, version, f"{m}-01", m, float(i) - 1.0, 2.0, 1.0, "mascon",
             "SATELLITE_RETRIEVAL", "2004-01/2009-12",
             f"PO.DAAC {version}", lineage_id))


def _seed_snapshot(conn, internal_id, collection, cri, is_primary, lineage_id,
                   first="2002-04", last="2026-05"):
    conn.execute(
        "INSERT INTO grace_source_snapshot(internal_product_id,collection_id,"
        "coastline_resolution_improvement,is_primary,filename,sha256,size_bytes,"
        "source_archive,product_version,processing_version,baseline_period,"
        "baseline_attr,unit,source_class,first_month,last_month,n_observed,"
        "n_missing,has_uncertainty,has_mascon_id,ingested_at,git_commit,lineage_id) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (internal_id, collection, int(cri), int(is_primary),
         "GRCTellus.example.nc", "deadbeef", 100, "PO.DAAC", "v3.0", "RL06.3Mv04",
         "2004-01/2009-12", "2004.000 to 2009.999", "cm_ewh", "SATELLITE_RETRIEVAL",
         first, last, 3, 2, 1, 1, "relinked", "cafe", lineage_id))


def _seed_availability(conn, internal_id, entries):
    for month, status, reason, has_raster in entries:
        conn.execute(
            "INSERT INTO grace_month_availability(internal_product_id,month,status,"
            "reason,has_raster) VALUES(?,?,?,?,?)",
            (internal_id, month, status, reason, has_raster))


def _seed_mascon(conn, internal_id, mascon_id, bounds, lineage_id, geom=None):
    lon_min, lat_min, lon_max, lat_max = bounds
    if geom is None:
        geom = {"type": "Polygon", "coordinates": [[
            [lon_min, lat_min], [lon_max, lat_min], [lon_max, lat_max],
            [lon_min, lat_max], [lon_min, lat_min]]]}
    conn.execute(
        "INSERT INTO grace_mascon(internal_product_id,mascon_id,lon_min,lat_min,"
        "lon_max,lat_max,n_cells,area_km2,effective_support_degrees,"
        "display_grid_degrees,geometry_geojson,lineage_id) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (internal_id, mascon_id, lon_min, lat_min, lon_max, lat_max, 4, 1000.0,
         3.0, 0.5, json.dumps(geom), lineage_id))


def _seed_mascon_monthly(conn, internal_id, mascon_id, month, twsa, lineage_id):
    conn.execute(
        "INSERT INTO grace_mascon_monthly(internal_product_id,mascon_id,month,"
        "twsa_cm,uncertainty_cm,source_class,lineage_id) VALUES(?,?,?,?,?,?,?)",
        (internal_id, mascon_id, month, twsa, 1.5, "SATELLITE_RETRIEVAL", lineage_id))


def _seed_raster_asset(conn, internal_id, band, month, lineage_id, href):
    conn.execute(
        "INSERT INTO raster_asset(asset_id,dataset_id,dataset_version,variable,"
        "datetime,href,media_type,spatial_support,display_grid_deg,stac_item_href,"
        "lineage_id,checksum,revision_state) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (f"{internal_id}_{band}_{month}", internal_id, internal_id, band,
         f"{month}-01T00:00:00Z", href, "image/tiff; application=geotiff",
         "mascon", 0.5, href + ".json", lineage_id, "ck", "final"))


def _build_products(conn, *, months=("2004-01", "2004-02", "2004-03"),
                    with_mascon_monthly=True):
    """Seed CRI (primary) + standard products + the legacy GEE series."""
    # GEE legacy (the previous primary) -- lexicographically SMALLER than the
    # PO.DAAC ids, so MAX() would pick standard, not this.
    gee_lin = _lineage(conn, "grace_regional_twsa", "JPL_RL06_V04_MASCON",
                       "GEE mirror")
    _seed_regional(conn, "JPL_RL06_V04_MASCON", "nile_basin",
                   ["2004-01", "2004-02"], gee_lin)
    # CRI (primary)
    cri_lin = _lineage(conn, "grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_cri",
                       "PO.DAAC CRI")
    _seed_regional(conn, "grace_jpl_rl063m04_cri", "nile_basin", months, cri_lin)
    _seed_snapshot(conn, "grace_jpl_rl063m04_cri",
                   "TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4", cri=1,
                   is_primary=1, lineage_id=cri_lin)
    # standard (comparison) -- lexicographic MAX of the three versions
    std_lin = _lineage(conn, "grace_jpl_rl063m04_standard",
                       "grace_jpl_rl063m04_standard", "PO.DAAC standard")
    _seed_regional(conn, "grace_jpl_rl063m04_standard", "nile_basin", months, std_lin)
    _seed_snapshot(conn, "grace_jpl_rl063m04_standard",
                   "TELLUS_GRAC-GRFO_MASCON_GRID_RL06.3_V4", cri=0, is_primary=0,
                   lineage_id=std_lin)
    # availability 2002-04..2026-05 with a real gap (2002-06 missing)
    avail = [("2002-04", "observed", None, 1), ("2002-05", "observed", None, 1),
             ("2002-06", "missing", "grace_monthly_dropout_no_solution", 0)]
    for m in months:
        avail.append((m, "observed", None, 1))
    avail.append(("2026-05", "observed", None, 1))
    for pid in ("grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard"):
        _seed_availability(conn, pid, avail)
    # a mascon over a Nile point, per product
    for pid, lin in (("grace_jpl_rl063m04_cri", cri_lin),
                     ("grace_jpl_rl063m04_standard", std_lin)):
        _seed_mascon(conn, pid, 1639, (32.5, 14.5, 33.5, 15.5), lin)
        _seed_raster_asset(conn, pid, "twsa", months[0], lin,
                           f"{pid}/twsa/{months[0][:4]}/{pid}_twsa_{months[0]}.tif")
        _seed_raster_asset(conn, pid, "uncertainty", months[0], lin,
                           f"{pid}/uncertainty/{months[0][:4]}/{pid}_uncertainty_{months[0]}.tif")
        if with_mascon_monthly:
            _seed_mascon_monthly(conn, pid, 1639, months[0], 7.5, lin)
    conn.commit()


def _client(db_path, monkeypatch):
    monkeypatch.setenv("INWO_DB", str(db_path))
    import core.api.grace as grace_mod
    importlib.reload(grace_mod)
    import core.api.app as app_mod
    importlib.reload(app_mod)
    from starlette.testclient import TestClient
    return TestClient(app_mod.app)


# --------------------------------------------------------------------------- #
# 1. THE SILENT-SWITCH FIX: default => CRI primary (never lexicographic MAX)
# --------------------------------------------------------------------------- #
def test_default_series_is_cri_primary_not_lexicographic_max(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    b = _client(db, monkeypatch).get("/api/v1/grace/region/nile_basin/series").json()
    p = b["product"]
    # DELIBERATE primary: the is_primary=1 (CRI) product, NOT the lexicographic
    # MAX(dataset_version) which is grace_jpl_rl063m04_standard.
    assert p["internal_product_id"] == "grace_jpl_rl063m04_cri"
    assert p["is_primary"] is True
    assert p["coastline_resolution_improvement"] is True
    assert p["internal_product_id"] != "grace_jpl_rl063m04_standard"
    # full self-identifying product block
    for k in ("collection_id", "product_version", "processing_version",
              "baseline_period", "unit", "source_class"):
        assert p[k], f"missing product identity field {k}"
    assert p["source_class"] == "SATELLITE_RETRIEVAL"     # never groundwater
    # display vs effective resolution are DISTINCT everywhere
    assert p["display_grid_degrees"] == 0.5
    assert p["effective_support_degrees"] == 3.0
    assert b["display_grid_degrees"] == 0.5
    assert b["effective_support_degrees"] == 3.0
    assert "leakage correction" in p["cri_note"].lower()
    assert "downscaling" in p["cri_note"].lower()


def test_metrics_default_is_cri_primary(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    b = _client(db, monkeypatch).get("/api/v1/grace/region/nile_basin/metrics").json()
    assert b["product"]["internal_product_id"] == "grace_jpl_rl063m04_cri"
    assert b["product"]["is_primary"] is True
    assert b["display_grid_degrees"] == 0.5 and b["effective_support_degrees"] == 3.0


def test_product_standard_switches_and_self_identifies(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    cl = _client(db, monkeypatch)
    b = cl.get("/api/v1/grace/region/nile_basin/series?product=standard").json()
    p = b["product"]
    assert p["internal_product_id"] == "grace_jpl_rl063m04_standard"
    assert p["is_primary"] is False
    assert p["coastline_resolution_improvement"] is False
    assert p["display_grid_degrees"] == 0.5 and p["effective_support_degrees"] == 3.0
    # explicit ?product=cri still returns CRI
    bc = cl.get("/api/v1/grace/region/nile_basin/series?product=cri").json()
    assert bc["product"]["internal_product_id"] == "grace_jpl_rl063m04_cri"


def test_unknown_product_rejected(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    r = _client(db, monkeypatch).get("/api/v1/grace/region/nile_basin/series?product=foo")
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# 2. Sanctioned supersession applied REPRODUCIBLY (build helper) + queryable
# --------------------------------------------------------------------------- #
def test_supersession_reproducible_and_gee_still_queryable(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.commit()
    # apply supersession exactly as the no-network build does (idempotent)
    s1 = PR.apply_gee_supersession(conn, git_commit="cafe")
    s2 = PR.apply_gee_supersession(conn, git_commit="cafe")   # re-run => no dupes
    conn.commit()
    assert s1["superseded"] is True and s1["revision_event"] is True
    assert s2["superseded"] is False and s2["revision_event"] is False   # idempotent

    old = conn.execute(
        "SELECT revision_state, superseded_by FROM dataset_lineage "
        "WHERE dataset_id='grace_regional_twsa' AND dataset_version='JPL_RL06_V04_MASCON'"
    ).fetchone()
    assert old[0] == "superseded"
    cri = conn.execute(
        "SELECT lineage_id FROM dataset_lineage WHERE dataset_id='grace_jpl_rl063m04_cri'"
    ).fetchone()[0]
    assert old[1] == cri     # superseded_by the CRI lineage
    # exactly one revision_event, from GEE -> CRI product
    evs = conn.execute(
        "SELECT reason_code, source_version_from, source_version_to FROM revision_event"
    ).fetchall()
    assert len(evs) == 1
    assert evs[0][1] == "JPL_RL06_V04_MASCON"
    assert evs[0][2] == "grace_jpl_rl063m04_cri"
    # the GEE series is SUPERSEDED, not deleted -> still queryable
    n = conn.execute(
        "SELECT COUNT(*) FROM grace_regional WHERE dataset_version='JPL_RL06_V04_MASCON'"
    ).fetchone()[0]
    assert n > 0
    conn.close()


def test_supersession_noop_without_cri(tmp_path):
    """A DB with the GEE series but no CRI lineage: supersession is deferred, not
    forced (no partial state)."""
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    gee = _lineage(conn, "grace_regional_twsa", "JPL_RL06_V04_MASCON", "GEE")
    _seed_regional(conn, "JPL_RL06_V04_MASCON", "nile_basin", ["2004-01"], gee)
    conn.commit()
    s = PR.apply_gee_supersession(conn, git_commit="cafe")
    assert s["superseded"] is False and s["revision_event"] is False
    assert "CRI primary" in s["reason"]
    conn.close()


# --------------------------------------------------------------------------- #
# 3. Raster availability: full month grid, missing months first-class
# --------------------------------------------------------------------------- #
def test_availability_spans_record_with_missing_no_asset(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    a = _client(db, monkeypatch).get("/api/v1/grace/rasters/availability").json()
    assert a["record_start"] == "2002-04"
    # Record end grows with JPL releases; pin a verified floor, not equality.
    assert a["record_end"] >= "2026-05"
    assert a["product"]["internal_product_id"] == "grace_jpl_rl063m04_cri"
    by = {e["month"]: e for e in a["availability"]}
    # a genuine missing month is PRESENT with observed=false and NO asset
    assert by["2002-06"]["observed"] is False
    assert by["2002-06"]["asset_available"] is False
    assert by["2002-06"]["uncertainty_available"] is False
    assert by["2002-06"]["quality_flags"]["gap_filled"] is False
    # an observed month with a linked COG asset
    assert by["2004-01"]["observed"] is True
    assert by["2004-01"]["asset_available"] is True


def test_availability_full_record_real_db():
    """Real-DB smoke: availability must span 2002-04..2026-05 with missing months
    (skips if the production DB lacks PO.DAAC snapshots)."""
    db = ROOT / "data" / "inwo_observatory.sqlite"
    if not db.exists():
        pytest.skip("no production DB")
    c = sqlite3.connect(db)
    has = c.execute("SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name='grace_source_snapshot'").fetchone()
    n = c.execute("SELECT COUNT(*) FROM grace_source_snapshot").fetchone()[0] if has else 0
    c.close()
    if not n:
        pytest.skip("no PO.DAAC snapshots in production DB")
    from starlette.testclient import TestClient
    import core.api.grace as grace_mod
    importlib.reload(grace_mod)
    import core.api.app as app_mod
    importlib.reload(app_mod)
    a = TestClient(app_mod.app).get("/api/v1/grace/rasters/availability").json()
    assert a["record_start"] == "2002-04"
    # Record end grows with JPL releases; pin a verified floor, not equality.
    assert a["record_end"] >= "2026-05"
    assert any(not e["observed"] for e in a["availability"])       # real gaps
    assert all(not (e["observed"] is False and e["asset_available"]) for e in a["availability"])


# --------------------------------------------------------------------------- #
# 4. Monthly raster metadata (observed + missing)
# --------------------------------------------------------------------------- #
def test_raster_month_observed_and_missing(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    cl = _client(db, monkeypatch)
    ob = cl.get("/api/v1/grace/rasters/2004-01").json()
    assert ob["observed"] is True
    assert ob["tile_url_template"].startswith("/api/v1/tiles/grace/twsa/2004-01/")
    assert "product=cri" in ob["tile_url_template"]
    assert ob["legend"]["symmetric_limit_cm"] > 0
    assert ob["display_grid_degrees"] == 0.5 and ob["effective_support_degrees"] == 3.0
    assert ob["source_class"] == "SATELLITE_RETRIEVAL"
    miss = cl.get("/api/v1/grace/rasters/2002-06").json()
    assert miss["observed"] is False
    assert miss["twsa_asset"] is None
    assert miss["tile_url_template"] is None
    # invalid month (bad month component)
    assert cl.get("/api/v1/grace/rasters/1999-13").status_code == 422


def test_raster_month_out_of_record(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    r = _client(db, monkeypatch).get("/api/v1/grace/rasters/2001-01")
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# 5. Identify -- mascon-supported value (mascon_id present), never a point claim
# --------------------------------------------------------------------------- #
def test_identify_returns_cell_value_and_mascon_mean_context(tmp_path, monkeypatch):
    """INWO-GRACE-RASTER-002: identify's primary twsa is the clicked 0.5 deg CELL
    read from the observed-month COG (so it MATCHES the tile), with the mascon
    spatial mean returned as clearly-labelled context. Here the COG is written
    with a cell value (-105.0) that DIFFERS from the seeded mascon mean (7.5) --
    the FIND-1 coastal case, now correct."""
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)               # seeds mascon_monthly twsa=7.5 for 1639
    conn.close()
    cl = _client(db, monkeypatch)
    import core.api.grace as gm
    rr = tmp_path / "rasters"           # isolated raster root (never touch prod COGs)
    monkeypatch.setattr(gm, "RASTERS_ROOT", rr)
    href = "grace_jpl_rl063m04_cri/twsa/2004/grace_jpl_rl063m04_cri_twsa_2004-01.tif"
    cog = rr / href
    cog.parent.mkdir(parents=True, exist_ok=True)
    # a cell that CONTAINS (33.0, 15.0) with value -105.0, != mascon mean 7.5
    _write_test_cog(cog, [[-105.0]], (32.5, 14.5, 33.5, 15.5))
    b = cl.get("/api/v1/grace/identify?month=2004-01&lon=33.0&lat=15.0").json()
    assert b["in_basin"] is True
    assert b["mascon_id"] == 1639             # mascon-supported, still present
    assert b["spatial_support"] == "mascon"
    assert b["value_type"] == "display_cell"
    assert b["cell_value_status"] == "ok"
    assert b["twsa"] == -105.0                # the CLICKED CELL (matches the tile)
    assert b["mascon_mean_twsa"] == 7.5       # ~3 deg mascon mean, as context
    assert b["twsa"] != b["mascon_mean_twsa"]  # the FIND-1 divergence, corrected
    assert b["source_class"] == "SATELLITE_RETRIEVAL"
    assert b["display_grid_degrees"] == 0.5 and b["effective_support_degrees"] == 3.0
    cav = b["caveat"].lower()
    assert "not an independent point observation" in cav
    assert "~3 deg mascons" in cav
    assert "cri" in cav and "redistribut" in cav
    assert "not groundwater" in cav


def test_identify_standard_cell_equals_mascon_value_uniform(tmp_path, monkeypatch):
    """For the standard product the cells within a mascon are uniform, so the cell
    value equals the mascon value (write the COG cell == the seeded mascon mean)."""
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)               # standard mascon_monthly twsa=7.5
    conn.close()
    cl = _client(db, monkeypatch)
    import core.api.grace as gm
    rr = tmp_path / "rasters"
    monkeypatch.setattr(gm, "RASTERS_ROOT", rr)
    href = ("grace_jpl_rl063m04_standard/twsa/2004/"
            "grace_jpl_rl063m04_standard_twsa_2004-01.tif")
    cog = rr / href
    cog.parent.mkdir(parents=True, exist_ok=True)
    _write_test_cog(cog, [[7.5]], (32.5, 14.5, 33.5, 15.5))   # uniform: == mascon
    b = cl.get("/api/v1/grace/identify?month=2004-01&lon=33.0&lat=15.0"
               "&product=standard").json()
    assert b["cell_value_status"] == "ok"
    assert b["twsa"] == 7.5
    assert b["mascon_mean_twsa"] == 7.5
    assert b["twsa"] == b["mascon_mean_twsa"]   # uniform product


def test_identify_cog_absent_reports_unavailable_keeps_mascon_id(tmp_path, monkeypatch):
    """Observed month whose COG is absent on this node: the cell value is honestly
    unavailable (never fabricated), but mascon_id + the mascon-mean context stay.

    RASTERS_ROOT is pointed at an EMPTY dir so this holds even where production
    COGs exist (deterministic, not gated on absence)."""
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    cl = _client(db, monkeypatch)
    import core.api.grace as gm
    monkeypatch.setattr(gm, "RASTERS_ROOT", tmp_path / "no_rasters_here")
    b = cl.get("/api/v1/grace/identify?month=2004-01&lon=33.0&lat=15.0").json()
    assert b["in_basin"] is True
    assert b["mascon_id"] == 1639               # mascon_id still present
    assert b["observed"] is True
    assert b["twsa"] is None                    # no fabricated cell value
    assert b["cell_value_status"] == "cog_unavailable_on_node"
    assert b["mascon_mean_twsa"] == 7.5         # mascon-mean context still available


def test_identify_out_of_basin_and_bad_month(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    cl = _client(db, monkeypatch)
    out = cl.get("/api/v1/grace/identify?month=2004-01&lon=-50.0&lat=0.0").json()
    assert out["in_basin"] is False
    assert out["mascon_id"] is None
    assert out["twsa"] is None                 # no fabricated value
    assert out["mascon_mean_twsa"] is None
    assert cl.get("/api/v1/grace/identify?month=1999-13&lon=33&lat=15").status_code == 422


def test_identify_missing_month_no_fabricated_value(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    b = _client(db, monkeypatch).get(
        "/api/v1/grace/identify?month=2002-06&lon=33.0&lat=15.0").json()
    assert b["in_basin"] is True
    assert b["mascon_id"] == 1639               # mascon_id still returned
    assert b["observed"] is False
    assert b["twsa"] is None                    # missing month -> no value fabricated
    assert b["mascon_mean_twsa"] is None        # no mascon monthly row for a gap


# --------------------------------------------------------------------------- #
# 6. Mascon time series
# --------------------------------------------------------------------------- #
def test_mascon_timeseries(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    b = _client(db, monkeypatch).get("/api/v1/grace/mascons/1639/timeseries").json()
    assert b["mascon_id"] == 1639
    assert b["product"]["internal_product_id"] == "grace_jpl_rl063m04_cri"
    assert b["spatial_support"] == "mascon"
    assert b["display_grid_degrees"] == 0.5 and b["effective_support_degrees"] == 3.0
    assert b["n_months"] == 1 and b["series"][0]["twsa_cm"] == 7.5
    # unknown mascon -> 404
    assert _client(db, monkeypatch).get(
        "/api/v1/grace/mascons/99999/timeseries").status_code == 404


# --------------------------------------------------------------------------- #
# 7. No filesystem path leakage anywhere
# --------------------------------------------------------------------------- #
def test_no_filesystem_path_leak(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn)
    conn.close()
    cl = _client(db, monkeypatch)
    for path in ("/api/v1/grace/region/nile_basin/series",
                 "/api/v1/grace/region/nile_basin/series?product=standard",
                 "/api/v1/grace/rasters/availability",
                 "/api/v1/grace/rasters/2004-01",
                 "/api/v1/grace/identify?month=2004-01&lon=33&lat=15",
                 "/api/v1/grace/mascons/1639/timeseries"):
        txt = cl.get(path).text
        for leak in ("/home/", str(ROOT), "data/rasters/", ".sqlite", ".nc"):
            assert leak not in txt, f"{leak!r} leaked in {path}"


# --------------------------------------------------------------------------- #
# 8. TILE pipeline: nearest sampling equals the source COG cell; transparency
#    (builds a TINY local test raster -- test scaffolding, not observatory data)
# --------------------------------------------------------------------------- #
rasterio = pytest.importorskip("rasterio")


def _write_test_cog(path: Path, values, bbox):
    """Write a tiny north-up EPSG:4326 GeoTIFF (test scaffolding only)."""
    import numpy as np
    from rasterio.transform import from_bounds
    arr = np.asarray(values, dtype="float32")
    h, w = arr.shape
    lon_min, lat_min, lon_max, lat_max = bbox
    with rasterio.open(
            path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
            crs="EPSG:4326", nodata=float("nan"),
            transform=from_bounds(lon_min, lat_min, lon_max, lat_max, w, h)) as dst:
        dst.write(arr, 1)


def _decode_png(png_bytes):
    import io as _io
    import numpy as np
    from PIL import Image
    return np.array(Image.open(_io.BytesIO(png_bytes)).convert("RGBA"))


def test_tile_pixel_equals_source_cell_nearest(tmp_path, monkeypatch):
    """A rendered tile pixel colour equals the fixed-scale colour of the single
    source COG cell it falls in (NEAREST -- no interpolation/smoothing)."""
    import numpy as np
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    months = ("2004-01",)
    _build_products(conn, months=months)
    conn.close()

    # a 2x2 cell raster covering a small area; distinct values per cell
    bbox = (32.0, 14.0, 34.0, 16.0)   # lon 32..34, lat 14..16 (2 deg -> 2x2 @1deg)
    grid = [[-30.0, 30.0], [0.0, 10.0]]  # row0 = north (lat 15..16), row1 = south
    href = "grace_jpl_rl063m04_cri/twsa/2004/grace_jpl_rl063m04_cri_twsa_2004-01.tif"
    cog = ROOT / "data" / "rasters" / href
    # write into the module's RASTERS_ROOT (real path the router reads); clean up
    cog.parent.mkdir(parents=True, exist_ok=True)
    created = not cog.exists()
    _write_test_cog(cog, grid, bbox)
    try:
        import core.api.grace as gm
        importlib.reload(gm)
        cfg = gm._tile_config()
        limit = cfg["symmetric_limit_cm"]
        lut = gm._colormap_lut(cfg, 256)

        # pick a WebMercator tile fully inside the raster and sample its centre
        # pixel; compare to the fixed-scale colour of the source cell there.
        # Use identify-free direct render: choose z/x/y covering ~lon33/lat15.5.
        # Compute the tile that contains (33.0, 15.5).
        import math
        lon, lat = 33.0, 15.5
        z = 8
        n = 2 ** z
        xt = int((lon + 180.0) / 360.0 * n)
        lat_rad = math.radians(lat)
        yt = int((1 - math.asinh(math.tan(lat_rad)) / math.pi) / 2 * n)

        png = gm._render_tile_png(cog, z, xt, yt, cfg, 256)
        img = _decode_png(png)
        # the tile is small; find its geographic centre and the source cell value
        lon_min, lat_min, lon_max, lat_max = gm._tile_to_bounds(z, xt, yt)
        clon = (lon_min + lon_max) / 2
        clat = (lat_min + lat_max) / 2
        # which source cell? row0 = lat 15..16, col1 = lon 33..34 -> value 30.0
        col = 0 if clon < 33.0 else 1
        row = 0 if clat >= 15.0 else 1
        src_val = grid[row][col]
        exp_idx = int(round((np.clip(src_val, -limit, limit) + limit) / (2 * limit) * 255))
        exp_rgb = lut[exp_idx]
        # centre pixel of the tile
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
        got = img[cy, cx]
        assert got[3] == 255, "expected opaque data pixel"
        # exact nearest colour (allow +/-1 for rounding in the ramp)
        assert abs(int(got[0]) - int(exp_rgb[0])) <= 1
        assert abs(int(got[1]) - int(exp_rgb[1])) <= 1
        assert abs(int(got[2]) - int(exp_rgb[2])) <= 1
    finally:
        if created:
            cog.unlink(missing_ok=True)


def test_tile_missing_month_is_transparent_no_bleed(tmp_path, monkeypatch):
    """A missing month renders fully transparent -- NEVER the previous month."""
    import numpy as np
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn, months=("2004-01",))
    conn.close()
    cl = _client(db, monkeypatch)
    # 2002-06 is a genuine gap: transparent tile, no COG read, cacheable
    t = cl.get("/api/v1/tiles/grace/twsa/2002-06/8/149/108.png")
    assert t.status_code == 200
    assert t.headers["content-type"] == "image/png"
    assert "max-age" in t.headers.get("Cache-Control", "")
    img = _decode_png(t.content)
    assert img[..., 3].max() == 0, "missing-month tile must be fully transparent"


def test_tile_observed_but_cog_absent_is_404_not_fabricated(tmp_path, monkeypatch):
    """Observed month whose COG binary is absent on this node -> honest 404, never
    a fabricated/blank frame masquerading as data."""
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _build_products(conn, months=("2004-01",))
    conn.close()
    # ensure the COG really is absent
    href = ROOT / "data" / "rasters" / "grace_jpl_rl063m04_cri" / "twsa" / "2004" / \
        "grace_jpl_rl063m04_cri_twsa_2004-01.tif"
    if href.exists():
        pytest.skip("production COG present")
    r = _client(db, monkeypatch).get("/api/v1/tiles/grace/twsa/2004-01/8/149/108.png")
    assert r.status_code == 404
