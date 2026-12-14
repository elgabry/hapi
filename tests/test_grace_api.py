"""GRACE regional API (INWO-GRACE-004) -- serialization-only, GEE-free.

The router reads the persisted grace_regional / grace_regional_metric / data_gap
/ dataset_lineage rows and shapes JSON. It recomputes NO science. These tests:

  - build an ISOLATED fixture DB from the tracked schema.sql (never production),
    seed a small labelled series WITH a genuine gap month, point the router at it
    via the INWO_DB env var, and exercise the three endpoints in-process with
    starlette.testclient.TestClient (no uvicorn, per CLAUDE.md);
  - assert the no-data ENVELOPE: a gap month is twsa_cm=null + status='no_data',
    NEVER 0, never interpolated; observed months are status='ok';
  - assert source_class discipline: SATELLITE_RETRIEVAL on the series, DERIVED on
    the metrics; effective_support / provenance surfaced;
  - assert the HONEST 503 when the GRACE tables are empty / DB absent;
  - a real-DB smoke test that SKIPS when data/inwo_observatory.sqlite lacks GRACE
    rows (repo skip-if-DB pattern).

No science is recomputed here or in the router -- the fixture writes rows via the
existing grace_regional_store writers, exactly as the build script does.
"""
import importlib
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"

from core.analytics import grace_regional as R
from core.analytics import grace_regional_store as RS
from core.ingestion import grace as G


# --------------------------------------------------------------------------- #
# Fixture DB seeded from the tracked schema (mirrors test_grace_regional.py)
# --------------------------------------------------------------------------- #
def _fixture_db(path: Path):
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(path)
    for s in ddl.split(";"):
        if s.strip().upper().startswith(("CREATE TABLE", "CREATE INDEX")):
            conn.execute(s + ";")
    conn.execute(
        "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
        "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
        "storage_kind,derived_from) VALUES('grace_regional_twsa','R','JPL',"
        "'lwe_thickness','cm_ewh','SATELLITE_RETRIEVAL','mascon','monthly',1,1,"
        "'tabular','[\"grace_twsa\"]')")
    conn.execute(
        "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
        "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
        "storage_kind,derived_from) VALUES('grace_regional_metrics','M','INWO',"
        "'twsa_metrics','mixed','DERIVED','mascon','record',0,0,'tabular',"
        "'[\"grace_twsa\"]')")
    return conn


def _series(pairs, region="nile_basin"):
    out = []
    for mk, v in pairs:
        ts, te = G.month_bounds(mk)
        out.append(R.RegionMonth(region_id=region, month=mk, twsa_cm=v,
                                 uncertainty_cm=None, coverage=1.0,
                                 time_start=ts, time_end=te))
    return out


def _seed_region(conn, region, pairs, gap_key, gap_end, version="v1",
                 baseline="2004-01/2009-12"):
    """Write a region's mean series + metrics + a data_gap run, as the build
    script does (namespaced data_gap key: '<region>:<gap_start>')."""
    series = _series(pairs, region=region)
    metrics = R.compute_region_metrics(series)
    run_mean = RS.upsert_ingestion_run(
        conn, dataset_id=RS.MEAN_DATASET_ID, version=version, processing_version="p",
        param_hash=f"phm-{region}", git_commit="deadbeef", status="completed",
        n_expected=len(series), n_written=len(series))
    lin_mean = RS.insert_lineage(
        conn, dataset_id=RS.MEAN_DATASET_ID, version=version, provider="JPL",
        time_start=series[0].time_start, time_end=series[-1].time_end, checksum="c",
        run_id=run_mean, git_commit="deadbeef", processing_version="p", coverage=1.0,
        uncertainty_cm=None, n_written=len(series),
        processing_method="area-weighted mean", baseline_period=baseline,
        derived_from=["grace_twsa"])
    RS.insert_regional_series(conn, series=series, version=version,
                              lineage_id=lin_mean, source_class=R.MEAN_SOURCE_CLASS,
                              baseline_period=baseline, effective_support_note=None)
    # a genuine gap run, keyed exactly as build_grace_regional.py writes it
    conn.execute(
        "INSERT OR REPLACE INTO data_gap(dataset_id,period_start,period_end,reason,"
        "lineage_id) VALUES(?,?,?,?,?)",
        (RS.MEAN_DATASET_ID, f"{region}:{gap_key}", gap_end,
         "no GRACE solution (instrument gap)", lin_mean))
    run_met = RS.upsert_ingestion_run(
        conn, dataset_id=RS.METRIC_DATASET_ID, version=version, processing_version="p",
        param_hash=f"phmet-{region}", git_commit="deadbeef", status="completed",
        n_expected=4, n_written=4)
    lin_met = RS.insert_lineage(
        conn, dataset_id=RS.METRIC_DATASET_ID, version=version, provider="INWO",
        time_start=series[0].time_start, time_end=series[-1].time_end, checksum="c",
        run_id=run_met, git_commit="deadbeef", processing_version="p", coverage=1.0,
        uncertainty_cm=None, n_written=len(series),
        processing_method="derived metrics", baseline_period=None,
        derived_from=list(R.METRIC_DERIVED_FROM))
    RS.insert_region_metrics(conn, region_id=region, version=version, metrics=metrics,
                             lineage_id=lin_met, source_class=R.METRIC_SOURCE_CLASS)
    conn.commit()


def _client(db_path, monkeypatch):
    """A TestClient bound to the app whose grace router points at db_path."""
    monkeypatch.setenv("INWO_DB", str(db_path))
    # re-import so the module-level DB_PATH picks up the env var
    import core.api.grace as grace_mod
    importlib.reload(grace_mod)
    import core.api.app as app_mod
    importlib.reload(app_mod)
    from starlette.testclient import TestClient
    return TestClient(app_mod.app)


# --------------------------------------------------------------------------- #
# 1. no-data envelope (the core contract) -- GEE-free
# --------------------------------------------------------------------------- #
def test_series_gap_month_is_null_and_no_data_never_zero(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    # 2004-02 genuinely absent between 2004-01 and 2004-03; declared a data_gap.
    _seed_region(conn, "nile_basin",
                 [("2004-01", 1.0), ("2004-03", 3.0), ("2005-01", 5.0)],
                 gap_key="2004-02", gap_end="2004-02")
    conn.close()

    r = _client(db, monkeypatch).get("/api/v1/grace/region/nile_basin/series")
    assert r.status_code == 200, r.text
    body = r.json()

    by = {p["month"]: p for p in body["series"]}
    # observed months present + status ok
    assert by["2004-01"]["status"] == "ok" and by["2004-01"]["twsa_cm"] == 1.0
    assert by["2004-03"]["status"] == "ok"
    # the gap month appears EXPLICITLY as null + no_data, NEVER 0, never interpolated
    assert "2004-02" in by, "gap month must be surfaced explicitly"
    assert by["2004-02"]["twsa_cm"] is None
    assert by["2004-02"]["status"] == "no_data"
    assert by["2004-02"]["twsa_cm"] != 0
    # n_months counts OBSERVED months only (the gap is not an observation)
    assert body["n_months"] == 3
    # top-level gaps array carries the raw run (de-namespaced)
    assert any(g["period_start"] == "2004-02" for g in body["gaps"])
    # provenance is surfaced
    assert body["provenance"]["dataset_version"] == "v1"
    assert body["provenance"]["git_commit"] == "deadbeef"


def test_series_source_class_and_support(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _seed_region(conn, "nile_basin",
                 [("2004-01", 1.0), ("2004-02", 2.0), ("2004-03", 3.0), ("2005-01", 4.0)],
                 gap_key="2010-01", gap_end="2010-01")
    conn.close()

    body = _client(db, monkeypatch).get("/api/v1/grace/region/nile_basin/series").json()
    # series is a SATELLITE_RETRIEVAL (total water storage, never groundwater)
    assert body["source_class"] == "SATELLITE_RETRIEVAL"
    assert body["spatial_support"] == "mascon"
    assert body["effective_support"] == "mascon"
    assert body["baseline_period"] == "2004-01/2009-12"
    # the variable is labelled total water storage, never groundwater; the caveat
    # explicitly DISCLAIMS groundwater (that mention is correct and required).
    assert body["variable"] == "total_water_storage_anomaly"
    assert "not groundwater" in body["caveat"].lower()
    assert "reservoir" in body["caveat"].lower()   # basin-scale-only caveat present


def test_metrics_source_class_derived(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _seed_region(conn, "nile_basin",
                 [("2004-01", 1.0), ("2004-02", 2.0), ("2004-03", 3.0), ("2005-01", 4.0)],
                 gap_key="2010-01", gap_end="2010-01")
    conn.close()

    body = _client(db, monkeypatch).get("/api/v1/grace/region/nile_basin/metrics").json()
    assert body["source_class"] == "DERIVED"
    assert body["metrics"], "expected >=1 derived metric"
    for m in body["metrics"]:
        assert m["source_class"] == "DERIVED"
        assert m["derived_from"] == ["grace_twsa"]
        # uncertainty is null where the analytics layer left it null (never 0)
        assert m["uncertainty"] is None or isinstance(m["uncertainty"], float)
    names = {m["metric"] for m in body["metrics"]}
    assert R.METRIC_TREND in names


def test_regions_listing(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _seed_region(conn, "nile_basin",
                 [("2004-01", 1.0), ("2004-02", 2.0)],
                 gap_key="2010-01", gap_end="2010-01")
    conn.close()

    body = _client(db, monkeypatch).get("/api/v1/grace/regions").json()
    by = {r["region_id"]: r for r in body}
    assert "nile_basin" in by
    assert by["nile_basin"]["has_data"] is True
    assert by["nile_basin"]["n_months"] == 2
    assert by["nile_basin"]["effective_support"] == "mascon"
    # a configured subbasin with no rows is listed honestly with has_data False
    assert "blue_nile" in by
    assert by["blue_nile"]["has_data"] is False
    assert by["blue_nile"]["n_months"] == 0


# --------------------------------------------------------------------------- #
# 2. honest empty/503 states -- GEE-free
# --------------------------------------------------------------------------- #
def test_503_when_grace_tables_empty(tmp_path, monkeypatch):
    """DB exists but grace_regional is empty -> honest 503, never fabricated."""
    db = tmp_path / "empty.sqlite"
    conn = _fixture_db(db)          # schema only, no grace rows
    conn.close()
    cl = _client(db, monkeypatch)
    for path in ("/api/v1/grace/regions",
                 "/api/v1/grace/region/nile_basin/series",
                 "/api/v1/grace/region/nile_basin/metrics"):
        r = cl.get(path)
        assert r.status_code == 503, (path, r.status_code, r.text)
        assert "build_grace_regional" in r.json()["detail"]


def test_503_when_db_absent(tmp_path, monkeypatch):
    db = tmp_path / "missing.sqlite"     # never created
    r = _client(db, monkeypatch).get("/api/v1/grace/region/nile_basin/series")
    assert r.status_code == 503
    assert "not built" in r.json()["detail"]


def test_404_unknown_region(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    conn = _fixture_db(db)
    _seed_region(conn, "nile_basin", [("2004-01", 1.0), ("2004-02", 2.0)],
                 gap_key="2010-01", gap_end="2010-01")
    conn.close()
    # a per-reservoir id must never be a valid GRACE region
    r = _client(db, monkeypatch).get("/api/v1/grace/region/GERD/series")
    assert r.status_code == 404


# --------------------------------------------------------------------------- #
# 3. real DB smoke test -- SKIP when the production DB lacks GRACE rows
# --------------------------------------------------------------------------- #
def _prod_has_grace() -> bool:
    db = ROOT / "data" / "inwo_observatory.sqlite"
    if not db.exists():
        return False
    try:
        c = sqlite3.connect(db)
        t = c.execute("SELECT name FROM sqlite_master WHERE type='table' "
                      "AND name='grace_regional'").fetchone()
        if t is None:
            return False
        n = c.execute("SELECT COUNT(*) FROM grace_regional").fetchone()[0]
        c.close()
        return n > 0
    except Exception:
        return False


@pytest.mark.skipif(not _prod_has_grace(),
                    reason="no GRACE rows in data/inwo_observatory.sqlite")
def test_real_db_series_shape(monkeypatch):
    monkeypatch.delenv("INWO_DB", raising=False)
    import core.api.grace as grace_mod
    importlib.reload(grace_mod)
    import core.api.app as app_mod
    importlib.reload(app_mod)
    from starlette.testclient import TestClient
    cl = TestClient(app_mod.app)

    regions = cl.get("/api/v1/grace/regions").json()
    with_data = [r for r in regions if r["has_data"]]
    assert with_data, "prod DB reported GRACE rows but no region has data"
    rid = with_data[0]["region_id"]
    body = cl.get(f"/api/v1/grace/region/{rid}/series").json()
    assert body["source_class"] == "SATELLITE_RETRIEVAL"
    assert body["spatial_support"] == "mascon"
    for p in body["series"]:
        assert p["status"] in ("ok", "no_data")
        if p["status"] == "no_data":
            assert p["twsa_cm"] is None      # never 0 for a gap
    met = cl.get(f"/api/v1/grace/region/{rid}/metrics").json()
    assert met["source_class"] == "DERIVED"
