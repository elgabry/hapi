"""Committed-CSV round-trip for GRACE regional series/metrics/gaps (INWO-GRACE-006).

GEE-free. Proves that build_observatory_db.py can rebuild the GRACE regional
tables from committed CSVs (data/grace/*.csv) WITHOUT touching GEE, reproducing
identical grace_regional / grace_regional_metric / data_gap rows and re-deriving
the matching dataset_lineage + ingestion_run rows.

Covers (binding scientific integrity):
  - source_class discipline (mean=SATELLITE_RETRIEVAL, metrics=DERIVED);
  - baseline 2004-01/2009-12 stamped from the CSV (never re-inferred);
  - absent region-months stay ABSENT (no row; no 0-fill);
  - NULL uncertainty round-trips as NULL (blank CSV cell -> None, never 0);
  - determinism/idempotence: two re-ingests yield identical rows;
  - write -> read round-trip: writing the compute outputs then re-ingesting
    reproduces the same rows a live GEE build would have written.

A tiny live build_grace_regional smoke path is gated to SKIP when `ee` is
unavailable, matching the repo's skip-never-fail pattern.
"""
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "grace"

from core.ingestion import grace as G
from core.analytics import grace_regional as R
from core.analytics import grace_regional_store as RS


# ---------------------------------------------------------------------------
# Isolated in-memory DB from the tracked schema + the two registry rows the
# real build seeds from config/datasets.yaml (never touches production).
# ---------------------------------------------------------------------------
def _fixture_db():
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(":memory:")
    stmts = [s.strip() for s in ddl.split(";")
             if s.strip().upper().startswith("CREATE TABLE")]
    for s in stmts:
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


def _reingest(conn, grace_dir, commit="cafef00d", pv="pv-test"):
    return RS.reingest_regional_csvs(conn, grace_dir, git_commit=commit,
                                     processing_version=pv)


# ---------------------------------------------------------------------------
# 1. Labelled-fixture re-ingest reproduces the expected rows.
# ---------------------------------------------------------------------------
def test_reingest_fixture_reproduces_series_rows():
    conn = _fixture_db()
    counts = _reingest(conn, FIXTURES)
    # 5 observed region-months in the fixture (3 nile_basin + 2 blue_nile)
    assert counts["grace_regional"] == 5
    rows = conn.execute(
        "SELECT region_id,month,twsa_cm,uncertainty_cm,coverage,spatial_support,"
        "source_class,baseline_period,date FROM grace_regional "
        "ORDER BY region_id,month").fetchall()
    by = {(r[0], r[1]): r for r in rows}
    # exact value round-trip
    assert by[("nile_basin", "2004-01")][2] == pytest.approx(1.5)
    assert by[("nile_basin", "2004-04")][2] == pytest.approx(2.25)
    # date column derived as YYYY-MM-01
    assert by[("nile_basin", "2004-01")][8] == "2004-01-01"
    # spatial_support + baseline stamped straight from the CSV
    assert by[("nile_basin", "2004-01")][5] == "mascon"
    assert by[("nile_basin", "2004-01")][7] == "2004-01/2009-12"


def test_reingest_source_class_discipline():
    conn = _fixture_db()
    _reingest(conn, FIXTURES)
    scs = {r[0] for r in conn.execute("SELECT source_class FROM grace_regional")}
    assert scs == {"SATELLITE_RETRIEVAL"}
    for sc, df in conn.execute(
            "SELECT source_class,derived_from FROM grace_regional_metric"):
        assert sc == "DERIVED"
        assert json.loads(df) == ["grace_twsa"]
    # lineage classification mirrors the products
    assert conn.execute(
        "SELECT source_class FROM dataset_lineage WHERE dataset_id='grace_regional_twsa'"
    ).fetchone()[0] == "SATELLITE_RETRIEVAL"
    assert conn.execute(
        "SELECT source_class FROM dataset_lineage WHERE dataset_id='grace_regional_metrics'"
    ).fetchone()[0] == "DERIVED"


def test_reingest_null_uncertainty_stays_null_never_zero():
    conn = _fixture_db()
    _reingest(conn, FIXTURES)
    # 2004-02 (nile) + both blue_nile months have blank uncertainty -> NULL
    null_unc = conn.execute(
        "SELECT COUNT(*) FROM grace_regional WHERE uncertainty_cm IS NULL").fetchone()[0]
    assert null_unc == 3
    # none were fabricated to 0
    zero_unc = conn.execute(
        "SELECT COUNT(*) FROM grace_regional WHERE uncertainty_cm = 0").fetchone()[0]
    assert zero_unc == 0
    # a metric with blank uncertainty -> NULL (never 0)
    row = conn.execute(
        "SELECT uncertainty FROM grace_regional_metric "
        "WHERE region_id='nile_basin' AND metric='percentile_latest'").fetchone()
    assert row[0] is None


def test_reingest_absent_month_stays_absent():
    conn = _fixture_db()
    _reingest(conn, FIXTURES)
    months = {r[0] for r in conn.execute(
        "SELECT month FROM grace_regional WHERE region_id='nile_basin'")}
    assert months == {"2004-01", "2004-02", "2004-04"}
    assert "2004-03" not in months                       # genuinely absent
    assert conn.execute(
        "SELECT COUNT(*) FROM grace_regional WHERE month='2004-03'").fetchone()[0] == 0


def test_reingest_gap_is_region_namespaced_and_linked():
    conn = _fixture_db()
    _reingest(conn, FIXTURES)
    gaps = conn.execute(
        "SELECT dataset_id,period_start,period_end,reason,lineage_id FROM data_gap"
    ).fetchall()
    assert len(gaps) == 1
    did, ps, pe, reason, lin = gaps[0]
    assert did == "grace_regional_twsa"
    assert ps == "nile_basin:2004-03"                    # region-namespaced
    assert pe == "2004-03"
    assert reason == "grace_monthly_dropout_no_solution"
    # linked to the mean-series lineage of its dataset_version
    assert lin is not None
    lin_dataset = conn.execute(
        "SELECT dataset_id FROM dataset_lineage WHERE lineage_id=?", (lin,)).fetchone()[0]
    assert lin_dataset == "grace_regional_twsa"


def test_reingest_metric_context_and_n_obs_round_trip():
    conn = _fixture_db()
    _reingest(conn, FIXTURES)
    val, unc, unit, aom, n_obs, ctx = conn.execute(
        "SELECT value,uncertainty,unit,as_of_month,n_obs,context_json "
        "FROM grace_regional_metric "
        "WHERE region_id='nile_basin' AND metric='trend_cm_per_yr'").fetchone()
    assert val == pytest.approx(4.2)
    assert unc == pytest.approx(0.9)
    assert unit == "cm/yr"
    assert aom == "2004-04"
    assert n_obs == 3
    assert json.loads(ctx) == {"n": 3, "r2": 0.91}
    # a metric with no context -> NULL context_json (not '{}')
    ctx2 = conn.execute(
        "SELECT context_json FROM grace_regional_metric "
        "WHERE region_id='nile_basin' AND metric='percentile_latest'").fetchone()[0]
    assert ctx2 is None


# ---------------------------------------------------------------------------
# 2. Determinism / idempotence: two re-ingests -> identical rows.
# ---------------------------------------------------------------------------
def _snapshot(conn):
    reg = conn.execute(
        "SELECT region_id,dataset_version,month,twsa_cm,uncertainty_cm,coverage,"
        "spatial_support,source_class,baseline_period,effective_support_note "
        "FROM grace_regional ORDER BY region_id,month").fetchall()
    met = conn.execute(
        "SELECT region_id,dataset_version,metric,value,uncertainty,unit,as_of_month,"
        "n_obs,context_json,source_class,derived_from "
        "FROM grace_regional_metric ORDER BY region_id,metric").fetchall()
    gap = conn.execute(
        "SELECT dataset_id,period_start,period_end,reason FROM data_gap "
        "ORDER BY dataset_id,period_start").fetchall()
    return reg, met, gap


def test_reingest_is_deterministic_across_two_builds():
    a = _fixture_db()
    _reingest(a, FIXTURES)
    snap_a = _snapshot(a)

    b = _fixture_db()
    _reingest(b, FIXTURES)
    snap_b = _snapshot(b)

    assert snap_a == snap_b                               # identical rows, no GEE


def test_reingest_idempotent_when_run_twice_same_db():
    conn = _fixture_db()
    _reingest(conn, FIXTURES)
    snap1 = _snapshot(conn)
    _reingest(conn, FIXTURES)                             # re-run: INSERT OR REPLACE
    snap2 = _snapshot(conn)
    assert snap1 == snap2
    # exactly one ingestion_run per (dataset_id, version) -- no duplicates
    n_runs = conn.execute(
        "SELECT COUNT(*) FROM ingestion_run WHERE dataset_id IN "
        "('grace_regional_twsa','grace_regional_metrics')").fetchone()[0]
    assert n_runs == 2


def test_reingest_missing_csvs_is_noop():
    conn = _fixture_db()
    counts = _reingest(conn, ROOT / "does" / "not" / "exist")
    assert counts == {"grace_regional": 0, "grace_regional_metric": 0, "data_gap": 0}
    assert conn.execute("SELECT COUNT(*) FROM grace_regional").fetchone()[0] == 0


# ---------------------------------------------------------------------------
# 3. Full write -> read cycle: compute outputs -> CSV -> re-ingest reproduces
#    what a live DB build would have written (proves the writer + reader agree).
# ---------------------------------------------------------------------------
def _series(pairs, region, unc=None, note=None, version="V"):
    out = []
    for mk, v, cov in pairs:
        ts, te = G.month_bounds(mk)
        out.append(R.RegionMonth(region_id=region, month=mk, twsa_cm=v,
                                 uncertainty_cm=unc, coverage=cov,
                                 time_start=ts, time_end=te))
    return out


def test_write_then_reingest_round_trip(tmp_path):
    version = "JPL_RL06_V04_MASCON"
    baseline = G.BASELINE_PERIOD
    series = _series([("2004-01", 1.0, 1.0), ("2004-03", 3.0, 0.7)],
                     region="nile_basin", unc=1.5)
    metrics = R.compute_region_metrics(series)

    series_rows = [RS.series_row(m, version=version,
                                 source_class=R.MEAN_SOURCE_CLASS,
                                 baseline_period=baseline,
                                 effective_support_note=None) for m in series]
    metric_rows = RS.metric_rows("nile_basin", version, metrics,
                                 source_class=R.METRIC_SOURCE_CLASS,
                                 derived_from=R.METRIC_DERIVED_FROM)
    gap_rows = [RS.gap_row("nile_basin", "2004-02", "2004-02",
                           "grace_monthly_dropout_no_solution", version=version)]

    grace_dir = tmp_path / "grace"
    RS.write_regional_csvs(grace_dir, series_rows=series_rows,
                           metric_rows_=metric_rows, gap_rows=gap_rows)
    assert (grace_dir / RS.SERIES_CSV).exists()

    conn = _fixture_db()
    counts = _reingest(conn, grace_dir)
    assert counts["grace_regional"] == 2
    # the re-ingested values match the computed ones exactly
    got = dict(conn.execute(
        "SELECT month,twsa_cm FROM grace_regional").fetchall())
    assert got["2004-01"] == pytest.approx(1.0)
    assert got["2004-03"] == pytest.approx(3.0)
    # uncertainty preserved (not zeroed), coverage honest
    covs = dict(conn.execute("SELECT month,coverage FROM grace_regional").fetchall())
    assert covs["2004-03"] == pytest.approx(0.7)
    # the 2004-02 gap re-ingested (region-namespaced)
    ps = conn.execute("SELECT period_start FROM data_gap").fetchone()[0]
    assert ps == "nile_basin:2004-02"


def test_write_preserves_null_uncertainty_as_blank(tmp_path):
    series = _series([("2004-01", 1.0, 1.0)], region="nile_basin", unc=None)
    rows = [RS.series_row(m, version="V", source_class=R.MEAN_SOURCE_CLASS,
                          baseline_period=G.BASELINE_PERIOD,
                          effective_support_note=None) for m in series]
    grace_dir = tmp_path / "grace"
    RS.write_regional_csvs(grace_dir, series_rows=rows, metric_rows_=[], gap_rows=[])
    text = (grace_dir / RS.SERIES_CSV).read_text()
    # the uncertainty cell is EMPTY (a NULL marker), never '0'
    header, row = text.strip().splitlines()
    ui = header.split(",").index("uncertainty_cm")
    assert row.split(",")[ui] == ""
    # and re-ingest decodes it back to NULL
    conn = _fixture_db()
    _reingest(conn, grace_dir)
    assert conn.execute(
        "SELECT uncertainty_cm FROM grace_regional").fetchone()[0] is None


# ---------------------------------------------------------------------------
# 4. Optional live GEE smoke: a tiny build emits CSVs that re-ingest cleanly.
# ---------------------------------------------------------------------------
def _gee_ready():
    try:
        import ee
    except Exception:
        return False
    try:
        ee.Number(1).getInfo()
        return True
    except Exception:
        try:
            ee.Initialize()
            ee.Number(1).getInfo()
            return True
        except Exception:
            return False


@pytest.mark.skipif(not _gee_ready(), reason="Earth Engine unavailable/uninitialised")
def test_live_build_emits_reingestable_csvs(tmp_path):
    """Aggregate a tiny live window, write CSVs, re-ingest -> non-empty, consistent."""
    regions = R.load_regions(
        ROOT / "config" / "grace_regions.yaml",
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson")
    basin = next(r for r in regions if r.region_id == "nile_basin")
    provider = G.GraceProvider()
    rebased, b, area = R.regional_mean_series(
        provider, basin, start="2004-01", end="2004-06",
        baseline="2004-01/2004-06")
    metrics = R.compute_region_metrics(rebased)
    note = R.effective_support_note(area)
    series_rows = [RS.series_row(m, version="V", source_class=R.MEAN_SOURCE_CLASS,
                                 baseline_period="2004-01/2004-06",
                                 effective_support_note=note) for m in rebased]
    metric_rows = RS.metric_rows(basin.region_id, "V", metrics)
    grace_dir = tmp_path / "grace"
    RS.write_regional_csvs(grace_dir, series_rows=series_rows,
                           metric_rows_=metric_rows, gap_rows=[])
    conn = _fixture_db()
    counts = _reingest(conn, grace_dir)
    assert counts["grace_regional"] == len(rebased) > 0
