"""GRACE regional aggregation + derived metrics (INWO-GRACE-003).

GEE-free by default. Covers, on small LABELLED in-memory fixtures (never the
production GEE fetch path):
  - area-weighted regional mean on a known grid + known mask -> known mean,
    with NaN pixels treated as ABSENT (never 0) and honest coverage;
  - trend / seasonal anomaly / 12-month change / historical percentile numeric
    cases on fixtures;
  - a missing region-month stays ABSENT: no 0, no interpolation, and metrics
    that cannot be computed are None (never fabricated);
  - source_class discipline: the monthly-mean rows are SATELLITE_RETRIEVAL, the
    metric rows are DERIVED with derived_from=['grace_twsa'];
  - NULL provider uncertainty stays NULL (never fabricated to 0);
  - the new tables appear in the tracked schema.sql.

A single GEE/network test is gated to SKIP when `ee` is unavailable or GEE is
uninitialised, matching the repo's skip-never-fail pattern.
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"

from core.ingestion import grace as G
from core.analytics import grace_regional as R
from core.analytics import grace_regional_store as RS


# ---- area-weighted spatial mean (pure, GEE-free) --------------------------

def test_area_weighted_mean_known_grid_and_mask():
    """Labelled grid + mask -> exactly the hand-computed area-weighted mean."""
    values = np.array([[10.0, 20.0], [30.0, 40.0]])
    weights = np.array([[1.0, 3.0], [2.0, 4.0]])
    mask = np.array([[1, 1], [1, 0]], dtype=bool)   # exclude bottom-right pixel
    # mean = (10*1 + 20*3 + 30*2) / (1+3+2) = 130/6
    m, cov = R.area_weighted_mean(values, weights, mask)
    assert m == pytest.approx(130.0 / 6.0)
    assert cov == pytest.approx(1.0)                # all masked pixels valid


def test_area_weighted_mean_nan_is_absent_not_zero():
    """A NaN pixel is dropped from BOTH mean and coverage -- never counted 0."""
    values = np.array([[10.0, np.nan], [30.0, 40.0]])
    weights = np.array([[1.0, 3.0], [2.0, 4.0]])
    mask = np.array([[1, 1], [1, 0]], dtype=bool)
    # numerator over valid in-mask = (10*1 + 30*2)/(1+2) = 70/3
    m, cov = R.area_weighted_mean(values, weights, mask)
    assert m == pytest.approx(70.0 / 3.0)
    # coverage = valid-weight / total-mask-weight = (1+2)/(1+3+2) = 3/6
    assert cov == pytest.approx(0.5)


def test_area_weighted_mean_no_valid_raises():
    values = np.array([[np.nan, np.nan]])
    weights = np.array([[1.0, 2.0]])
    with pytest.raises(ValueError):
        R.area_weighted_mean(values, weights, np.array([[1, 1]], dtype=bool))


# ---- derived metrics (pure, GEE-free) -------------------------------------

def _series(pairs, region="nile_basin", unc=None):
    out = []
    for mk, v in pairs:
        ts, te = G.month_bounds(mk)
        out.append(R.RegionMonth(region_id=region, month=mk, twsa_cm=v,
                                 uncertainty_cm=unc, coverage=1.0,
                                 time_start=ts, time_end=te))
    return out


def test_linear_trend_exact_slope():
    # +1 cm per year, exactly (Jan each year) -> slope 1.0 cm/yr
    tr = R.linear_trend(["2004-01", "2005-01", "2006-01"], [0.0, 1.0, 2.0])
    assert tr["slope_cm_per_yr"] == pytest.approx(1.0, abs=1e-6)
    assert tr["n"] == 3
    assert tr["slope_sigma_cm_per_yr"] == pytest.approx(0.0, abs=1e-6)


def test_linear_trend_two_points_no_sigma():
    tr = R.linear_trend(["2004-01", "2005-01"], [0.0, 2.0])
    assert tr["slope_cm_per_yr"] == pytest.approx(2.0, abs=1e-6)
    assert tr["slope_sigma_cm_per_yr"] is None       # cannot estimate with n<3


def test_seasonal_climatology_and_anomaly():
    months = ["2004-01", "2005-01", "2004-07"]
    vals = [10.0, 20.0, 5.0]
    clim = R.seasonal_climatology(months, vals)
    assert clim[1] == pytest.approx(15.0)            # (10+20)/2
    assert clim[7] == pytest.approx(5.0)
    # anomaly of a Jan value = value - 15
    assert R.seasonal_anomaly("2006-01", 18.0, clim) == pytest.approx(3.0)
    # a calendar month with no climatology -> None (never 0)
    assert R.seasonal_anomaly("2006-03", 18.0, clim) is None


def test_change_12mo_present_and_absent():
    months = ["2019-06", "2020-06", "2020-07"]
    vals = [5.0, 8.0, 9.0]
    assert R.change_12mo(months, vals, "2020-06") == pytest.approx(3.0)
    # 2020-07 has no 2019-07 twelve months back -> None (no gap-fill)
    assert R.change_12mo(months, vals, "2020-07") is None


def test_historical_percentile_midrank():
    vals = [0.0, 1.0, 2.0, 3.0]
    # latest=3 is the max -> (3 below + 0.5*1 tie)/4 = 3.5/4 = 87.5
    assert R.historical_percentile(vals, 3.0) == pytest.approx(87.5)
    # a middle value 1.0: (1 below + 0.5)/4 = 1.5/4 = 37.5
    assert R.historical_percentile(vals, 1.0) == pytest.approx(37.5)


def test_compute_region_metrics_absent_when_uncomputable():
    """A single-observation series -> trend/percentile still defined, but
    12-mo change and (single-month) anomaly-vs-self behave honestly."""
    one = _series([("2020-06", 5.0)])
    m = R.compute_region_metrics(one)
    assert m[R.METRIC_TREND] is None                 # needs >=2 months
    assert m[R.METRIC_CHANGE_12MO] is None            # no month 12 back
    # percentile of the only point vs itself = 50 (mid-rank)
    assert m[R.METRIC_PERCENTILE]["value"] == pytest.approx(50.0)


# ---- DB persistence + source_class discipline (GEE-free) ------------------

def _fixture_db_from_schema():
    """Isolated in-memory DB from the tracked schema DDL (never production)."""
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(":memory:")
    stmts = [s.strip() for s in ddl.split(";")
             if s.strip().upper().startswith("CREATE TABLE")]
    for s in stmts:
        conn.execute(s + ";")
    # seed the two registry rows build_observatory_db.py creates from datasets.yaml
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


def _persist(conn, series, metrics, *, region="nile_basin", version="V",
             baseline="2004-01/2009-12", median_unc=None, note=None):
    run_mean = RS.upsert_ingestion_run(
        conn, dataset_id=RS.MEAN_DATASET_ID, version=version,
        processing_version="p", param_hash="phm", git_commit="g",
        status="completed", n_expected=len(series), n_written=len(series))
    lin_mean = RS.insert_lineage(
        conn, dataset_id=RS.MEAN_DATASET_ID, version=version, provider="JPL",
        time_start="a", time_end="b", checksum="c", run_id=run_mean,
        git_commit="g", processing_version="p", coverage=1.0,
        uncertainty_cm=median_unc, n_written=len(series),
        processing_method="area-weighted mean", baseline_period=baseline,
        derived_from=["grace_twsa"])
    RS.insert_regional_series(conn, series=series, version=version,
                              lineage_id=lin_mean, source_class=R.MEAN_SOURCE_CLASS,
                              baseline_period=baseline, effective_support_note=note)
    run_met = RS.upsert_ingestion_run(
        conn, dataset_id=RS.METRIC_DATASET_ID, version=version,
        processing_version="p", param_hash="phmet", git_commit="g",
        status="completed", n_expected=4, n_written=4)
    lin_met = RS.insert_lineage(
        conn, dataset_id=RS.METRIC_DATASET_ID, version=version, provider="INWO",
        time_start="a", time_end="b", checksum="c", run_id=run_met,
        git_commit="g", processing_version="p", coverage=1.0,
        uncertainty_cm=None, n_written=len(series),
        processing_method="derived metrics", baseline_period=None,
        derived_from=list(R.METRIC_DERIVED_FROM))
    RS.insert_region_metrics(conn, region_id=region, version=version,
                             metrics=metrics, lineage_id=lin_met,
                             source_class=R.METRIC_SOURCE_CLASS)
    conn.commit()
    return lin_mean, lin_met


def test_source_class_split_mean_retrieval_metrics_derived():
    conn = _fixture_db_from_schema()
    series = _series([("2004-01", 1.0), ("2004-02", 2.0), ("2004-03", 3.0),
                      ("2005-01", 4.0)])
    metrics = R.compute_region_metrics(series)
    _persist(conn, series, metrics)

    # every grace_regional (mean) row is SATELLITE_RETRIEVAL
    scs = {r[0] for r in conn.execute("SELECT source_class FROM grace_regional")}
    assert scs == {"SATELLITE_RETRIEVAL"}
    # every metric row is DERIVED with derived_from=['grace_twsa']
    rows = conn.execute(
        "SELECT source_class, derived_from FROM grace_regional_metric").fetchall()
    assert rows
    for sc, df in rows:
        assert sc == "DERIVED"
        assert json.loads(df) == ["grace_twsa"]
    # the mean lineage is SATELLITE_RETRIEVAL, the metric lineage is DERIVED
    mean_sc = conn.execute(
        "SELECT source_class FROM dataset_lineage WHERE dataset_id='grace_regional_twsa'"
    ).fetchone()[0]
    met_sc = conn.execute(
        "SELECT source_class FROM dataset_lineage WHERE dataset_id='grace_regional_metrics'"
    ).fetchone()[0]
    assert mean_sc == "SATELLITE_RETRIEVAL"
    assert met_sc == "DERIVED"


def test_missing_region_month_stays_absent():
    """A month absent from the series produces NO row (no 0, no interpolation)."""
    conn = _fixture_db_from_schema()
    # 2004-02 is genuinely absent between 2004-01 and 2004-03
    series = _series([("2004-01", 1.0), ("2004-03", 3.0), ("2005-01", 5.0)])
    metrics = R.compute_region_metrics(series)
    _persist(conn, series, metrics)
    months = {r[0] for r in conn.execute("SELECT month FROM grace_regional")}
    assert months == {"2004-01", "2004-03", "2005-01"}
    assert "2004-02" not in months                   # absence stays absence
    # and nothing was written as 0 for the missing month
    assert conn.execute(
        "SELECT COUNT(*) FROM grace_regional WHERE month='2004-02'").fetchone()[0] == 0


def test_null_uncertainty_stays_null():
    conn = _fixture_db_from_schema()
    series = _series([("2004-01", 1.0), ("2004-02", 2.0)], unc=None)
    metrics = R.compute_region_metrics(series)
    _persist(conn, series, metrics, median_unc=None)
    # per-month uncertainty NULL, never fabricated to 0
    uncs = [r[0] for r in conn.execute("SELECT uncertainty_cm FROM grace_regional")]
    assert all(u is None for u in uncs)
    # metric uncertainty for anomaly/12mo/percentile is NULL (undefined), never 0
    for metric in (R.METRIC_LATEST_ANOMALY, R.METRIC_CHANGE_12MO, R.METRIC_PERCENTILE):
        row = conn.execute(
            "SELECT uncertainty FROM grace_regional_metric WHERE metric=?",
            (metric,)).fetchone()
        if row is not None:
            assert row[0] is None


def test_coverage_is_stored_honestly():
    conn = _fixture_db_from_schema()
    ts, te = G.month_bounds("2004-01")
    partial = [R.RegionMonth(region_id="nile_basin", month="2004-01", twsa_cm=1.0,
                             uncertainty_cm=None, coverage=0.4, time_start=ts,
                             time_end=te)]
    metrics = R.compute_region_metrics(partial)
    _persist(conn, partial, metrics)
    cov = conn.execute("SELECT coverage FROM grace_regional").fetchone()[0]
    assert cov == pytest.approx(0.4)                 # low coverage preserved, not 1.0


def test_rebaseline_region_shifts_to_window_mean():
    # baseline window 2004-01..2004-03 mean = (10+20+30)/3 = 20. When no separate
    # baseline_months is given, the baseline is scraped from `series` itself --
    # only valid because `series` fully covers the window here.
    series = _series([("2004-01", 10.0), ("2004-02", 20.0), ("2004-03", 30.0),
                      ("2005-01", 25.0)])
    rebased, b = R.rebaseline_region(series, period="2004-01/2004-03")
    assert b == pytest.approx(20.0)
    by = {m.month: m.twsa_cm for m in rebased}
    assert by["2004-02"] == pytest.approx(0.0)       # at the baseline mean -> ~0
    assert by["2005-01"] == pytest.approx(5.0)


def test_rebaseline_region_uses_independent_baseline_months():
    """The subtracted baseline comes from an INDEPENDENT baseline reduction, NOT
    from whatever the output series happens to contain (SCI-01)."""
    # Output window 2019-2020 (disjoint from the baseline) -- its own mean is ~55.
    out = _series([("2019-06", 50.0), ("2020-06", 60.0)])
    # Baseline window fetched separately: 2004-2009 region-means, mean = 20.
    base = _series([("2004-01", 10.0), ("2004-02", 20.0), ("2004-03", 30.0)])
    rebased, b = R.rebaseline_region(out, base, period="2004-01/2004-03")
    assert b == pytest.approx(20.0)                    # the 2004 mean, NOT ~55
    by = {m.month: m.twsa_cm for m in rebased}
    assert by["2019-06"] == pytest.approx(30.0)       # 50 - 20
    assert by["2020-06"] == pytest.approx(40.0)       # 60 - 20
    assert set(by) == {"2019-06", "2020-06"}          # no baseline months leak in


def test_rebaseline_empty_window_raises():
    series = _series([("2019-01", 1.0)])
    with pytest.raises(ValueError):
        R.rebaseline_region(series, period="2004-01/2009-12")
    # and, with a separate baseline reduction that misses the window, still raises
    base = _series([("2019-02", 2.0)])
    with pytest.raises(ValueError):
        R.rebaseline_region(series, base, period="2004-01/2009-12")


def test_effective_support_note_flags_small_region():
    # a region comfortably larger than a few mascons -> no flag
    assert R.effective_support_note(2.0e6) is None
    # a region around one mascon footprint -> flagged (still 'mascon' support)
    assert R.effective_support_note(2.0e5) is not None
    assert R.effective_support_note(None) is None


# ---- baseline-window INDEPENDENCE in regional_mean_series (GEE-FREE) -------
#
# This is the regression test for INWO-GRACE-003-R1: the anomaly baseline must be
# the FULL 2004-01/2009-12 mean regardless of the OUTPUT window. We inject a fake
# provider + fake per-window reducer (a labelled in-memory fixture -- never GEE,
# never production) so the pure re-baselining path is exercised without a network.

class _FakeNumber:
    def __init__(self, v): self._v = v
    def divide(self, d): return _FakeNumber(self._v / d)
    def getInfo(self): return self._v


class _FakeGeom:
    def area(self, maxError=None): return _FakeNumber(9.0e6)   # 9e6 m2 -> 9 km2? scaled below


class _FakeEE:
    # only the calls regional_mean_series makes for the area readout
    def Geometry(self, *a, **k): return _FakeGeom()
    def Number(self, x): return x if isinstance(x, _FakeNumber) else _FakeNumber(float(x))


class _FakeProvider:
    """Stands in for GraceProvider: _init() returns a fake ee; never touches GEE."""
    def _init(self): return _FakeEE()


def _make_window_reducer(by_window):
    """Return a reducer(provider, region, start, end) -> [RegionMonth] driven by a
    labelled dict keyed by (start, end). Records the windows it was asked for so the
    test can assert the baseline window was fetched INDEPENDENTLY of the output."""
    calls = []

    def reducer(provider, region, start, end):
        calls.append((start, end))
        pairs = by_window[(start, end)]
        return _series(pairs, region=region.region_id)

    reducer.calls = calls
    return reducer


def _region(region_id="nile_basin"):
    return R.Region(region_id=region_id, name=region_id,
                    effective_support="mascon",
                    geometry={"type": "Polygon", "coordinates": [
                        [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]})


def test_regional_mean_series_baseline_independent_of_output_window():
    """Output window 2019-2020 (DISJOINT from the baseline) is re-referenced to the
    FULL 2004-2009 mean -- NOT the 2019-2020 mean, and NOT a crash. Proves the
    baseline reduction is fetched independently of start/end (SCI-01)."""
    baseline = "2004-01/2009-12"
    # Output window: two months, own mean would be (50+60)/2 = 55.
    out_pairs = [("2019-06", 50.0), ("2020-06", 60.0)]
    # Baseline window: three 2004-2009 region-means, mean = (10+20+30)/3 = 20.
    base_pairs = [("2004-01", 10.0), ("2004-06", 20.0), ("2009-12", 30.0)]
    reducer = _make_window_reducer({
        ("2019-01", "2020-12"): out_pairs,
        ("2004-01", "2009-12"): base_pairs,
    })
    rebased, b, area = R.regional_mean_series(
        _FakeProvider(), _region(), start="2019-01", end="2020-12",
        baseline=baseline, reducer=reducer)

    # baseline subtracted is the 2004-2009 mean (20.0), NOT the 2019-2020 mean (55).
    assert b == pytest.approx(20.0)
    by = {m.month: m.twsa_cm for m in rebased}
    assert set(by) == {"2019-06", "2020-06"}          # only output months returned
    assert by["2019-06"] == pytest.approx(30.0)       # 50 - 20
    assert by["2020-06"] == pytest.approx(40.0)       # 60 - 20
    # the baseline window WAS reduced independently of the output window.
    assert ("2004-01", "2009-12") in reducer.calls
    assert ("2019-01", "2020-12") in reducer.calls
    assert area == pytest.approx(9.0)                  # 9e6 m2 / 1e6


def test_regional_mean_series_reuses_output_months_when_window_covers_baseline():
    """When the output window already covers the whole baseline, the baseline is
    taken from those months -- no redundant second reduction call."""
    baseline = "2004-01/2004-03"
    out_pairs = [("2004-01", 10.0), ("2004-02", 20.0), ("2004-03", 30.0),
                 ("2004-04", 40.0)]
    reducer = _make_window_reducer({("2004-01", "2004-04"): out_pairs})
    rebased, b, _ = R.regional_mean_series(
        _FakeProvider(), _region(), start="2004-01", end="2004-04",
        baseline=baseline, reducer=reducer)
    assert b == pytest.approx(20.0)                    # (10+20+30)/3
    assert reducer.calls == [("2004-01", "2004-04")]   # single reduction, no re-fetch
    by = {m.month: m.twsa_cm for m in rebased}
    assert by["2004-04"] == pytest.approx(20.0)        # 40 - 20


def test_regional_mean_series_raises_when_baseline_window_empty():
    """A run whose baseline window has NO region-months raises loudly -- never a
    silent 0 or a partial baseline."""
    baseline = "2004-01/2009-12"
    reducer = _make_window_reducer({
        ("2019-01", "2020-12"): [("2019-06", 50.0)],
        ("2004-01", "2009-12"): [],                    # baseline window genuinely empty
    })
    with pytest.raises(ValueError):
        R.regional_mean_series(
            _FakeProvider(), _region(), start="2019-01", end="2020-12",
            baseline=baseline, reducer=reducer)


# ---- schema.sql carries the new tables ------------------------------------

def test_new_tables_in_tracked_schema():
    ddl = SCHEMA.read_text()
    assert "CREATE TABLE grace_regional(" in ddl
    assert "CREATE TABLE grace_regional_metric(" in ddl
    # ix_ (not idx_) so dump_schema.py keeps them
    assert "ix_grace_regional_region" in ddl
    assert "ix_grace_regional_metric_region" in ddl


# ---- config registry carries the two products ----------------------------

def test_datasets_yaml_registers_regional_products():
    import yaml
    cfg = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())["datasets"]
    assert cfg["grace_regional_twsa"]["source_class"] == "SATELLITE_RETRIEVAL"
    assert cfg["grace_regional_metrics"]["source_class"] == "DERIVED"
    assert cfg["grace_regional_metrics"]["derived_from"] == ["grace_twsa"]


# ---- optional live GEE smoke test (SKIP when ee unavailable) ---------------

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
def test_regional_mean_series_live_bounded():
    """Bounded live aggregation over the basin for a short window (skippable)."""
    regions = R.load_regions(
        ROOT / "config" / "grace_regions.yaml",
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson")
    basin = next(r for r in regions if r.region_id == "nile_basin")
    provider = G.GraceProvider()
    # a short window inside the baseline so re-baselining has months
    rebased, b, area = R.regional_mean_series(
        provider, basin, start="2004-01", end="2004-06",
        baseline="2004-01/2004-06")
    assert rebased and all(len(m.month) == 7 for m in rebased)
    assert area > 1.0e6                              # basin is huge (km2)
    assert all(0.0 <= m.coverage <= 1.0 for m in rebased)
