"""GRACE/GRACE-FO TWSA ingestion adapter + persistence (INWO-GRACE-001).

GEE-free by default. Covers, on small LABELLED in-memory fixtures (never the
production fetch path):
  - adapter normalization: month keys, month bounds, expected-grid enumeration,
    GraceMonth contract (variable/unit/support/source_class).
  - baseline re-referencing math: mean over the window is subtracted; a value
    at the baseline mean becomes ~0; an empty window raises (never silent 0).
  - a simulated MISSING month stays ABSENT and yields a contiguous data_gap run
    with the correct reason (incl. the 2017-2018 GRACE->GRACE-FO transition).
  - persistence: writing a COG from an in-memory array produces a real file, a
    STAC-lite item + raster_asset row that reference a file that EXISTS, and the
    lineage row carries source_class='SATELLITE_RETRIEVAL' and
    baseline_period='2004-01/2009-12'. Uses an isolated in-memory DB built from
    the tracked schema DDL -- never the production DB.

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
from core.ingestion import grace_store as S


# ---- adapter normalization (pure, GEE-free) -------------------------------

def _labelled_months():
    """A small LABELLED fixture series (raw cm EWH), NOT the production path."""
    # baseline window 2004-01..2004-03 has mean = (10+20+30)/3 = 20
    data = {
        "2004-01": 10.0, "2004-02": 20.0, "2004-03": 30.0,
        "2005-01": 25.0, "2005-02": 5.0,
    }
    out = []
    for m, v in data.items():
        ts, te = G.month_bounds(m)
        out.append(G.GraceMonth(month=m, lwe_cm=v, uncertainty_cm=1.5,
                                time_start=ts, time_end=te))
    return out


def test_month_key_and_bounds():
    from datetime import datetime, timezone
    d = datetime(2019, 5, 15, tzinfo=timezone.utc)
    assert G.month_key(d) == "2019-05"
    ts, te = G.month_bounds("2019-05")
    assert ts == "2019-05-01T00:00:00Z"
    assert te == "2019-05-31T00:00:00Z"
    # December rolls the year for the end-of-month
    _, dec_end = G.month_bounds("2020-12")
    assert dec_end == "2020-12-31T00:00:00Z"


def test_enumerate_expected_months_inclusive():
    ms = G.enumerate_expected_months("2019-11", "2020-02")
    assert ms == ["2019-11", "2019-12", "2020-01", "2020-02"]


def test_grace_month_contract_defaults():
    ts, te = G.month_bounds("2019-05")
    gm = G.GraceMonth(month="2019-05", lwe_cm=3.2, uncertainty_cm=1.8,
                      time_start=ts, time_end=te)
    assert gm.variable == "lwe_thickness"
    assert gm.unit == "cm_ewh"
    assert gm.spatial_support == "mascon"        # effective support, not display grid
    assert G.SOURCE_CLASS == "SATELLITE_RETRIEVAL"   # never groundwater


def test_parse_period_valid_and_invalid():
    assert G.parse_period("2004-01/2009-12") == ("2004-01", "2009-12")
    with pytest.raises(ValueError):
        G.parse_period("2009-12/2004-01")        # end precedes start
    with pytest.raises(ValueError):
        G.parse_period("2004-13/2009-12")        # bad month


# ---- baseline re-referencing math (labelled fixture) ----------------------

def test_baseline_mean_over_window():
    months = _labelled_months()
    b = G.baseline_mean(months, "2004-01/2004-03")
    assert b == pytest.approx(20.0)


def test_rebaseline_subtracts_window_mean():
    months = _labelled_months()
    rebased, b = G.rebaseline(months, "2004-01/2004-03")
    assert b == pytest.approx(20.0)
    by = {m.month: m.lwe_cm for m in rebased}
    # a month AT the baseline mean becomes ~0
    assert by["2004-02"] == pytest.approx(0.0)
    assert by["2004-01"] == pytest.approx(-10.0)
    assert by["2005-01"] == pytest.approx(5.0)
    # uncertainty is untouched by a shift; no month added/dropped
    assert len(rebased) == len(months)
    assert all(m.uncertainty_cm == 1.5 for m in rebased)


def test_rebaseline_empty_window_raises_not_zero():
    """An unusable baseline must be LOUD, never a silent 0 reference."""
    months = _labelled_months()
    with pytest.raises(ValueError):
        G.baseline_mean(months, "1990-01/1990-12")


# ---- missing months stay ABSENT + data_gap (no infill) --------------------

def test_missing_month_stays_absent():
    # present set omits 2020-01 on purpose (simulated dropout)
    present = ["2019-12", "2020-02", "2020-03"]
    missing = G.find_missing_months(present, "2019-12", "2020-03")
    assert missing == ["2020-01"]              # the gap is surfaced, not filled


def test_contiguous_gaps_and_reason_tags():
    # a single dropout + the long GRACE->GRACE-FO transition
    missing = ["2016-01"] + G.enumerate_expected_months("2017-07", "2018-05")
    runs = G.contiguous_gaps(missing)
    assert ("2016-01", "2016-01") in runs
    assert ("2017-07", "2018-05") in runs
    assert G.gap_reason("2016-01", "2016-01") == "grace_monthly_dropout_no_solution"
    assert G.gap_reason("2017-07", "2018-05") == \
        "grace_to_gracefo_transition_gap_2017_2018"


# ---- persistence: COG + STAC + DB rows (isolated in-memory DB) -------------

def _fixture_db_from_schema():
    """Isolated in-memory DB from the tracked schema DDL (never production)."""
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(":memory:")
    stmts = [s.strip() for s in ddl.split(";")
             if s.strip().upper().startswith("CREATE TABLE")]
    for s in stmts:
        conn.execute(s + ";")
    # seed the grace_twsa registry row (build_observatory_db.py does this from
    # config/datasets.yaml; here we insert the minimal required fields).
    conn.execute(
        "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
        "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
        "storage_kind) VALUES('grace_twsa','GRACE TWSA','JPL','lwe_thickness',"
        "'cm_ewh','SATELLITE_RETRIEVAL','mascon','monthly',1,1,'raster')")
    return conn


def test_write_cog_creates_real_file(tmp_path):
    arr = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]], dtype="float32")
    bbox = (28.8, 9.8, 36.2, 24.6)
    cog = S.write_cog(tmp_path, "TESTVER", "2019-05", arr, bbox)
    assert cog.exists()
    # readable back with rasterio, correct CRS + shape
    import rasterio
    with rasterio.open(cog) as ds:
        assert ds.crs.to_epsg() == 4326
        assert (ds.height, ds.width) == (2, 3)
        band = ds.read(1)
    assert band[0, 0] == pytest.approx(1.0)
    assert np.isnan(band[0, 2])              # no-data preserved, not zero


def test_stac_item_and_raster_asset_reference_existing_file(tmp_path):
    conn = _fixture_db_from_schema()
    S.ensure_registered(conn, "TESTVER")
    bbox = (28.8, 9.8, 36.2, 24.6)
    month = "2019-05"
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    cog = S.write_cog(tmp_path, "TESTVER", month, arr, bbox)
    cks = S.sha256_file(cog)
    ts, te = G.month_bounds(month)
    gm = G.GraceMonth(month=month, lwe_cm=2.5, uncertainty_cm=1.8,
                      time_start=ts, time_end=te)
    run_id = S.upsert_ingestion_run(
        conn, version="TESTVER", processing_version="inwo-grace-etl-1.0.0",
        param_hash="ph", git_commit="deadbeef", status="completed",
        n_expected=1, n_written=1)
    item = S.stac_item(tmp_path, "TESTVER", gm, bbox, cks, "deadbeef", run_id, 1.8)
    S.write_stac_item(tmp_path, "TESTVER", item)
    lineage_id = S.insert_lineage(
        conn, version="TESTVER", provider="JPL", time_start=ts, time_end=te,
        checksum=cks, run_id=run_id, git_commit="deadbeef",
        processing_version="inwo-grace-etl-1.0.0", coverage=1.0,
        uncertainty_cm=1.8, n_written=1)
    S.insert_raster_asset(conn, version="TESTVER", month=month,
                          href=S._rel_href("TESTVER", month, "tif"),
                          stac_item_href=S._rel_href("TESTVER", month, "json"),
                          checksum=cks, lineage_id=lineage_id)
    conn.commit()

    # lineage integrity: SATELLITE_RETRIEVAL + approved baseline (never groundwater)
    row = conn.execute(
        "SELECT source_class, baseline_period, variable, unit FROM dataset_lineage "
        "WHERE dataset_id='grace_twsa'").fetchone()
    assert row[0] == "SATELLITE_RETRIEVAL"
    assert row[1] == "2004-01/2009-12"
    assert row[2] == "lwe_thickness" and row[3] == "cm_ewh"

    # raster_asset row references a file that EXISTS on disk
    href, support, disp = conn.execute(
        "SELECT href, spatial_support, display_grid_deg FROM raster_asset "
        "WHERE dataset_id='grace_twsa'").fetchone()
    assert (S.rasters_root(tmp_path) / href).exists()
    # effective support kept SEPARATE from display grid
    assert support == "mascon"
    assert disp == pytest.approx(0.5)
    assert support != str(disp)

    # STAC item on disk references the same COG, and separates support vs display
    stac_path = S.rasters_root(tmp_path) / S._rel_href("TESTVER", month, "json")
    it = json.loads(stac_path.read_text())
    assert it["properties"]["source_class"] == "SATELLITE_RETRIEVAL"
    assert it["properties"]["spatial_support"] == "mascon"
    assert it["properties"]["display_grid_deg"] == 0.5
    assert it["properties"]["baseline_period"] == "2004-01/2009-12"
    data_href = it["assets"]["data"]["href"]
    assert (S.rasters_root(tmp_path) / data_href).exists()


def test_missing_month_yields_data_gap_row(tmp_path):
    """End-to-end (GEE-free): a simulated missing month -> data_gap, not infill."""
    conn = _fixture_db_from_schema()
    run_id = S.upsert_ingestion_run(
        conn, version="TESTVER", processing_version="p", param_hash="ph",
        git_commit="g", status="completed", n_expected=3, n_written=2)
    lineage_id = S.insert_lineage(
        conn, version="TESTVER", provider="JPL", time_start="a", time_end="b",
        checksum="c", run_id=run_id, git_commit="g", processing_version="p",
        coverage=0.67, uncertainty_cm=None, n_written=2)
    # 2020-01 absent between 2019-12 and 2020-02
    present = ["2019-12", "2020-02"]
    missing = G.find_missing_months(present, "2019-12", "2020-02")
    assert missing == ["2020-01"]
    gaps = [(gs, ge, G.gap_reason(gs, ge)) for gs, ge in G.contiguous_gaps(missing)]
    n = S.insert_data_gaps(conn, gaps=gaps, lineage_id=lineage_id)
    conn.commit()
    assert n == 1
    row = conn.execute(
        "SELECT period_start, period_end, reason FROM data_gap "
        "WHERE dataset_id='grace_twsa'").fetchone()
    assert row[0] == "2020-01" and row[1] == "2020-01"
    assert row[2] == "grace_monthly_dropout_no_solution"
    # uncertainty NULL (unknown) never fabricated to 0
    unc = conn.execute(
        "SELECT uncertainty FROM dataset_lineage WHERE dataset_id='grace_twsa'"
    ).fetchone()[0]
    assert unc is None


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
def test_provider_available_months_live():
    prov = G.GraceProvider()
    months = prov.available_months(start="2019-01", end="2019-06")
    # provider returns real months in the window (some may be absent -- fine)
    assert all(len(m["month"]) == 7 for m in months)
    assert all("2019-01" <= m["month"] <= "2019-06" for m in months)
