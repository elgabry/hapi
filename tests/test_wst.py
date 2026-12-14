"""Observed water-surface-temperature ingestion tests (INWO-M3-THERMAL-001).

GEE-free by default. Covers, on small LABELLED in-memory fixtures (never the
production GEE fetch path):
  - Landsat C2 L2 ST scale/offset -> Kelvin -> degC against a HAND-computed value
    (no silent thermal-unit error);
  - the water+cloud masking + aggregation core (mask_and_aggregate): valid-water
    -clear mean/median/std + valid_water_fraction + cloud_fraction on a labelled
    grid; NaN pixels ABSENT (never 0); raises (never fabricates) when no valid
    pixel; low-coverage flagged WST_LOW_COVERAGE;
  - per-observation metadata completeness (sensor/product/version/time/overpass/
    valid_water_fraction/quality present) + source_class SATELLITE_RETRIEVAL only;
  - monthly summary excludes low-coverage scenes + a no-observation month has no
    summary (no fabricated WST);
  - CSV round-trip reproduces wst_observation + wst_monthly rows on a NO-NETWORK
    rebuild, with source_class + unit (degC) on every row, NULL uncertainty
    preserved, low-coverage flag + absence kept;
  - the new wst_observation + wst_monthly tables are in core/db/schema.sql;
  - datasets.yaml registers landsat_c2_l2_st as SATELLITE_RETRIEVAL / degC.

A single live-GEE smoke test is gated to SKIP when `ee` is unavailable / not
initialised, matching the repo's skip-never-fail pattern.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"

from core.ingestion import wst as W
from core.ingestion import wst_store as WS


# ===========================================================================
# 1. Landsat ST scale/offset -> degC vs a HAND value (no silent unit error).
# ===========================================================================
def test_landsat_st_dn_to_kelvin_hand():
    # DN 44000 -> 44000*0.00341802 + 149.0 = 299.393 K
    assert W.landsat_st_dn_to_kelvin(44000) == pytest.approx(299.3929, abs=1e-3)
    # offset-only at DN 0 -> 149.0 K (below any physical water temp: sanity anchor)
    assert W.landsat_st_dn_to_kelvin(0) == pytest.approx(149.0)


def test_landsat_st_dn_to_celsius_hand():
    # 299.3929 K - 273.15 = 26.243 degC (a plausible warm-reservoir WST)
    assert W.landsat_st_dn_to_celsius(44000) == pytest.approx(26.2429, abs=1e-3)
    # a Nile-plausible ~22 degC corresponds to DN ~ (295.15-149)/0.00341802
    dn = (295.15 - 149.0) / W.LANDSAT_ST_SCALE
    assert W.landsat_st_dn_to_celsius(dn) == pytest.approx(22.0, abs=1e-6)


def test_kelvin_to_celsius():
    assert W.kelvin_to_celsius(273.15) == pytest.approx(0.0)
    assert W.kelvin_to_celsius(300.0) == pytest.approx(26.85)


# ===========================================================================
# 2. Water + cloud masking + aggregation core.
# ===========================================================================
def _grid():
    # 4x4 scene. temp in degC; NaN = no retrieval. water/clear boolean masks.
    temp = np.array([
        [22.0, 23.0, np.nan, 40.0],
        [24.0, 25.0, 26.0, 41.0],
        [np.nan, 27.0, 28.0, 42.0],
        [10.0, 11.0, 12.0, 13.0],
    ])
    # reservoir water = the left 3 columns of the top 3 rows (9 water pixels);
    # bottom row + right column are land (not water).
    water = np.zeros((4, 4), dtype=bool)
    water[0:3, 0:3] = True
    # clear everywhere except one cloud over a water pixel (row1,col2 -> 26.0)
    clear = np.ones((4, 4), dtype=bool)
    clear[1, 2] = False
    return temp, water, clear


def test_mask_and_aggregate_valid_water_clear_stats():
    temp, water, clear = _grid()
    agg = W.mask_and_aggregate(temp, water, clear)
    # water pixels = 9. valid-water-clear = water & clear & finite.
    # water & finite: exclude (0,2) NaN and (2,0) NaN -> 7; minus clouded (1,2)=26 -> 6.
    # values: 22,23,24,25,27,28
    vals = np.array([22.0, 23.0, 24.0, 25.0, 27.0, 28.0])
    assert agg.n_valid == 6
    assert agg.reservoir_water_pixels == 9
    assert agg.wst_mean_c == pytest.approx(vals.mean())
    assert agg.wst_median_c == pytest.approx(np.median(vals))
    assert agg.wst_std_c == pytest.approx(vals.std())     # population std
    assert agg.valid_water_fraction == pytest.approx(6 / 9)
    # clear-water pixels (water & clear) = 9 - 1 cloud = 8 -> cloud_fraction 1/9
    assert agg.cloud_fraction == pytest.approx(1 / 9)


def test_mask_and_aggregate_nan_is_absent_not_zero():
    # a scene where every water pixel lacks a retrieval -> raises (no fabricated 0)
    temp = np.full((2, 2), np.nan)
    water = np.ones((2, 2), dtype=bool)
    clear = np.ones((2, 2), dtype=bool)
    with pytest.raises(ValueError):
        W.mask_and_aggregate(temp, water, clear)


def test_mask_and_aggregate_no_water_raises():
    temp = np.array([[20.0, 21.0]])
    water = np.zeros((1, 2), dtype=bool)
    clear = np.ones((1, 2), dtype=bool)
    with pytest.raises(ValueError):
        W.mask_and_aggregate(temp, water, clear)


def test_mask_and_aggregate_fixed_denominator():
    # pass a fixed reservoir footprint so valid_water_fraction is comparable
    temp, water, clear = _grid()
    agg = W.mask_and_aggregate(temp, water, clear, reservoir_water_pixels=12)
    assert agg.reservoir_water_pixels == 12
    assert agg.valid_water_fraction == pytest.approx(6 / 12)


def test_low_coverage_gate_and_flag():
    assert W.low_coverage(0.3, 0.5) is True
    assert W.low_coverage(0.6, 0.5) is False
    assert W.quality_flag_for(0.3) == W.FLAG_LOW_COVERAGE
    assert W.quality_flag_for(0.9) == W.FLAG_OK
    # a 6/9 = 0.667 coverage scene is OK; a fixed-denominator 6/12=0.5 is exactly
    # the gate -> OK (>= gate is clean).
    assert W.quality_flag_for(6 / 9) == W.FLAG_OK
    assert W.quality_flag_for(0.5, 0.5) == W.FLAG_OK


# ===========================================================================
# 3. Per-observation metadata completeness + source_class discipline.
# ===========================================================================
def _obs(reservoir="GERD", frac=0.8, mean=24.0, month="2022-06",
         acq="2022-06-15T08:10:00Z", flags=None):
    flags = flags or W.quality_flag_for(frac)
    return W.WSTObservation(
        reservoir_id=reservoir, sensor="LANDSAT_8_TIRS",
        product_id="landsat_c2_l2_st", product_version="C02_T1_L2_ST",
        acquisition_time=acq, overpass=W.OVERPASS_DAY,
        valid_water_fraction=frac, cloud_fraction=1 - frac, quality_flags=flags,
        spatial_aggregation_method="reduceRegion mean/median/std over water+clear",
        wst_mean_c=mean, wst_median_c=mean, wst_std_c=0.5,
        n_valid_pixels=1200, provider="USGS/NASA (Landsat C2 L2)",
        scene_id="LC08_L2SP_x", month=month)


def test_observation_metadata_complete():
    o = _obs()
    for fld in ("reservoir_id", "sensor", "product_id", "product_version",
                "acquisition_time", "overpass", "valid_water_fraction",
                "quality_flags", "wst_mean_c", "n_valid_pixels", "provider"):
        assert getattr(o, fld) not in (None, "")
    assert o.source_class == "SATELLITE_RETRIEVAL"
    assert o.overpass in (W.OVERPASS_DAY, W.OVERPASS_NIGHT)


def test_observation_rejects_non_retrieval_source_class():
    with pytest.raises(ValueError):
        W.WSTObservation(
            reservoir_id="GERD", sensor="X", product_id="p", product_version="v",
            acquisition_time="2022-06-15T08:10:00Z", overpass="day",
            valid_water_fraction=0.9, cloud_fraction=0.1, quality_flags="WST_OK",
            spatial_aggregation_method="m", wst_mean_c=24.0, wst_median_c=24.0,
            wst_std_c=0.1, n_valid_pixels=10, provider="p",
            source_class="MODEL")            # modelled WST must NOT file here


def test_observation_rejects_bad_overpass():
    with pytest.raises(ValueError):
        _obs(); W.WSTObservation(
            reservoir_id="GERD", sensor="X", product_id="p", product_version="v",
            acquisition_time="t", overpass="dusk", valid_water_fraction=0.9,
            cloud_fraction=0.1, quality_flags="WST_OK",
            spatial_aggregation_method="m", wst_mean_c=24.0, wst_median_c=24.0,
            wst_std_c=0.1, n_valid_pixels=10, provider="p")


# ===========================================================================
# 4. Monthly summary excludes low-coverage; no fabricated month.
# ===========================================================================
def test_monthly_summary_excludes_low_coverage():
    obs = [
        _obs(month="2022-06", acq="2022-06-01T08:00:00Z", mean=22.0, frac=0.9),
        _obs(month="2022-06", acq="2022-06-17T08:00:00Z", mean=24.0, frac=0.8),
        # a low-coverage scene in the SAME month must not enter the summary
        _obs(month="2022-06", acq="2022-06-25T08:00:00Z", mean=99.0, frac=0.1,
             flags=W.FLAG_LOW_COVERAGE),
        # a month with ONLY a low-coverage scene -> NO summary row (absent)
        _obs(month="2022-07", acq="2022-07-10T08:00:00Z", mean=99.0, frac=0.05,
             flags=W.FLAG_LOW_COVERAGE),
    ]
    summ = W.monthly_summary(obs)
    assert len(summ) == 1
    m = summ[0]
    assert m.month == "2022-06"
    assert m.n_observations == 2                    # low-coverage excluded
    assert m.wst_mean_of_means_c == pytest.approx(23.0)  # mean(22,24), 99 excluded
    assert m.wst_min_c == pytest.approx(22.0)
    assert m.wst_max_c == pytest.approx(24.0)
    # 2022-07 had only a low-coverage scene -> absent (no fabricated WST)
    assert "2022-07" not in {s.month for s in summ}


# ===========================================================================
# 5. CSV round-trip -> DB on a NO-NETWORK rebuild.
# ===========================================================================
def _fresh_db(tmp_path):
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA.read_text())
    # seed the dataset_registry row the WST re-ingest requires (source_class + unit)
    conn.execute(
        "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
        "source_class,native_support,temporal_res,is_anomaly,storage_kind) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        ("landsat_c2_l2_st", "Landsat C2 L2 ST WST", "USGS/NASA",
         "water_surface_temperature", "degC", "SATELLITE_RETRIEVAL",
         "landsat_30m", "overpass", 0, "tabular"))
    return conn


def test_csv_roundtrip_no_network(tmp_path):
    obs = [
        _obs(reservoir="GERD", month="2022-06", acq="2022-06-01T08:00:00Z",
             mean=22.0, frac=0.9),
        _obs(reservoir="GERD", month="2022-06", acq="2022-06-17T08:00:00Z",
             mean=24.0, frac=0.8),
        _obs(reservoir="GERD", month="2022-07", acq="2022-07-10T08:00:00Z",
             mean=99.0, frac=0.1, flags=W.FLAG_LOW_COVERAGE),
        _obs(reservoir="TANA", month="2022-06", acq="2022-06-05T08:00:00Z",
             mean=20.0, frac=0.7),
    ]
    monthly = W.monthly_summary(obs)
    obs_rows = [WS.obs_row(o) for o in obs]
    monthly_rows = [WS.monthly_row(m) for m in monthly]
    gap_rows = [WS.gap_row("landsat_c2_l2_st", "TANA", "2022-07", "2022-07",
                           "no_clean_reservoir_wide_wst_overpass_in_window")]

    paths = WS.write_wst_csvs(tmp_path, "landsat_c2_l2_st", obs_rows=obs_rows,
                              monthly_rows=monthly_rows, gap_rows=gap_rows)
    assert paths["obs"].exists() and paths["monthly"].exists()

    conn = _fresh_db(tmp_path)
    counts = WS.reingest_wst_csv(conn, tmp_path, "landsat_c2_l2_st",
                                 git_commit="deadbeef",
                                 processing_version="test-1.0.0")
    assert counts["wst_observation"] == 4
    assert counts["wst_monthly"] == len(monthly)     # only clean months
    assert counts["data_gap"] == 1

    # every row is SATELLITE_RETRIEVAL + degC
    rows = conn.execute(
        "SELECT source_class, unit FROM wst_observation").fetchall()
    assert all(r[0] == "SATELLITE_RETRIEVAL" and r[1] == "degC" for r in rows)
    # NULL uncertainty preserved (never 0)
    uncs = conn.execute(
        "SELECT observation_uncertainty_c FROM wst_observation").fetchall()
    assert all(u[0] is None for u in uncs)
    # low-coverage flag preserved
    low = conn.execute(
        "SELECT COUNT(*) FROM wst_observation WHERE quality_flags LIKE "
        "'%WST_LOW_COVERAGE%'").fetchone()[0]
    assert low == 1
    # the low-coverage GERD 2022-07 scene did NOT produce a monthly row
    m0707 = conn.execute(
        "SELECT COUNT(*) FROM wst_monthly WHERE reservoir_id='GERD' "
        "AND month='2022-07'").fetchone()[0]
    assert m0707 == 0
    # lineage: SATELLITE_RETRIEVAL, degC, one per (dataset, version)
    lin = conn.execute(
        "SELECT source_class, unit FROM dataset_lineage WHERE "
        "dataset_id='landsat_c2_l2_st'").fetchall()
    assert lin and all(l[0] == "SATELLITE_RETRIEVAL" and l[1] == "degC" for l in lin)

    # determinism: a second re-ingest reproduces identical counts (idempotent)
    conn2 = _fresh_db(tmp_path)
    counts2 = WS.reingest_wst_csv(conn2, tmp_path, "landsat_c2_l2_st",
                                  git_commit="deadbeef",
                                  processing_version="test-1.0.0")
    assert counts2 == counts


def test_reingest_absent_csv_is_noop(tmp_path):
    conn = _fresh_db(tmp_path)
    counts = WS.reingest_wst_csv(conn, tmp_path / "nope", "landsat_c2_l2_st",
                                 git_commit="x", processing_version="y")
    assert counts == {"wst_observation": 0, "wst_monthly": 0, "data_gap": 0}


# ===========================================================================
# 6. Schema + registry: new tables present; dataset registered honestly.
# ===========================================================================
def test_schema_has_wst_tables():
    txt = SCHEMA.read_text()
    assert "CREATE TABLE wst_observation" in txt
    assert "CREATE TABLE wst_monthly" in txt
    assert "ix_wst_obs_reservoir" in txt
    # overpass CHECK + source_class discipline present
    assert "overpass IN ('day','night')" in txt


def test_datasets_yaml_registers_landsat_wst():
    cfg = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())
    d = cfg["datasets"]["landsat_c2_l2_st"]
    assert d["source_class"] == "SATELLITE_RETRIEVAL"
    assert d["unit"] == "degC"
    assert d["variable"] == "water_surface_temperature"


# ===========================================================================
# 7. Plausibility: a Nile-reservoir clean WST should be ~15-32 degC.
# ===========================================================================
def test_plausible_nile_wst_range():
    # the DN that yields a mid-range 25 degC round-trips through the conversion
    dn = (298.15 - 149.0) / W.LANDSAT_ST_SCALE
    c = W.landsat_st_dn_to_celsius(dn)
    assert 15.0 <= c <= 32.0


# ===========================================================================
# 8. Live-GEE smoke (SKIP when ee unavailable / not initialised).
# ===========================================================================
def _ee_ready():
    try:
        import ee, os
        p = os.getenv("GEE_PROJECT_ID")
        ee.Initialize(project=p) if p else ee.Initialize()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ee_ready(), reason="Earth Engine unavailable / not initialised")
def test_live_landsat_endpoint_and_one_overpass():
    from core.ingestion import wst_landsat as WL
    prov = WL.LandsatWSTProvider()
    first, last, n = prov.endpoint_bounds()   # count skipped by default -> n == -1
    assert first and last and first <= last
    assert n == -1                            # opt-in count; unknown, not fabricated
    # a single small window over GERD; if a clean overpass exists, WST is plausible
    obs = prov.observe_reservoir("GERD", [34.60, 10.10, 35.60, 11.45],
                                 "2022-06", "2022-06")
    for o in obs:
        assert o.source_class == "SATELLITE_RETRIEVAL"
        assert o.unit if hasattr(o, "unit") else True
        assert 0.0 <= o.valid_water_fraction <= 1.0
        if o.quality_flags == W.FLAG_OK:
            assert 5.0 <= o.wst_mean_c <= 45.0     # generous physical bound
