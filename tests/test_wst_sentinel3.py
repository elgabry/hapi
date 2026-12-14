"""Sentinel-3 SLSTR L2 LST -> reservoir WST tests (INWO-M3-THERMAL-002).

GEE-/network-FREE by default (the CDSE token/catalogue/download + GEE GSW-mask
fetch are gated to SKIP without creds). Covers, on small LABELLED in-memory
fixtures (never the production CDSE/GEE fetch path):
  - SLSTR LST K -> degC + SLSTR cloud/confidence/exception flag decoding + the
    water+cloud masking + aggregation core on a labelled grid (valid-water-clear
    mean/median/std; low-coverage flag; NaN ABSENT not 0; raises when no valid
    pixel -> no fabricated obs);
  - day/night derivation from the SLSTR confidence day bit;
  - product-version / sensor / acquisition-time parsing from the granule name;
  - the no-pre-2016 guard (Advisor policy);
  - per-observation metadata completeness + source_class SATELLITE_RETRIEVAL only;
  - no fabricated WST on a no-observation month (monthly summary absence);
  - CSV round-trip reproduces wst_observation + wst_monthly rows for the NEW
    product on a NO-NETWORK rebuild, with source_class + unit (degC), observation
    uncertainty carried, low-coverage flag + absence preserved;
  - the NEW product s3_slstr_l2_lst registered in config/datasets.yaml
    (SATELLITE_RETRIEVAL / degC) and re-ingestable into the existing schema tables;
  - a gated live-CDSE smoke test (SKIP without ~/.netrc CDSE creds).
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
from core.ingestion import wst_sentinel3 as S3


# ===========================================================================
# 1. SLSTR LST K -> degC (reuses the shared kelvin_to_celsius; sanity anchor).
# ===========================================================================
def test_slstr_kelvin_to_celsius_plausible_nile():
    # a Nile-plausible ~25 degC lake WST is 298.15 K
    assert W.kelvin_to_celsius(298.15) == pytest.approx(25.0, abs=1e-6)
    assert W.kelvin_to_celsius(273.15) == pytest.approx(0.0)


# ===========================================================================
# 2. SLSTR flag decoding: cloud/confidence/exception -> clear mask.
# ===========================================================================
def test_clear_mask_from_flags():
    # 5 pixels: 0 clear; 1 cloud_in set; 2 summary_cloud set; 3 exception set; 4 clear
    cloud = np.array([0, S3.CONF_INLAND_WATER * 0 + 1, 0, 0, 0], dtype="uint16")
    #                       ^ a nonzero cloud_in word for pixel 1
    conf = np.array([S3.CONF_INLAND_WATER | S3.CONF_DAY,
                     S3.CONF_INLAND_WATER | S3.CONF_DAY,
                     S3.CONF_INLAND_WATER | S3.CONF_SUMMARY_CLOUD | S3.CONF_DAY,
                     S3.CONF_INLAND_WATER | S3.CONF_DAY,
                     S3.CONF_INLAND_WATER | S3.CONF_DAY], dtype="uint16")
    exc = np.array([0, 0, 0, 8, 0], dtype="int16")   # pixel 3 has a nonzero exception
    clear = S3.clear_mask_from_flags(cloud, conf, exc)
    assert clear.tolist() == [True, False, False, False, True]


def test_float_flag_arrays_keep_fills_invalid_and_decode_finite_values():
    # xarray/netCDF can promote a packed flag variable to float when it masks a
    # fill value.  Finite values must retain their bit semantics; NaN must not
    # become a clear/inland-water pixel after coercion.
    conf = np.array([S3.CONF_INLAND_WATER | S3.CONF_DAY, np.nan], dtype=float)
    cloud = np.array([0.0, 0.0])
    exc = np.array([0.0, 0.0])
    assert S3.slstr_inland_water_mask(conf).tolist() == [True, False]
    assert S3.clear_mask_from_flags(cloud, conf, exc).tolist() == [True, False]
    assert S3.overpass_from_confidence(conf) == W.OVERPASS_DAY


def test_overpass_from_confidence_day_and_night():
    # majority day over water -> day; majority night -> night
    conf_day = np.array([S3.CONF_DAY, S3.CONF_DAY, 0], dtype="uint16")
    conf_night = np.array([0, 0, S3.CONF_DAY], dtype="uint16")
    water = np.array([True, True, True])
    assert S3.overpass_from_confidence(conf_day, water) == W.OVERPASS_DAY
    assert S3.overpass_from_confidence(conf_night, water) == W.OVERPASS_NIGHT


# ===========================================================================
# 3. Aggregation over a labelled SLSTR scene (valid-water-clear stats).
# ===========================================================================
def _labelled_scene():
    # 3x3 SLSTR subset. LST (degC). water = top 2 rows (6 water pixels).
    lst_c = np.array([
        [24.0, 25.0, np.nan],     # (0,2) no retrieval
        [26.0, 27.0, 28.0],
        [10.0, 11.0, 12.0],       # bottom row is land
    ])
    lst_k = lst_c + 273.15
    lst_k[np.isnan(lst_c)] = np.nan
    water = np.zeros((3, 3), dtype=bool)
    water[0:2, :] = True
    # one cloud over a water pixel (1,2)=28.0 -> not clear
    cloud = np.zeros((3, 3), dtype="uint16")
    conf = np.full((3, 3), S3.CONF_INLAND_WATER | S3.CONF_DAY, dtype="uint16")
    conf[1, 2] |= S3.CONF_SUMMARY_CLOUD       # clouded water pixel
    exc = np.zeros((3, 3), dtype="int16")
    unc = np.full((3, 3), 1.5)
    scene = S3.SLSTRScene(lst_c=lst_k - 273.15, lst_uncertainty_k=unc,
                          lat=None, lon=None, cloud_in=cloud, confidence_in=conf,
                          exception=exc)
    return scene, water


def test_aggregate_scene_valid_water_clear():
    scene, water = _labelled_scene()
    n_water = int(water.sum())               # 6
    agg, overpass, mean_unc = S3.aggregate_scene(scene, water, n_water)
    # water & clear & finite: (0,0)24 (0,1)25 (1,0)26 (1,1)27 -- (0,2) NaN, (1,2) cloud
    vals = np.array([24.0, 25.0, 26.0, 27.0])
    assert agg.n_valid == 4
    assert agg.reservoir_water_pixels == 6
    assert agg.wst_mean_c == pytest.approx(vals.mean())
    assert agg.wst_median_c == pytest.approx(np.median(vals))
    assert agg.wst_std_c == pytest.approx(vals.std())
    assert agg.valid_water_fraction == pytest.approx(4 / 6)
    assert overpass == W.OVERPASS_DAY
    assert mean_unc == pytest.approx(1.5)     # mean LST_uncertainty over valid


def test_aggregate_scene_all_cloud_raises_no_fabrication():
    scene, water = _labelled_scene()
    # cloud everything -> no valid-water-clear pixel -> raises (never fabricates 0)
    scene = S3.SLSTRScene(
        lst_c=scene.lst_c, lst_uncertainty_k=scene.lst_uncertainty_k,
        lat=None, lon=None,
        cloud_in=np.ones_like(scene.cloud_in),           # every pixel cloudy
        confidence_in=scene.confidence_in, exception=scene.exception)
    with pytest.raises(ValueError):
        S3.aggregate_scene(scene, water, int(water.sum()))


def test_slstr_inland_water_intersection_removes_shore():
    # GSW says the whole top row is water, but SLSTR classifies only the first two
    # top pixels as inland_water; the third is a hot shore/land pixel -> must be
    # excluded when both references are required.
    lst_c = np.array([[25.0, 26.0, 55.0]])          # third is a hot shore pixel
    water = np.array([[True, True, True]])          # GSW water everywhere on the row
    conf = np.array([[S3.CONF_INLAND_WATER | S3.CONF_DAY,
                      S3.CONF_INLAND_WATER | S3.CONF_DAY,
                      S3.CONF_DAY]], dtype="uint16")  # 3rd NOT inland water
    scene = S3.SLSTRScene(
        lst_c=lst_c, lst_uncertainty_k=np.full((1, 3), 1.0), lat=None, lon=None,
        cloud_in=np.zeros((1, 3), dtype="uint16"), confidence_in=conf,
        exception=np.zeros((1, 3), dtype="int16"))
    agg, _op, _u = S3.aggregate_scene(scene, water, reservoir_water_pixels=3)
    # only the two SLSTR-inland pixels survive -> mean(25,26)=25.5, hot shore dropped
    assert agg.n_valid == 2
    assert agg.wst_mean_c == pytest.approx(25.5)


def test_slstr_inland_intersection_can_be_disabled():
    lst_c = np.array([[25.0, 26.0, 55.0]])
    water = np.array([[True, True, True]])
    conf = np.array([[S3.CONF_DAY, S3.CONF_DAY, S3.CONF_DAY]], dtype="uint16")
    scene = S3.SLSTRScene(
        lst_c=lst_c, lst_uncertainty_k=np.full((1, 3), 1.0), lat=None, lon=None,
        cloud_in=np.zeros((1, 3), dtype="uint16"), confidence_in=conf,
        exception=np.zeros((1, 3), dtype="int16"))
    # with the intersection OFF, all three GSW pixels are used (incl. the hot one)
    agg, _op, _u = S3.aggregate_scene(scene, water, reservoir_water_pixels=3,
                                      require_slstr_inland_water=False)
    assert agg.n_valid == 3


def test_low_coverage_flag_on_sparse_scene():
    scene, water = _labelled_scene()
    # inflate the fixed denominator (require_slstr_inland_water=False keeps it) so
    # valid_water_fraction falls below the 0.5 gate -> WST_LOW_COVERAGE
    agg, _op, _u = S3.aggregate_scene(scene, water, reservoir_water_pixels=20,
                                      require_slstr_inland_water=False)
    assert agg.valid_water_fraction == pytest.approx(4 / 20)
    assert W.quality_flag_for(agg.valid_water_fraction) == W.FLAG_LOW_COVERAGE


# ===========================================================================
# 4. Granule-name parsing + no-pre-2016 guard.
# ===========================================================================
NAME = ("S3B_SL_2_LST____20240701T075925_20240701T080225_20240701T230616_"
        "0179_094_363_2520_PS2_O_NT_004.SEN3")


def test_parse_product_version_sensor_time():
    assert S3.parse_product_version(NAME) == "C004"
    assert S3.sensor_from_name(NAME) == "Sentinel-3B SLSTR"
    assert S3.sensor_from_name("S3A_SL_2_LST____2020" + NAME[15:]) == "Sentinel-3A SLSTR"
    assert S3.acquisition_time_from_name(NAME) == "2024-07-01T07:59:25Z"


def test_no_pre_2016_guard():
    S3.assert_no_pre_2016("2016-01")          # ok
    S3.assert_no_pre_2016("2019-06-15T00:00:00Z")
    with pytest.raises(ValueError):
        S3.assert_no_pre_2016("2015-12")
    with pytest.raises(ValueError):
        S3.assert_no_pre_2016("2010-01-01T00:00:00Z")


def test_build_odata_filter_shape():
    flt = S3.build_odata_filter(31.8, 22.3, "2024-07-01T00:00:00.000Z",
                                "2024-08-01T00:00:00.000Z")
    assert "SL_2_LST" in flt and "SENTINEL-3" in flt
    assert "POINT(31.8 22.3)" in flt
    assert "ContentDate/Start gt 2024-07-01" in flt


# ===========================================================================
# 5. Per-observation metadata completeness + source_class discipline.
# ===========================================================================
def _obs(reservoir="NASSER_NUBIA", frac=0.8, mean=24.0, month="2022-06",
         acq="2022-06-15T08:10:00Z", overpass=W.OVERPASS_DAY, unc=1.4, flags=None):
    flags = flags or W.quality_flag_for(frac)
    return W.WSTObservation(
        reservoir_id=reservoir, sensor="Sentinel-3B SLSTR",
        product_id="s3_slstr_l2_lst", product_version="C004",
        acquisition_time=acq, overpass=overpass,
        valid_water_fraction=frac, cloud_fraction=1 - frac, quality_flags=flags,
        spatial_aggregation_method=S3.SPATIAL_AGG_METHOD,
        wst_mean_c=mean, wst_median_c=mean, wst_std_c=0.5,
        n_valid_pixels=800, provider=S3.PROVIDER, scene_id="S3B_SL_2_LST_x",
        observation_uncertainty_c=unc, month=month)


def test_observation_metadata_complete_and_source_class():
    o = _obs()
    for fld in ("reservoir_id", "sensor", "product_id", "product_version",
                "acquisition_time", "overpass", "valid_water_fraction",
                "quality_flags", "wst_mean_c", "n_valid_pixels", "provider"):
        assert getattr(o, fld) not in (None, "")
    assert o.source_class == "SATELLITE_RETRIEVAL"
    assert o.overpass in (W.OVERPASS_DAY, W.OVERPASS_NIGHT)
    assert o.observation_uncertainty_c == 1.4     # SLSTR carries LST_uncertainty


def test_observation_rejects_non_retrieval_source_class():
    with pytest.raises(ValueError):
        W.WSTObservation(
            reservoir_id="NASSER_NUBIA", sensor="Sentinel-3B SLSTR",
            product_id="s3_slstr_l2_lst", product_version="C004",
            acquisition_time="2022-06-15T08:10:00Z", overpass="day",
            valid_water_fraction=0.9, cloud_fraction=0.1, quality_flags="WST_OK",
            spatial_aggregation_method="m", wst_mean_c=24.0, wst_median_c=24.0,
            wst_std_c=0.1, n_valid_pixels=10, provider="p",
            source_class="MODEL")             # modelled WST must NOT file here


# ===========================================================================
# 6. Monthly summary excludes low-coverage; no fabricated month.
# ===========================================================================
def test_monthly_summary_excludes_low_coverage_no_fabrication():
    obs = [
        _obs(month="2022-06", acq="2022-06-02T08:00:00Z", mean=27.0, frac=0.9),
        _obs(month="2022-06", acq="2022-06-14T20:00:00Z", mean=25.0, frac=0.8,
             overpass=W.OVERPASS_NIGHT),
        _obs(month="2022-06", acq="2022-06-25T08:00:00Z", mean=99.0, frac=0.1,
             flags=W.FLAG_LOW_COVERAGE),
        _obs(month="2022-07", acq="2022-07-10T08:00:00Z", mean=99.0, frac=0.05,
             flags=W.FLAG_LOW_COVERAGE),   # month with ONLY a low-coverage scene
    ]
    summ = W.monthly_summary(obs)
    assert len(summ) == 1 and summ[0].month == "2022-06"
    assert summ[0].n_observations == 2
    assert summ[0].wst_mean_of_means_c == pytest.approx(26.0)  # mean(27,25)
    assert "2022-07" not in {s.month for s in summ}            # absent (no fabrication)


# ===========================================================================
# 7. CSV round-trip -> DB on a NO-NETWORK rebuild (the NEW product).
# ===========================================================================
def _fresh_db():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA.read_text())
    conn.execute(
        "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
        "source_class,native_support,temporal_res,is_anomaly,storage_kind) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        ("s3_slstr_l2_lst", "Sentinel-3 SLSTR L2 LST WST",
         "ESA/Copernicus (CDSE)", "water_surface_temperature", "degC",
         "SATELLITE_RETRIEVAL", "slstr_1km", "overpass", 0, "tabular"))
    return conn


def test_csv_roundtrip_no_network(tmp_path):
    obs = [
        _obs(reservoir="NASSER_NUBIA", month="2022-06", acq="2022-06-02T08:00:00Z",
             mean=27.0, frac=0.9, unc=1.2),
        _obs(reservoir="NASSER_NUBIA", month="2022-06", acq="2022-06-14T20:00:00Z",
             mean=25.0, frac=0.8, overpass=W.OVERPASS_NIGHT, unc=None),
        _obs(reservoir="NASSER_NUBIA", month="2022-07", acq="2022-07-10T08:00:00Z",
             mean=99.0, frac=0.1, flags=W.FLAG_LOW_COVERAGE, unc=2.0),
        _obs(reservoir="GERD", month="2022-06", acq="2022-06-05T08:00:00Z",
             mean=22.0, frac=0.7, unc=1.6),
    ]
    monthly = W.monthly_summary(obs)
    obs_rows = [WS.obs_row(o) for o in obs]
    monthly_rows = [WS.monthly_row(m) for m in monthly]
    gap_rows = [WS.gap_row("s3_slstr_l2_lst", "NASSER_NUBIA", "2022-07", "2022-07",
                           "no_clean_reservoir_wide_wst_acquisition_in_window")]

    paths = WS.write_wst_csvs(tmp_path, "s3_slstr_l2_lst", obs_rows=obs_rows,
                              monthly_rows=monthly_rows, gap_rows=gap_rows)
    assert paths["obs"].exists()

    conn = _fresh_db()
    counts = WS.reingest_wst_csv(
        conn, tmp_path, "s3_slstr_l2_lst", git_commit="deadbeef",
        processing_version="test-1.0.0", spatial_support="slstr_1km")
    assert counts["wst_observation"] == 4
    assert counts["wst_monthly"] == len(monthly)
    assert counts["data_gap"] == 1

    rows = conn.execute("SELECT source_class, unit FROM wst_observation").fetchall()
    assert all(r[0] == "SATELLITE_RETRIEVAL" and r[1] == "degC" for r in rows)
    # NULL uncertainty preserved (the night scene had unc=None), non-NULL carried
    uncs = dict(conn.execute(
        "SELECT acquisition_time, observation_uncertainty_c FROM wst_observation "
        "WHERE reservoir_id='NASSER_NUBIA'").fetchall())
    assert uncs["2022-06-14T20:00:00Z"] is None      # blank -> None (never 0)
    assert uncs["2022-06-02T08:00:00Z"] == pytest.approx(1.2)
    # low-coverage flagged, and its month has NO monthly row (absent)
    low = conn.execute("SELECT COUNT(*) FROM wst_observation WHERE quality_flags "
                       "LIKE '%WST_LOW_COVERAGE%'").fetchone()[0]
    assert low == 1
    m07 = conn.execute("SELECT COUNT(*) FROM wst_monthly WHERE "
                       "reservoir_id='NASSER_NUBIA' AND month='2022-07'").fetchone()[0]
    assert m07 == 0
    # no pre-2016 rows ever
    pre = conn.execute("SELECT COUNT(*) FROM wst_observation WHERE "
                       "substr(acquisition_time,1,4) < '2016'").fetchone()[0]
    assert pre == 0
    # day + night both retained
    ops = {r[0] for r in conn.execute("SELECT DISTINCT overpass FROM wst_observation")}
    assert ops == {"day", "night"}

    # determinism: a second re-ingest reproduces identical counts (idempotent)
    conn2 = _fresh_db()
    counts2 = WS.reingest_wst_csv(
        conn2, tmp_path, "s3_slstr_l2_lst", git_commit="deadbeef",
        processing_version="test-1.0.0", spatial_support="slstr_1km")
    assert counts2 == counts


# ===========================================================================
# 8. Registry: NEW product registered honestly; schema tables reused.
# ===========================================================================
def test_datasets_yaml_registers_s3_slstr_wst():
    cfg = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())
    d = cfg["datasets"]["s3_slstr_l2_lst"]
    assert d["source_class"] == "SATELLITE_RETRIEVAL"
    assert d["unit"] == "degC"
    assert d["variable"] == "water_surface_temperature"
    assert d["native_support"] == "slstr_1km"


def test_schema_reused_no_change_needed():
    # the new provider reuses the SAME wst tables (no schema change)
    txt = SCHEMA.read_text()
    assert "CREATE TABLE wst_observation" in txt
    assert "CREATE TABLE wst_monthly" in txt


# ===========================================================================
# 8b. FULL-RECORD ingest (INWO-WST-FULL-001): resumability, day/night
#     segregation, idempotent re-ingest, no-pre-2016 -- all network/GEE-free.
# ===========================================================================
def test_night_only_monthly_rollup_segregates_day():
    # a month with a clean NIGHT scene (25 degC) and a clean DAY scene (45 degC, warm
    # LAND-over-water). NIGHT-only roll-up must use ONLY the night scene (25), never
    # pool the warm day value in -- day is kept per-overpass but excluded from monthly.
    obs = [
        _obs(month="2022-06", acq="2022-06-01T20:00:00Z", overpass=W.OVERPASS_NIGHT,
             mean=25.0, frac=0.9),
        _obs(month="2022-06", acq="2022-06-02T08:00:00Z", overpass=W.OVERPASS_DAY,
             mean=45.0, frac=0.9),          # clean by fraction but a warm DAY scene
    ]
    mixed = W.monthly_summary(obs, overpass_policy=W.OVERPASS_POLICY_MIXED)
    night = W.monthly_summary(obs, overpass_policy=W.OVERPASS_POLICY_NIGHT_ONLY)
    # mixed pools both -> (25+45)/2 = 35 (the silent-mix hazard we AVOID)
    assert mixed[0].wst_mean_of_means_c == pytest.approx(35.0)
    # night-only uses ONLY the night scene -> 25, day never pooled in
    assert len(night) == 1
    assert night[0].n_observations == 1
    assert night[0].wst_mean_of_means_c == pytest.approx(25.0)


def test_separate_policy_emits_one_row_per_regime_never_pooled():
    obs = [
        _obs(month="2022-06", acq="2022-06-01T20:00:00Z", overpass=W.OVERPASS_NIGHT,
             mean=25.0, frac=0.9),
        _obs(month="2022-06", acq="2022-06-02T08:00:00Z", overpass=W.OVERPASS_DAY,
             mean=45.0, frac=0.9),
    ]
    sep = W.monthly_summary(obs, overpass_policy=W.OVERPASS_POLICY_SEPARATE)
    by_ver = {m.product_version: m for m in sep}
    assert set(by_ver) == {"C004:night", "C004:day"}    # regime folded into version
    assert by_ver["C004:night"].wst_mean_of_means_c == pytest.approx(25.0)
    assert by_ver["C004:day"].wst_mean_of_means_c == pytest.approx(45.0)


def test_monthly_summary_rejects_unknown_policy():
    with pytest.raises(ValueError):
        W.monthly_summary([_obs()], overpass_policy="bogus")


def test_already_ingested_months_for_resume():
    rows = [
        {"reservoir_id": "NASSER_NUBIA", "month": "2022-06",
         "acquisition_time": "2022-06-02T08:00:00Z"},
        {"reservoir_id": "NASSER_NUBIA", "month": "",
         "acquisition_time": "2022-07-10T20:00:00Z"},    # month derived from acq
        {"reservoir_id": "GERD", "month": "2023-01",
         "acquisition_time": "2023-01-05T08:00:00Z"},
    ]
    assert S3.already_ingested_months(rows, "NASSER_NUBIA") == {"2022-06", "2022-07"}
    assert S3.already_ingested_months(rows, "GERD") == {"2023-01"}
    assert S3.already_ingested_months(rows, "MEROWE") == set()   # never fetched


def test_observe_reservoir_skips_done_months_and_checkpoints(monkeypatch):
    # drive observe_reservoir over a 3-month window with a STUB observe_month so no
    # network/GEE is touched; verify (a) already-done months are SKIPPED, (b) on_month
    # is invoked per NON-skipped month (the checkpoint hook), (c) no pre-2016.
    prov = S3.Sentinel3WSTProvider()
    fetched = []

    def fake_observe_month(reservoir_id, bbox, month):
        fetched.append(month)
        return [_obs(reservoir=reservoir_id, month=month,
                     acq=f"{month}-15T20:00:00Z", overpass=W.OVERPASS_NIGHT)]

    monkeypatch.setattr(prov, "observe_month", fake_observe_month)
    seen = []
    obs = prov.observe_reservoir(
        "NASSER_NUBIA", [30, 22, 33, 24], "2022-06", "2022-08",
        skip_months={"2022-07"}, on_month=lambda m, o: seen.append(m))
    assert fetched == ["2022-06", "2022-08"]        # 2022-07 skipped
    assert seen == ["2022-06", "2022-08"]           # checkpoint hook per fetched month
    assert len(obs) == 2


def test_observe_reservoir_no_pre_2016():
    prov = S3.Sentinel3WSTProvider()
    with pytest.raises(ValueError):
        prov.observe_reservoir("GERD", [30, 10, 33, 12], "2015-06", "2015-08")


def test_full_record_idempotent_reingest_no_dup_rows(tmp_path):
    # Two consecutive builds of the SAME obs (simulating a resume that re-touches a
    # month) must not create duplicate DB rows -- INSERT OR REPLACE keys on
    # (reservoir,sensor,product,version,acquisition_time,month,overpass).
    obs = [
        _obs(reservoir="NASSER_NUBIA", month="2022-06", acq="2022-06-14T20:00:00Z",
             overpass=W.OVERPASS_NIGHT, mean=25.0, frac=0.9),
        _obs(reservoir="NASSER_NUBIA", month="2022-06", acq="2022-06-02T08:00:00Z",
             overpass=W.OVERPASS_DAY, mean=45.0, frac=0.1, flags=W.FLAG_LOW_COVERAGE),
    ]
    monthly = W.monthly_summary(obs, overpass_policy=W.OVERPASS_POLICY_NIGHT_ONLY)
    obs_rows = [WS.obs_row(o) for o in obs]
    monthly_rows = [WS.monthly_row(m) for m in monthly]
    WS.write_wst_csvs(tmp_path, "s3_slstr_l2_lst", obs_rows=obs_rows,
                      monthly_rows=monthly_rows, gap_rows=[])
    conn = _fresh_db()
    for _ in range(2):                              # ingest TWICE (idempotency)
        WS.reingest_wst_csv(conn, tmp_path, "s3_slstr_l2_lst",
                            git_commit="deadbeef", processing_version="t",
                            spatial_support="slstr_1km")
    n = conn.execute("SELECT COUNT(*) FROM wst_observation").fetchone()[0]
    assert n == 2                                   # no duplicate rows across re-ingest
    # the night-segregated monthly row used ONLY the night scene (25), not the day 45
    mm = conn.execute("SELECT wst_mean_of_means_c, n_observations FROM wst_monthly "
                      "WHERE reservoir_id='NASSER_NUBIA' AND month='2022-06'").fetchone()
    assert mm[1] == 1 and mm[0] == pytest.approx(25.0)


def test_build_script_obs_from_row_dual_type_coercion():
    # the build script re-derives WSTObservations for the night-segregated monthly
    # roll-up from BOTH freshly-built rows (native float/int/None) AND CSV-read rows
    # (strings; '' for NULL) -- both must coerce, and blank/None uncertainty -> None.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bws", ROOT / "scripts" / "build_wst_sentinel3.py")
    bws = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bws)

    o = _obs(overpass=W.OVERPASS_NIGHT, unc=None)
    native = WS.obs_row(o)                     # native floats + None uncertainty
    r1 = bws._obs_from_row(native)
    assert r1.observation_uncertainty_c is None      # None never coerced to 0
    assert r1.wst_mean_c == pytest.approx(o.wst_mean_c)

    csv_row = {k: ("" if v is None else str(v)) for k, v in native.items()}
    r2 = bws._obs_from_row(csv_row)                   # CSV strings, '' unc
    assert r2.observation_uncertainty_c is None
    csv_row["observation_uncertainty_c"] = "1.4"
    r3 = bws._obs_from_row(csv_row)
    assert r3.observation_uncertainty_c == pytest.approx(1.4)


# ===========================================================================
# 9. Live-CDSE smoke (SKIP without ~/.netrc CDSE creds).
# ===========================================================================
def _cdse_ready():
    try:
        import netrc
        a = netrc.netrc().authenticators(S3._IDENTITY_HOST)
        return bool(a and a[0] and a[2])
    except Exception:
        return False


@pytest.mark.skipif(not _cdse_ready(),
                    reason="CDSE credentials not in ~/.netrc")
def test_live_cdse_catalogue_and_token():
    client = S3.CDSEClient()
    tok = client.token()
    assert isinstance(tok, str) and len(tok) > 100
    # a 1-week Nasser catalogue query returns real SL_2_LST products
    prods = client.search(31.8, 22.3, "2024-07-01T00:00:00.000Z",
                          "2024-07-08T00:00:00.000Z", top=10)
    assert prods, "expected SL_2_LST products over Nasser in Jul-2024"
    for p in prods:
        assert "SL_2_LST" in p["Name"]
        S3.assert_no_pre_2016(S3.acquisition_time_from_name(p["Name"]))
