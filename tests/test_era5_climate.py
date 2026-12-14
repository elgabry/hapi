"""ERA5-Land ingestion + hydroclimate scaffolding tests (INWO-M2-ERA5-001).

GEE-free by default. Covers, on small LABELLED in-memory fixtures (never the
production fetch path):
  - unit-conversion correctness against HAND-COMPUTED values (K->degC, Pa->hPa,
    m->mm, m/month->mm/day, J/m2/month->W/m2, VPD from T/Td, wind from u/v) --
    no silent unit errors;
  - correct per-variable SPATIAL reducer + region aggregation on a labelled
    grid+mask (with NaN = ABSENT, coverage reported, never fabricated 0);
  - the ERA5 variable specs convert region-reduced raw values correctly and are
    labelled REANALYSIS / not primary precip;
  - preliminary vs final (ERA5T) revision_state on trailing months;
  - CSV round-trip reproduces rows on a NO-NETWORK rebuild, with source_class=
    'REANALYSIS' + units on every row, NULL uncertainty preserved, absence kept;
  - no fabricated months (missing stays missing).

A single live-GEE smoke test is gated to SKIP when `ee` is unavailable / not
initialised, matching the repo's skip-never-fail pattern.
"""
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"

from core.ingestion import climate as C
from core.ingestion import climate_store as CS
from core.ingestion import era5 as E


# ===========================================================================
# 1. Unit conversions vs hand-computed values (no silent unit errors).
# ===========================================================================
def test_kelvin_to_celsius():
    assert C.kelvin_to_celsius(273.15) == pytest.approx(0.0)
    assert C.kelvin_to_celsius(300.0) == pytest.approx(26.85)
    assert C.kelvin_to_celsius(298.10949481) == pytest.approx(24.959, abs=1e-3)


def test_pa_to_hpa():
    assert C.pa_to_hpa(101325.0) == pytest.approx(1013.25)
    assert C.pa_to_hpa(93714.27) == pytest.approx(937.1427)


def test_m_to_mm():
    assert C.m_to_mm(0.0812414176762104) == pytest.approx(81.2414, abs=1e-3)
    assert C.m_to_mm(1.0) == 1000.0


def test_seconds_and_days_in_month_leap_aware():
    assert C.days_in_month("2020-02") == 29        # leap year
    assert C.days_in_month("2021-02") == 28
    assert C.days_in_month("2020-07") == 31
    assert C.seconds_in_month("2020-07") == 31 * 86400.0
    assert C.seconds_in_month("2021-02") == 28 * 86400.0


def test_joules_per_m2_to_wm2_hand_computed():
    # ERA5 SSRD 2020-07 ~ 4.672e8 J/m2 over the month; 31 days.
    # W/m2 = 4.672e8 / (31*86400) = 174.48...  (physically a real month-mean irradiance)
    wm2 = C.joules_per_m2_to_wm2(4.672e8, "2020-07")
    assert wm2 == pytest.approx(4.672e8 / (31 * 86400.0))
    assert wm2 == pytest.approx(174.48, abs=0.1)
    # exactly 1 W/m2 for one month = seconds_in_month J/m2
    assert C.joules_per_m2_to_wm2(C.seconds_in_month("2021-02"), "2021-02") == pytest.approx(1.0)


def test_m_month_to_mm_per_day_hand_computed():
    # 0.15546 m over July (31 d) = 155.46 mm total => 5.015 mm/day
    r = C.m_month_to_mm_per_day(0.15546085, "2020-07")
    assert r == pytest.approx(155.46085 / 31.0, abs=1e-3)
    assert r == pytest.approx(5.0149, abs=1e-3)
    # month-length matters: same depth in Feb (28 d) => larger daily rate
    assert C.m_month_to_mm_per_day(0.028, "2021-02") == pytest.approx(1.0)  # 28mm/28d


def test_wind_speed_from_uv():
    assert C.wind_speed(3.0, 4.0) == pytest.approx(5.0)      # 3-4-5 triangle
    assert C.wind_speed(0.5404351, 1.0551124) == pytest.approx(
        math.hypot(0.5404351, 1.0551124))
    assert C.wind_speed(0.0, 0.0) == 0.0


def test_vpd_from_t_td_hand_computed():
    # FAO-56: e_s(25C) = 0.6108*exp(17.27*25/(25+237.3)) = 3.1670 kPa
    assert C.saturation_vapour_pressure_kpa(25.0) == pytest.approx(3.1670, abs=1e-3)
    # e_s(15C) = 1.7053 kPa -> VPD(25,15) = 3.1670 - 1.7053 = 1.4617 kPa
    assert C.vpd_kpa(25.0, 15.0) == pytest.approx(1.4617, abs=1e-3)
    # saturated air (T==Td) -> VPD 0; and never negative for Td>T (clamped)
    assert C.vpd_kpa(20.0, 20.0) == pytest.approx(0.0)
    assert C.vpd_kpa(18.0, 20.0) == 0.0


def test_net_radiation_all_component_net_bands():
    # All-component R_n = net_SW + net_LW (net_LW normally negative). No albedo.
    assert C.net_radiation_wm2(220.0, -95.0) == pytest.approx(125.0)
    assert C.net_radiation_wm2(0.0, 0.0) == 0.0
    # The ERA5 net_radiation VARIABLE spec converts the two TRUE net bands
    # (surface_net_solar_radiation_sum, surface_net_thermal_radiation_sum), each
    # a monthly J/m2 accumulation, to a month-mean W/m2 and sums them.
    month = "2020-07"
    spec = {v.name: v for v in E.VARIABLES}["net_radiation"]
    assert spec.raw_bands == ("surface_net_solar_radiation_sum",
                              "surface_net_thermal_radiation_sum")
    # HAND-COMPUTED: net SW ~7.0e8 J/m2, net LW ~ -2.5e8 J/m2 over July (31 d).
    net_sw_j, net_lw_j = 7.0e8, -2.5e8
    sec = 31 * 86400.0
    expected = net_sw_j / sec + net_lw_j / sec
    assert spec.apply([net_sw_j, net_lw_j], month) == pytest.approx(expected)
    assert spec.apply([net_sw_j, net_lw_j], month) == pytest.approx(168.08, abs=0.1)
    # PHYSICAL RANGE: a Nile summer month-mean R_n must be ~80-230 W/m2, NOT ~527.
    val = spec.apply([net_sw_j, net_lw_j], month)
    assert 80.0 <= val <= 230.0
    assert val < 300.0        # reject the old downward-band ~527 W/m2 defect


# ===========================================================================
# 2. Region aggregation on a labelled grid + mask (correct reducer + coverage).
# ===========================================================================
def test_masked_reduce_area_weighted_mean_and_coverage():
    # 2x2 grid; mask selects 3 of 4 pixels; equal weights -> plain mean of masked.
    vals = np.array([[10.0, 20.0], [30.0, 40.0]])
    w = np.ones((2, 2))
    mask = np.array([[1, 1], [1, 0]], dtype=bool)
    val, cov = C.masked_reduce(vals, w, mask, "mean")
    assert val == pytest.approx((10 + 20 + 30) / 3.0)
    assert cov == pytest.approx(1.0)          # all in-mask pixels valid


def test_masked_reduce_weights_matter():
    vals = np.array([10.0, 20.0])
    w = np.array([1.0, 3.0])                  # weight the second pixel 3x
    mask = np.array([1, 1], dtype=bool)
    val, cov = C.masked_reduce(vals, w, mask, "mean")
    assert val == pytest.approx((10 * 1 + 20 * 3) / 4.0)   # = 17.5
    assert cov == pytest.approx(1.0)


def test_masked_reduce_nan_is_absent_not_zero_and_reduces_coverage():
    vals = np.array([10.0, np.nan, 30.0, 40.0])
    w = np.ones(4)
    mask = np.array([1, 1, 1, 1], dtype=bool)
    val, cov = C.masked_reduce(vals, w, mask, "mean")
    assert val == pytest.approx((10 + 30 + 40) / 3.0)   # NaN excluded, NOT counted as 0
    assert cov == pytest.approx(3.0 / 4.0)              # one in-mask pixel had no value


def test_masked_reduce_no_valid_pixel_raises_never_zero():
    vals = np.array([np.nan, np.nan])
    w = np.ones(2)
    mask = np.array([1, 1], dtype=bool)
    with pytest.raises(ValueError):
        C.masked_reduce(vals, w, mask, "mean")


# ===========================================================================
# 3. ERA5 variable specs: correct conversions from region-reduced raw values.
# ===========================================================================
def test_era5_variable_specs_apply_correct_conversions():
    month = "2020-07"
    specs = {v.name: v for v in E.VARIABLES}

    # temperature K->degC
    assert specs["air_temperature_2m"].apply([298.15], month) == pytest.approx(25.0)
    assert specs["dewpoint_temperature_2m"].apply([288.15], month) == pytest.approx(15.0)
    # VPD from region-mean T,Td (K in) matches vpd_kpa on the converted values
    vpd = specs["vapour_pressure_deficit"].apply([298.15, 288.15], month)
    assert vpd == pytest.approx(C.vpd_kpa(25.0, 15.0))
    # wind from u,v
    assert specs["wind_speed_10m"].apply([3.0, 4.0], month) == pytest.approx(5.0)
    # pressure Pa->hPa
    assert specs["surface_pressure"].apply([101325.0], month) == pytest.approx(1013.25)
    # radiation J/m2/month -> W/m2 (month-length aware)
    assert specs["surface_solar_radiation_down"].apply([4.672e8], month) == pytest.approx(
        4.672e8 / (31 * 86400.0))
    # evaporation / runoff / precip: m/month -> mm/day
    assert specs["total_evaporation"].apply([0.031], month) == pytest.approx(
        31.0 / 31.0)            # 31 mm over 31 days = 1 mm/day
    assert specs["runoff"].apply([0.0], month) == 0.0
    assert specs["precip_reanalysis"].apply([0.15546085], month) == pytest.approx(
        155.46085 / 31.0, abs=1e-3)
    # soil moisture passes through (already m3/m3)
    assert specs["volumetric_soil_water_layer_1"].apply([0.272], month) == pytest.approx(0.272)


def test_era5_variable_apply_arity_guard():
    spec = {v.name: v for v in E.VARIABLES}["wind_speed_10m"]
    with pytest.raises(ValueError):
        spec.apply([1.0], "2020-07")     # needs 2 raw values (u,v)


def test_era5_is_reanalysis_and_precip_is_comparison_only():
    assert E.SOURCE_CLASS == "REANALYSIS"
    names = {v.name for v in E.VARIABLES}
    # ERA5 precip is present but NAMED as reanalysis comparison, not "precipitation"
    assert "precip_reanalysis" in names
    assert "precipitation" not in names
    precip = {v.name: v for v in E.VARIABLES}["precip_reanalysis"]
    assert "COMPARISON" in precip.note and "primary" in precip.note.lower()


# ===========================================================================
# 4. preliminary vs final (ERA5T) revision_state on trailing months.
# ===========================================================================
def test_revision_state_preliminary_trailing_then_final():
    last = "2026-06"
    # trailing 3 months (inclusive of last) are preliminary
    assert E.revision_state_for_month("2026-06", last) == "preliminary"
    assert E.revision_state_for_month("2026-05", last) == "preliminary"
    assert E.revision_state_for_month("2026-04", last) == "preliminary"
    # 4th-from-last and older are final/consolidated
    assert E.revision_state_for_month("2026-03", last) == "final"
    assert E.revision_state_for_month("2020-01", last) == "final"


# ===========================================================================
# 5. Region loading reuses the shared GeoJSON + reservoirs.yaml geometry.
# ===========================================================================
def test_load_climate_regions_basin_subbasins_reservoirs():
    regions = C.load_climate_regions(
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson",
        ROOT / "reservoirs.yaml")
    ids = [r.region_id for r in regions]
    kinds = {r.region_id: r.kind for r in regions}
    assert "nile_basin" in ids and kinds["nile_basin"] == "basin"
    assert {"blue_nile", "white_nile", "atbara", "main_nile"}.issubset(set(ids))
    for rid in ("GERD", "NASSER_NUBIA", "ROSEIRES", "MEROWE", "TANA"):
        assert rid in ids
        assert kinds[rid] == "reservoir"
    # basin=1 + subbasins + reservoirs, derived from config (the registry grows;
    # never hardcode the count).
    import yaml as _yaml
    n_sub = len(json.loads(
        (ROOT / "data" / "gis" / "nile_subbasins.geojson").read_text())["features"])
    n_res = len(_yaml.safe_load((ROOT / "reservoirs.yaml").read_text())["reservoirs"])
    assert len(regions) == 1 + n_sub + n_res
    assert len(ids) == len(set(ids))                 # no duplicate region ids
    # every geometry is a real polygon dict
    for r in regions:
        assert r.geometry["type"] in ("Polygon", "MultiPolygon")


# ===========================================================================
# 6. CSV round-trip: no-network rebuild reproduces rows (integrity end-to-end).
# ===========================================================================
def _fixture_db():
    """In-memory DB from the tracked schema + the era5 registry row (isolated)."""
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(":memory:")
    stmts = [s.strip() for s in ddl.split(";")
             if s.strip().upper().startswith("CREATE TABLE")]
    for s in stmts:
        conn.execute(s + ";")
    conn.execute(
        "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
        "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
        "storage_kind) VALUES('era5_land_monthly','E','ECMWF','hydroclimate_monthly',"
        "'mixed','REANALYSIS','era5_land_0p1deg','monthly',0,0,'tabular')")
    return conn


def _sample_climate_months():
    """A tiny labelled set of ClimateMonth rows spanning regions/vars/months."""
    mk = lambda **kw: C.ClimateMonth(
        dataset_id="era5_land_monthly", dataset_version="ERA5_LAND_MONTHLY_AGGR",
        provider="ECMWF", source_class="REANALYSIS", **kw)
    return [
        mk(region_id="nile_basin", region_kind="basin", variable="air_temperature_2m",
           month="2024-01", value=24.5, unit="degC", coverage=1.0, uncertainty=None,
           revision_state="final"),
        mk(region_id="nile_basin", region_kind="basin", variable="runoff",
           month="2024-01", value=0.31, unit="mm/day", coverage=0.98, uncertainty=None,
           revision_state="final"),
        mk(region_id="GERD", region_kind="reservoir", variable="air_temperature_2m",
           month="2024-01", value=26.1, unit="degC", coverage=1.0, uncertainty=None,
           revision_state="final"),
        # a trailing preliminary (ERA5T) month
        mk(region_id="GERD", region_kind="reservoir", variable="air_temperature_2m",
           month="2026-05", value=30.2, unit="degC", coverage=1.0, uncertainty=None,
           revision_state="preliminary"),
    ]


def test_csv_roundtrip_no_network_reproduces_rows(tmp_path):
    months = _sample_climate_months()
    series_rows = [CS.series_row(m) for m in months]
    # one honest gap for a month absent from the collection
    gap_rows = [CS.gap_row("era5_land_monthly", "nile_basin", "*",
                           "2024-02", "2024-02", "era5_land_month_absent_in_collection")]
    paths = CS.write_climate_csvs(tmp_path, "era5_land_monthly",
                                  series_rows=series_rows, gap_rows=gap_rows)
    assert paths["series"].exists()

    conn = _fixture_db()
    counts = CS.reingest_climate_csv(
        conn, tmp_path, "era5_land_monthly", git_commit="deadbeef",
        processing_version="test-1.0.0")
    assert counts["climate_monthly"] == 4
    assert counts["data_gap"] == 1

    # every row REANALYSIS + carries a unit
    n_total = conn.execute("SELECT COUNT(*) FROM climate_monthly").fetchone()[0]
    n_rean = conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE source_class='REANALYSIS'").fetchone()[0]
    n_unit = conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE unit IS NOT NULL AND unit!=''").fetchone()[0]
    assert n_total == n_rean == n_unit == 4
    # NULL uncertainty preserved (never 0)
    nulls = conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE uncertainty IS NULL").fetchone()[0]
    assert nulls == 4
    # preliminary flag survives
    prelim = conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE revision_state='preliminary'").fetchone()[0]
    assert prelim == 1
    # lineage carries REANALYSIS + is preliminary at release level (has a prelim month)
    lrow = conn.execute(
        "SELECT source_class, revision_state FROM dataset_lineage "
        "WHERE dataset_id='era5_land_monthly'").fetchone()
    assert lrow == ("REANALYSIS", "preliminary")


def test_csv_roundtrip_is_deterministic_idempotent(tmp_path):
    months = _sample_climate_months()
    CS.write_climate_csvs(tmp_path, "era5_land_monthly",
                          series_rows=[CS.series_row(m) for m in months], gap_rows=[])

    def _rows():
        conn = _fixture_db()
        CS.reingest_climate_csv(conn, tmp_path, "era5_land_monthly",
                                git_commit="c", processing_version="p")
        return conn.execute(
            "SELECT region_id,variable,month,value,unit,source_class,revision_state "
            "FROM climate_monthly ORDER BY region_id,variable,month").fetchall()

    assert _rows() == _rows()      # two independent re-ingests -> identical rows


def test_incremental_window_preserves_history_and_prior_gaps(tmp_path):
    """A tail poll must not replace the historical climate artifact/DB rows."""
    jan = _sample_climate_months()[0]
    feb = C.ClimateMonth(
        dataset_id="era5_land_monthly", dataset_version="ERA5_LAND_MONTHLY_AGGR",
        provider="ECMWF", source_class="REANALYSIS", region_id="nile_basin",
        region_kind="basin", variable="air_temperature_2m", month="2024-02",
        value=25.0, unit="degC", coverage=1.0, uncertainty=None,
        revision_state="final")
    old_gap = CS.gap_row("era5_land_monthly", "nile_basin", "*",
                         "2020-01", "2020-01", "source_absent")
    CS.write_climate_csvs(tmp_path, "era5_land_monthly",
                          series_rows=[CS.series_row(jan)], gap_rows=[old_gap])
    conn = _fixture_db()
    CS.reingest_climate_csv(conn, tmp_path, "era5_land_monthly",
                            git_commit="c", processing_version="p")

    CS.write_climate_csvs(
        tmp_path, "era5_land_monthly", series_rows=[CS.series_row(feb)], gap_rows=[],
        replace_start="2024-02", replace_end="2024-02",
        replace_region_ids=["nile_basin"])
    CS.reingest_climate_csv(
        conn, tmp_path, "era5_land_monthly", git_commit="c", processing_version="p",
        replace_start="2024-02", replace_end="2024-02",
        replace_region_ids=["nile_basin"])

    assert conn.execute(
        "SELECT month FROM climate_monthly WHERE dataset_id='era5_land_monthly' "
        "ORDER BY month").fetchall() == [("2024-01",), ("2024-02",)]
    assert conn.execute(
        "SELECT COUNT(*) FROM data_gap WHERE dataset_id='era5_land_monthly'"
    ).fetchone()[0] == 1


def test_absent_month_stays_absent_no_fabrication(tmp_path):
    # Only 2024-01 present for the basin temperature; 2024-02 is NOT written.
    months = [_sample_climate_months()[0]]
    CS.write_climate_csvs(tmp_path, "era5_land_monthly",
                          series_rows=[CS.series_row(m) for m in months], gap_rows=[])
    conn = _fixture_db()
    CS.reingest_climate_csv(conn, tmp_path, "era5_land_monthly",
                            git_commit="c", processing_version="p")
    present = [r[0] for r in conn.execute(
        "SELECT month FROM climate_monthly WHERE region_id='nile_basin' "
        "AND variable='air_temperature_2m'").fetchall()]
    assert present == ["2024-01"]      # 2024-02 never fabricated


def test_empty_csv_is_noop(tmp_path):
    # No CSV at all -> zero counts, no crash (fresh-checkout safety).
    conn = _fixture_db()
    counts = CS.reingest_climate_csv(conn, tmp_path, "era5_land_monthly",
                                     git_commit="c", processing_version="p")
    assert counts == {"climate_monthly": 0, "data_gap": 0}


def test_datasets_yaml_registers_era5_as_reanalysis():
    import yaml
    cfg = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())
    d = cfg["datasets"]["era5_land_monthly"]
    assert d["source_class"] == "REANALYSIS"
    assert d["provider"] == "ECMWF"


# ===========================================================================
# 7. Live-GEE smoke (SKIP when ee unavailable) -- verify endpoint FROM COLLECTION.
# ===========================================================================
@pytest.mark.skipif(
    __import__("importlib").util.find_spec("ee") is None,
    reason="earthengine-api not installed")
def test_live_era5_endpoint_and_one_region_month():
    try:
        provider = E.Era5Provider()
        first, last, n = provider.endpoint_bounds()
    except Exception as e:
        pytest.skip(f"GEE unavailable/uninitialised: {type(e).__name__}: {e}")
    assert first <= "1951-01"          # ERA5-Land starts 1950-02
    assert last >= "2024-01" and n > 800
    regions = C.load_climate_regions(
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson",
        ROOT / "reservoirs.yaml")
    gerd = next(r for r in regions if r.region_id == "GERD")
    rows = provider.reduce_region_months(gerd, start="2020-07", end="2020-07",
                                         last_month=last)
    by_var = {r.variable: r for r in rows}
    assert by_var["air_temperature_2m"].unit == "degC"
    assert 10.0 < by_var["air_temperature_2m"].value < 45.0     # sane Nile temp
    assert all(r.source_class == "REANALYSIS" for r in rows)
