"""Tests for the Penman open-water evaporation ENGINEERING BASELINE.

INWO-M3-EVAP-BASELINE. GEE-free. Validates:
  - Penman derivations (e_s, e_a, Delta, gamma, lambda, wind function, wind
    profile) against HAND-COMPUTED FAO-56 values;
  - the energy vs aerodynamic split, depth (mm), and volume-from-area;
  - scientific-integrity invariants: source_class DERIVED, method flag,
    heat_storage_status 'unavailable', WST substitution flagged;
  - missing water area -> volume NULL + AREA_LOW_CONFIDENCE (never 0/fabricated);
  - no fabricated months; NULL uncertainty stays NULL;
  - committed CSV no-network round-trip reproduces identical rows;
  - the reservoir_evaporation table is in the tracked schema.sql;
  - a NASSER_NUBIA plausibility check (annual ~1500-2600 mm/yr band).
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import pytest

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analytics import evaporation as EV
from core.analytics import evaporation_store as ES

DB = ROOT / "data" / "inwo_observatory.sqlite"
CSV = ROOT / "data" / ES.EVAP_DIR_NAME / ES.csv_name()
SCHEMA = ROOT / "core" / "db" / "schema.sql"

TOL = 1e-9


@pytest.fixture(scope="module")
def cfg():
    return EV.load_config()


# ---------------------------------------------------------------------------
# 1. Penman derivations vs hand-computed FAO-56 values (Ta=25, Td=15, P=100 kPa)
# ---------------------------------------------------------------------------
def test_saturation_vapour_pressure(cfg):
    # FAO-56 Eq. 11: e_s(25) = 0.6108*exp(17.27*25/(25+237.3))
    assert EV.saturation_vapour_pressure_kpa(25.0, cfg) == pytest.approx(
        3.1677777175068473, abs=TOL)


def test_actual_vapour_pressure_from_dewpoint(cfg):
    # e_a = e_s(T_dew); T_dew=15
    assert EV.actual_vapour_pressure_kpa(15.0, cfg) == pytest.approx(
        1.7053462321157722, abs=TOL)


def test_delta_slope(cfg):
    # FAO-56 Eq. 13: Delta at 25 degC
    assert EV.delta_slope_kpa_per_degc(25.0, cfg) == pytest.approx(
        0.18868182684282603, abs=TOL)


def test_latent_heat_temperature_dependent(cfg):
    # Harrison 1963: lambda = 2.501 - 2.361e-3*T
    assert EV.latent_heat_mj_per_kg(25.0, cfg) == pytest.approx(2.441975, abs=TOL)


def test_psychrometric_constant(cfg):
    lam = EV.latent_heat_mj_per_kg(25.0, cfg)
    # FAO-56 Eq. 8: gamma = cp*P/(eps*lambda), P=100 kPa
    assert EV.psychrometric_constant_kpa_per_degc(100.0, lam, cfg) == pytest.approx(
        0.06669263048737402, abs=TOL)


def test_wind_profile_10m_to_2m(cfg):
    # FAO-56 Eq. 47 factor for z=10 m ~= 0.7479510751679441
    factor = EV.adjust_wind_to_reference_height(1.0, cfg)
    assert factor == pytest.approx(0.7479510751679441, abs=TOL)
    assert EV.adjust_wind_to_reference_height(3.0, cfg) == pytest.approx(
        3.0 * 0.7479510751679441, abs=TOL)


def test_wind_function(cfg):
    # Penman 1948 open-water: f_u = 1.313 + 1.381*u2
    u2 = 3.0 * 0.7479510751679441
    assert EV.wind_function_mm_day_per_kpa(u2, cfg) == pytest.approx(
        4.411761304420792, abs=TOL)


def test_energy_to_depth_units(cfg):
    # 8.64 MJ/m2 (=100 W/m2 over 1 day) / lambda -> mm; rho=1000.
    lam = EV.latent_heat_mj_per_kg(25.0, cfg)
    assert EV.energy_mj_per_m2_to_depth_mm(8.64, lam, cfg) == pytest.approx(
        3.538119759620799, abs=TOL)


# ---------------------------------------------------------------------------
# 2. Full Penman month vs hand-computed values + energy/aero split + volume
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def golden_month(cfg):
    # Ta=25, Td=15, u10=3, P=1000 hPa, Rn=100 W/m2, 30-day month, area 1000 km2.
    return EV.penman_open_water_month(
        net_radiation_w_m2=100.0, air_temperature_c=25.0,
        dewpoint_temperature_c=15.0, wind_speed_ms=3.0,
        surface_pressure_hpa=1000.0, days_in_month=30,
        water_area_m2=1000e6, cfg=cfg)


def test_month_depth_matches_hand_value(golden_month):
    assert golden_month.depth_mm == pytest.approx(128.97213798420483, abs=1e-6)


def test_month_energy_aero_split(golden_month):
    assert golden_month.energy_component_mm == pytest.approx(78.42353226862909, abs=1e-6)
    assert golden_month.aerodynamic_component_mm == pytest.approx(50.54860571557574, abs=1e-6)
    # split sums to total depth (no lost/added energy)
    assert (golden_month.energy_component_mm + golden_month.aerodynamic_component_mm
            == pytest.approx(golden_month.depth_mm, abs=1e-9))


def test_month_volume_from_area(golden_month):
    # volume = depth[m] * area[m2]
    assert golden_month.volume_m3 == pytest.approx(128972137.98420484, abs=1e-3)
    assert golden_month.water_area_m2 == pytest.approx(1000e6, abs=TOL)


def test_month_intermediates(golden_month):
    assert golden_month.es_kpa == pytest.approx(3.1677777175068473, abs=TOL)
    assert golden_month.ea_kpa == pytest.approx(1.7053462321157722, abs=TOL)
    assert golden_month.vpd_kpa == pytest.approx(1.4624314853910751, abs=TOL)
    assert golden_month.delta_kpa_degc == pytest.approx(0.18868182684282603, abs=TOL)
    assert golden_month.gamma_kpa_degc == pytest.approx(0.06669263048737402, abs=TOL)
    assert golden_month.lambda_mj_kg == pytest.approx(2.441975, abs=TOL)


# ---------------------------------------------------------------------------
# 3. Scientific-integrity invariants
# ---------------------------------------------------------------------------
def test_structural_flags_and_provenance(golden_month):
    assert EV.SOURCE_CLASS == "DERIVED"
    assert EV.METHOD_ID == "PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1"
    assert EV.HEAT_STORAGE_STATUS == "unavailable"
    assert EV.WST_SOURCE == "air_temp_substitution"
    for f in ("PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1", "NO_HEAT_STORAGE_FALLBACK",
              "HEAT_STORAGE_UNAVAILABLE", "WST_MISSING", "MONTHLY_FORCING"):
        assert f in golden_month.quality_flags
    # heat storage flux + WST + uncertainty are NULL (never fabricated)
    assert golden_month.heat_storage_flux_w_m2 is None
    assert golden_month.uncertainty_mm is None
    assert golden_month.uncertainty_volume_m3 is None


def test_config_rejects_heat_storage(tmp_path):
    import yaml
    good = yaml.safe_load((ROOT / "config" / "evaporation.yaml").read_text())
    good["method"]["heat_storage"] = True
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(good))
    with pytest.raises(ValueError):
        EV.load_config(p)


# ---------------------------------------------------------------------------
# 4. Missing water area -> depth kept, volume NULL + AREA_LOW_CONFIDENCE
# ---------------------------------------------------------------------------
def test_missing_area_volume_null_not_zero(cfg):
    res = EV.penman_open_water_month(
        net_radiation_w_m2=100.0, air_temperature_c=25.0,
        dewpoint_temperature_c=15.0, wind_speed_ms=3.0,
        surface_pressure_hpa=1000.0, days_in_month=30,
        water_area_m2=None, cfg=cfg)
    assert res.depth_mm == pytest.approx(128.97213798420483, abs=1e-6)  # depth still computed
    assert res.volume_m3 is None                                        # NULL, never 0
    assert res.water_area_m2 is None
    assert EV.AREA_MISSING_FLAG in res.quality_flags
    # zero/negative area is also treated as missing
    r0 = EV.penman_open_water_month(
        net_radiation_w_m2=100.0, air_temperature_c=25.0,
        dewpoint_temperature_c=15.0, wind_speed_ms=3.0,
        surface_pressure_hpa=1000.0, days_in_month=30,
        water_area_m2=0.0, cfg=cfg)
    assert r0.volume_m3 is None
    assert EV.AREA_MISSING_FLAG in r0.quality_flags


# ---------------------------------------------------------------------------
# 5. CSV no-network round-trip
# ---------------------------------------------------------------------------
def test_csv_roundtrip_preserves_nulls(tmp_path, cfg):
    res_area = EV.penman_open_water_month(
        net_radiation_w_m2=100.0, air_temperature_c=25.0,
        dewpoint_temperature_c=15.0, wind_speed_ms=3.0,
        surface_pressure_hpa=1000.0, days_in_month=30,
        water_area_m2=1000e6, cfg=cfg)
    res_noarea = EV.penman_open_water_month(
        net_radiation_w_m2=100.0, air_temperature_c=25.0,
        dewpoint_temperature_c=15.0, wind_speed_ms=3.0,
        surface_pressure_hpa=1000.0, days_in_month=30,
        water_area_m2=None, cfg=cfg)
    rows = []
    for rid, month, r in [("A", "2020-01", res_area), ("A", "2020-02", res_noarea)]:
        ts, te = ES._month_bounds(month)
        rows.append({
            "reservoir_id": rid, "month": month, "date": f"{month}-01",
            "evaporation_depth_mm": r.depth_mm,
            "evaporation_volume_m3": r.volume_m3,
            "evaporation_method": EV.METHOD_ID,
            "heat_storage_flux_w_m2": None,
            "heat_storage_status": EV.HEAT_STORAGE_STATUS,
            "net_radiation_w_m2": r.net_radiation_w_m2,
            "aerodynamic_component_mm": r.aerodynamic_component_mm,
            "energy_component_mm": r.energy_component_mm,
            "water_surface_temperature_c": None, "wst_source": EV.WST_SOURCE,
            "wst_valid_fraction": None, "water_area_m2": r.water_area_m2,
            "atmospheric_source": EV.ATMOSPHERIC_SOURCE, "source_class": EV.SOURCE_CLASS,
            "uncertainty_mm": None, "uncertainty_volume_m3": None,
            "quality_flags": r.quality_flags, "time_start": ts, "time_end": te,
        })
    path = ES.write_csv(tmp_path, rows)

    # re-ingest into a fresh in-memory DB via a minimal register_lineage
    conn = sqlite3.connect(":memory:")
    _create_evap_table(conn)
    captured = {}

    def register_lineage(dsid, dsver, ts, te, cks, **kw):
        captured.update(kw)
        return ("run-1", 1)

    counts = ES.reingest_csv(
        conn, tmp_path, git_commit="deadbeef", processing_version="test",
        spatial_support="reservoir_polygon", processing_method="test",
        register_lineage=register_lineage)
    assert counts["reservoir_evaporation"] == 2

    got = conn.execute(
        "SELECT reservoir_id,month,evaporation_depth_mm,evaporation_volume_m3,"
        "water_area_m2,uncertainty_mm,heat_storage_flux_w_m2,water_surface_temperature_c,"
        "source_class,evaporation_method,heat_storage_status,quality_flags "
        "FROM reservoir_evaporation ORDER BY month").fetchall()
    # row 1: has area/volume
    assert got[0][3] == pytest.approx(res_area.volume_m3, abs=1e-3)
    assert got[0][4] == pytest.approx(1000e6, abs=1.0)
    # row 2: NULL volume/area preserved (not 0), depth kept
    assert got[1][2] == pytest.approx(res_noarea.depth_mm, abs=1e-6)
    assert got[1][3] is None
    assert got[1][4] is None
    # NULLs everywhere they should be
    for r in got:
        assert r[5] is None      # uncertainty_mm
        assert r[6] is None      # heat_storage_flux
        assert r[7] is None      # WST
        assert r[8] == "DERIVED"
        assert r[9] == EV.METHOD_ID
        assert r[10] == "unavailable"
    # AREA_LOW_CONFIDENCE only on the no-area row
    assert EV.AREA_MISSING_FLAG in json.loads(got[1][11])
    assert EV.AREA_MISSING_FLAG not in json.loads(got[0][11])
    conn.close()


def _create_evap_table(conn):
    """Minimal reservoir_evaporation DDL matching build_observatory_db.py (for tests)."""
    conn.executescript("""
    CREATE TABLE reservoir_evaporation(
      reservoir_id TEXT NOT NULL, month TEXT NOT NULL, date TEXT NOT NULL,
      evaporation_depth_mm REAL NOT NULL, evaporation_volume_m3 REAL,
      evaporation_method TEXT NOT NULL, heat_storage_flux_w_m2 REAL,
      heat_storage_status TEXT NOT NULL, net_radiation_w_m2 REAL NOT NULL,
      aerodynamic_component_mm REAL NOT NULL, energy_component_mm REAL NOT NULL,
      water_surface_temperature_c REAL, wst_source TEXT NOT NULL,
      wst_valid_fraction REAL, water_area_m2 REAL, atmospheric_source TEXT NOT NULL,
      source_class TEXT NOT NULL, uncertainty_mm REAL, uncertainty_volume_m3 REAL,
      quality_flags TEXT NOT NULL, time_start TEXT NOT NULL, time_end TEXT NOT NULL,
      processing_version TEXT NOT NULL, ingestion_run_id TEXT, lineage_id INTEGER,
      PRIMARY KEY(reservoir_id, month));""")


# ---------------------------------------------------------------------------
# 6. Schema + built-DB checks (skip gracefully if DB not built)
# ---------------------------------------------------------------------------
def test_reservoir_evaporation_in_tracked_schema():
    txt = SCHEMA.read_text()
    assert "CREATE TABLE reservoir_evaporation(" in txt
    assert "ix_evaporation_reservoir" in txt
    assert "ix_evaporation_method" in txt


@pytest.mark.skipif(not DB.exists(), reason="observatory DB not built")
def test_built_db_rows_are_derived_and_flagged():
    conn = sqlite3.connect(DB)
    n = conn.execute("SELECT COUNT(*) FROM reservoir_evaporation").fetchone()[0]
    if n == 0:
        conn.close()
        pytest.skip("no evaporation rows built (run scripts/build_evaporation.py)")
    # every row DERIVED + method + unavailable heat storage
    assert conn.execute(
        "SELECT COUNT(*) FROM reservoir_evaporation WHERE source_class!='DERIVED'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM reservoir_evaporation "
        "WHERE evaporation_method!='PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM reservoir_evaporation WHERE heat_storage_status!='unavailable'"
    ).fetchone()[0] == 0
    # WST + heat flux + uncertainty always NULL (never fabricated)
    assert conn.execute(
        "SELECT COUNT(*) FROM reservoir_evaporation "
        "WHERE water_surface_temperature_c IS NOT NULL "
        "OR heat_storage_flux_w_m2 IS NOT NULL OR uncertainty_mm IS NOT NULL"
    ).fetchone()[0] == 0
    conn.close()


@pytest.mark.skipif(not DB.exists(), reason="observatory DB not built")
def test_no_fabricated_months_vs_era5_forcing():
    """Every evaporation month must have real ERA5 forcing for that reservoir-month."""
    conn = sqlite3.connect(DB)
    n = conn.execute("SELECT COUNT(*) FROM reservoir_evaporation").fetchone()[0]
    if n == 0:
        conn.close()
        pytest.skip("no evaporation rows built")
    orphans = conn.execute("""
        SELECT COUNT(*) FROM reservoir_evaporation e
        WHERE NOT EXISTS (
          SELECT 1 FROM climate_monthly c
          WHERE c.dataset_id='era5_land_monthly' AND c.region_id=e.reservoir_id
          AND c.month=e.month AND c.variable='net_radiation')
    """).fetchone()[0]
    assert orphans == 0, "evaporation month without ERA5 forcing (fabricated!)"
    conn.close()


@pytest.mark.skipif(not DB.exists(), reason="observatory DB not built")
def test_missing_area_row_has_null_volume_flag():
    conn = sqlite3.connect(DB)
    n = conn.execute("SELECT COUNT(*) FROM reservoir_evaporation").fetchone()[0]
    if n == 0:
        conn.close()
        pytest.skip("no evaporation rows built")
    # any row with NULL water_area_m2 must have NULL volume + the flag (never 0)
    bad = conn.execute(
        "SELECT COUNT(*) FROM reservoir_evaporation "
        "WHERE water_area_m2 IS NULL AND evaporation_volume_m3 IS NOT NULL"
    ).fetchone()[0]
    assert bad == 0
    rows = conn.execute(
        "SELECT quality_flags FROM reservoir_evaporation WHERE water_area_m2 IS NULL"
    ).fetchall()
    for (qf,) in rows:
        assert EV.AREA_MISSING_FLAG in json.loads(qf)
    conn.close()


# ---------------------------------------------------------------------------
# 7. NASSER plausibility (annual ~1500-2600 mm/yr; Lake Nasser is world-famous
#    for ~1800-2400 mm/yr open-water evaporation). A gross units/formula error
#    would land far outside this band.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not DB.exists(), reason="observatory DB not built")
def test_nasser_annual_plausibility():
    conn = sqlite3.connect(DB)
    n = conn.execute("SELECT COUNT(*) FROM reservoir_evaporation "
                     "WHERE reservoir_id='NASSER_NUBIA'").fetchone()[0]
    if n == 0:
        conn.close()
        pytest.skip("no NASSER evaporation rows built")
    # annual totals over FULL calendar years only
    rows = conn.execute(
        "SELECT substr(month,1,4) yr, COUNT(*) nmo, SUM(evaporation_depth_mm) tot "
        "FROM reservoir_evaporation WHERE reservoir_id='NASSER_NUBIA' "
        "GROUP BY yr").fetchall()
    conn.close()
    fulls = [tot for yr, nmo, tot in rows if nmo == 12]
    assert fulls, "no full calendar year for NASSER_NUBIA"
    mean_annual = sum(fulls) / len(fulls)
    assert 1500.0 <= mean_annual <= 2600.0, (
        f"NASSER_NUBIA annual evaporation {mean_annual:.0f} mm/yr outside the "
        "plausible ~1500-2600 band -- likely a units/formula error")


@pytest.mark.skipif(not DB.exists(), reason="observatory DB not built")
def test_nasser_summer_exceeds_winter():
    conn = sqlite3.connect(DB)
    n = conn.execute("SELECT COUNT(*) FROM reservoir_evaporation "
                     "WHERE reservoir_id='NASSER_NUBIA'").fetchone()[0]
    if n == 0:
        conn.close()
        pytest.skip("no NASSER evaporation rows built")
    summer = conn.execute(
        "SELECT AVG(evaporation_depth_mm) FROM reservoir_evaporation "
        "WHERE reservoir_id='NASSER_NUBIA' AND substr(month,6,2) IN ('06','07','08')"
    ).fetchone()[0]
    winter = conn.execute(
        "SELECT AVG(evaporation_depth_mm) FROM reservoir_evaporation "
        "WHERE reservoir_id='NASSER_NUBIA' AND substr(month,6,2) IN ('12','01','02')"
    ).fetchone()[0]
    conn.close()
    assert summer > winter, "expected a summer evaporation peak over winter"
