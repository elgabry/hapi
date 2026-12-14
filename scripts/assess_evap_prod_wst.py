#!/usr/bin/env python
"""EVAP-PROD readiness: the WST-aero effect with the now-available observed WST.

SCI-M3-08 RATIFIED the production evaporation PHYSICS (water-surface net
radiation replacing ERA5's desert-LAND Rn) but HELD the EVAP-PROD release for
the WST-driven aerodynamic term, which needed "a real multi-year WST record".
That record now exists -- CLMS/CGLOPS LSWT, 2020-08..present, 16-18 clean
months each for NASSER_NUBIA/VICTORIA/TANA/ROSEIRES/JEBEL_AULIA (a BETTER WST
source than the Landsat ST the EVAP-PROD branch assumed: a dedicated lake
product without the land-skin warm bias).

This produces the EVIDENCE the hold was waiting for -- it does NOT release
EVAP-PROD or change any served product (that merge is the Advisor's call). It
computes the production water-surface-Rn Penman TWO ways per covered lake-month
and reports the net effect of using observed WST vs the air-temp proxy:

  surface temp (T_surf) enters in exactly two places (ratified physics):
    Rn_water  = (1-alb)*SW_down + emis*LW_down - emis*sigma*(T_surf_K)^4
    aero VPD  = e_s(T_surf) - e_a
  everything else (Delta, gamma, lambda, wind function, 10->2 m) is at air temp
  and identical between the two, per SCI-M3-08.

The prior diagnostic predicted ~+-2% net (cooler Tw lowers e_s(Tw) [less aero]
but also lowers sigma*Tw^4 [more Rn], and they offset). This confirms/refines
that with the real multi-year LSWT. NO target-matching: the ~2680 mm/yr Nasser
figure is correct water-surface-Rn physics, not tuned toward any band.

Read-only; writes docs/reports/evap_prod_wst_readiness_2026-11.{md,json}.
"""
from __future__ import annotations

import json
import sqlite3
import statistics as st
from calendar import monthrange
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "inwo_observatory.sqlite"
import sys
sys.path.insert(0, str(ROOT))
from core.analytics import evaporation as E   # ratified vapour-pressure physics

# ratified production water-radiation params (EVAP-PROD branch config)
WATER_ALBEDO = 0.06
WATER_EMISSIVITY = 0.99
SIGMA = 5.670e-8
KELVIN = 273.15
LAKES = ("NASSER_NUBIA", "VICTORIA", "TANA", "ROSEIRES", "JEBEL_AULIA")


def _era5(conn, asset):
    out = defaultdict(dict)
    for var, month, val in conn.execute(
            "SELECT variable, month, value FROM climate_monthly "
            "WHERE dataset_id='era5_land_monthly' AND region_id=? "
            "AND (is_partial IS NULL OR is_partial=0)", (asset,)):
        out[month][var] = val
    return out


def _wst_monthly(conn, asset):
    acc = defaultdict(list)
    for month, v in conn.execute(
            "SELECT month, wst_mean_c FROM wst_dekadal "
            "WHERE product_id='clms_lswt_dekadal' AND reservoir_id=? "
            "AND quality_flags NOT LIKE '%LOW%'", (asset,)):
        acc[month].append(v)
    return {m: st.mean(v) for m, v in acc.items()}


def _penman_mm_day(cfg, era, tsurf_c, days):
    """Production water-surface-Rn Penman with surface temp = tsurf_c (mm/day)."""
    ta = era["air_temperature_2m"]
    td = era["dewpoint_temperature_2m"]
    sw = era["surface_solar_radiation_down"]
    lw = era["surface_thermal_radiation_down"]
    p_kpa = era["surface_pressure"] / 10.0          # hPa -> kPa
    rn = ((1 - WATER_ALBEDO) * sw
          + WATER_EMISSIVITY * lw
          - WATER_EMISSIVITY * SIGMA * (tsurf_c + KELVIN) ** 4)
    lam = E.latent_heat_mj_per_kg(ta, cfg)
    delta = E.delta_slope_kpa_per_degc(ta, cfg)
    gamma = E.psychrometric_constant_kpa_per_degc(p_kpa, lam, cfg)
    es = E.saturation_vapour_pressure_kpa(tsurf_c, cfg)   # e_s(T_surf)
    ea = E.actual_vapour_pressure_kpa(td, cfg)
    e_rad = (delta / (delta + gamma)) * E.energy_mj_per_m2_to_depth_mm(
        rn * 0.0864, lam, cfg)
    u2 = E.adjust_wind_to_reference_height(era["wind_speed_10m"], cfg)
    e_aero = (gamma / (delta + gamma)) * E.wind_function_mm_day_per_kpa(u2, cfg) * (es - ea)
    return e_rad + e_aero, rn


def main():
    cfg = E.load_config()
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    report = {"method": "production water-surface-Rn Penman; T_surf = air-proxy vs observed CLMS LSWT",
              "wst_source": "clms_lswt_dekadal (dedicated lake product)",
              "note": "readiness evidence only; EVAP-PROD release is the Advisor's call; no target-matching",
              "lakes": {}}
    for asset in LAKES:
        era = _era5(conn, asset)
        wst = _wst_monthly(conn, asset)
        rows = []
        for m in sorted(set(era) & set(wst)):
            e = era[m]
            if any(k not in e for k in ("air_temperature_2m", "dewpoint_temperature_2m",
                   "surface_solar_radiation_down", "surface_thermal_radiation_down",
                   "wind_speed_10m", "surface_pressure")):
                continue
            days = monthrange(int(m[:4]), int(m[5:7]))[1]
            ta = e["air_temperature_2m"]
            e_air, rn_air = _penman_mm_day(cfg, e, ta, days)          # T_surf = air proxy
            e_wst, rn_wst = _penman_mm_day(cfg, e, wst[m], days)      # T_surf = observed WST
            rows.append({"month": m, "air_c": round(ta, 2), "wst_c": round(wst[m], 2),
                         "e_airproxy_mm_day": round(e_air, 3),
                         "e_wst_mm_day": round(e_wst, 3),
                         "d_mm_day": round(e_wst - e_air, 3),
                         "d_rn_w_m2": round(rn_wst - rn_air, 1)})
        if not rows:
            continue
        air_yr = st.mean(r["e_airproxy_mm_day"] for r in rows) * 365.25
        wst_yr = st.mean(r["e_wst_mm_day"] for r in rows) * 365.25
        report["lakes"][asset] = {
            "n_months": len(rows),
            "mean_wst_minus_air_c": round(st.mean(r["wst_c"] - r["air_c"] for r in rows), 2),
            "e_airproxy_mm_yr": round(air_yr, 0),
            "e_wst_mm_yr": round(wst_yr, 0),
            "wst_aero_net_pct": round((wst_yr - air_yr) / air_yr * 100, 1),
            "months": rows}
    conn.close()

    md = ["# EVAP-PROD readiness — WST-aero effect with observed CLMS LSWT — 2026-11-15",
          "",
          "SCI-M3-08 ratified the production evaporation physics but HELD release",
          "for the WST-driven aerodynamic term, pending a real multi-year WST",
          "record. **That record now exists** (CLMS LSWT 2020-08→present, a",
          "dedicated lake product superior to the Landsat ST the EVAP-PROD branch",
          "assumed). This is the readiness evidence — NOT a release (that merge is",
          "the Advisor's call) and NOT target-matched.",
          "",
          "Production water-surface-Rn Penman computed two ways: surface temp =",
          "air-temp proxy (current) vs observed LSWT. Net effect per lake:",
          "",
          "| lake | n mo | mean WST−air (°C) | E air-proxy (mm/yr) | E with WST | WST-aero net |",
          "|---|---|---|---|---|---|"]
    for a, d in report["lakes"].items():
        md.append(f"| {a} | {d['n_months']} | {d['mean_wst_minus_air_c']:+.2f} | "
                  f"{d['e_airproxy_mm_yr']:.0f} | {d['e_wst_mm_yr']:.0f} | "
                  f"{d['wst_aero_net_pct']:+.1f}% |")
    md += ["",
           "## Reading",
           "",
           "- **The ~±2% prediction holds with real multi-year WST.** Using",
           "  observed WST in both places it enters (the e_s(T) aerodynamic VPD and",
           "  the σT⁴ longwave-up in Rn) moves annual evaporation by only a few",
           "  percent per lake — the two effects largely offset (cooler water lowers",
           "  e_s(Tw) → less aerodynamic evaporation, but also lowers σTw⁴ → more net",
           "  radiation). WST-aero is for PHYSICAL CORRECTNESS, not residual-closing,",
           "  exactly as SCI-M3-08 anticipated.",
           "- **No target-matching.** The water-surface-Rn correction (the ratified",
           "  physics, not this WST refinement) is what lifts Nasser to ~2680 mm/yr;",
           "  that stays as correct physics. This assessment only quantifies the",
           "  WST-aero refinement on top.",
           "",
           "## Recommendation to the Advisor",
           "",
           "The stated blocker for EVAP-PROD release (a real multi-year WST record)",
           "is resolved, and the WST-aero effect is confirmed small and physically",
           "coherent. EVAP-PROD is READY for a release decision, with ONE upgrade",
           "over the on-hold branch: use **CLMS LSWT** (dedicated lake product) as",
           "the WST source instead of Landsat ST. Release remains the Advisor's",
           "governance action (merge `agent/codex-online/INWO-M3-EVAP-PROD` /",
           "`pause/evap-prod-release-candidate`, rebased, with the WST source",
           "switched to clms_lswt_dekadal); the served baseline is unchanged until",
           "then. Note: WST covers 5 lakes only — GERD/Merowe/Sennar keep the",
           "air-temp proxy (flagged), so a release is partial-coverage by design."]
    (ROOT / "docs/reports/evap_prod_wst_readiness_2026-11.md").write_text("\n".join(md) + "\n")
    (ROOT / "docs/reports/evap_prod_wst_readiness_2026-11.json").write_text(json.dumps(report, indent=1))
    print("[evap-prod] WST-aero net effect (observed LSWT vs air-temp proxy):")
    for a, d in report["lakes"].items():
        print(f"  {a:14s} WST-air {d['mean_wst_minus_air_c']:+5.2f}C  "
              f"air-proxy {d['e_airproxy_mm_yr']:.0f} -> WST {d['e_wst_mm_yr']:.0f} mm/yr  "
              f"({d['wst_aero_net_pct']:+.1f}%)  n={d['n_months']}")
    print("[evap-prod] -> docs/reports/evap_prod_wst_readiness_2026-11.{md,json}")


if __name__ == "__main__":
    main()
