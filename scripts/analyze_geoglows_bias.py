#!/usr/bin/env python
"""GEOGloWS bias analysis: seasonal correction + the inflow/outflow verdict.

The GEOGloWS v2 MODEL discharge (modeled_discharge_monthly) is ~2.3-15x biased
(config/geoglows_reaches.yaml). This analysis settles the two questions the
GERD bring-up left open:

1. **Seasonal bias correction** (for anomaly/seasonality/relative context):
   the model's seasonal SHAPE is good (Blue Nile 78% of flow in Jul-Oct,
   peaking Aug-Sep; r>0.9 interannual per the scan), so a single per-reach
   factor = literature_annual / model_annual anchors the magnitude to the
   published mean while preserving the validated structure. This is VALID for
   "is this flow season high or low vs normal", NEVER as a km3 water-balance
   term.

2. **Quantitative inflow/outflow separation** (corrected_inflow - dV/dt ->
   outflow): the VERDICT is that it is INFEASIBLE for GERD, demonstrated two
   ways, NOT merely "pending":
   - outflow dominance: GERD is now full (~0 net annual retention) so annual
     release ~= annual inflow (~49 km3); even mid-fill, release was ~60% of
     inflow. Recovering a quantity that is 60-100% of inflow as the residual of
     two large uncertain numbers inherits the full bias-correction uncertainty.
   - no clean calibration month: the "release~0 during filling" assumption
     fails -- the empirical model/obs factor over GERD's strong-fill months
     scatters 1.7-28x (vs the 2.25x annual bias), precisely because the dam
     passed most of the flood (release != 0) in every one.

Read-only; writes docs/reports/geoglows_bias_correction_2026-11.{md,json}.
"""
from __future__ import annotations

import json
import sqlite3
import statistics as st
from calendar import monthrange
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "inwo_observatory.sqlite"
REACHES = ROOT / "config" / "geoglows_reaches.yaml"


def _model_annual(conn, asset, role):
    rows = conn.execute(
        "SELECT month, volume_km3 FROM modeled_discharge_monthly "
        "WHERE asset_id=? AND role=?", (asset, role)).fetchall()
    by_year = defaultdict(float)
    for m, v in rows:
        by_year[m[:4]] += v
    full = [y for y, t in by_year.items() if _months_in(rows, y) == 12]
    return st.mean(by_year[y] for y in full) if full else None


def _months_in(rows, year):
    return len({m[5:7] for m, _ in rows if m[:4] == year})


def _gerd_fill_factors(conn):
    """model/obs factor over GERD strong-fill months (obs = dV/dt + evap)."""
    acc = defaultdict(list)
    for ts, net in conn.execute(
            "SELECT timestamp, net_flow_cms FROM reservoir_kinematics "
            "WHERE asset_id='GERD' AND net_flow_cms IS NOT NULL"):
        acc[str(ts)[:7]].append(net)
    dv = {m: st.mean(v) * monthrange(int(m[:4]), int(m[5:7]))[1] * 86400 / 1e9
          for m, v in acc.items()}
    qi = dict(conn.execute("SELECT month, volume_km3 FROM modeled_discharge_monthly "
                           "WHERE asset_id='GERD' AND role='inflow_proxy'"))
    ev = {m: e / 1e9 for m, e in conn.execute(
        "SELECT month, evaporation_volume_m3 FROM reservoir_evaporation "
        "WHERE reservoir_id='GERD'") if e is not None}
    out = []
    for m in sorted(set(dv) & set(qi)):
        if not ("2020-07" <= m <= "2022-10") or dv[m] < 1.0:
            continue
        inflow_obs = dv[m] + ev.get(m, 0.0)
        if inflow_obs > 0:
            out.append({"month": m, "dv_dt_km3": round(dv[m], 2),
                        "inflow_obs_km3": round(inflow_obs, 2),
                        "model_km3": round(qi[m], 2),
                        "factor": round(qi[m] / inflow_obs, 2)})
    return out


def main():
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    reaches = yaml.safe_load(REACHES.read_text())["reaches"]
    result = {"bias_factors": [], "gerd_fill_test": _gerd_fill_factors(conn)}
    for r in reaches:
        if not r.get("reach_id") or not r.get("literature_mean_km3_yr"):
            continue
        ma = _model_annual(conn, r["asset"], r["role"])
        if ma is None:
            continue
        lit = float(r["literature_mean_km3_yr"])
        result["bias_factors"].append({
            "asset": r["asset"], "role": r["role"],
            "model_annual_km3": round(ma, 1), "literature_km3": lit,
            "correction_factor_to_literature": round(lit / ma, 3),
            "naturalization": r["naturalization"]})
    conn.close()

    ff = result["gerd_fill_test"]
    factors = [x["factor"] for x in ff]
    md = ["# GEOGloWS bias correction & inflow/outflow verdict — 2026-11-12",
          "",
          "## 1. Seasonal bias correction (anomaly/seasonality context only)",
          "",
          "Per-reach multiplicative factor = literature_annual / model_annual",
          "(anchors magnitude to the published mean; the model's validated",
          "seasonal + interannual structure is preserved). VALID for relative",
          "'high/low vs normal' context, NEVER a km3 water-balance term.",
          "",
          "| asset | role | model km³/yr | literature | ×factor | naturalization |",
          "|---|---|---|---|---|---|"]
    for b in result["bias_factors"]:
        md.append(f"| {b['asset']} | {b['role'].replace('_proxy','')} | "
                  f"{b['model_annual_km3']} | {b['literature_km3']} | "
                  f"{b['correction_factor_to_literature']} | {b['naturalization']} |")
    md += ["",
           "## 2. Quantitative inflow/outflow separation — VERDICT: INFEASIBLE for GERD",
           "",
           "Not 'pending' — demonstrated:",
           "",
           "**(a) Outflow is the dominant term.** GERD is now full (~0 net annual",
           "retention) so annual release ≈ annual inflow (~49 km³/yr); even",
           "mid-fill, release was ~60% of inflow. Recovering a quantity that is",
           "60–100% of inflow as the residual `corrected_inflow − dV/dt` inherits",
           "the full bias-correction uncertainty — not quantitatively usable.",
           "",
           "**(b) No clean calibration month exists.** The 'release ≈ 0 during",
           "filling' assumption fails: the empirical model/obs factor over GERD's",
           "strong-fill months (obs = dV/dt + evaporation) scatters as below —",
           f"**{min(factors):.1f}×–{max(factors):.1f}×** vs the ~2.25× annual bias —",
           "because the dam passed most of the flood (release ≠ 0) in every one.",
           "",
           "| month | dV/dt (km³) | inflow_obs=dV/dt+evap | model Qin | factor |",
           "|---|---|---|---|---|"]
    for x in ff:
        md.append(f"| {x['month']} | {x['dv_dt_km3']} | {x['inflow_obs_km3']} | "
                  f"{x['model_km3']} | {x['factor']} |")
    md += ["",
           "## Conclusion",
           "",
           "- The seasonal bias factors (§1) make the GEOGloWS series usable for",
           "  **seasonality / anomaly / relative-magnitude context**, clearly",
           "  labelled MODEL — the `use_caveat` is now `seasonality_only` with a",
           "  quantified factor, not an open 'pending'.",
           "- **Quantitative km³ inflow/outflow separation stays BLOCKED, now",
           "  confirmed infeasible with the current inputs** — it needs an actual",
           "  gauge or a reach-level observed discharge (SWOT L4 SoS RiverSP, a",
           "  static product ending 2025-05 — a candidate future ingest), not a",
           "  better bias correction. No corrected km³ series is persisted, to",
           "  prevent its misuse as a water-balance term.",
           "- White/Main-Nile reaches stay `diagnostic_only` (order-of-magnitude",
           "  wrong: the model gains volume across the Sudd where reality loses",
           "  half); no literature-anchor correction is meaningful there."]
    (ROOT / "docs/reports/geoglows_bias_correction_2026-11.md").write_text(
        "\n".join(md) + "\n")
    (ROOT / "docs/reports/geoglows_bias_correction_2026-11.json").write_text(
        json.dumps(result, indent=1))
    print("[geoglows-bias] per-reach correction factor to literature:")
    for b in result["bias_factors"]:
        print(f"  {b['asset']:14s} {b['role'].replace('_proxy',''):7s} "
              f"model {b['model_annual_km3']:6.1f} -> x{b['correction_factor_to_literature']:.3f}")
    print(f"[geoglows-bias] GERD fill-month factor scatter: "
          f"{min(factors):.1f}x-{max(factors):.1f}x (median {st.median(factors):.1f}) "
          f"-> separation INFEASIBLE")
    print("[geoglows-bias] -> docs/reports/geoglows_bias_correction_2026-11.{md,json}")


if __name__ == "__main__":
    main()
