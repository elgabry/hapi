#!/usr/bin/env python
"""Nile Delta lakes -- water-quality trends against the major HUMAN INTERVENTIONS.

Manzala and Maryut are under active national dredging/restoration, and the Bahr
el-Baqar wastewater treatment plant (one of the world's largest) came online in
2021, treating the Bahr el-Baqar drain that feeds Manzala. This figure sets the
satellite eutrophication (NDCI) and turbidity records beside the intervention
timeline and fits SEGMENTED trends (pre-2021 vs 2021+), which tell a different
story from a single trend line:
  - Manzala NDCI rose strongly pre-2021 then went FLAT after 2021 (plant online +
    dredging completed) -- the rise appears arrested.
  - Maryut NDCI was flat pre-2021 and rises significantly AFTER 2021 -- the
    ongoing alarm.

Output: docs/studies/nile_delta/delta_interventions.png (+ .csv of segmented fits)
"""
from __future__ import annotations
import csv
from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = Path("docs/studies/nile_delta")
plt.rcParams.update({"font.family": "serif", "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
COL = {"manzala": "#d62728", "maryut": "#9467bd"}
LAB = {"manzala": "Manzala (← Bahr el-Baqar)", "maryut": "Maryut (← Alexandria)"}
BREAK = 2021   # Bahr el-Baqar WWTP inaugurated 2021; Manzala dredging 2017-2022


def seg(ax, x, y, c, label):
    ax.plot(x, y, marker="o", ms=4, lw=1.6, color=c, label=label)
    rows = []
    for lo, hi, ls in [(x.min(), BREAK, "-"), (BREAK, x.max(), "--")]:
        m = (x >= lo) & (x <= hi)
        if m.sum() >= 3:
            r = stats.linregress(x[m], y[m])
            xs = x[m]
            ax.plot(xs, r.intercept + r.slope * xs, ls=ls, lw=1.4, color=c, alpha=.7)
            rows.append((lo, hi, r.slope, r.pvalue))
    return rows


def main():
    s2 = pd.read_csv(D / "delta_lakes_s2_monthly.csv")
    s2["year"] = s2.month.str[:4].astype(int)
    ann = s2.groupby(["lake", "year"], as_index=False).ndci.mean()
    ls = pd.read_csv(D / "delta_lakes_landsat_annual.csv")

    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2))
    out = []
    # Panel A: NDCI eutrophication with intervention timeline
    ax = axs[0]
    ax.axvspan(2017, 2022, color="#dfeadd", alpha=.7, label="Manzala dredging 2017–22")
    ax.axvline(2021, color="#1a7f37", lw=1.6, ls=":", label="Bahr el-Baqar WWTP online (2021)")
    for lk in ["manzala", "maryut"]:
        g = ann[ann.lake == lk].sort_values("year")
        for lo, hi, sl, p in seg(ax, g.year.values.astype(float), g.ndci.values.astype(float), COL[lk], LAB[lk]):
            out.append({"lake": lk, "var": "ndci", "from": int(lo), "to": int(hi), "slope_per_yr": round(sl, 5), "p": round(p, 3)})
    ax.set_title("Eutrophication (NDCI) vs interventions — segmented pre/post-2021"); ax.set_xlabel("Year")
    ax.set_ylabel("NDCI (annual mean)"); ax.legend(fontsize=7.5, loc="upper left")
    ax.annotate("Manzala: rise HALTS after 2021", (2023, 0.024), fontsize=8, color=COL["manzala"], fontweight="bold")
    ax.annotate("Maryut: rises AFTER 2021", (2022.2, 0.037), fontsize=8, color=COL["maryut"], fontweight="bold")

    # Panel B: Landsat long turbidity record with dredging window
    ax = axs[1]
    ax.axvspan(2017, 2022, color="#dfeadd", alpha=.7)
    ax.axvline(2021, color="#1a7f37", lw=1.6, ls=":")
    for lk in ["manzala", "maryut"]:
        g = ls[ls.lake == lk].dropna(subset=["red"]).sort_values("year")
        ax.plot(g.year, g.red, marker="o", ms=3, lw=1.3, color=COL[lk], label=LAB[lk])
    ax.set_title("Turbidity (Landsat red) 2000–2026 — Manzala fell early; Maryut rising"); ax.set_xlabel("Year")
    ax.set_ylabel("Landsat red reflectance"); ax.legend(fontsize=7.5)
    ax.annotate("Manzala step-down 2012–14\n(pre-dredging)", (2012.5, 0.045), fontsize=7.5, color=COL["manzala"])
    ax.annotate("Maryut rising\npost-2020", (2022, 0.083), fontsize=7.5, color=COL["maryut"])

    fig.suptitle("Nile Delta lakes: the satellite trends re-read against dredging + the Bahr el-Baqar treatment plant\n"
                 "(the interventions appear to arrest Manzala's eutrophication rise, while Maryut keeps worsening)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(D / "delta_interventions.png"); fig.savefig(D / "delta_interventions.pdf"); plt.close(fig)
    with (D / "delta_interventions_fits.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["lake", "var", "from", "to", "slope_per_yr", "p"]); w.writeheader(); w.writerows(out)
    for r in out:
        print(f"  {r['lake']:8s} {r['var']} {r['from']}-{r['to']}: {r['slope_per_yr']:+.5f}/yr (p={r['p']})")
    print("wrote delta_interventions.png")


if __name__ == "__main__":
    main()
