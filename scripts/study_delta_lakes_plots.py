#!/usr/bin/env python
"""Nile Delta lakes -- figures + trend stats from the extracted CSVs.

  delta_lakes_trends.png  -- per-lake annual NDCI (eutrophication) + turbidity 2015-2026
  delta_lakes_long.png    -- Landsat turbidity 2000-2026 per lake
and prints the trend slopes / p-values used in the synthesis.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = Path("docs/studies/nile_delta")
plt.rcParams.update({"font.family": "serif", "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
LAKES = ["manzala", "burullus", "idku", "maryut"]
LAB = {"manzala": "Manzala (Bahr el-Baqar)", "burullus": "Burullus (Ramsar)",
       "idku": "Idku / Edku", "maryut": "Maryut (Alexandria)"}
COL = {"manzala": "#d62728", "burullus": "#2ca02c", "idku": "#1f77b4", "maryut": "#9467bd"}


def _trend(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return None
    return stats.linregress(x[m], y[m])


def trends():
    df = pd.read_csv(D / "delta_lakes_s2_monthly.csv")
    df["year"] = df.month.str[:4].astype(int)
    ann = df.groupby(["lake", "year"], as_index=False)[["ndci", "ndti", "red", "fai"]].mean()
    fig, axs = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True)
    print("\n== Delta lakes S2 2015-2026 trends ==")
    for lake in LAKES:
        s = ann[ann.lake == lake].sort_values("year")
        for ax, var in zip(axs, ["ndci", "red"]):
            v = s.dropna(subset=[var])
            ax.plot(v.year, v[var], marker="o", ms=4, lw=1.5, color=COL[lake], label=LAB[lake])
            t = _trend(v.year.values.astype(float), v[var].values.astype(float))
            if t:
                ax.plot(v.year, t.intercept + t.slope * v.year, ls="--", lw=1, color=COL[lake], alpha=.6)
                if var == "ndci":
                    print(f"  {lake:9s} NDCI {t.slope:+.5f}/yr (p={t.pvalue:.3f})  red trend follows")
    axs[0].set_ylabel("NDCI (chlorophyll / eutrophication)"); axs[0].set_title("Eutrophication proxy (NDCI)")
    axs[1].set_ylabel("red reflectance (turbidity)"); axs[1].set_title("Turbidity magnitude")
    axs[1].set_xlabel("Year"); axs[0].legend(fontsize=7)
    fig.suptitle("Nile Delta northern lakes -- Sentinel-2 water-quality proxies, 2015-2026\n"
                 "(annual means over each lake's JRC-water footprint; uncalibrated proxies)", fontsize=9)
    fig.savefig(D / "delta_lakes_trends.png"); fig.savefig(D / "delta_lakes_trends.pdf"); plt.close(fig)
    print("wrote delta_lakes_trends.png")


def longrec():
    df = pd.read_csv(D / "delta_lakes_landsat_annual.csv")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    print("\n== Delta lakes Landsat 2000-2026 turbidity (red) trend ==")
    for lake in LAKES:
        s = df[df.lake == lake].dropna(subset=["red"]).sort_values("year")
        ax.plot(s.year, s.red, marker="o", ms=3, lw=1.3, color=COL[lake], label=LAB[lake])
        t = _trend(s.year.values.astype(float), s.red.values.astype(float))
        if t:
            ax.plot(s.year, t.intercept + t.slope * s.year, ls="--", lw=1, color=COL[lake], alpha=.6)
            print(f"  {lake:9s} red {t.slope:+.5f}/yr (p={t.pvalue:.3f}, n={len(s)})  {s.red.iloc[0]:.3f}->{s.red.iloc[-1]:.3f}")
    ax.set_xlabel("Year"); ax.set_ylabel("Landsat red reflectance (turbidity)")
    ax.set_title("Nile Delta lakes -- Landsat turbidity, 2000-2026"); ax.legend(fontsize=7.5)
    fig.savefig(D / "delta_lakes_long.png"); fig.savefig(D / "delta_lakes_long.pdf"); plt.close(fig)
    print("wrote delta_lakes_long.png")


if __name__ == "__main__":
    import sys
    for t in (sys.argv[1:] or ["trends", "longrec"]):
        try:
            globals()[t]()
        except FileNotFoundError as e:
            print(f"SKIP {t}: {e}")
