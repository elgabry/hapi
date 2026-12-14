#!/usr/bin/env python
"""Damietta branch -- figures + trend stats from the extracted CSVs.

Generates (mirroring the Rosetta study):
  damietta_trends.png   -- S2 2015-2026 annual NDCI + red per segment, with linear trend
  damietta_profile.png  -- along-branch early(2015-18) vs recent(2021-25) NDCI + red
  damietta_ghsl.png     -- built-up area + population growth per segment 2000-2025
and prints the % changes / slopes / p-values used in the report.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = Path("docs/studies/damietta_branch")
plt.rcParams.update({"font.family": "serif", "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
SEGS = ["upper", "middle", "lower"]
COL = {"upper": "#d62728", "middle": "#ff7f0e", "lower": "#1f77b4"}
LAB = {"upper": "Upper (Barrage -> Mit Ghamr)", "middle": "Middle (Mansoura/Talkha)",
       "lower": "Lower (Faraskour -> Damietta mouth)"}


def trends():
    df = pd.read_csv(D / "damietta_s2_monthly.csv")
    df["year"] = df.month.str[:4].astype(int)
    ann = df.groupby(["segment", "year"], as_index=False)[["ndci", "ndti", "red"]].mean()
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
    print("\n== S2 2015-2026 turbidity (red) trend per segment ==")
    for seg in SEGS:
        s = ann[ann.segment == seg].sort_values("year")
        for ax, var in zip(axs, ["ndci", "red"]):
            v = s.dropna(subset=[var])
            ax.plot(v.year, v[var], marker="o", ms=4, lw=1.4, color=COL[seg], label=LAB[seg])
            if len(v) >= 4:
                sl, ic, r, p, se = stats.linregress(v.year, v[var])
                ax.plot(v.year, ic + sl * v.year, ls="--", lw=1, color=COL[seg], alpha=.7)
                if var == "red":
                    pct = 100 * (ic + sl * v.year.max() - (ic + sl * v.year.min())) / (ic + sl * v.year.min())
                    print(f"  {seg:6s}: red {pct:+.0f}% over window, slope {sl:+.5f}/yr, p={p:.3f}")
    axs[0].set_ylabel("NDCI"); axs[0].set_title("Chlorophyll / eutrophication proxy (NDCI)")
    axs[1].set_ylabel("red reflectance"); axs[1].set_title("Turbidity magnitude (red reflectance)")
    axs[1].set_xlabel("Year"); axs[0].legend(fontsize=7)
    fig.suptitle("Damietta (Dumyat) branch of the Nile -- Sentinel-2 water-quality proxies, 2015-2026\n"
                 "(annual means; dashed = linear trend; Sentinel-2 TOA, uncalibrated proxies)", fontsize=9)
    fig.savefig(D / "damietta_trends.png"); fig.savefig(D / "damietta_trends.pdf"); plt.close(fig)
    print("wrote damietta_trends.png")


def profile():
    df = pd.read_csv(D / "damietta_profile.csv")
    order = df[df.period == "recent"].sort_values("lat_mid")["reach"].tolist()  # head(south) -> mouth(north)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, var, tit in zip(axs, ["ndci", "red"],
                            ["Chlorophyll / eutrophication (NDCI)", "Turbidity (red reflectance)"]):
        for per, c, mk in [("early", "#1f77b4", "o"), ("recent", "#ff7f0e", "s")]:
            p = df[df.period == per].set_index("reach").reindex(order)
            ax.plot(range(len(order)), p[var].values, marker=mk, ms=7, lw=1.6, color=c, label=per)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
        ax.set_xlabel("Reach  (head/Cairo -> Damietta mouth)"); ax.set_ylabel(var); ax.set_title(tit)
        ax.legend()
    fig.suptitle("Damietta branch along-branch profile -- Sentinel-2, early (2015-18) vs recent (2021-25)", fontsize=11)
    fig.savefig(D / "damietta_profile.png"); fig.savefig(D / "damietta_profile.pdf"); plt.close(fig)
    print("wrote damietta_profile.png")


def ghsl():
    df = pd.read_csv(D / "damietta_ghsl.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    print("\n== GHSL urban-pressure growth 2000->2025 ==")
    for seg in SEGS:
        s = df[df.segment == seg].sort_values("epoch")
        axs[0].plot(s.epoch, s.built_km2, marker="o", color=COL[seg], label=LAB[seg])
        axs[1].plot(s.epoch, s.population_M, marker="o", color=COL[seg], label=LAB[seg])
        b0, b1 = s.built_km2.iloc[0], s.built_km2.iloc[-1]
        p0, p1 = s.population_M.iloc[0], s.population_M.iloc[-1]
        print(f"  {seg:6s}: built {b0:.0f}->{b1:.0f} km2 (+{100*(b1-b0)/b0:.0f}%), "
              f"pop {p0:.2f}->{p1:.2f} M (+{100*(p1-p0)/p0:.0f}%)")
    axs[0].set_ylabel("built-up area (km²)"); axs[0].set_title("Built-up area within 10 km of branch")
    axs[1].set_ylabel("population (millions)"); axs[1].set_title("Population within 10 km of branch")
    for ax in axs:
        ax.set_xlabel("Year"); ax.legend(fontsize=7)
    fig.suptitle("Damietta branch -- urban-pressure driver (GHSL P2023A), 2000-2025", fontsize=11)
    fig.savefig(D / "damietta_ghsl.png"); fig.savefig(D / "damietta_ghsl.pdf"); plt.close(fig)
    print("wrote damietta_ghsl.png")


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["trends", "profile", "ghsl"]
    for t in todo:
        try:
            globals()[t]()
        except FileNotFoundError as e:
            print(f"SKIP {t}: {e}")
