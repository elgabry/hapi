#!/usr/bin/env python
"""Damietta branch -- the 2022-2024 turbidity peak vs GERD filling.

Whole-branch Sentinel-2 turbidity (red reflectance) shows a discrete 2022-2024
peak that recovers fully by 2025-2026 -- the SAME event seen on the Rosetta
branch, here even stronger. This figure characterises it and sets it beside the
GERD reservoir-filling curve (from the INWO observatory kinematics), which
impounded ~55 km3 over 2022-2024 (the peak) and reached full supply by 2025
(the recovery).

Panel A: monthly whole-branch red turbidity + NDCI (no algal signal) with the
         GERD %-filled curve and the 2022-2024 filling window shaded.
Panel B: low-flow-season (Dec-May) mean turbidity per season-year -- baseline,
         peak, recovery -- the season when drain water (not the sediment-starved
         Nile) dominates, so reduced dilution shows most.

Output: docs/studies/damietta_branch/damietta_peak_2023.png
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = Path("docs/studies/damietta_branch")
plt.rcParams.update({"font.family": "serif", "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def main():
    d = pd.read_csv(D / "damietta_s2_monthly.csv")
    br = d.groupby("month", as_index=False).agg(red=("red", "mean"), ndci=("ndci", "mean"),
                                                px=("water_px", "sum"))
    br["t"] = pd.to_datetime(br.month + "-15")
    br["mo"] = br.t.dt.month; br["year"] = br.t.dt.year
    g = pd.read_csv(D / "_gerd_filling.csv")
    g["t"] = pd.to_datetime(g.ym + "-15")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.7, 1]})

    # Panel A --------------------------------------------------------------
    ax = axs[0]
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31"), color="#ffd9b3", alpha=.5,
               label="GERD main filling 2022-24")
    ax.plot(br.t, br.red, color="#d62728", lw=1.5, label="turbidity (red reflectance)")
    ax.plot(br.t, br.ndci, color="#2ca02c", lw=1.2, alpha=.8, label="NDCI (chlorophyll)")
    ax.set_ylabel("Sentinel-2 reflectance / NDCI"); ax.set_xlabel("Date")
    ax.set_title("Whole-branch turbidity peak vs GERD filling")
    axr = ax.twinx()
    axr.plot(g.t, g.percent_filled, color="#1f77b4", lw=1.6, ls="--", label="GERD % filled")
    axr.set_ylabel("GERD reservoir filled (%)", color="#1f77b4")
    axr.tick_params(axis="y", labelcolor="#1f77b4"); axr.set_ylim(0, 105); axr.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = axr.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    # Panel B --------------------------------------------------------------
    ax = axs[1]
    br["lfy"] = np.where(br.mo >= 12, br.year + 1, br.year)
    lf = br[(br.mo >= 12) | (br.mo <= 5)].groupby("lfy").red.mean()
    lf = lf[(lf.index >= 2016) & (lf.index <= 2026)]
    base = lf[lf.index <= 2021].mean()
    colors = ["#d62728" if v > 1.6 * base else "#4c78a8" for v in lf.values]
    ax.bar(lf.index.astype(str), lf.values, color=colors)
    ax.axhline(base, color="#666", ls=":", lw=1, label=f"2016-21 baseline ({base:.3f})")
    ax.set_ylabel("low-flow-season (Dec-May) mean red"); ax.set_xlabel("season-year")
    ax.set_title("Reduced-dilution signature")
    ax.tick_params(axis="x", rotation=90); ax.legend(fontsize=7.5)
    peak = lf.max(); py = int(lf.idxmax())
    ax.annotate(f"{peak/base:.1f}x baseline", xy=(str(py), peak), xytext=(0, -18),
                textcoords="offset points", ha="center", fontsize=8, color="#d62728", fontweight="bold")

    fig.suptitle("Damietta (Dumyat) branch -- the 2022-2024 turbidity peak is a reduced-flow event "
                 "during GERD filling, not a trend (recovered by 2025-26)", fontsize=10)
    fig.savefig(D / "damietta_peak_2023.png"); fig.savefig(D / "damietta_peak_2023.pdf"); plt.close(fig)

    print("baseline (2016-21 low-flow) red = %.4f" % base)
    print("peak season-year %d = %.4f (%.1fx baseline)" % (py, peak, peak / base))
    print("recovery 2025 = %.4f, 2026 = %.4f" % (lf.get(2025, np.nan), lf.get(2026, np.nan)))
    print("wrote damietta_peak_2023.png")


if __name__ == "__main__":
    main()
