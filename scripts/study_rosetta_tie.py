#!/usr/bin/env python
"""Tie Landsat (2000-) and Sentinel-2 (2015-) turbidity into one long record.

The two sensors measure the same turbidity proxy (NDTI) but on different
instruments/processing, so their absolute values differ by an offset/scale. Over
their OVERLAP (2015-2026) we regress S2-annual NDTI on Landsat-annual NDTI to get
the cross-sensor tie (S2 = a*Landsat + b), apply it to express the 2000-2014
Landsat record in Sentinel-2-equivalent units, and fit a single 2000-2026 trend.
NDTI (a band ratio) is the tie variable -- more sensor-comparable than absolute
reflectance (Landsat SR vs S2 TOA differ too much to tie directly).

Reads rosetta_s2_monthly.csv + rosetta_landsat_annual.csv; writes a figure and
prints the tie coefficients, overlap agreement, and the harmonised long trend.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = Path("docs/studies/rosetta_branch")
plt.rcParams.update({"font.family": "serif", "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
SEGS = ["upper", "middle", "lower"]
COL = {"upper": "#d62728", "middle": "#ff7f0e", "lower": "#1f77b4"}


def main():
    s2 = pd.read_csv(D / "rosetta_s2_monthly.csv")
    s2["yr"] = pd.to_datetime(s2["month"]).dt.year
    s2a = s2.groupby(["segment", "yr"], as_index=False)["ndti"].mean().rename(columns={"ndti": "ndti_s2"})
    ls = pd.read_csv(D / "rosetta_landsat_annual.csv").rename(columns={"year": "yr", "ndti": "ndti_ls"})
    ov = s2a.merge(ls[["segment", "yr", "ndti_ls"]], on=["segment", "yr"])
    print(f"overlap points: {len(ov)} (years {ov.yr.min()}-{ov.yr.max()})")

    # pooled cross-sensor tie: S2 = a*LS + b
    a, b, r, p, se = stats.linregress(ov["ndti_ls"], ov["ndti_s2"])
    print(f"\nTIE (pooled):  S2_NDTI = {a:.3f} * Landsat_NDTI + {b:+.3f}")
    print(f"  overlap r = {r:.2f} (r2={r**2:.2f}), p={p:.1e}, n={len(ov)}")
    print(f"  mean offset S2-LS = {(ov.ndti_s2 - ov.ndti_ls).mean():+.3f}")
    for seg in SEGS:
        o = ov[ov.segment == seg]
        if len(o) >= 4:
            rr = np.corrcoef(o.ndti_ls, o.ndti_s2)[0, 1]
            print(f"  {seg:6s}: r={rr:.2f}, mean offset {(o.ndti_s2-o.ndti_ls).mean():+.3f} (n={len(o)})")

    # harmonise Landsat into S2-equivalent units; combined long series
    ls["ndti_tied"] = a * ls["ndti_ls"] + b
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    # (a) overlap scatter + tie line
    for seg in SEGS:
        o = ov[ov.segment == seg]
        axs[0].scatter(o.ndti_ls, o.ndti_s2, s=22, color=COL[seg], label=seg, alpha=.8)
    xs = np.array([ov.ndti_ls.min(), ov.ndti_ls.max()])
    axs[0].plot(xs, a * xs + b, "k--", lw=1.2, label=f"tie (r={r:.2f})")
    axs[0].plot(xs, xs, color="#999", lw=.8, ls=":", label="1:1")
    axs[0].set_xlabel("Landsat NDTI (annual)"); axs[0].set_ylabel("Sentinel-2 NDTI (annual)")
    axs[0].set_title("Cross-sensor tie over the 2015–2026 overlap"); axs[0].legend(fontsize=7.5)
    # (b) harmonised long series 2000-2026 (Landsat tied) + S2 native
    print("\nHARMONISED long turbidity trend (2000-2026, NDTI in S2-equivalent units):")
    for seg in SEGS:
        lseg = ls[ls.segment == seg].sort_values("yr")
        sseg = s2a[s2a.segment == seg].sort_values("yr")
        axs[1].plot(lseg.yr, lseg.ndti_tied, color=COL[seg], lw=1.2, marker="o", ms=3, label=f"{seg} (Landsat, tied)")
        axs[1].plot(sseg.yr, sseg.ndti_s2, color=COL[seg], lw=0, marker="^", ms=5, alpha=.6)
        # combined harmonised series: tied Landsat pre-2015 + S2 2015+
        comb = pd.concat([lseg[lseg.yr < 2015][["yr", "ndti_tied"]].rename(columns={"ndti_tied": "v"}),
                          sseg[["yr", "ndti_s2"]].rename(columns={"ndti_s2": "v"})]).groupby("yr", as_index=False).v.mean()
        if len(comb) >= 8:
            sl, ic, rr, pp, sef = stats.linregress(comb.yr, comb.v)
            axs[1].plot(comb.yr, ic + sl * comb.yr, color=COL[seg], ls="--", lw=1, alpha=.7)
            print(f"  {seg:6s}: slope {sl:+.5f}/yr ({'UP' if sl>0 else 'DOWN'}, p={pp:.3f}, r2={rr**2:.2f}) "
                  f"| {comb.yr.min()} {comb[comb.yr==comb.yr.min()].v.values[0]:.3f} -> {comb.yr.max()} {comb[comb.yr==comb.yr.max()].v.values[0]:.3f}")
    axs[1].set_xlabel("Year"); axs[1].set_ylabel("NDTI (S2-equivalent)")
    axs[1].set_title("Harmonised turbidity 2000–2026  (● Landsat tied, ▲ Sentinel-2, -- trend)")
    axs[1].legend(fontsize=7)
    fig.suptitle("Rosetta branch — tying Landsat and Sentinel-2 into one 2000–2026 turbidity record", fontsize=11)
    fig.savefig(D / "rosetta_tie.png"); fig.savefig(D / "rosetta_tie.pdf"); plt.close(fig)
    print(f"\nwrote {D/'rosetta_tie.png'}")


if __name__ == "__main__":
    main()
