#!/usr/bin/env python
"""Clean SR-to-SR tie: Landsat SR (2000-) x Sentinel-2 SR (2017-) turbidity.

Re-does the cross-sensor tie with BOTH sensors at surface reflectance (the earlier
tie was weak mainly because S2 was TOA vs Landsat SR). Regresses S2-SR annual NDTI
on Landsat SR annual NDTI over the 2017-2026 overlap, applies it to express the
2000-2016 Landsat record in S2-SR-equivalent units, and fits one 2000-2026 trend.
Prints the tie strength (compare with the TOA tie r=0.34) and the harmonised trend.

Output figure: docs/studies/rosetta_branch/rosetta_tie_sr.png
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
    s2 = pd.read_csv(D / "rosetta_s2sr_annual.csv")[["segment", "year", "ndti"]].rename(columns={"ndti": "ndti_s2"})
    ls = pd.read_csv(D / "rosetta_landsat_annual.csv")[["segment", "year", "ndti"]].rename(columns={"ndti": "ndti_ls"})
    ov = s2.merge(ls, on=["segment", "year"])
    print(f"overlap points: {len(ov)} (years {ov.year.min()}-{ov.year.max()})")

    a, b, r, p, se = stats.linregress(ov["ndti_ls"], ov["ndti_s2"])
    print(f"\nCLEAN SR->SR TIE:  S2sr_NDTI = {a:.3f} * Landsat_NDTI + {b:+.3f}")
    print(f"  overlap r = {r:.2f} (r2={r**2:.2f}), p={p:.1e}, n={len(ov)}   [TOA tie was r=0.34]")
    print(f"  mean offset S2sr-LS = {(ov.ndti_s2 - ov.ndti_ls).mean():+.3f}")
    for seg in SEGS:
        o = ov[ov.segment == seg]
        if len(o) >= 4:
            print(f"  {seg:6s}: r={np.corrcoef(o.ndti_ls, o.ndti_s2)[0,1]:.2f}, "
                  f"offset {(o.ndti_s2-o.ndti_ls).mean():+.3f} (n={len(o)})")

    ls["ndti_tied"] = a * ls["ndti_ls"] + b
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    for seg in SEGS:
        o = ov[ov.segment == seg]
        axs[0].scatter(o.ndti_ls, o.ndti_s2, s=24, color=COL[seg], label=seg, alpha=.8)
    xs = np.array([ov.ndti_ls.min(), ov.ndti_ls.max()])
    axs[0].plot(xs, a * xs + b, "k--", lw=1.2, label=f"tie (r={r:.2f})")
    axs[0].plot(xs, xs, color="#999", lw=.8, ls=":", label="1:1")
    axs[0].set_xlabel("Landsat SR NDTI"); axs[0].set_ylabel("Sentinel-2 SR NDTI")
    axs[0].set_title("Clean SR-to-SR tie (2017-2026 overlap)"); axs[0].legend(fontsize=7.5)

    print("\nHARMONISED SR trend 2000-2026 (NDTI, S2-SR-equivalent):")
    for seg in SEGS:
        lseg = ls[ls.segment == seg].sort_values("year")
        sseg = s2[s2.segment == seg].sort_values("year")
        axs[1].plot(lseg.year, lseg.ndti_tied, color=COL[seg], lw=1.2, marker="o", ms=3, label=f"{seg} (Landsat, tied)")
        axs[1].plot(sseg.year, sseg.ndti_s2, color=COL[seg], lw=0, marker="^", ms=6, alpha=.7)
        comb = pd.concat([lseg[lseg.year < 2017][["year", "ndti_tied"]].rename(columns={"ndti_tied": "v"}),
                          sseg[["year", "ndti_s2"]].rename(columns={"ndti_s2": "v"})]).groupby("year", as_index=False).v.mean()
        sl, ic, rr, pp, sef = stats.linregress(comb.year, comb.v)
        axs[1].plot(comb.year, ic + sl * comb.year, color=COL[seg], ls="--", lw=1, alpha=.7)
        print(f"  {seg:6s}: slope {sl:+.5f}/yr ({'UP' if sl>0 else 'DOWN'}, p={pp:.3f}, r2={rr**2:.2f}) | "
              f"{int(comb.year.min())} {comb.v.iloc[0]:.3f} -> {int(comb.year.max())} {comb.v.iloc[-1]:.3f}")
    axs[1].set_xlabel("Year"); axs[1].set_ylabel("NDTI (S2-SR-equivalent)")
    axs[1].set_title("Harmonised turbidity 2000-2026 (SR-to-SR)  (● Landsat tied, ▲ S2-SR, -- trend)")
    axs[1].legend(fontsize=7)
    fig.suptitle("Rosetta branch -- clean SR-to-SR tie of Landsat and Sentinel-2 turbidity, 2000-2026", fontsize=11)
    fig.savefig(D / "rosetta_tie_sr.png"); fig.savefig(D / "rosetta_tie_sr.pdf"); plt.close(fig)
    print(f"\nwrote {D/'rosetta_tie_sr.png'}")


if __name__ == "__main__":
    main()
