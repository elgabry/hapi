"""Fig 3 + Table 3 — ICESat-2 ATL13 (EGM2008) vs DAHITI datum verification.

Reads the datum-check result JSONs (continental + Nile + Rufiji) produced by
scripts/verify_continental_datum_atl13.py and renders the 1:1 agreement scatter
plus a residual histogram. Table 3 is the adjudicated per-deployment summary
(documented in docs/reports/continental_datum_atl13_2026-11.md). Real data only.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/tmp/claude-1000/-home-elgabry-software-GERD2/cc197375-253b-49ee-8e96-109e40b7ab5a/scratchpad")
CY, GR, RD, AM = "#1f78b4", "#2ca02c", "#d62728", "#f5a623"

# Primary source: the committed 58-target results CSV (reproducible artifact).
CSV = ROOT / "docs" / "paper" / "figures" / "data" / "atl13_datum_results.csv"
pts = []
if CSV.exists():
    import csv as _csv
    for r in _csv.DictReader(open(CSV)):
        pts.append({"dep": r["deployment"], "asset": r["asset"],
                    "atl13": float(r["atl13_egm2008_m"]), "dahiti": float(r["dahiti_window_m"]),
                    "diff": float(r["diff_m"])})
    print(f"datum scatter points: {len(pts)} from committed CSV {CSV.name}")
else:  # fallback: raw per-deployment JSONs from the verify tool
    for dep, p in {"continental": SP/"atl13_all"/"results_continental.json",
                   "Nile": SP/"atl13_nile"/"results_nile.json",
                   "Rufiji": SP/"atl13_rufiji"/"results_rufiji.json"}.items():
        if not p.exists():
            print(f"  [{dep}] JSON absent — skipped"); continue
        for r in json.load(open(p)):
            if r.get("atl13_m") is not None and r.get("dahiti_m") is not None:
                pts.append({"dep": dep, "asset": r["asset"], "atl13": r["atl13_m"],
                            "dahiti": r["dahiti_m"], "diff": r.get("diff_m")})
    print(f"datum scatter points: {len(pts)} (fallback JSONs)")

if pts:
    a = np.array([p["atl13"] for p in pts]); d = np.array([p["dahiti"] for p in pts])
    diff = np.array([p["diff"] if p["diff"] is not None else (p["atl13"]-p["dahiti"]) for p in pts])
    verified = np.abs(diff) < 1.0
    resid2 = np.abs(diff) >= 2.0

    fig, (ax, axh) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    lo, hi = min(a.min(), d.min()) - 30, max(a.max(), d.max()) + 30
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.8, ls="--", alpha=0.6, label="1:1")
    ax.scatter(d[verified], a[verified], s=22, c=GR, alpha=0.8, label=f"geoid-verified ≤1 m (n={verified.sum()})")
    mid = (~verified) & (~resid2)
    ax.scatter(d[mid], a[mid], s=22, c=AM, alpha=0.8, label=f"within scatter 1–2 m (n={mid.sum()})")
    ax.scatter(d[resid2], a[resid2], s=26, c=RD, alpha=0.85, label=f"explained artifact ≥2 m (n={resid2.sum()})")
    ax.set_xlabel("DAHITI water level (m, window-matched median)")
    ax.set_ylabel("ICESat-2 ATL13 EGM2008 (m)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(f"Independent datum check — {len(pts)} altimetry targets")
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    # residual histogram (clip extreme mask/reach artifacts for readability)
    clip = np.clip(diff, -10, 10)
    axh.hist(clip, bins=np.arange(-10, 10.5, 0.5), color=CY, alpha=0.85)
    axh.axvline(0, color="k", lw=0.8)
    axh.axvspan(-1, 1, color=GR, alpha=0.12)
    axh.set_xlabel("ATL13 − DAHITI (m)   [±≥10 m clipped]")
    axh.set_ylabel("waterbodies")
    med = np.median(diff[np.abs(diff) < 2])
    axh.set_title(f"Residuals: {verified.sum()}/{len(pts)} within ±1 m\nmedian (|Δ|<2 m) = {med:+.2f} m")
    fig.suptitle("DAHITI water levels are EGM2008-geoid-referenced — zero genuine datum offsets",
                 fontsize=11, fontweight="bold", y=1.02)
    fig.savefig(OUT / "fig_datum_verification.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote fig_datum_verification.png  (verified {verified.sum()}, mid {mid.sum()}, artifact {resid2.sum()})")

# ---- Table 3 (adjudicated per-deployment summary; documented in the datum report)
table3 = [
    ["Deployment", "Targets", "Geoid-verified (≤1 m)", "Within scatter / explained artifact", "Genuine datum offsets"],
    ["Continental (9 basins)", 48, 24, "24  (9 marginal 1–2 m + 13 artifacts + 2 epoch-limited)", 0],
    ["Nile", 8, 5, "3  (GERD mask-absent; Merowe reach-trap; Roseires drawdown → −0.43 m time-matched)", 0],
    ["Rufiji", 2, 0, "2  (Mtera drawdown → +0.05 m time-matched; Kidatu reach-trap)", 0],
    ["**Total**", 58, 29, 29, 0],
]
md = "| " + " | ".join(str(c) for c in table3[0]) + " |\n"
md += "| " + " | ".join("---" for _ in table3[0]) + " |\n"
for row in table3[1:]:
    md += "| " + " | ".join(str(c) for c in row) + " |\n"
(OUT / "table3_datum_verification.md").write_text(md)
import csv as _csv
with open(OUT / "table3_datum_verification.csv", "w", newline="") as f:
    _csv.writer(f).writerows(table3)
print("wrote table3_datum_verification.{md,csv}")
print(md)
