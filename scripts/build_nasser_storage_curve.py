#!/usr/bin/env python
"""Build a real Lake Nasser/Nubia hypsometric storage curve.

Method (fully data-derived shape; single external anchor for absolute volume):
  1. Level H(t): satellite altimetry, monthly mean of DAHITI 210 + Theia Hydroweb
     (two independent chains agreeing to ~8 mm; see catalog/insitu_catalog.py).
  2. Area  A(t): JRC Global Surface Water MonthlyHistory water extent over the
     Nasser+Nubia main-channel ROI (Toshka excluded), well-observed months only.
  3. Pair H(t),A(t) by calendar month -> empirical hypsometry A(H).
  4. Robustly fit A(H); integrate hydrostatically  dV/dH = A(H)  ->  V(H).
  5. Absolute datum: anchor V at FSL to the published AHD gross capacity
     (external, clearly labelled). The *shape* (A(H), dV) is observational.

Outputs (versioned):
  calibration/nasser/hypsometry_v1.csv        level_m, area_km2, volume_km3, n_obs
  calibration/nasser/hypsometry_v1_pairs.csv  the raw paired (date,H,A) used
  calibration/nasser/metadata.yaml            provenance + fit scores
  calibration/nasser/hypsometry_v1.png        A(H) and V(H) plots

No synthetic data: every input row traces to a real observation; months without
both a real level and a well-observed JRC area are dropped, never imputed.
"""
import subprocess, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CAL = ROOT / "calibration" / "nasser"
ALT = ROOT / "data" / "altimetry"

# --- external anchor (NOT derived) -----------------------------------------
FSL_M = 182.0            # Full Supply Level, m a.s.l. (Aswan High Dam)
GROSS_CAPACITY_KM3 = 162.0   # published AHD gross storage at FSL (design value)
COVERAGE_MIN = 0.90      # keep JRC months observing >=90% of the ROI
MIN_OBS_PER_BIN = 3


def load_levels() -> pd.DataFrame:
    frames = []
    for f in ["hydroweb_nasser.csv", "dahiti_nasser_210.csv"]:
        p = ALT / f
        if p.exists():
            d = pd.read_csv(p, parse_dates=["date"])
            frames.append(d[["date", "level_m"]])
    if not frames:
        sys.exit("No altimetry inputs found in data/altimetry/")
    lv = pd.concat(frames, ignore_index=True)
    lv["ym"] = lv["date"].dt.to_period("M")
    return lv.groupby("ym")["level_m"].mean().rename("level_m").reset_index()


def load_areas() -> pd.DataFrame:
    a = pd.read_csv(CAL / "jrc_monthly_area.csv", parse_dates=["date"])
    a = a[a["coverage"] >= COVERAGE_MIN].copy()
    a["ym"] = a["date"].dt.to_period("M")
    return a.groupby("ym")["area_km2"].mean().rename("area_km2").reset_index()


def main():
    lv, ar = load_levels(), load_areas()
    pairs = lv.merge(ar, on="ym").dropna()
    pairs["date"] = pairs["ym"].dt.to_timestamp()
    pairs = pairs.sort_values("level_m").reset_index(drop=True)
    if len(pairs) < 20:
        sys.exit(f"Too few paired months ({len(pairs)}) to fit a curve.")
    pairs[["date", "level_m", "area_km2"]].to_csv(CAL / "hypsometry_v1_pairs.csv", index=False)

    # Empirical A(H): 0.5 m bins, median area per bin (robust to pass scatter)
    lo, hi = np.floor(pairs.level_m.min()), np.ceil(pairs.level_m.max())
    edges = np.arange(lo, hi + 0.5, 0.5)
    pairs["bin"] = pd.cut(pairs.level_m, edges)
    binned = pairs.groupby("bin", observed=True).agg(
        level_m=("level_m", "median"), area_km2=("area_km2", "median"),
        n_obs=("area_km2", "size")).dropna()
    binned = binned[binned.n_obs >= MIN_OBS_PER_BIN].reset_index(drop=True)

    # Robust monotonic fit of A(H): weighted quadratic, then enforce monotonic
    w = binned.n_obs.values.astype(float)
    coef = np.polyfit(binned.level_m, binned.area_km2, 2, w=w)
    grid = np.round(np.arange(binned.level_m.min(), binned.level_m.max() + 0.1, 0.1), 1)
    area_fit = np.polyval(coef, grid)
    area_fit = np.maximum.accumulate(area_fit)          # non-decreasing with H
    # fit quality on binned medians
    pred = np.polyval(coef, binned.level_m)
    rmse = float(np.sqrt(np.mean((pred - binned.area_km2) ** 2)))
    ss = 1 - np.sum((binned.area_km2 - pred) ** 2) / np.sum((binned.area_km2 - binned.area_km2.mean()) ** 2)

    # Hydrostatic integration dV = A dH (trapezoid on 0.1 m grid)
    dV = np.concatenate([[0], (area_fit[1:] + area_fit[:-1]) / 2 * np.diff(grid)])  # km2*m = 1e-3 km3
    vol_rel = np.cumsum(dV) / 1000.0                     # km3, relative to grid[0]
    # Anchor the integration constant so V(FSL) = published gross capacity.
    # Extrapolate from the top of the observed grid up to FSL at the top area.
    v_top_to_fsl = (FSL_M - grid[-1]) * area_fit[-1] / 1000.0
    volume = vol_rel + (GROSS_CAPACITY_KM3 - vol_rel[-1] - v_top_to_fsl)

    curve = pd.DataFrame({"level_m": grid, "area_km2": np.round(area_fit, 2),
                          "volume_km3": np.round(volume, 3)})
    # attach per-grid n_obs (nearest bin)
    curve["n_obs"] = np.interp(grid, binned.level_m, binned.n_obs).round().astype(int)
    curve.to_csv(CAL / "hypsometry_v1.csv", index=False)

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {
        "version": "nasser_hypsometry_v1",
        "built_utc": pd.Timestamp.utcnow().isoformat(),
        "git_commit": commit,
        "method": "JRC GSW MonthlyHistory area x altimetry level; robust weighted "
                  "quadratic A(H); hydrostatic dV=A dH; absolute anchor V(FSL)=gross capacity",
        "roi": "Lake Nasser (Egypt) UNION Lake Nubia (Sudan); Toshka excluded",
        "inputs": {
            "levels": ["data/altimetry/hydroweb_nasser.csv", "data/altimetry/dahiti_nasser_210.csv"],
            "areas": "calibration/nasser/jrc_monthly_area.csv (JRC/GSW1_4/MonthlyHistory)",
            "coverage_min": COVERAGE_MIN,
        },
        "external_anchor": {"FSL_m": FSL_M, "gross_capacity_km3": GROSS_CAPACITY_KM3,
                             "note": "absolute datum only; A(H) shape is observational"},
        "n_paired_months": int(len(pairs)),
        "n_level_bins": int(len(binned)),
        "level_range_m": [float(pairs.level_m.min()), float(pairs.level_m.max())],
        "area_range_km2": [float(pairs.area_km2.min()), float(pairs.area_km2.max())],
        "fit_A_of_H": {"rmse_km2": round(rmse, 1), "r2": round(float(ss), 4),
                       "poly_coef_high_to_low": [float(c) for c in coef]},
    }
    (CAL / "metadata.yaml").write_text(_yaml(meta))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].scatter(pairs.level_m, pairs.area_km2, s=8, alpha=0.3, label="monthly pairs")
        ax[0].plot(grid, area_fit, "r-", lw=2, label="A(H) fit")
        ax[0].set(xlabel="Level (m a.s.l.)", ylabel="Area (km²)", title="Hypsometry A(H)")
        ax[0].legend()
        ax[1].plot(curve.level_m, curve.volume_km3, "b-", lw=2)
        ax[1].axhline(GROSS_CAPACITY_KM3, ls="--", c="grey", lw=1, label=f"anchor V(FSL)={GROSS_CAPACITY_KM3}")
        ax[1].set(xlabel="Level (m a.s.l.)", ylabel="Volume (km³)", title="Storage V(H)")
        ax[1].legend()
        fig.suptitle(f"Lake Nasser/Nubia hypsometric curve v1  (n={len(pairs)} months, "
                     f"A(H) R²={ss:.3f})")
        fig.tight_layout()
        fig.savefig(CAL / "hypsometry_v1.png", dpi=130)
    except Exception as e:
        print("plot skipped:", e)

    print(f"paired months: {len(pairs)} | level bins: {len(binned)}")
    print(f"A(H) fit: R²={ss:.4f}, RMSE={rmse:.1f} km²")
    print(f"level range: {pairs.level_m.min():.2f}-{pairs.level_m.max():.2f} m")
    print(f"area range:  {pairs.area_km2.min():.0f}-{pairs.area_km2.max():.0f} km²")
    print(f"volume @ {grid[0]:.1f} m = {curve.volume_km3.iloc[0]:.1f} km³ ; "
          f"@ {grid[-1]:.1f} m = {curve.volume_km3.iloc[-1]:.1f} km³")
    print("wrote calibration/nasser/hypsometry_v1.{csv,png}, metadata.yaml, _pairs.csv")


def _yaml(d, indent=0):
    """Minimal YAML emitter (avoid a hard pyyaml dep)."""
    out = []
    pad = "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(f"{pad}{k}:")
            out.append(_yaml(v, indent + 1))
        elif isinstance(v, list):
            out.append(f"{pad}{k}: {json.dumps(v)}")
        else:
            out.append(f"{pad}{k}: {json.dumps(v) if isinstance(v, str) else v}")
    return "\n".join(out)


if __name__ == "__main__":
    main()
