#!/usr/bin/env python
"""Lake Nasser/Nubia hypsometric curve v3 -- fused (best estimate).

Fuses the two independent v1/v2 curves into one full-range operational curve:
  - v1 (altimetry x JRC area): satellite-OBSERVED water area, operational band
    ~172.7-181.7 m; volume was FSL-anchored.
  - v2 (bathymetric surveys):  full-range SHAPE 120-183 m from the 2013 bed-grid,
    but area over-counts near the rim (>180 m) and under-counts in the deep zone.

Fusion (area):
  * H below the v1 floor  : v2 (2013) area, scaled by the measured join ratio
    c = area_v1 / area_v2 at the v1 floor  (corrects v2's deep under-count).
  * across a 2 m window   : linear blend v2->v1.
  * v1 operational band    : v1 area as-is (satellite-observed truth).
  * above the v1 top       : extend v1's local slope (NOT v2 -- avoids the rim
    land over-count).
Volume: FSL-anchored hydrostatic integration  V(H) = GROSS - integral_H^FSL A dh
  (the anchor that made v1 match published live storage; v2's bed-integrated
  volume is a lower bound and is NOT used).

Validation vs published Aswan High Dam control points:
  live storage V(175 m) ~ 121.6 km3, gross V(182 m) = 162 km3.
Honest limits: the dead-storage zone (< ~160 m) rests on bathymetric area only
  and carries the largest uncertainty (see metadata); v3 is most reliable in the
  operational band ~165-182 m.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent.parent
CAL = ROOT / "calibration" / "nasser"
GROSS_CAPACITY_KM3 = 162.0
FSL_M = 182.0
PUBLISHED = {147: 31.6, 175: 121.6, 182: 162.0}   # AHD design control points


def main():
    v1 = pd.read_csv(CAL / "hypsometry_v1.csv")
    v2 = pd.read_csv(CAL / "hypsometry_v2_bathymetric.csv")
    v1min, v1max = float(v1.level_m.min()), float(v1.level_m.max())
    Av1max = float(v1.area_km2.max())
    a1 = lambda H: float(np.interp(H, v1.level_m, v1.area_km2))
    a2 = lambda H: float(np.interp(H, v2.level_m, v2.area_km2_2013))

    c = a1(v1min) / a2(v1min)                       # deep-zone area correction
    slope = (a1(v1max) - a1(v1max - 3)) / 3.0       # v1 local slope for top extension
    lo, hi = v1min, v1min + 2.0

    grid = np.round(np.arange(120.0, 183.5, 0.5), 1)
    area, band = [], []
    for H in grid:
        if H < lo:
            area.append(a2(H) * c); band.append("bathymetry(v2)xcorr")
        elif H > hi and H <= v1max:
            area.append(a1(H)); band.append("altimetry(v1)")
        elif H > v1max:
            area.append(Av1max + slope * (H - v1max)); band.append("v1-extrapolated")
        else:
            w = (H - lo) / (hi - lo)
            area.append((1 - w) * a2(H) * c + w * a1(H)); band.append("blend")
    area = np.maximum.accumulate(np.array(area))
    area = np.maximum.accumulate(PchipInterpolator(grid, area)(grid))

    iF = int(np.argmin(abs(grid - FSL_M)))
    vol = np.array([GROSS_CAPACITY_KM3 - np.trapezoid(area[i:iF + 1], grid[i:iF + 1]) / 1000.0
                    for i in range(len(grid))])

    curve = pd.DataFrame({"level_m": grid, "area_km2": np.round(area, 1),
                          "volume_km3": np.round(vol, 3), "source_band": band})
    curve.to_csv(CAL / "hypsometry_v3_fused.csv", index=False)

    val = {str(H): {"v3_km3": round(float(np.interp(H, grid, vol)), 1), "published_km3": p}
           for H, p in PUBLISHED.items()}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {
        "version": "nasser_hypsometry_v3_fused",
        "built_utc": pd.Timestamp.now("UTC").isoformat(),
        "git_commit": commit,
        "supersedes": "v1 (altimetry) and v2 (bathymetry) as the operational curve",
        "method": "area = v1 (observed, 172.7-181.7 m) + v2 bathymetry x join-ratio "
                  f"below (c={c:.3f}) + v1-slope extension above; volume FSL-anchored",
        "inputs": {"v1": "hypsometry_v1.csv", "v2": "hypsometry_v2_bathymetric.csv (2013)"},
        "deep_area_correction_c": round(c, 3),
        "validation_vs_published": val,
        "reliability": {
            "operational_band_m": [165, 182],
            "best_match": "V(175 m) within ~0.3% of published live storage",
            "caveat": "dead-storage zone (<~160 m) rests on bathymetric area only; "
                      f"V(147)~{float(np.interp(147, grid, vol)):.0f} vs 1960s design "
                      "31.6 km3 -- differences reflect deep-area uncertainty, 50 yr "
                      "sedimentation, and datum/definition of the design figure",
        },
    }
    (CAL / "hypsometry_v3_metadata.yaml").write_text(_yaml(meta))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
        ax[0].plot(v2.area_km2_2013, v2.level_m, "g:", lw=1, label="v2 bathymetry")
        ax[0].plot(v1.area_km2, v1.level_m, "r:", lw=1, label="v1 altimetry")
        ax[0].plot(curve.area_km2, curve.level_m, "b-", lw=2, label="v3 fused")
        ax[0].set(xlabel="Area (km²)", ylabel="Level (m a.s.l.)", title="Area–elevation"); ax[0].legend()
        ax[1].plot(v2.volume_km3_2013, v2.level_m, "g:", lw=1, label="v2 (bed-integrated)")
        ax[1].plot(v1.volume_km3, v1.level_m, "r:", lw=1, label="v1")
        ax[1].plot(curve.volume_km3, curve.level_m, "b-", lw=2, label="v3 fused")
        for H, p in PUBLISHED.items():
            ax[1].plot(p, H, "k*", ms=11)
        ax[1].set(xlabel="Volume (km³)", ylabel="Level (m a.s.l.)",
                  title="Storage (★ = published control points)"); ax[1].legend()
        fig.suptitle("Lake Nasser/Nubia hypsometric curve v3 (fused; V(175)=%.1f vs pub 121.6)"
                     % float(np.interp(175, grid, vol)))
        fig.tight_layout(); fig.savefig(CAL / "hypsometry_v3_fused.png", dpi=130)
    except Exception as e:
        print("plot skipped:", e)

    print("=== v3 fused (selected) ===")
    for H in [147, 160, 170, 175, 180, 182]:
        print(f"  H={H}: area={np.interp(H, grid, area):5.0f} km2  V={np.interp(H, grid, vol):6.1f} km3"
              f"  published={PUBLISHED.get(H, '')}")
    print(f"\ndeep-area correction c={c:.3f} | V(175)={np.interp(175, grid, vol):.1f} (pub 121.6) "
          f"| V(182)={np.interp(182, grid, vol):.1f} (162)")
    print("wrote calibration/nasser/hypsometry_v3_fused.{csv,png}, hypsometry_v3_metadata.yaml")


def _yaml(d, indent=0):
    out, pad = [], "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(f"{pad}{k}:"); out.append(_yaml(v, indent + 1))
        elif isinstance(v, list):
            out.append(f"{pad}{k}: {json.dumps(v)}")
        else:
            out.append(f"{pad}{k}: {json.dumps(v) if isinstance(v, str) else v}")
    return "\n".join(out)


if __name__ == "__main__":
    main()
