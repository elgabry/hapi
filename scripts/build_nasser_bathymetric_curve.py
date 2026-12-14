#!/usr/bin/env python
"""Lake Nasser/Nubia hypsometric curve v2 -- from bathymetric surveys.

Uses the gridded bed-elevation surveys produced by the Nile Research Institute
bathymetry pipeline (500 m grid, UTM 36N, EPSG:32636):
  - grid_1963.npy : pre-impoundment valley floor (before High Aswan Dam)
  - grid_2013.npy : post-50yr lake-floor survey  (current bathymetry)

For each water-surface level H, DEM-style hypsometry over the surveyed footprint:
  area(H)   = (# cells with bed <= H) * cell_area
  volume(H) = sum( (H - bed) over cells with bed <= H ) * cell_area
Storage loss to sedimentation = V_1963(H) - V_2013(H).

WHY v2, and its honest limits (see metadata):
  - v1 (altimetry x JRC area) only spanned the operational band 170-182 m and
    anchored absolute volume to the published gross capacity. v2 covers the FULL
    range from the lake bed (~100 m) with survey-grade *area*.
  - Cross-check: v2 area agrees with v1 to ~5% over 175-178 m (independent
    methods) -> the hypsometric SHAPE is validated in the operational range.
  - Known biases, NOT hidden:
      * volume is a LOWER BOUND: contour interpolation flattens the deep thalweg
        below the lowest surveyed contour, so deep-water storage is under-counted
        (V(183)~140 km3 vs published gross ~162 km3).
      * area OVER-counts above ~180 m: the interpolation mask includes marginal
        land cells that are not truly inundated.
  => v2 is the best *shape*/sedimentation product; v1 remains the volume-anchored
     operational curve. A future v3 can fuse them (v2 area, v1/design volume anchor).

Source grids are external (Google Drive); this script records their path + sha256
in provenance and writes only the derived curve into the repo. No synthetic data.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CAL = ROOT / "calibration" / "nasser"
# repo-local copies of the NRI bathymetry grids (portable, reproducible)
SRC = ROOT / "calibration" / "nasser" / "bathy_grids"
CELL_KM2 = 0.25          # 500 m x 500 m
FSL_M = 182.0
GROSS_CAPACITY_KM3 = 162.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def hypso(grid, levels):
    bed = grid[np.isfinite(grid)]
    area, vol = [], []
    for H in levels:
        wet = bed[bed <= H]
        area.append(wet.size * CELL_KM2)
        vol.append((H - wet).sum() * CELL_KM2 / 1000.0)   # km3
    return np.array(area), np.array(vol)


def main():
    g63 = np.load(SRC / "grid_1963.npy")
    g13 = np.load(SRC / "grid_2013.npy")
    levels = np.round(np.arange(120.0, 183.5, 0.5), 1)
    a63, v63 = hypso(g63, levels)
    a13, v13 = hypso(g13, levels)

    curve = pd.DataFrame({
        "level_m": levels,
        "area_km2_2013": np.round(a13, 2), "volume_km3_2013": np.round(v13, 3),
        "area_km2_1963": np.round(a63, 2), "volume_km3_1963": np.round(v63, 3),
        "storage_loss_km3": np.round(v63 - v13, 3),      # sediment-driven capacity loss
    })
    curve.to_csv(CAL / "hypsometry_v2_bathymetric.csv", index=False)

    # cross-validation vs v1 (altimetry x JRC), operational overlap
    v1 = pd.read_csv(CAL / "hypsometry_v1.csv")
    xval = []
    for H in [172, 175, 178, 181]:
        a_v1 = float(np.interp(H, v1.level_m, v1.area_km2))
        a_b = float(np.interp(H, levels, a13))
        xval.append({"level_m": H, "area_v1_km2": round(a_v1), "area_bathy2013_km2": round(a_b),
                     "ratio_bathy_over_v1": round(a_b / a_v1, 3)})

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {
        "version": "nasser_hypsometry_v2_bathymetric",
        "built_utc": pd.Timestamp.now("UTC").isoformat(),
        "git_commit": commit,
        "method": "DEM-style hypsometry from 500 m bathymetric bed-grids "
                  "(area=count(bed<=H)*cell; volume=sum(H-bed)*cell)",
        "source_grids": {
            "dir": str(SRC),
            "grid_1963.npy": {"sha256_16": sha(SRC / "grid_1963.npy"), "epoch": "pre-impoundment"},
            "grid_2013.npy": {"sha256_16": sha(SRC / "grid_2013.npy"), "epoch": "post-50yr survey"},
            "crs": "EPSG:32636", "grid_res_m": 500,
            "provenance": "Nile Research Institute contour surveys -> NRI bathymetry pipeline",
        },
        "primary_curve": "2013 (current bathymetry) = area_km2_2013 / volume_km3_2013",
        "cross_validation_vs_v1": xval,
        "known_biases": {
            "volume": "lower bound; deep thalweg under lowest contour is flattened "
                      f"(V(183)~{v13[np.isclose(levels,183)][0]:.0f} vs gross ~{GROSS_CAPACITY_KM3} km3)",
            "area": "over-counts above ~180 m (marginal land cells in interpolation mask)",
        },
        "sedimentation": {
            "storage_loss_at_175m_km3": round(float(np.interp(175, levels, v63) - np.interp(175, levels, v13)), 2),
            "area_loss_at_175m_km2": round(float(np.interp(175, levels, a63) - np.interp(175, levels, a13)), 1),
            "note": "1963 grid has its own footprint/interpolation uncertainty; treat "
                    "absolute loss as indicative, spatial pattern (isopach) as robust",
        },
    }
    (CAL / "hypsometry_v2_metadata.yaml").write_text(_yaml(meta))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        ax[0].plot(a13, levels, "b-", label="2013 (current)")
        ax[0].plot(a63, levels, "g--", label="1963 (pre-dam)")
        ax[0].plot(v1.area_km2, v1.level_m, "r:", lw=2, label="v1 (altimetry×JRC)")
        ax[0].set(xlabel="Area (km²)", ylabel="Level (m a.s.l.)", title="Area–elevation")
        ax[0].legend()
        ax[1].plot(v13, levels, "b-", label="2013")
        ax[1].plot(v63, levels, "g--", label="1963")
        ax[1].axvline(GROSS_CAPACITY_KM3, color="grey", ls=":", label=f"gross {GROSS_CAPACITY_KM3}")
        ax[1].set(xlabel="Volume (km³)", ylabel="Level (m a.s.l.)", title="Storage–elevation")
        ax[1].legend()
        ax[2].plot(curve.storage_loss_km3, levels, "m-")
        ax[2].set(xlabel="Storage loss 1963→2013 (km³)", ylabel="Level (m a.s.l.)",
                  title="Sedimentation (capacity loss)")
        fig.suptitle("Lake Nasser/Nubia bathymetric hypsometry v2  (surveys 1963 & 2013)")
        fig.tight_layout()
        fig.savefig(CAL / "hypsometry_v2_bathymetric.png", dpi=130)
    except Exception as e:
        print("plot skipped:", e)

    print("=== bathymetric curve v2 (selected) ===")
    print(curve[curve.level_m.isin([147, 160, 170, 175, 180, 183])].to_string(index=False))
    print("\n=== cross-validation vs v1 (area) ===")
    for x in xval:
        print(f"  H={x['level_m']}m  bathy={x['area_bathy2013_km2']} v1={x['area_v1_km2']} km2  "
              f"ratio={x['ratio_bathy_over_v1']}")
    print(f"\nsediment storage loss @175m: {meta['sedimentation']['storage_loss_at_175m_km3']} km3")
    print("wrote calibration/nasser/hypsometry_v2_bathymetric.{csv,png}, hypsometry_v2_metadata.yaml")


def _yaml(d, indent=0):
    out, pad = [], "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(f"{pad}{k}:"); out.append(_yaml(v, indent + 1))
        elif isinstance(v, list):
            out.append(f"{pad}{k}:")
            for item in v:
                out.append(f"{pad}  - {json.dumps(item)}")
        else:
            out.append(f"{pad}{k}: {json.dumps(v) if isinstance(v, str) else v}")
    return "\n".join(out)


if __name__ == "__main__":
    main()
