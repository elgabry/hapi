#!/usr/bin/env python3
"""
Data-driven hypsometric calibration for GERD (audit Phase 3, §4.3.6-4.3.8).

Builds a versioned storage-curve artifact from:
1. Merged multi-mission altimetry (DAHITI + any of G-REALM / Hydroweb /
   ICESat-2 present under data/altimetry/) — the consensus water level.
2. The pipeline's own detected areas (from the scored baseline run CSV),
   QC-gated against single-sensor collapses.

Two distinct relationships are calibrated (they differ because sensors
under-detect area in narrow arms):
- area_detected_km2(h): what the sensors measure at level h — used for
  level INVERSION. Fit from the altimetry x area pairs.
- area_dem_km2(h) and volume_km3(h): geometric hypsometry from the
  pre-dam SRTM DEM (Feb 2000, i.e. the reservoir bed) — used for STORAGE.

Outputs (calibration/):
- hypsometry_v<N>.csv           the curve artifact loaded by the pipeline
- hypsometry_v<N>_pairs.csv     every calibration pair with QC flags
- metadata.yaml                 provenance + scores, one section per version

Usage:
    python scripts/calibrate_storage_curve.py [--no-gee] [--qc-ratio 0.6]
"""

import argparse
import glob
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from src.altimetry import load_all_available, merge_series
from src.analysis.corrected_water_level import (
    CorrectedStorageCurve, build_calibrated_storage_curve, CalibrationError
)

CAL_DIR = PROJECT_ROOT / "calibration"
GRID_MIN, GRID_MAX, GRID_STEP = 500.0, 645.0, 1.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--baseline-csv",
                   default="data/output_corrected/gerd_timeseries_corrected.csv",
                   help="Pipeline run providing detected areas")
    p.add_argument("--qc-ratio", type=float, default=0.6,
                   help="Reject months where min(sensor areas)/max < this "
                        "(single-sensor collapse; default 0.6)")
    p.add_argument("--bin-width", type=float, default=5.0,
                   help="Elevation bin width in m for the monotone fit")
    p.add_argument("--no-gee", action="store_true",
                   help="Skip the DEM hypsometry (reuse volume leg from the "
                        "previous artifact version)")
    p.add_argument("--version", type=int, default=None,
                   help="Artifact version number (default: next available)")
    return p.parse_args()


def next_version() -> int:
    versions = [int(m.group(1)) for f in glob.glob(str(CAL_DIR / "hypsometry_v*.csv"))
                if (m := re.match(r"hypsometry_v(\d+)\.csv$", os.path.basename(f)))]
    return max(versions, default=0) + 1


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            text=True).strip()
    except Exception:
        return "unknown"


def build_pairs(consensus: pd.DataFrame, baseline_csv: str, qc_ratio: float
                ) -> pd.DataFrame:
    """Pair monthly consensus levels with the pipeline's detected areas."""
    df = pd.read_csv(baseline_csv, parse_dates=["date"])
    df["_ym"] = df["date"].dt.to_period("M")
    con = consensus.copy()
    con["_ym"] = con["date"].dt.to_period("M")

    pairs = df.merge(
        con[["_ym", "level_m", "sigma_m", "n_obs", "n_sources", "sources"]],
        on="_ym", how="inner",
    ).rename(columns={"level_m": "level_consensus_m"})

    # QC gates, each recorded so rejections are auditable
    pairs["qc_flag"] = "ok"
    pairs.loc[pairs["is_pre_filling"] == True, "qc_flag"] = "pre_filling"  # noqa: E712
    pairs.loc[pairs["raw_area_km2"].isna() | (pairs["raw_area_km2"] < 5.0),
              "qc_flag"] = "no_area"

    both = pairs["sar_area_km2"].notna() & pairs["optical_area_km2"].notna() \
        & (pairs["sar_area_km2"] > 0) & (pairs["optical_area_km2"] > 0)
    ratio = np.minimum(pairs["sar_area_km2"], pairs["optical_area_km2"]) / \
        np.maximum(pairs["sar_area_km2"], pairs["optical_area_km2"])
    pairs["sensor_ratio"] = np.where(both, ratio, np.nan)
    collapse = both & (ratio < qc_ratio) & (pairs["qc_flag"] == "ok")
    pairs.loc[collapse, "qc_flag"] = "sensor_collapse"

    single = ~both & (pairs["qc_flag"] == "ok")
    pairs.loc[single, "qc_flag"] = "single_sensor"  # kept, but flagged

    n = pairs["qc_flag"].value_counts().to_dict()
    print(f"  Pairs: {len(pairs)} total, QC: {n}")
    return pairs


def fit_detected_area_curve(pairs: pd.DataFrame, bin_width: float
                            ) -> tuple:
    """
    Monotone fit of detected area vs consensus elevation.

    Elevation-binned medians -> enforced monotone -> PCHIP -> dense grid.
    Below the observed range the legacy v1 curve shape is spliced in,
    scaled to match at the junction; above it the last PCHIP slope extends
    the curve to GRID_MAX. Returns (grid, area_fit, fit_report).
    """
    ok = pairs[pairs["qc_flag"].isin(["ok", "single_sensor"])]
    lv = ok["level_consensus_m"].values
    ar = ok["raw_area_km2"].values

    bins = np.arange(np.floor(lv.min()), np.ceil(lv.max()) + bin_width, bin_width)
    idx = np.digitize(lv, bins)
    centers, medians, counts = [], [], []
    for b in np.unique(idx):
        sel = idx == b
        centers.append(float(np.median(lv[sel])))
        medians.append(float(np.median(ar[sel])))
        counts.append(int(sel.sum()))

    centers = np.array(centers)
    medians = np.array(medians)
    order = np.argsort(centers)
    centers, medians = centers[order], medians[order]

    # Enforce strictly increasing areas (cummax + epsilon to break ties)
    medians = np.maximum.accumulate(medians)
    for i in range(1, len(medians)):
        if medians[i] <= medians[i - 1]:
            medians[i] = medians[i - 1] + 0.1

    pchip = PchipInterpolator(centers, medians, extrapolate=False)

    grid = np.arange(GRID_MIN, GRID_MAX + GRID_STEP, GRID_STEP)
    area = np.full_like(grid, np.nan)
    inside = (grid >= centers[0]) & (grid <= centers[-1])
    area[inside] = pchip(grid[inside])

    # Splice v1 shape below the observed range, scaled to match at junction
    v1 = build_calibrated_storage_curve(version="v1")
    junction = float(centers[0])
    v1_at_junction = float(v1.get_area_from_elevation(junction))
    scale = float(pchip(junction)) / v1_at_junction if v1_at_junction > 0 else 1.0
    below = grid < centers[0]
    area[below] = np.array(
        [v1.get_area_from_elevation(h) for h in grid[below]]) * scale

    # Extend above the observed range with the last PCHIP slope
    above = grid > centers[-1]
    if above.any():
        slope = float(pchip.derivative()(centers[-1]))
        slope = max(slope, 1.0)  # keep strictly increasing
        area[above] = medians[-1] + slope * (grid[above] - centers[-1])

    area = np.maximum.accumulate(area)
    for i in range(1, len(area)):
        if area[i] <= area[i - 1]:
            area[i] = area[i - 1] + 0.01

    report = {
        "n_pairs_used": int(len(ok)),
        "observed_level_range_m": [float(lv.min()), float(lv.max())],
        "bin_width_m": bin_width,
        "n_bins": len(centers),
        "splice_below_m": junction,
        "splice_scale_vs_v1": round(scale, 4),
        "extrapolated_above_m": float(centers[-1]),
    }
    return grid, area, report


def dem_hypsometry_via_gee() -> tuple:
    """
    Geometric area(h) from the pre-dam SRTM DEM in ONE reduceRegion call:
    grouped sum of pixelArea by integer elevation, then cumulative area and
    trapezoidal volume. Returns (grid, area_dem_km2, volume_km3).
    """
    import ee
    from config.settings import get_config
    from src.dem.processing import initialize_ee

    config = get_config()
    initialize_ee(config.gee.project_id)
    roi = ee.Geometry.Rectangle([config.roi.lon_min, config.roi.lat_min,
                                 config.roi.lon_max, config.roi.lat_max])
    dem = ee.Image(config.dem.srtm_dataset).select("elevation").clip(roi)
    banded = ee.Image.pixelArea().addBands(
        dem.max(int(GRID_MIN)).min(int(GRID_MAX)).int().rename("elev"))

    print("  Querying DEM hypsometry (single grouped reduce)...")
    grouped = banded.reduceRegion(
        reducer=ee.Reducer.sum().group(groupField=1, groupName="elev"),
        geometry=roi, scale=config.gee.scale,
        maxPixels=config.gee.max_pixels,
    ).get("groups").getInfo()

    area_by_elev = {g["elev"]: g["sum"] / 1e6 for g in grouped}  # km²
    grid = np.arange(GRID_MIN, GRID_MAX + GRID_STEP, GRID_STEP)
    # Cumulative: area flooded at level h = sum of bins <= h.
    # The GRID_MIN bin absorbs all terrain below it (dem.max clamp), which
    # would wrongly count sub-500m area; but SRTM min here is ~478m within
    # the gorge — real flooded terrain — so it stays included.
    incr = np.array([area_by_elev.get(int(h), 0.0) for h in grid])
    area_dem = np.cumsum(incr)

    volume = np.zeros_like(grid)
    for i in range(1, len(grid)):
        volume[i] = volume[i - 1] + (area_dem[i] + area_dem[i - 1]) / 2 \
            * (grid[i] - grid[i - 1]) / 1000.0
    return grid, area_dem, volume


def volume_from_previous_artifact(grid: np.ndarray) -> tuple:
    """--no-gee fallback: carry the volume leg over from the latest artifact."""
    prev = build_calibrated_storage_curve()  # latest available
    area_dem = np.array([np.nan] * len(grid))
    volume = np.array([prev.get_volume_from_elevation(h) for h in grid])
    return area_dem, volume


def leave_one_year_out_cv(pairs: pd.DataFrame, bin_width: float) -> dict:
    """LOYO cross-validation of the inversion curve."""
    ok = pairs[pairs["qc_flag"].isin(["ok", "single_sensor"])].copy()
    ok["year"] = ok["date"].dt.year if np.issubdtype(ok["date"].dtype, np.datetime64) \
        else pd.to_datetime(ok["date"]).dt.year
    errors = {}
    for year in sorted(ok["year"].unique()):
        train, test = ok[ok["year"] != year], ok[ok["year"] == year]
        if len(train) < 8 or len(test) == 0:
            continue
        grid, area, _ = fit_detected_area_curve(train, bin_width)
        inv = PchipInterpolator(area, grid, extrapolate=True)
        pred = inv(test["raw_area_km2"].values)
        errors[int(year)] = (pred - test["level_consensus_m"].values).tolist()

    pooled = np.concatenate([np.array(v) for v in errors.values()])
    return {
        "pooled": {
            "n": int(len(pooled)),
            "rmse_m": round(float(np.sqrt(np.mean(pooled ** 2))), 2),
            "mae_m": round(float(np.mean(np.abs(pooled))), 2),
            "bias_m": round(float(np.mean(pooled)), 2),
        },
        "per_year": {y: {"n": len(v),
                         "rmse_m": round(float(np.sqrt(np.mean(np.array(v) ** 2))), 2)}
                     for y, v in errors.items()},
    }


def score_curve(curve: CorrectedStorageCurve, pairs: pd.DataFrame) -> dict:
    """Score a curve's inversion against the consensus levels."""
    ok = pairs[pairs["qc_flag"].isin(["ok", "single_sensor"])]
    pred = np.array([curve.get_elevation_from_area(a) for a in ok["raw_area_km2"]])
    err = pred - ok["level_consensus_m"].values
    return {"n": int(len(err)),
            "rmse_m": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "mae_m": round(float(np.mean(np.abs(err))), 2),
            "bias_m": round(float(np.mean(err)), 2)}


def write_metadata(version: str, sections: dict):
    """Append a version section to calibration/metadata.yaml."""
    try:
        import yaml
        text = yaml.safe_dump({version: sections}, sort_keys=False,
                              default_flow_style=False)
    except ImportError:
        import json
        text = f"{version}: " + json.dumps(sections, indent=2) + "\n"
    path = CAL_DIR / "metadata.yaml"
    with open(path, "a") as f:
        f.write(f"# --- appended {datetime.now(timezone.utc).isoformat()} ---\n")
        f.write(text + "\n")
    print(f"  Metadata appended to {path}")


def main():
    args = parse_args()
    version_n = args.version or next_version()
    version = f"v{version_n}"
    print("=" * 70)
    print(f"GERD hypsometric calibration -> {version}")
    print("=" * 70)

    # 1. Merge altimetry
    print("\n[1/5] Loading altimetry sources...")
    sources = load_all_available(str(PROJECT_ROOT))
    if "DAHITI" not in sources:
        raise CalibrationError("DAHITI source is required as the reference frame")
    consensus, merge_report = merge_series(sources, reference_name="DAHITI")
    merged_path = PROJECT_ROOT / "data" / "altimetry" / "gerd_level_merged.csv"
    consensus.to_csv(merged_path, index=False)
    print(f"  Consensus series: {len(consensus)} months -> {merged_path}")

    # 2. Pair with detected areas
    print("\n[2/5] Pairing with detected areas...")
    if not os.path.exists(args.baseline_csv):
        raise CalibrationError(
            f"Baseline areas not found: {args.baseline_csv} — run "
            "scripts/run_monitoring_corrected.py first")
    fusion_methods = pd.read_csv(args.baseline_csv)["fusion_method"].dropna().unique()
    pairs = build_pairs(consensus, args.baseline_csv, args.qc_ratio)

    # 3. Fit inversion curve
    print("\n[3/5] Fitting detected-area inversion curve...")
    grid, area_fit, fit_report = fit_detected_area_curve(pairs, args.bin_width)

    # 4. Volume leg
    print("\n[4/5] Computing volume leg...")
    fsl_i = int(np.argmin(np.abs(grid - 640.0)))
    if args.no_gee:
        area_dem, volume = volume_from_previous_artifact(grid)
        volume_source = "carried over from previous artifact (--no-gee)"
        volume_raw_fsl = float(volume[fsl_i])
    else:
        _, area_dem, volume = dem_hypsometry_via_gee()
        # The elevation-band DEM hypsometry includes hydraulically
        # disconnected terrain, inflating the integral (+~27% at FSL).
        # Keep the DEM-derived SHAPE but anchor the magnitude to the design
        # capacity (74 km³ at 640 m) until a connectivity-constrained
        # hypsometry replaces it (see metadata caveat).
        volume_raw_fsl = float(volume[fsl_i])
        anchor = 74.0 / volume_raw_fsl
        volume = volume * anchor
        volume_source = (
            "SRTM (pre-dam, Feb 2000) grouped-histogram hypsometry, volume "
            f"shape scaled by {anchor:.4f} to the 74 km³ design capacity "
            f"anchor (raw integral was {volume_raw_fsl:.1f} km³)")
    print(f"  Area at 640m: detected-fit {area_fit[fsl_i]:.0f} km², "
          f"DEM {area_dem[fsl_i]:.0f} km² (design 1874 km²)")
    print(f"  Volume at 640m: {volume[fsl_i]:.1f} km³ (design 74 km³)")

    # 5. Validation
    print("\n[5/5] Cross-validation and scoring...")
    cv = leave_one_year_out_cv(pairs, args.bin_width)
    curve_new = CorrectedStorageCurve.from_arrays_with_inverse(grid, area_fit, volume)
    score_new = score_curve(curve_new, pairs)

    # Curve-intrinsic sigma (audit E9): LOYO RMSE minus the area-noise term
    # implied by sensor disagreement, in quadrature. Read back by the
    # artifact loader for per-month uncertainty propagation.
    ok = pairs[pairs["qc_flag"].isin(["ok", "single_sensor"])].dropna(
        subset=["sar_area_km2", "optical_area_km2"])
    terms = []
    for _, r in ok.iterrows():
        slope = (curve_new.get_area_from_elevation(r.level_consensus_m + 1)
                 - curve_new.get_area_from_elevation(r.level_consensus_m - 1)) / 2
        if slope > 0:
            terms.append(abs(r.sar_area_km2 - r.optical_area_km2) / 2 / slope)
    med_area_term = float(np.median(terms)) if terms else 0.0
    curve_sigma = float(np.sqrt(max(
        0.0, cv["pooled"]["rmse_m"] ** 2 - med_area_term ** 2)))
    print(f"  curve_sigma_m: {curve_sigma:.2f} "
          f"(LOYO {cv['pooled']['rmse_m']:.2f}, area term {med_area_term:.2f})")
    score_v1 = score_curve(build_calibrated_storage_curve(version="v1"), pairs)
    print(f"  {version} fit score : {score_new}")
    print(f"  v1 (legacy) score : {score_v1}")
    print(f"  LOYO CV pooled    : {cv['pooled']}")

    # Write artifacts
    out = CAL_DIR / f"hypsometry_{version}.csv"
    header = (
        f"# GERD hypsometry {version} — generated {datetime.now(timezone.utc).isoformat()}\n"
        f"# git={git_commit_hash()} pairs={fit_report['n_pairs_used']} "
        f"fusion={list(fusion_methods)} volume={volume_source}\n"
        f"# area_detected_km2: sensor-detected area at level (LEVEL INVERSION)\n"
        f"# area_dem_km2/volume_km3: geometric hypsometry (STORAGE)\n"
        f"# curve_sigma_m: {curve_sigma:.2f} "
        f"(LOYO {cv['pooled']['rmse_m']:.2f}, area term {med_area_term:.2f})\n"
    )
    body = pd.DataFrame({
        "elevation_m": grid.round(1),
        "area_detected_km2": area_fit.round(2),
        "area_dem_km2": np.round(area_dem, 2),
        "volume_km3": volume.round(4),
    })
    with open(out, "w") as f:
        f.write(header)
        body.to_csv(f, index=False)
    print(f"\n  Artifact -> {out}")

    pairs_out = CAL_DIR / f"hypsometry_{version}_pairs.csv"
    pairs.drop(columns=["_ym"], errors="ignore").to_csv(pairs_out, index=False)
    print(f"  Pairs    -> {pairs_out}")

    write_metadata(version, {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "baseline_csv": args.baseline_csv,
        "fusion_method": list(map(str, fusion_methods)),
        "altimetry_merge": merge_report,
        "fit": fit_report,
        "qc": {"ratio_threshold": args.qc_ratio,
               "counts": pairs["qc_flag"].value_counts().to_dict()},
        "volume_leg": {"source": volume_source,
                       "fsl_volume_km3": round(float(volume[fsl_i]), 2),
                       "fsl_volume_raw_dem_km3": round(volume_raw_fsl, 2),
                       "caveats": [
                           "SRTM(EGM96) vs DAHITI frame offset assumed 0; "
                           "see audit §4.3.8",
                           "elevation-band DEM areas include disconnected "
                           "terrain; volume anchored to design capacity — "
                           "replace with connectivity-constrained hypsometry"
                       ]},
        "scores": {"fit": score_new, "legacy_v1_same_pairs": score_v1,
                   "loyo_cv": cv,
                   "curve_sigma_m": round(curve_sigma, 2),
                   "median_area_noise_term_m": round(med_area_term, 2)},
        "notes": "FSL design area (1874 km²) deliberately NOT used as an "
                 "anchor for area_detected: baseline diagnosis showed sensors "
                 "read ~20% below geometric area at high levels; the design "
                 "point belongs to the geometric (DEM) leg.",
    })

    print("\nDone. The pipeline will pick this up automatically "
          f"(--storage-curve calibrated loads the latest version, now {version}).")


if __name__ == "__main__":
    main()
