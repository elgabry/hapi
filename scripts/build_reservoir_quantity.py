#!/usr/bin/env python
"""Generalized quantity pipeline (v1 storage curve) for any reservoir in reservoirs.yaml.

For each requested reservoir:
  1. JRC GSW MonthlyHistory water area over its bbox (sequential, retry).
  2. Pair monthly area with monthly-mean DAHITI altimetry level.
  3. Empirical A(H) (robust weighted quadratic) -> FSL-anchored volume V(H)
     (anchor = gross_capacity_km3 at fsl_m).  == the Nasser v1 method.

Writes calibration/<res>/{jrc_monthly_area.csv, hypsometry_v1.csv, metadata.yaml}.
Real observations only; months without both a real level and a well-observed
JRC area are dropped, never imputed.

Usage: python scripts/build_reservoir_quantity.py ROSEIRES MEROWE
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import reservoirs_path  # noqa: E402

COVERAGE_MIN, MIN_OBS_PER_BIN = 0.85, 3
ALTI = {"ROSEIRES": "dahiti_roseires_216.csv", "MEROWE": "dahiti_merowe_pool_vs23350.csv",
        "JEBEL_AULIA": "dahiti_jebel_aulia_48956.csv", "VICTORIA": "dahiti_victoria_2.csv",
        "SENNAR": "dahiti_sennar_17764.csv", "TANA": "dahiti_tana_110.csv",
        # Rufiji basin (INWO-Rufiji deployment)
        "MTERA": "dahiti_mtera_10519.csv", "KIDATU": "dahiti_kidatu_16571.csv",
        "JULIUS_NYERERE": "dahiti_julius_nyerere_23969.csv"}


def alti_csv(res):
    """Resolve the reservoir's DAHITI level CSV: the hardcoded map first (back-
    compat), else the active update_registry.yaml station -> source_file. This
    makes the builder basin-agnostic for the continental Hapi basins without
    re-listing every reservoir here."""
    if res in ALTI:
        return ROOT / "data" / "altimetry" / ALTI[res]
    registry = yaml.safe_load((ROOT / "config" / "update_registry.yaml").read_text())
    stations = (registry.get("datasets") or registry)["dahiti_altimetry"].get("stations") or ()
    for station in stations:
        if station.get("reservoir_id") == res:
            return ROOT / station["source_file"]
    raise KeyError(f"no DAHITI altimetry source_file for {res} (ALTI dict or update_registry.yaml)")


def jrc_area(bbox, log, scale=None):
    """Monthly JRC GSW water area over the AOI.

    Aggregated SERVER-SIDE in 5-year windows (one reduce mapped over the window,
    pulled with aggregate_array) instead of ~450 per-image getInfo round-trips --
    so continental-scale lakes (Kariba, Volta, Malawi) are tractable. Scale
    auto-coarsens with AOI area (small Nile/Rufiji boxes still resolve to 100 m,
    so existing curves are unchanged)."""
    roi = ee.Geometry.Rectangle(bbox)
    px = ee.Image.pixelArea()
    if scale is None:
        deg2 = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        scale = 100 if deg2 < 1.0 else (200 if deg2 < 4.0 else 300)

    def per(img):
        two = img.eq(2).rename("w").addBands(img.gte(1).rename("v")).multiply(px)
        r = two.reduceRegion(ee.Reducer.sum(), roi, scale, maxPixels=1e13, bestEffort=True)
        return ee.Feature(None, {"t": img.get("system:time_start"),
                                 "w": r.get("w"), "v": r.get("v")})

    base = ee.ImageCollection("JRC/GSW1_4/MonthlyHistory")
    rows = []
    for y0 in range(1984, 2022, 5):
        win = base.filterDate(f"{y0}-01-01", f"{min(y0 + 5, 2022)}-01-01")
        fc = ee.FeatureCollection(win.map(per))
        ts = ws = vs = []
        for attempt in range(5):
            try:
                ts = fc.aggregate_array("t").getInfo()
                ws = fc.aggregate_array("w").getInfo()
                vs = fc.aggregate_array("v").getInfo()
                break
            except Exception as e:
                if attempt == 4:
                    print(f"    SKIP {y0}-{y0 + 5} {str(e)[:60]}", flush=True)
                else:
                    time.sleep(2.0 * (attempt + 1))
        for tt, ww, vv in zip(ts, ws, vs):
            if tt is None:
                continue
            rows.append({"date": pd.to_datetime(tt, unit="ms"),
                         "area_km2": (ww or 0) / 1e6, "valid_km2": (vv or 0) / 1e6})
        print(f"    jrc {log} {y0}-{y0 + 5}: {len(ts)} months (scale {scale} m)", flush=True)
    df = pd.DataFrame(rows).dropna(subset=["area_km2"]).sort_values("date").reset_index(drop=True)
    df["coverage"] = df["valid_km2"] / df["valid_km2"].max() if len(df) else 0.0
    return df


def build_v1(res, cfg, out, area_source="jrc"):
    fsl, gross = cfg["hypsometry"]["fsl_m"], cfg["hypsometry"]["gross_capacity_km3"]
    if area_source == "s2":
        # Committed Sentinel-2 monthly water area (build_water_quality.py).
        # Needed when the altimetry record starts after the JRC GSW monthly
        # record ends (2021-12) -- e.g. Jebel Aulia's 2023+ DAHITI target,
        # where JRC x DAHITI has ZERO overlapping months.
        area = pd.read_csv(ROOT / "data" / "water_quality" / f"{res}_s2_monthly.csv",
                           parse_dates=["date"])
        area = area[area.n_scenes > 0].rename(columns={"water_km2": "area_km2"})
    else:
        area = pd.read_csv(out / "jrc_monthly_area.csv", parse_dates=["date"])
        area = area[area.coverage >= COVERAGE_MIN].copy()
    area["ym"] = area.date.dt.to_period("M")
    am = area.groupby("ym").area_km2.mean().reset_index()
    lv = pd.read_csv(alti_csv(res), parse_dates=["date"])
    lv["ym"] = lv.date.dt.to_period("M")
    lm = lv.groupby("ym").level_m.mean().reset_index()
    pairs = lm.merge(am, on="ym").dropna().sort_values("level_m").reset_index(drop=True)
    if len(pairs) < 15:
        print(f"  {res}: only {len(pairs)} paired months -- v1 skipped"); return None
    pairs[["ym", "level_m", "area_km2"]].astype({"ym": str}).to_csv(out / "hypsometry_v1_pairs.csv", index=False)

    lo, hi = np.floor(pairs.level_m.min()), np.ceil(pairs.level_m.max())
    edges = np.arange(lo, hi + 0.5, 0.5)
    pairs["bin"] = pd.cut(pairs.level_m, edges)
    b = pairs.groupby("bin", observed=True).agg(level_m=("level_m", "median"),
        area_km2=("area_km2", "median"), n=("area_km2", "size")).dropna()
    b = b[b.n >= MIN_OBS_PER_BIN].reset_index(drop=True)
    if len(b) < 4:
        print(f"  {res}: only {len(b)} level bins -- v1 skipped"); return None
    coef = np.polyfit(b.level_m, b.area_km2, 2, w=b.n.values.astype(float))
    grid = np.round(np.arange(b.level_m.min(), min(hi, fsl) + 0.1, 0.1), 1)
    afit = np.maximum.accumulate(np.polyval(coef, grid))
    pred = np.polyval(coef, b.level_m)
    r2 = 1 - np.sum((b.area_km2 - pred) ** 2) / np.sum((b.area_km2 - b.area_km2.mean()) ** 2)
    # FSL-anchored volume
    v_top_to_fsl = (fsl - grid[-1]) * afit[-1] / 1000.0
    volrel = np.concatenate([[0], np.cumsum((afit[1:] + afit[:-1]) / 2 * np.diff(grid))]) / 1000.0
    vol = volrel + (gross - volrel[-1] - v_top_to_fsl)
    curve = pd.DataFrame({"level_m": grid, "area_km2": np.round(afit, 1), "volume_km3": np.round(vol, 3)})
    curve.to_csv(out / "hypsometry_v1.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    area_label = ("Sentinel-2 MNDWI monthly area" if area_source == "s2" else "JRC area")
    meta = {"version": f"{res.lower()}_hypsometry_v1", "built_utc": pd.Timestamp.now("UTC").isoformat(),
            "git_commit": commit, "area_source": area_source,
            "method": f"{area_label} x DAHITI altimetry; robust weighted quadratic A(H); "
            "FSL-anchored volume", "n_paired_months": int(len(pairs)), "n_level_bins": int(len(b)),
            "level_range_m": [float(pairs.level_m.min()), float(pairs.level_m.max())],
            "fsl_m": fsl, "gross_capacity_km3": gross, "fit_A_of_H_r2": round(float(r2), 4)}
    (out / "metadata.yaml").write_text(json.dumps(meta, indent=2))
    print(f"  {res}: v1 built -- {len(pairs)} pairs, A(H) R2={r2:.3f}, "
          f"level {pairs.level_m.min():.1f}-{pairs.level_m.max():.1f} m, "
          f"V(fsl)={np.interp(fsl, grid, vol):.1f} km3 (gross {gross})", flush=True)
    return curve


def main(reservoirs, area_source="jrc"):
    cfg = yaml.safe_load(open(reservoirs_path()))["reservoirs"]
    for res in reservoirs:
        out = ROOT / "calibration" / res.lower()
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== {res} (area source: {area_source}) ===", flush=True)
        if area_source == "jrc":
            ee.Initialize()
            df = jrc_area(cfg[res]["bbox"], res)
            df.to_csv(out / "jrc_monthly_area.csv", index=False)
            print(f"  JRC: {len(df)} months, area {df.area_km2.min():.1f}-{df.area_km2.max():.1f} km2, "
                  f"coverage>0.85: {int((df.coverage > 0.85).sum())}", flush=True)
        build_v1(res, cfg[res], out, area_source=area_source)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    source = "s2" if "--area-source=s2" in sys.argv else "jrc"
    main(argv or ["ROSEIRES", "MEROWE"], area_source=source)
