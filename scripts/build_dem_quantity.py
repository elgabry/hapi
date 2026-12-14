#!/usr/bin/env python
"""DEM-hypsometric quantity (GERD methodology) for altimetry-poor reservoirs.

For a reservoir whose pool level cannot be observed by altimetry (e.g. Julius
Nyerere, whose only DAHITI VS is river stage), this derives level and volume
the way the corrected GERD engine does — WITHOUT a gauge:

  1. DEM storage curve: an SRTM histogram within the reservoir's observed water
     footprint gives area(elevation) = pre-dam bed pixels <= elevation; volume
     by trapezoidal integration, FSL-anchored to the design gross capacity
     (platform convention; the geometric SRTM volume is reported too and runs
     LOW because SRTM images the year-2000 water surface, not bathymetry — the
     documented DEM-vs-calibrated caveat).
  2. Water detection: the committed Sentinel-2 optical (water_quality.water_km2)
     and Sentinel-1 SAR (water_area_sar.water_km2) monthly areas, fused by the
     GERD 'minimum' rule (conservative; reduces optical/SAR overestimation).
  3. Hypsometric inversion: fused area -> elevation -> volume via the DEM curve.
     Areas above the FSL-pool saturate at FSL (reservoir full / spilling).

Writes calibration/<res>/hypsometry_dem_v1.csv (+ metadata), ingests the curve
into hypsometry_curve, and writes reservoir_kinematics rows with
estimate_method='DEM_HYPSOMETRIC_AREA'. Env-selected DB/registry via core.basin.

Usage:
  INWO_DB=data/inwo_rufiji.sqlite INWO_RESERVOIRS=config/reservoirs_rufiji.yaml \
      python scripts/build_dem_quantity.py JULIUS_NYERERE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import db_path, reservoirs_path  # noqa: E402
from core.analytics.hydrology_kinematics import (  # noqa: E402
    calculate_percent_filled,
    net_flow_cms,
)

PROCESSING_VERSION = "inwo-dem-hypsometric-1.0.0"
SCALE = 120
CURVE_FLOOR_BELOW_FSL = 54.0     # curve spans FSL-54 .. FSL (m)


def build_dem_curve(bbox, fsl: float, gross: float, footprint_period: tuple[str, str],
                    observed_fsl_area: float | None = None, dem: str = "srtm"
                    ) -> tuple[pd.DataFrame, float, float, dict]:
    """DEM area(elevation) within the SAR pool footprint; FSL-anchored volume.

    ``observed_fsl_area`` (the sensor full-pool area) rescales the DEM area axis
    onto the observatory's S2/S1 area products, so inverting an observed area
    lands within [floor, FSL] instead of overshooting — the area-side anchor
    analogous to FSL-anchoring the volume, needed because the DEM footprint
    detector and the S2/S1 products measure area on slightly different scales.

    ``dem``: 'srtm' (Feb-2000 epoch, EGM96) or 'glo30' (Copernicus DEM
    GLO30_2024_1 mosaic; TanDEM-X 2011-2015 epoch, EGM2008, <4 m LE90 — still
    pre-impoundment for GERD/JNR). Water-flattened pixels (GLO-30 WBM; the
    pre-dam river surface) are KEPT, same convention as SRTM's flattened
    year-2000 surface, so the two curves stay comparable; their fraction and
    the mean provider height error (HEM) are returned as diagnostics. The
    constant EGM2008-EGM96 geoid difference (dm-level here) translates the
    elevation axis only and is absorbed by the FSL/area anchoring convention.
    """
    aoi = ee.Geometry.Rectangle(bbox)
    diag: dict = {"dem": dem}
    if dem == "glo30":
        glo = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1")
        dem_img = glo.select("DEM").mosaic().rename("elevation")
        wbm = glo.select("WBM").mosaic()
        hem = glo.select("HEM").mosaic()
    else:
        dem_img = ee.Image("USGS/SRTMGL1_003").select("elevation")
        wbm = hem = None
    start, end = footprint_period
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi)
          .filterDate(start, end)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .select("VV"))
    # pool footprint: SAR water in the impounded valley (bed <= FSL+3); the
    # histogram of pre-dam bed elevation within it IS the hypsometry.
    water = s1.median().lt(-15).And(dem_img.lte(fsl + 3))
    bed = dem_img.updateMask(water)
    if wbm is not None:
        stats = (wbm.gt(0).rename("wbm").addBands(hem.rename("hem"))
                 .updateMask(water).reduceRegion(
                     ee.Reducer.mean(), aoi, SCALE, maxPixels=1e13,
                     bestEffort=True).getInfo())
        diag["wbm_flattened_fraction"] = (round(float(stats["wbm"]), 4)
                                          if stats.get("wbm") is not None else None)
        diag["hem_mean_height_error_m"] = (round(float(stats["hem"]), 3)
                                           if stats.get("hem") is not None else None)
    floor = fsl - CURVE_FLOOR_BELOW_FSL
    nbins = int(round((fsl + 2 - floor)))            # 1 m bins
    hist = bed.reduceRegion(
        ee.Reducer.fixedHistogram(floor, fsl + 2, nbins),
        aoi, SCALE, maxPixels=1e13, bestEffort=True).get("elevation").getInfo()
    h = np.asarray(hist, dtype=float)
    edges, counts = h[:, 0], h[:, 1]
    px_km2 = (SCALE * SCALE) / 1e6
    elev = edges + (edges[1] - edges[0]) / 2.0
    area = np.cumsum(counts) * px_km2                 # bed <= elev == inundated area
    area_scale = 1.0
    if observed_fsl_area:
        geom_fsl_area = float(np.interp(fsl, elev, area))
        if geom_fsl_area > 0:
            area_scale = observed_fsl_area / geom_fsl_area
            area = area * area_scale
    vol_geom = np.concatenate([[0.0], np.cumsum((area[1:] + area[:-1]) / 2 * np.diff(elev))]) / 1000.0
    # FSL-anchor to design gross capacity (same convention as the v1 curves);
    # the shift is the SRTM bathymetry allowance below the year-2000 surface.
    geometric_fsl = float(np.interp(fsl, elev, vol_geom))
    vol = vol_geom + (gross - geometric_fsl)
    curve = pd.DataFrame({
        "level_m": np.round(elev, 1),
        "area_km2": np.round(area, 2),
        "volume_km3": np.round(vol, 4),
    })
    # keep the monotonic, physically-meaningful span (area increasing)
    curve = curve[curve["area_km2"] > 1.0].reset_index(drop=True)
    return curve, geometric_fsl, area_scale, diag


def fuse_areas(conn: sqlite3.Connection, reservoir_id: str) -> pd.DataFrame:
    """GERD 'minimum' fusion of the committed optical (S2) and SAR (S1) areas."""
    s2 = pd.read_sql(
        "SELECT date, water_km2 AS s2 FROM water_quality "
        "WHERE reservoir_id=? AND water_km2>0", conn, params=[reservoir_id])
    s1 = pd.read_sql(
        "SELECT date, water_km2 AS s1 FROM water_area_sar "
        "WHERE reservoir_id=? AND water_km2>0", conn, params=[reservoir_id])
    both = s2.merge(s1, on="date", how="outer")
    both["fused_area"] = both[["s2", "s1"]].min(axis=1)          # minimum fusion
    both["source"] = np.where(both["s2"].notna() & both["s1"].notna(), "S2 minimum S1",
                              np.where(both["s2"].notna(), "S2 only", "S1 only"))
    both["date"] = pd.to_datetime(both["date"])
    return both.dropna(subset=["fused_area"]).sort_values("date").reset_index(drop=True)


def invert(curve: pd.DataFrame, area: float) -> tuple[float, float, bool]:
    """area -> (elevation, volume, saturated) via the monotone DEM curve."""
    ca, cl, cv = curve["area_km2"].values, curve["level_m"].values, curve["volume_km3"].values
    saturated = area >= ca[-1]
    level = float(np.interp(min(area, ca[-1]), ca, cl))
    volume = float(np.interp(level, cl, cv))
    return level, volume, saturated


def main(reservoir_id: str, footprint_period: tuple[str, str],
         dem: str = "srtm", curve_only: bool = False) -> None:
    ee.Initialize()
    cfg = yaml.safe_load(reservoirs_path().read_text())["reservoirs"][reservoir_id]
    h = cfg["hypsometry"]
    fsl, gross = float(h["fsl_m"]), float(h["gross_capacity_km3"])
    dead = float(h.get("dead_storage_km3") or 0.0)
    suffix = "dem_glo30_v1" if dem == "glo30" else "dem_v1"
    version = f"{reservoir_id.lower()}_hypsometry_{suffix}"
    if dem == "glo30" and not curve_only:
        # the production estimate_method stays on the ratified SRTM curve; the
        # GLO-30 curve is a versioned artifact for comparison/ratification.
        curve_only = True
        print("[dem] glo30 is CURVE-ONLY (kinematics stay on the ratified SRTM "
              "curve until the Advisor ratifies a switch)")

    conn = sqlite3.connect(db_path())
    fused = fuse_areas(conn, reservoir_id)
    # observed full-supply area = high percentile of the post-fill fused area
    # (the reservoir's near-FSL steady state); anchors the DEM area axis.
    post_fill = fused[fused["date"] >= "2024-01-01"]["fused_area"]
    observed_fsl_area = float(np.percentile(post_fill if len(post_fill) else fused["fused_area"], 92))

    dem_label = "GLO-30 (2011-15, EGM2008)" if dem == "glo30" else "SRTM (2000, EGM96)"
    print(f"[dem] {reservoir_id}: building {dem_label} curve (FSL {fsl} m, gross "
          f"{gross} km3; observed FSL area ~{observed_fsl_area:.0f} km2) ...", flush=True)
    curve, geom_fsl, area_scale, diag = build_dem_curve(
        cfg["bbox"], fsl, gross, footprint_period, observed_fsl_area, dem=dem)
    print(f"[dem]   area@FSL={curve.area_km2.iloc[-1]:.0f} km2 (area_scale {area_scale:.3f})  "
          f"geometric V(FSL)={geom_fsl:.1f} km3 -> FSL-anchored to {gross} km3  "
          f"({len(curve)} levels {curve.level_m.min():.0f}-{curve.level_m.max():.0f} m)"
          + (f"  diag={ {k: v for k, v in diag.items() if k != 'dem'} }"
             if dem == "glo30" else ""), flush=True)

    out = ROOT / "calibration" / reservoir_id.lower()
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / f"hypsometry_{suffix}.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    caveat = ("SRTM (2000) images the pre-dam water surface, not bathymetry, "
              "so the geometric volume under-reads; volume is FSL-anchored to the design "
              "gross capacity. Level comes from area->elevation inversion (no altimetry)."
              if dem == "srtm" else
              "GLO-30 (TanDEM-X 2011-2015, EGM2008, <4 m LE90) predates the "
              "impoundment but its hydro-flattened WBM pixels carry the pre-dam "
              "river surface, not bathymetry (fraction in diagnostics) -- the "
              "geometric volume still under-reads and is FSL-anchored. Elevations "
              "are EGM2008-frame; the dm-level EGM2008-EGM96 difference is absorbed "
              "by the FSL/area anchoring. CURVE ARTIFACT ONLY until ratified.")
    (out / f"metadata_{suffix}.yaml").write_text(json.dumps({
        "version": version,
        "method": f"GERD DEM-hypsometric ({dem_label} area-elevation) + "
        "optical/SAR minimum fusion + hypsometric inversion", "built_utc":
        pd.Timestamp.now("UTC").isoformat(), "git_commit": commit,
        "fsl_m": fsl, "gross_capacity_km3": gross,
        "geometric_dem_volume_at_fsl_km3": round(geom_fsl, 2),
        "observed_fsl_area_km2": round(observed_fsl_area, 1),
        "area_axis_scale": round(area_scale, 4),
        "dem_diagnostics": diag,
        "sar_footprint_period": list(footprint_period), "scale_m": SCALE,
        "caveat": caveat,
    }, indent=2))

    conn.execute("DELETE FROM hypsometry_curve WHERE reservoir_id=? AND version=?",
                 (reservoir_id, version))
    conn.executemany(
        "INSERT INTO hypsometry_curve(reservoir_id,version,level_m,area_km2,volume_km3,n_obs) "
        "VALUES(?,?,?,?,?,?)",
        [(reservoir_id, version, r.level_m, r.area_km2, r.volume_km3, len(curve))
         for r in curve.itertuples()])

    if curve_only:
        conn.commit()
        print(f"[dem] {reservoir_id}: curve {version} written + ingested "
              "(CURVE-ONLY; kinematics untouched)")
        conn.close()
        return

    monthly = (fused.set_index("date")
               .resample("MS").agg({"fused_area": "mean", "source": "last"}).dropna())
    now_month = pd.Timestamp.now("UTC").strftime("%Y-%m")

    conn.execute("DELETE FROM reservoir_kinematics WHERE asset_id=?", (reservoir_id,))
    rows, prev_v, prev_t = [], None, None
    for t, r in monthly.iterrows():
        level, volume, sat = invert(curve, float(r.fused_area))
        pf = calculate_percent_filled(volume, gross, dead)
        nf = net_flow_cms(volume - prev_v, (t - prev_t).total_seconds()) if prev_v is not None else None
        prov = (f"DEM_HYPSOMETRIC_INVERSION:SRTM×({r.source}):"
                f"area={r.fused_area:.0f}km2{'→FSL(saturated)' if sat else ''} × "
                f"hypsometry:{version}")
        period = "PRELIMINARY" if t.strftime("%Y-%m") >= now_month else "FINAL"
        rows.append((reservoir_id, t.strftime("%Y-%m-%dT00:00:00"), round(level, 3),
                     round(volume, 4), round(pf, 2), round(nf, 1) if nf is not None else None,
                     None, None, prov, PROCESSING_VERSION, None, "dem-hypsometric",
                     t.strftime("%Y-%m-%dT00:00:00"), period, 1.0,
                     "DEM_HYPSOMETRIC_AREA", None, None, round(float(r.fused_area), 2)))
        prev_v, prev_t = volume, t
    conn.executemany(
        "INSERT INTO reservoir_kinematics(asset_id,timestamp,fused_elevation_masl,"
        "calculated_volume_km3,percent_filled,net_flow_cms,estimated_inflow_cms,"
        "estimated_outflow_cms,elevation_provenance,processing_version,input_hash,"
        "source_run_id,latest_observation_date,period_status,quality_coverage,"
        "estimate_method,level_uncertainty_m,source_observation_id,source_area_km2) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    last = rows[-1]
    print(f"[dem] {reservoir_id}: {len(rows)} kinematics months; "
          f"latest {last[1][:7]} level {last[2]} m, vol {last[3]} km3, {last[4]}% filled",
          flush=True)
    conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reservoir")
    ap.add_argument("--footprint-start", default="2025-04-01")
    ap.add_argument("--footprint-end", default="2025-07-01")
    ap.add_argument("--dem", choices=["srtm", "glo30"], default="srtm",
                    help="glo30 = Copernicus DEM GLO30_2024_1 (2011-15 epoch, "
                         "EGM2008); always CURVE-ONLY pending ratification")
    ap.add_argument("--curve-only", action="store_true",
                    help="write+ingest the curve, leave kinematics untouched")
    args = ap.parse_args()
    main(args.reservoir, (args.footprint_start, args.footprint_end),
         dem=args.dem, curve_only=args.curve_only)
