#!/usr/bin/env python
"""NISAR L-band Sudd pilot (roadmap P3): inundation UNDER vegetation.

A bounded, study-grade analysis (NOT wired into the observatory pipeline):
classify open water vs flooded vegetation from NISAR L2 GCOV L-band
gamma0 (VALIDATED maturity only) over the central Sudd, and compare with the
C-band Sentinel-1 view of the same footprint on the same month -- the
observatory's documented blind spot is water under papyrus, which C-band
cannot see but L-band double-bounce can.

Pilot classification (literature-anchored L-band HH thresholds; pilot-grade,
documented, NOT a calibrated product):
  open water        : gamma0_HH < -18 dB       (specular, smooth)
  flooded vegetation: gamma0_HH > -7 dB AND (HH-HV) > 7 dB   (double-bounce)
  other             : everything else (dry land / dry vegetation / low veg)

Inputs: data/nisar/source/*.h5 (gitignored granule snapshots; VALIDATED
collection NISAR_L2_GCOV_V1), read strided to ~100 m. C-band comparison via
GEE: October-2026 S1 VV median over the SAME frame-intersect-SUDD polygon,
open water = VV < -15 dB (the DEM-builder convention).

Output: printed summary + docs/reports/nisar_sudd_pilot_2026-11.json
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STRIDE = 5                      # 20 m -> 100 m analysis posting
WATER_HH_DB = -18.0
DBL_HH_DB = -7.0
DBL_RATIO_DB = 7.0
C_BAND_WATER_VV_DB = -15.0


def classify_frame(path: Path, sudd_bbox) -> dict:
    from pyproj import Transformer
    with h5py.File(path, "r") as h:
        g = h["science/LSAR/GCOV/grids/frequencyA"]
        epsg = int(g["projection"][()])
        hh = g["HHHH"][::STRIDE, ::STRIDE]
        hv = g["HVHV"][::STRIDE, ::STRIDE]
        mask = g["mask"][::STRIDE, ::STRIDE]
        x = g["xCoordinates"][::STRIDE]
        y = g["yCoordinates"][::STRIDE]
        spacing = float(g["xCoordinateSpacing"][()]) * STRIDE
    valid = (mask != 255) & (mask > 0) & (hh > 0) & (hv > 0)
    # cell centers -> lon/lat for the SUDD bbox clip
    tr = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    xx, yy = np.meshgrid(x, y)
    lon, lat = tr.transform(xx, yy)
    w, s, e, n = sudd_bbox
    inside = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
    sel = valid & inside
    hh_db = np.full(hh.shape, np.nan, dtype=np.float32)
    hv_db = np.full(hv.shape, np.nan, dtype=np.float32)
    hh_db[sel] = 10 * np.log10(hh[sel])
    hv_db[sel] = 10 * np.log10(hv[sel])
    water = sel & (hh_db < WATER_HH_DB)
    flooded = sel & (hh_db > DBL_HH_DB) & ((hh_db - hv_db) > DBL_RATIO_DB)
    km2 = (spacing / 1000.0) ** 2
    # frame footprint polygon (lon/lat bbox of valid+inside cells, for C-band)
    flon, flat = lon[sel], lat[sel]
    return {
        "granule": path.name,
        "epsg": epsg, "posting_m": spacing,
        "n_valid_km2": round(float(sel.sum()) * km2, 1),
        "open_water_km2": round(float(water.sum()) * km2, 1),
        "flooded_vegetation_km2": round(float(flooded.sum()) * km2, 1),
        "footprint_lonlat_bbox": [round(float(flon.min()), 3), round(float(flat.min()), 3),
                                  round(float(flon.max()), 3), round(float(flat.max()), 3)],
    }


def cband_open_water_km2(bbox, start: str, end: str) -> float:
    import ee
    import os
    ee.Initialize(project=os.getenv("GEE_PROJECT_ID") or None)
    aoi = ee.Geometry.Rectangle(bbox)
    vv = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi)
          .filterDate(start, end)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .select("VV").median())
    water = vv.lt(C_BAND_WATER_VV_DB)
    area = water.multiply(ee.Image.pixelArea()).reduceRegion(
        ee.Reducer.sum(), aoi, 100, maxPixels=1e12, bestEffort=True).getInfo()
    return round(list(area.values())[0] / 1e6, 1)


def main() -> None:
    sudd_bbox = yaml.safe_load((ROOT / "reservoirs.yaml").read_text())[
        "reservoirs"]["SUDD"]["bbox"]
    frames = sorted(glob.glob(str(ROOT / "data/nisar/source/*.h5")))
    if not frames:
        sys.exit("no GCOV granules under data/nisar/source/")
    results = [classify_frame(Path(f), sudd_bbox) for f in frames]
    for r in results:
        print(f"[nisar] {r['granule'][:60]}...")
        print(f"        valid {r['n_valid_km2']} km2 | open water "
              f"{r['open_water_km2']} km2 | flooded vegetation "
              f"{r['flooded_vegetation_km2']} km2")
    # combined footprint for the like-for-like C-band view
    boxes = [r["footprint_lonlat_bbox"] for r in results]
    union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes)]
    l_total_water = sum(r["open_water_km2"] for r in results)
    l_total_flooded = sum(r["flooded_vegetation_km2"] for r in results)
    print(f"[nisar] union footprint {union}; L-band open={l_total_water:.0f} km2, "
          f"flooded-veg={l_total_flooded:.0f} km2, "
          f"TOTAL inundation={l_total_water + l_total_flooded:.0f} km2", flush=True)
    print("[nisar] computing C-band October open water over the same box (GEE)...",
          flush=True)
    c_water = cband_open_water_km2(union, "2026-10-01", "2026-11-01")
    out = {
        "pilot": "NISAR L-band Sudd inundation-under-vegetation (roadmap P3)",
        "date_utc": "2026-10-27", "maturity": "VALIDATED (NISAR_L2_GCOV_V1)",
        "thresholds_db": {"open_water_hh_lt": WATER_HH_DB,
                          "flooded_veg_hh_gt": DBL_HH_DB,
                          "flooded_veg_hh_minus_hv_gt": DBL_RATIO_DB,
                          "cband_open_water_vv_lt": C_BAND_WATER_VV_DB},
        "frames": results,
        "union_footprint_lonlat_bbox": union,
        "l_band_open_water_km2": round(l_total_water, 1),
        "l_band_flooded_vegetation_km2": round(l_total_flooded, 1),
        "l_band_total_inundation_km2": round(l_total_water + l_total_flooded, 1),
        "c_band_open_water_km2_same_box_oct2026": c_water,
    }
    dest = ROOT / "docs" / "reports" / "nisar_sudd_pilot_2026-11.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"[nisar] C-band open water (same box, Oct 2026): {c_water} km2")
    print(f"[nisar] -> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
