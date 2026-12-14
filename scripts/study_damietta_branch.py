#!/usr/bin/env python
"""Damietta (Dumyat) branch of the Nile -- satellite water-quality PROXY trend, 2015-now.

Twin study to the Rosetta-branch analysis, for the Nile's EASTERN Delta distributary.
Optical satellites cannot measure chemical pollutants (metals, coliform, dissolved
chemicals). They DO track robust eutrophication / organic-load proxies, which is
the satellite signature of drain/sewage/agricultural/industrial pollution:
  - NDCI = (B5-B4)/(B5+B4)  -> chlorophyll-a / algal proxy (nutrient enrichment)
  - NDTI = (B4-B3)/(B4+B3)  -> turbidity proxy (suspended solids / organic load)
  - red  = B4 reflectance   -> turbidity magnitude

Sentinel-2 (harmonised TOA; from 2015) monthly composites, cloud-masked (QA60),
water-masked (MNDWI>0, robust in turbid channels), reduced over three segments of
the branch from the Delta Barrage (Qanater, below Cairo) NE past Banha, Zifta,
Mit Ghamr, Mansoura/Talkha, Sherbin, Faraskour to the Damietta / Ras al-Bar mouth.
Per-month reduceRegions keeps each request memory-safe.

Honest: TOA band-ratio proxies (not atmospherically-corrected concentrations);
values are uncalibrated proxies, not mg/L; months without a clear scene are gaps.

Output: docs/studies/damietta_branch/damietta_s2_monthly.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "damietta_branch"
# Damietta branch centreline [lon,lat], Delta Barrage -> Damietta/Ras al-Bar mouth
WP = [[31.13, 30.18], [31.19, 30.46], [31.24, 30.60], [31.25, 30.72], [31.33, 30.90],
      [31.38, 31.04], [31.51, 31.19], [31.66, 31.35], [31.81, 31.42], [31.84, 31.52]]
SEGMENTS = {"upper": WP[0:5], "middle": WP[4:8], "lower": WP[7:10]}
START, END = "2015-07", "2026-10"


def main():
    ee.Initialize()
    segs = ee.FeatureCollection([
        ee.Feature(ee.Geometry.LineString(pts).buffer(1200), {"seg": name})
        for name, pts in SEGMENTS.items()])

    def prep(img):
        qa = img.select("QA60")
        clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        s = img.divide(10000)
        water = s.normalizedDifference(["B3", "B11"]).gt(0.0)   # MNDWI
        return s.updateMask(clear.And(water))

    base = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(segs.geometry())
    months = pd.date_range(START + "-01", END + "-01", freq="MS")
    rows = []
    for m in months:
        m0 = m.strftime("%Y-%m-%d"); m1 = (m + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        col = base.filterDate(m0, m1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70)).map(prep)
        comp = col.median()
        ndci = comp.normalizedDifference(["B5", "B4"]).rename("ndci")
        ndti = comp.normalizedDifference(["B4", "B3"]).rename("ndti")
        stack = ndci.addBands(ndti).addBands(comp.select("B4").rename("red"))
        try:
            fc = stack.reduceRegions(
                collection=segs,
                reducer=ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                scale=30).getInfo()
        except Exception as e:
            print(f"  {m:%Y-%m} SKIP {str(e)[:50]}", flush=True); continue
        for f in fc["features"]:
            p = f["properties"]
            wpx = p.get("red_count") or 0
            if wpx and wpx >= 200:          # QC: need enough water pixels for a stable mean
                rows.append({"segment": p["seg"], "month": m.strftime("%Y-%m"),
                             "ndci": round(p.get("ndci_mean"), 4) if p.get("ndci_mean") is not None else None,
                             "ndti": round(p.get("ndti_mean"), 4) if p.get("ndti_mean") is not None else None,
                             "red": round(p.get("red_mean"), 4) if p.get("red_mean") is not None else None,
                             "water_px": int(wpx)})
        if m.month == 1:
            print(f"  ...{m:%Y}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "damietta_s2_monthly.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["segment", "month", "ndci", "ndti", "red", "water_px"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows, "
          f"{len({r['month'] for r in rows})} months, {len({r['segment'] for r in rows})} segments)")


if __name__ == "__main__":
    sys.exit(main())
