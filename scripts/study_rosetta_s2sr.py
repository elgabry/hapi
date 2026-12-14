#!/usr/bin/env python
"""Rosetta branch -- Sentinel-2 SURFACE REFLECTANCE annual proxies, 2017-2026.

Companion to the Landsat C2 L2 SR record, at the SAME processing level (surface
reflectance) so the two can be cross-calibrated cleanly (the earlier tie was weak
mainly because Sentinel-2 was top-of-atmosphere while Landsat was SR). Uses
COPERNICUS/S2_SR_HARMONIZED (available 2017+), SCL cloud mask, MNDWI water mask,
annual median per segment. NDTI/red = turbidity (the tie variables); NDCI kept
for the S2-only eutrophication signal.

Output: docs/studies/rosetta_branch/rosetta_s2sr_annual.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "rosetta_branch"
WP = [[31.13,30.18],[31.00,30.36],[30.93,30.52],[30.87,30.68],[30.82,30.82],
      [30.72,30.97],[30.64,31.13],[30.52,31.25],[30.42,31.40]]
SEGMENTS = {"upper": WP[0:5], "middle": WP[4:7], "lower": WP[6:9]}


def main():
    ee.Initialize()

    def prep(img):
        scl = img.select("SCL")
        clear = scl.neq(3).And(scl.lt(8))          # drop shadow(3), cloud(8,9,10), snow(11)
        s = img.divide(10000)
        water = s.normalizedDifference(["B3", "B11"]).gt(0.0)
        return s.updateMask(clear.And(water))

    rows = []
    for name, pts in SEGMENTS.items():
        geom = ee.Geometry.LineString(pts).buffer(1200)
        base = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom)
        for y in range(2017, 2027):
            comp = (base.filterDate(f"{y}-01-01", f"{y+1}-01-01")
                    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70)).map(prep).median())
            ndti = comp.normalizedDifference(["B4", "B3"]).rename("ndti")
            ndci = comp.normalizedDifference(["B5", "B4"]).rename("ndci")
            stack = ndti.addBands(ndci).addBands(comp.select("B4").rename("red"))
            r = None
            for attempt in range(3):
                try:
                    r = stack.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                           geom, 30, maxPixels=1e9, bestEffort=True).getInfo()
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"  {name} {y} SKIP {str(e)[:40]}", flush=True)
            if r and (r.get("red_count") or 0) >= 150 and r.get("ndti_mean") is not None:
                rows.append({"segment": name, "year": y,
                             "ndti": round(r["ndti_mean"], 4),
                             "ndci": round(r["ndci_mean"], 4) if r.get("ndci_mean") is not None else None,
                             "red": round(r["red_mean"], 4) if r.get("red_mean") is not None else None,
                             "water_px": int(r["red_count"])})
        print(f"  {name}: {len([x for x in rows if x['segment']==name])}/10 yrs", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rosetta_s2sr_annual.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["segment", "year", "ndti", "ndci", "red", "water_px"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote rosetta_s2sr_annual.csv ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
