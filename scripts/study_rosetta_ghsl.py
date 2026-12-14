#!/usr/bin/env python
"""Rosetta branch -- urban/population DRIVER covariate from GHSL, 2000-2025.

The turbidity/eutrophication trend needs a driver to attribute it. GHSL (JRC
Global Human Settlement Layer, P2023A, 100 m) quantifies the growth of built-up
surface and resident population near the branch and its drains -- the upper reach
below Cairo (El-Rahawy sewage drain) drains one of the fastest-growing urban
regions on Earth. This sums built-up area and population within a 10 km buffer of
each branch segment at 5-year epochs 2000-2025, giving the urban-pressure trend
to set beside the water-quality trend (a covariate, NOT a water measurement).

Output: docs/studies/rosetta_branch/rosetta_ghsl.csv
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
EPOCHS = [2000, 2005, 2010, 2015, 2020, 2025]


def main():
    ee.Initialize()
    built = ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S")
    pop = ee.ImageCollection("JRC/GHSL/P2023A/GHS_POP")
    rows = []
    for name, pts in SEGMENTS.items():
        buf = ee.Geometry.LineString(pts).buffer(10000)   # 10 km urban-pressure buffer
        for ep in EPOCHS:
            bimg = built.filter(ee.Filter.eq("system:index", str(ep))).first()
            pimg = pop.filter(ee.Filter.eq("system:index", str(ep))).first()
            try:
                b = ee.Image(bimg).select("built_surface").reduceRegion(
                    ee.Reducer.sum(), buf, 100, maxPixels=1e9, bestEffort=True).getInfo().get("built_surface")
                p = ee.Image(pimg).select("population_count").reduceRegion(
                    ee.Reducer.sum(), buf, 100, maxPixels=1e9, bestEffort=True).getInfo().get("population_count")
            except Exception as e:
                print(f"  {name} {ep} SKIP {str(e)[:40]}", flush=True); continue
            rows.append({"segment": name, "epoch": ep,
                         "built_km2": round((b or 0) / 1e6, 1),           # m2 -> km2
                         "population_M": round((p or 0) / 1e6, 3)})       # count -> millions
            print(f"  {name} {ep}: built {rows[-1]['built_km2']} km2, pop {rows[-1]['population_M']} M", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rosetta_ghsl.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["segment", "epoch", "built_km2", "population_M"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote rosetta_ghsl.csv ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
