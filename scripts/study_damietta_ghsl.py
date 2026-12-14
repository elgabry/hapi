#!/usr/bin/env python
"""Damietta branch -- urban/population DRIVER covariate from GHSL, 2000-2025.

The turbidity/eutrophication trend needs a driver to attribute it. GHSL (JRC
Global Human Settlement Layer, P2023A, 100 m) quantifies the growth of built-up
surface and resident population near the branch and its drains -- the corridor
passes Banha, Mit Ghamr, the Mansoura/Talkha conurbation (a ~0.5-1 M city plus
the Talkha fertilizer complex) and Damietta. This sums built-up area and
population within a 10 km buffer of each branch segment at 5-year epochs
2000-2025, giving the urban-pressure trend to set beside the water-quality trend
(a covariate, NOT a water measurement).

Output: docs/studies/damietta_branch/damietta_ghsl.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "damietta_branch"
WP = [[31.13, 30.18], [31.19, 30.46], [31.24, 30.60], [31.25, 30.72], [31.33, 30.90],
      [31.38, 31.04], [31.51, 31.19], [31.66, 31.35], [31.81, 31.42], [31.84, 31.52]]
SEGMENTS = {"upper": WP[0:5], "middle": WP[4:8], "lower": WP[7:10]}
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
    with (OUT / "damietta_ghsl.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["segment", "epoch", "built_km2", "population_M"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote damietta_ghsl.csv ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
