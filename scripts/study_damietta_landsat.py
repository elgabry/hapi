#!/usr/bin/env python
"""Damietta (Dumyat) branch -- LONG turbidity record from Landsat, 2000-2026.

Extends the Sentinel-2 study back to 2000 using Landsat Collection-2 Level-2
surface reflectance. Landsat has no red-edge band, so this long record is a
TURBIDITY record (NDTI = (red-green)/(red+green); red-band reflectance);
chlorophyll/NDCI needs Sentinel-2's red-edge and stays 2015+ only.

Memory-safe by construction: one SMALL request per (segment, year) -- a fresh
single-sensor annual median over one segment. Clean sensors are used per era to
minimise cross-sensor noise: Landsat-5 (2000-2011), Landsat-8 (2013-2020),
Landsat-8+9 (2021-), and Landsat-7 ONLY for the 2012 gap (SLC-off, noted).
Cloud-masked (QA_PIXEL), water-masked (MNDWI>0), scale 30 m. Honest gaps.

Output: docs/studies/damietta_branch/damietta_landsat_annual.csv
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
TM = ["SR_B2", "SR_B3", "SR_B5"]     # L5/L7 -> green, red, swir1
OLI = ["SR_B3", "SR_B4", "SR_B6"]    # L8/L9 -> green, red, swir1


def _qa_clear(img):
    qa = img.select("QA_PIXEL")
    return (qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0)))


def _prep(bands):
    def f(img):
        sr = img.select(bands, ["green", "red", "swir1"]).multiply(0.0000275).add(-0.2)
        water = sr.normalizedDifference(["green", "swir1"]).gt(0.0)
        return sr.updateMask(_qa_clear(img).And(water))
    return f


def year_collection(y, geom, y0, y1):
    """Raw collection FILTERED (bounds+date) first, THEN prep -- prep drops the
    metadata filterBounds/filterDate need, so filtering must precede the map."""
    def fb(cid):
        return ee.ImageCollection(cid).filterBounds(geom).filterDate(y0, y1)
    if y <= 2011:
        return fb("LANDSAT/LT05/C02/T1_L2").map(_prep(TM))
    if y == 2012:
        return fb("LANDSAT/LE07/C02/T1_L2").map(_prep(TM))   # gap year (SLC-off)
    c = fb("LANDSAT/LC08/C02/T1_L2").map(_prep(OLI))
    if y >= 2021:
        c = c.merge(fb("LANDSAT/LC09/C02/T1_L2").map(_prep(OLI)))
    return c


def main():
    ee.Initialize()
    rows = []
    for name, pts in SEGMENTS.items():
        geom = ee.Geometry.LineString(pts).buffer(1200)
        for y in range(2000, 2027):
            comp = year_collection(y, geom, f"{y}-01-01", f"{y+1}-01-01").median()
            ndti = comp.normalizedDifference(["red", "green"]).rename("ndti")
            stack = ndti.addBands(comp.select("red").rename("red"))
            ok = False
            for attempt in range(3):
                try:
                    r = stack.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                           geom, 30, maxPixels=1e9, bestEffort=True).getInfo()
                    ok = True; break
                except Exception as e:
                    if attempt == 2:
                        print(f"  {name} {y} SKIP {str(e)[:40]}", flush=True)
            if not ok:
                continue
            wpx = r.get("red_count") or 0
            if wpx >= 150:
                rows.append({"segment": name, "year": y,
                             "ndti": round(r.get("ndti_mean"), 4) if r.get("ndti_mean") is not None else None,
                             "red": round(r.get("red_mean"), 4) if r.get("red_mean") is not None else None,
                             "water_px": int(wpx)})
        print(f"  {name}: {len([x for x in rows if x['segment']==name])}/27 years", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "damietta_landsat_annual.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["segment", "year", "ndti", "red", "water_px"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows, {len({r['year'] for r in rows})} years)")


if __name__ == "__main__":
    sys.exit(main())
