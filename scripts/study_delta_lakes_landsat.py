#!/usr/bin/env python
"""Nile Delta northern lakes -- LONG turbidity record from Landsat, 2000-2026.

Extends the lake water-quality study back to 2000 with Landsat C2 L2 surface
reflectance (turbidity only -- no red-edge, so NDCI stays Sentinel-2/2015+).
Per (lake, year) a single-sensor annual median over the lake's JRC-water
footprint gives NDTI and red. Clean sensors per era; filter-before-map.

Output: docs/studies/nile_delta/delta_lakes_landsat_annual.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "nile_delta"
LAKES = {
    "manzala":  [31.78, 31.08, 32.30, 31.45],
    "burullus": [30.35, 31.40, 31.00, 31.62],
    "idku":     [30.08, 31.16, 30.36, 31.34],
    "maryut":   [29.82, 31.05, 30.05, 31.20],
}
TM = ["SR_B2", "SR_B3", "SR_B5"]
OLI = ["SR_B3", "SR_B4", "SR_B6"]


def _qa_clear(img):
    qa = img.select("QA_PIXEL")
    return (qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0)))


def _prep(bands):
    def f(img):
        sr = img.select(bands, ["green", "red", "swir1"]).multiply(0.0000275).add(-0.2)
        ndti = sr.normalizedDifference(["red", "green"]).rename("ndti")
        return ndti.addBands(sr.select("red").rename("red")).updateMask(_qa_clear(img))
    return f


def year_collection(y, geom, y0, y1):
    def fb(cid):
        return ee.ImageCollection(cid).filterBounds(geom).filterDate(y0, y1)
    if y <= 2011:
        return fb("LANDSAT/LT05/C02/T1_L2").map(_prep(TM))
    if y == 2012:
        return fb("LANDSAT/LE07/C02/T1_L2").map(_prep(TM))
    c = fb("LANDSAT/LC08/C02/T1_L2").map(_prep(OLI))
    if y >= 2021:
        c = c.merge(fb("LANDSAT/LC09/C02/T1_L2").map(_prep(OLI)))
    return c


def main():
    ee.Initialize()
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(25)
    feats = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle(bb), {"lake": name}) for name, bb in LAKES.items()])
    rows = []
    for y in range(2000, 2027):
        comp = year_collection(y, feats.geometry(), f"{y}-01-01", f"{y+1}-01-01").median().updateMask(water)
        ok = False
        for attempt in range(3):
            try:
                fc = comp.reduceRegions(collection=feats,
                                        reducer=ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                        scale=30).getInfo()
                ok = True; break
            except Exception as e:
                if attempt == 2:
                    print(f"  {y} SKIP {str(e)[:45]}", flush=True)
        if not ok:
            continue
        for f in fc["features"]:
            p = f["properties"]; px = p.get("red_count") or 0
            if px >= 300 and p.get("ndti_mean") is not None:
                rows.append({"lake": p["lake"], "year": y,
                             "ndti": round(p["ndti_mean"], 4),
                             "red": round(p.get("red_mean"), 4) if p.get("red_mean") is not None else None,
                             "water_px": int(px)})
        print(f"  {y}: {len([r for r in rows if r['year']==y])}/4 lakes", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "delta_lakes_landsat_annual.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["lake", "year", "ndti", "red", "water_px"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
