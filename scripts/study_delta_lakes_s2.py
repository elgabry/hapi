#!/usr/bin/env python
"""Nile Delta northern coastal lakes -- Sentinel-2 water-quality proxies, 2015-2026.

Extends the two-branch Delta study to the four northern lagoons -- Manzala,
Burullus, Idku, Maryut -- the large hypereutrophic sinks of the Delta drainage.
Unlike the narrow branches, these lakes are large water bodies where optical
satellites DO resolve eutrophication and turbidity well.

Per month, over each lake's JRC-permanent-water footprint (occurrence>=25 within
the lake bbox -> land removed), a cloud-masked Sentinel-2 median gives:
  NDCI = (B5-B4)/(B5+B4)   chlorophyll / eutrophication proxy
  NDTI = (B4-B3)/(B4+B3)   turbidity proxy;  red = B4 turbidity magnitude
  FAI  = B8 - [B4 + (B11-B4)*(833-665)/(1610-665)]   floating-algae / bloom index
Honest: uncalibrated proxies (not chl-a/mg/L); months without a clear scene are
gaps; JRC water is a static reference footprint, not a per-month boundary.

Output: docs/studies/nile_delta/delta_lakes_s2_monthly.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "nile_delta"
LAKES = {   # tight bbox [lon0,lat0,lon1,lat1] around each lake's open water
    "manzala":  [31.78, 31.08, 32.30, 31.45],
    "burullus": [30.35, 31.40, 31.00, 31.62],
    "idku":     [30.08, 31.16, 30.36, 31.34],
    "maryut":   [29.82, 31.05, 30.05, 31.20],
}
START, END = "2015-07", "2026-10"


def main():
    ee.Initialize()
    feats = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle(bb), {"lake": name}) for name, bb in LAKES.items()])
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(25)

    def prep(img):
        qa = img.select("QA60")
        clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        s = img.select(["B3", "B4", "B5", "B8", "B11"]).divide(10000)
        ndci = s.normalizedDifference(["B5", "B4"]).rename("ndci")
        ndti = s.normalizedDifference(["B4", "B3"]).rename("ndti")
        red = s.select("B4").rename("red")
        fai = s.select("B8").subtract(
            s.select("B4").add(s.select("B11").subtract(s.select("B4")).multiply((833.0 - 665.0) / (1610.0 - 665.0)))
        ).rename("fai")
        return ndci.addBands(ndti).addBands(red).addBands(fai).updateMask(clear).updateMask(water)

    base = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(feats.geometry())
    months = pd.date_range(START + "-01", END + "-01", freq="MS")
    rows = []
    for m in months:
        m0 = m.strftime("%Y-%m-%d"); m1 = (m + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        comp = base.filterDate(m0, m1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80)).map(prep).median()
        try:
            fc = comp.reduceRegions(collection=feats,
                                    reducer=ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                    scale=30).getInfo()
        except Exception as e:
            print(f"  {m:%Y-%m} SKIP {str(e)[:45]}", flush=True); continue
        for f in fc["features"]:
            p = f["properties"]; px = p.get("red_count") or 0
            if px >= 500 and p.get("ndci_mean") is not None:
                rows.append({"lake": p["lake"], "month": m.strftime("%Y-%m"),
                             "ndci": round(p["ndci_mean"], 4),
                             "ndti": round(p.get("ndti_mean"), 4) if p.get("ndti_mean") is not None else None,
                             "red": round(p.get("red_mean"), 4) if p.get("red_mean") is not None else None,
                             "fai": round(p.get("fai_mean"), 4) if p.get("fai_mean") is not None else None,
                             "water_px": int(px)})
        if m.month == 12:
            print(f"  ...{m:%Y} ({len([r for r in rows if r['month'].startswith(str(m.year))])} lake-months)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "delta_lakes_s2_monthly.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["lake", "month", "ndci", "ndti", "red", "fai", "water_px"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows; lakes {sorted(set(r['lake'] for r in rows))})")


if __name__ == "__main__":
    sys.exit(main())
