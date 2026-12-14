#!/usr/bin/env python
"""Damietta branch -- Sentinel-2 SURFACE REFLECTANCE annual proxies, 2017-2026.

Companion to the Landsat C2 L2 SR record at the SAME processing level (surface
reflectance) for a clean cross-sensor tie. NDTI/red = turbidity (the tie
variables); NDCI kept for the S2-only eutrophication signal.

MEMORY-SAFE by construction: a full-YEAR S2-SR median over the large upper
segment exceeds Earth Engine's user memory limit, so this composites PER MONTH
(few images -> light median), reduces all three segments in one reduceRegions
call, then aggregates the monthly proxy values to an ANNUAL MEDIAN per segment
(same pattern that made the S2 monthly extraction succeed for every month).

Output: docs/studies/damietta_branch/damietta_s2sr_annual.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "damietta_branch"
WP = [[31.13, 30.18], [31.19, 30.46], [31.24, 30.60], [31.25, 30.72], [31.33, 30.90],
      [31.38, 31.04], [31.51, 31.19], [31.66, 31.35], [31.81, 31.42], [31.84, 31.52]]
SEGMENTS = {"upper": WP[0:5], "middle": WP[4:8], "lower": WP[7:10]}
START, END = "2017-01", "2026-12"


def main():
    ee.Initialize()
    segs = ee.FeatureCollection([
        ee.Feature(ee.Geometry.LineString(pts).buffer(1200), {"seg": name})
        for name, pts in SEGMENTS.items()])

    def prep(img):
        scl = img.select("SCL")
        clear = scl.neq(3).And(scl.lt(8))
        s = img.select(["B3", "B4", "B5", "B11"]).divide(10000)
        water = s.normalizedDifference(["B3", "B11"]).gt(0.0)   # MNDWI
        ndti = s.normalizedDifference(["B4", "B3"]).rename("ndti")
        ndci = s.normalizedDifference(["B5", "B4"]).rename("ndci")
        red = s.select("B4").rename("red")
        return ndti.addBands(ndci).addBands(red).updateMask(clear.And(water))

    base = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(segs.geometry())
    months = pd.date_range(START + "-01", END + "-01", freq="MS")
    monthly = []
    for m in months:
        m0 = m.strftime("%Y-%m-%d"); m1 = (m + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        comp = base.filterDate(m0, m1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70)).map(prep).median()
        try:
            fc = comp.reduceRegions(collection=segs,
                                    reducer=ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                    scale=30).getInfo()
        except Exception as e:
            print(f"  {m:%Y-%m} SKIP {str(e)[:45]}", flush=True); continue
        for f in fc["features"]:
            p = f["properties"]; px = p.get("red_count") or 0
            if px >= 150 and p.get("ndti_mean") is not None:
                monthly.append({"segment": p["seg"], "year": m.year,
                                "ndti": p["ndti_mean"], "ndci": p.get("ndci_mean"), "red": p.get("red_mean")})
        if m.month == 12:
            print(f"  ...{m:%Y} ({len([x for x in monthly if x['year']==m.year])} seg-months)", flush=True)

    df = pd.DataFrame(monthly)
    ann = (df.groupby(["segment", "year"])
             .agg(ndti=("ndti", "median"), ndci=("ndci", "median"),
                  red=("red", "median"), n_months=("ndti", "size")).reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "damietta_s2sr_annual.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["segment", "year", "ndti", "ndci", "red", "n_months"])
        w.writeheader()
        for _, r in ann.iterrows():
            w.writerow({"segment": r.segment, "year": int(r.year),
                        "ndti": round(r.ndti, 4), "ndci": round(r.ndci, 4) if pd.notna(r.ndci) else None,
                        "red": round(r.red, 4) if pd.notna(r.red) else None, "n_months": int(r.n_months)})
    print(f"wrote damietta_s2sr_annual.csv ({len(ann)} rows; "
          f"{sorted(ann.segment.unique())})")


if __name__ == "__main__":
    sys.exit(main())
