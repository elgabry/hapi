#!/usr/bin/env python
"""Damietta branch -- along-branch water-quality profile to locate DRAIN/industry impacts.

Satellites cannot monitor the narrow drain channels themselves, nor measure their
chemical load. What they CAN do is map the branch's RESPONSE: an along-branch
profile of the water-quality proxies reveals where pollution enters -- turbidity
and chlorophyll jump downstream of a major drain or industrial confluence. This
divides the branch into consecutive reaches (head below Cairo -> Damietta mouth)
and compares an EARLY (2015-2018) and RECENT (2021-2025) mean per reach, so both
the spatial pollution gradient and its change over time are visible.

Documented major sources on the Damietta branch (context; NOT satellite-measured):
  - Talkha fertilizer complex (industrial NH3/organics; Mansoura/Talkha reach) -- dominant industrial source
  - Omar-Bek drain (>600,000 m3/day mixed waste, upstream of Talkha) -- dominant drain
  - Talkha + Kafr Saad thermal power stations (heated cooling water)

MEMORY-SAFE: composites PER MONTH (light median) and reduces all reaches in one
reduceRegions call, then aggregates the monthly values to a per-reach MEDIAN for
each period (a multi-year period median exceeded EE's user memory limit).

Output: docs/studies/damietta_branch/damietta_profile.csv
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
REACHES = [(f"R{i+1}", WP[i:i+2]) for i in range(len(WP) - 1)]
PERIODS = {"early": ("2015-07", "2018-12"), "recent": ("2021-01", "2025-12")}


def main():
    ee.Initialize()
    reaches = ee.FeatureCollection([
        ee.Feature(ee.Geometry.LineString(pts).buffer(1000),
                   {"reach": rid, "lat_mid": round((pts[0][1] + pts[1][1]) / 2, 3)})
        for rid, pts in REACHES])

    def prep(img):
        qa = img.select("QA60")
        clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        s = img.select(["B3", "B4", "B5", "B11"]).divide(10000)
        water = s.normalizedDifference(["B3", "B11"]).gt(0.0)
        ndci = s.normalizedDifference(["B5", "B4"]).rename("ndci")
        ndti = s.normalizedDifference(["B4", "B3"]).rename("ndti")
        red = s.select("B4").rename("red")
        return ndci.addBands(ndti).addBands(red).updateMask(clear.And(water))

    base = ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
    monthly = []
    for per, (a, b) in PERIODS.items():
        for m in pd.date_range(a + "-01", b + "-01", freq="MS"):
            m0 = m.strftime("%Y-%m-%d"); m1 = (m + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
            comp = base.filterDate(m0, m1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70)).map(prep).median()
            try:
                fc = comp.reduceRegions(collection=reaches,
                                        reducer=ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                        scale=30).getInfo()
            except Exception as e:
                print(f"  {per} {m:%Y-%m} SKIP {str(e)[:40]}", flush=True); continue
            for f in fc["features"]:
                p = f["properties"]; px = p.get("red_count") or 0
                if px >= 80 and p.get("ndti_mean") is not None:
                    monthly.append({"reach": p["reach"], "lat_mid": p["lat_mid"], "period": per,
                                    "ndci": p.get("ndci_mean"), "ndti": p["ndti_mean"], "red": p.get("red_mean")})
        print(f"  {per}: {len([x for x in monthly if x['period']==per])} reach-months", flush=True)

    df = pd.DataFrame(monthly)
    prof = (df.groupby(["reach", "period", "lat_mid"])
              .agg(ndci=("ndci", "median"), ndti=("ndti", "median"),
                   red=("red", "median"), n_months=("ndti", "size")).reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "damietta_profile.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["reach", "period", "lat_mid", "ndci", "ndti", "red", "n_months"])
        w.writeheader()
        for _, r in prof.sort_values(["period", "lat_mid"]).iterrows():
            w.writerow({"reach": r.reach, "period": r.period, "lat_mid": r.lat_mid,
                        "ndci": round(r.ndci, 4) if pd.notna(r.ndci) else None,
                        "ndti": round(r.ndti, 4), "red": round(r.red, 4) if pd.notna(r.red) else None,
                        "n_months": int(r.n_months)})
    print(f"wrote damietta_profile.csv ({len(prof)} rows)")


if __name__ == "__main__":
    sys.exit(main())
