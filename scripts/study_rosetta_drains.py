#!/usr/bin/env python
"""Rosetta branch -- along-branch water-quality profile to locate DRAIN impacts.

Satellites cannot monitor the narrow drain channels themselves, nor measure their
chemical load. What they CAN do is map the branch's RESPONSE: an along-branch
profile of the water-quality proxies reveals where pollution enters -- turbidity
and chlorophyll jump downstream of a major drain confluence. This divides the
branch into consecutive reaches (head below Cairo -> Rasheed mouth) and compares
an EARLY (2015-2018) and RECENT (2021-2025) Sentinel-2 mean per reach, so both
the spatial pollution gradient and its change over time are visible.

Documented major drains discharging to the Rosetta branch (context for reading
the peaks; approximate along-branch position, from the Egyptian water-quality
literature -- NOT satellite-measured):
  - El-Rahawy drain  (Greater-Cairo sewage; enters near the head/Barrage) -- dominant
  - Sabal drain, Tala drain, Zawiet El-Bahr (Zaghloul) drain -- agricultural + mixed

Output: docs/studies/rosetta_branch/rosetta_profile.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "rosetta_branch"
WP = [[31.13,30.18],[31.00,30.36],[30.93,30.52],[30.87,30.68],[30.82,30.82],
      [30.72,30.97],[30.64,31.13],[30.52,31.25],[30.42,31.40]]
# consecutive reaches head -> mouth (8 reaches from 9 waypoints)
REACHES = [(f"R{i+1}", WP[i:i+2]) for i in range(len(WP) - 1)]
PERIODS = {"early": ("2015-07-01", "2019-01-01"), "recent": ("2021-01-01", "2026-01-01")}


def main():
    ee.Initialize()

    def prep(img):
        qa = img.select("QA60")
        clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        s = img.divide(10000)
        water = s.normalizedDifference(["B3", "B11"]).gt(0.0)
        return s.updateMask(clear.And(water))

    base = ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
    rows = []
    for rid, pts in REACHES:
        geom = ee.Geometry.LineString(pts).buffer(1000)
        lat_mid = (pts[0][1] + pts[1][1]) / 2
        for per, (t0, t1) in PERIODS.items():
            col = (base.filterBounds(geom).filterDate(t0, t1)
                   .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70)).map(prep))
            comp = col.median()
            ndci = comp.normalizedDifference(["B5", "B4"]).rename("ndci")
            ndti = comp.normalizedDifference(["B4", "B3"]).rename("ndti")
            stack = ndci.addBands(ndti).addBands(comp.select("B4").rename("red"))
            r = None
            for attempt in range(3):
                try:
                    r = stack.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                           geom, 30, maxPixels=1e9, bestEffort=True).getInfo()
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"  {rid}/{per} SKIP {str(e)[:40]}", flush=True)
            if r is None:
                continue
            rows.append({"reach": rid, "period": per, "lat_mid": round(lat_mid, 3),
                         "ndci": round(r.get("ndci_mean"), 4) if r.get("ndci_mean") is not None else None,
                         "ndti": round(r.get("ndti_mean"), 4) if r.get("ndti_mean") is not None else None,
                         "red": round(r.get("red_mean"), 4) if r.get("red_mean") is not None else None,
                         "water_px": int(r.get("red_count") or 0)})
            print(f"  {rid} ({per}): NDCI={rows[-1]['ndci']} NDTI={rows[-1]['ndti']} "
                  f"red={rows[-1]['red']} px={rows[-1]['water_px']}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "rosetta_profile.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["reach", "period", "lat_mid", "ndci", "ndti", "red", "water_px"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
