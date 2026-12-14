#!/usr/bin/env python
"""Damietta (Dumyat) branch -- extract HydroWASTE v1.0 WWTPs near the corridor.

Spatially joins the open HydroWASTE v1.0 database (Ehalt Macedo et al. 2022,
GEE asset projects/sat-io/open-datasets/HydroWaste/HydroWASTE_v10) against the
Damietta branch centreline (Delta Barrage -> Damietta/Ras al-Bar), reporting for
each plant within a corridor buffer: name, lon/lat, population served, effluent
(m3/day), treatment level, receiving-water discharge, and distance to the branch.

Output: docs/studies/damietta_branch/damietta_wwtp_hydrowaste.csv
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import ee

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "studies" / "damietta_branch"

# Damietta branch centreline (lon, lat) -- same waypoints as study_damietta_drains.py:
# Delta Barrage (Qanater) -> Banha -> Zifta -> Mit Ghamr -> Mansoura/Talkha ->
# Sherbin -> Faraskour -> Damietta/Ras al-Bar mouth.
WP = [[31.13, 30.18], [31.19, 30.46], [31.24, 30.60], [31.25, 30.72], [31.33, 30.90],
      [31.38, 31.04], [31.51, 31.19], [31.66, 31.35], [31.81, 31.42], [31.84, 31.52]]

CORRIDOR_KM = 12.0  # match the Rosetta corridor extent (<= ~12 km flagged there)


def main():
    ee.Initialize()
    branch = ee.Geometry.LineString(WP)
    corridor = branch.buffer(CORRIDOR_KM * 1000)

    hw = ee.FeatureCollection("projects/sat-io/open-datasets/HydroWaste/HydroWASTE_v10")
    near = hw.filter(ee.Filter.eq("COUNTRY", "Egypt")).filterBounds(corridor)

    def enrich(f):
        d_m = f.geometry().distance(branch)
        return f.set("km_to_branch", d_m.divide(1000))

    near = near.map(enrich).sort("km_to_branch")
    feats = near.getInfo()["features"]

    rows = []
    for ft in feats:
        p = ft["properties"]
        geom = ft["geometry"]["coordinates"]  # [lon, lat]
        rows.append({
            "WWTP_NAME": p.get("WWTP_NAME") or "",
            "COUNTRY": p.get("COUNTRY") or "",
            "LON_WWTP": round(geom[0], 6),
            "LAT_WWTP": round(geom[1], 6),
            "STATUS": p.get("STATUS") or "",
            "LEVEL": p.get("LEVEL") or "",
            "DESIGN_CAP": p.get("DESIGN_CAP"),
            "WASTE_DIS": p.get("WASTE_DIS"),
            "POP_SERVED": p.get("POP_SERVED"),
            "RIVER_DIS": p.get("RIVER_DIS"),
            "DF": p.get("DF"),
            "WASTE_ID": p.get("WASTE_ID"),
            "km_to_branch": round(p.get("km_to_branch"), 2) if p.get("km_to_branch") is not None else None,
        })

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "damietta_wwtp_hydrowaste.csv"
    fields = ["WWTP_NAME", "COUNTRY", "LON_WWTP", "LAT_WWTP", "STATUS", "LEVEL",
              "DESIGN_CAP", "WASTE_DIS", "POP_SERVED", "RIVER_DIS", "DF", "WASTE_ID", "km_to_branch"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} plants within {CORRIDOR_KM} km of Damietta branch)")

    # quick summary: the big municipal plants (pop-served > 100k)
    big = [r for r in rows if (r["POP_SERVED"] or 0) > 100000]
    big.sort(key=lambda r: -(r["POP_SERVED"] or 0))
    print(f"\n{len(big)} plants serving >100k people:")
    for r in big:
        print(f"  lon={r['LON_WWTP']} lat={r['LAT_WWTP']} pop={r['POP_SERVED']:,} "
              f"eff={r['WASTE_DIS']} m3/d level={r['LEVEL']} dist={r['km_to_branch']}km "
              f"river_dis={r['RIVER_DIS']}")


if __name__ == "__main__":
    sys.exit(main())
