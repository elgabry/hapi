#!/usr/bin/env python
"""Damietta branch -- thermal signal from Landsat surface temperature, 2000-2026.

Adds a variable optical proxies cannot see: WATER-SURFACE TEMPERATURE, and with
it warm discharge plumes. This matters MORE on the Damietta branch than on the
Rosetta branch, because thermal pollution is documented here: the Talkha thermal
power station (~7 Mm3/day of heated cooling water near Mansoura/Talkha) and the
Kafr Saad / Kafr al-Batek power station (~70 km downstream, near Damietta) are
named in the literature as major sources. Two products:
  (1) per-segment annual mean WST 2000-2026  -> warming/thermal trend
  (2) along-branch WST profile (9 reaches) for an EARLY (2000-2010) and RECENT
      (2016-2025) composite -> reach-to-reach anomalies localise warm discharges
      (a reach warmer than its neighbours in the same composite = a plume).

Landsat C2 L2 Surface Temperature: L5/L7 ST_B6, L8/L9 ST_B10, scaled
ST(Kelvin)=DN*0.00341802+149.0 -> degC. Cloud-masked (QA_PIXEL), water-masked
(MNDWI>0). Filter-before-map (metadata!). Honest: thermal shows warm/cool
anomalies and daytime overpass only, not effluent chemistry.

Output: damietta_thermal_annual.csv (segments) + damietta_thermal_profile.csv (reaches)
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
REACHES = [(f"R{i+1}", WP[i:i+2]) for i in range(len(WP) - 1)]


def _qa_clear(img):
    qa = img.select("QA_PIXEL")
    return (qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0)))


def _prep(green, swir1, st):
    def f(img):
        sr = img.select([green, swir1], ["green", "swir1"]).multiply(0.0000275).add(-0.2)
        wst = img.select(st).multiply(0.00341802).add(149.0).subtract(273.15).rename("wst")
        water = sr.normalizedDifference(["green", "swir1"]).gt(0.0)
        return wst.updateMask(_qa_clear(img).And(water))
    return f


def collection(y0, y1, geom):
    """Filter (bounds+date) THEN map -- prep drops metadata."""
    def fb(cid):
        return ee.ImageCollection(cid).filterBounds(geom).filterDate(y0, y1)
    yr = int(y0[:4])
    if yr <= 2012:
        c = fb("LANDSAT/LT05/C02/T1_L2").map(_prep("SR_B2", "SR_B5", "ST_B6"))
        c = c.merge(fb("LANDSAT/LE07/C02/T1_L2").map(_prep("SR_B2", "SR_B5", "ST_B6")))
    else:
        c = fb("LANDSAT/LC08/C02/T1_L2").map(_prep("SR_B3", "SR_B6", "ST_B10"))
        c = c.merge(fb("LANDSAT/LC09/C02/T1_L2").map(_prep("SR_B3", "SR_B6", "ST_B10")))
    return c


def wst_mean(geom, y0, y1):
    comp = collection(y0, y1, geom).median()
    for attempt in range(3):
        try:
            r = comp.select("wst").reduceRegion(
                ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                geom, 100, maxPixels=1e9, bestEffort=True).getInfo()
            return r
        except Exception as e:
            if attempt == 2:
                return None


def main():
    ee.Initialize()
    # (1) per-segment annual trend
    ann = []
    for name, pts in SEGMENTS.items():
        geom = ee.Geometry.LineString(pts).buffer(1200)
        for y in range(2000, 2027):
            r = wst_mean(geom, f"{y}-01-01", f"{y+1}-01-01")
            if r and (r.get("wst_count") or 0) >= 100 and r.get("wst_mean") is not None:
                ann.append({"segment": name, "year": y, "wst_c": round(r["wst_mean"], 2),
                            "n_px": int(r["wst_count"])})
        print(f"  [trend] {name}: {len([a for a in ann if a['segment']==name])}/27 yrs", flush=True)
    (OUT).mkdir(parents=True, exist_ok=True)
    with (OUT / "damietta_thermal_annual.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["segment", "year", "wst_c", "n_px"]); w.writeheader(); w.writerows(ann)

    # (2) along-branch profile, early vs recent
    prof = []
    for rid, pts in REACHES:
        geom = ee.Geometry.LineString(pts).buffer(1000)
        lat = round((pts[0][1] + pts[1][1]) / 2, 3)
        for per, (a, b) in {"early": ("2000-01-01", "2011-01-01"), "recent": ("2016-01-01", "2026-01-01")}.items():
            r = wst_mean(geom, a, b)
            if r and (r.get("wst_count") or 0) >= 60 and r.get("wst_mean") is not None:
                prof.append({"reach": rid, "period": per, "lat_mid": lat,
                             "wst_c": round(r["wst_mean"], 2), "n_px": int(r["wst_count"])})
                print(f"  [profile] {rid}/{per}: {prof[-1]['wst_c']} degC", flush=True)
    with (OUT / "damietta_thermal_profile.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["reach", "period", "lat_mid", "wst_c", "n_px"]); w.writeheader(); w.writerows(prof)
    print(f"wrote thermal: {len(ann)} annual rows, {len(prof)} profile rows")


if __name__ == "__main__":
    sys.exit(main())
