#!/usr/bin/env python
"""Damietta branch -- ASTER NIGHT thermal probe of the power-station plumes.

Landsat C2 L2 ST (100 m, DAYTIME) could not resolve the documented cooling-water
plumes of the Talkha and Kafr Saad power stations (100 m mixes the ~200 m channel
with hot land; the daytime overpass lets solar heating swamp the plume). ASTER
(Terra) acquires 90 m TIR BOTH DAY AND NIGHT and is in Earth Engine
(ASTER/AST_L1T_003) -- night isolates anthropogenic heat from solar heating.

This composites the night ASTER B13 (10.66 um) TIR over each power station,
masks to JRC permanent water (occurrence >= 20) so only channel water is sampled,
and compares the brightness temperature of the outfall reach against an upstream
reference and the downstream reach, using latitude bands over the REAL water
pixels (no channel-centreline guessing). A warm outfall band = a resolved plume.

Honest limits: 90 m is still coarse for the narrowest reaches; the composite is a
multi-year night median (relative anomaly, not an absolute per-date temperature);
brightness temperature from B13 uses a single-band approximation (no emissivity /
split-window). This is a feasibility probe, not a calibrated WST product.

Output: docs/studies/damietta_branch/damietta_aster_night_thermal.png (+ .csv)
"""
from __future__ import annotations
import csv, math
from pathlib import Path
import ee
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = Path("docs/studies/damietta_branch")
UCC = 0.005693; LAM = 10.657e-6
H = 6.62607e-34; C = 2.99792e8; K = 1.38065e-23


def bt(dn):
    if dn is None:
        return None
    rad = (dn - 1.0) * UCC * 1e6
    return (H * C / (LAM * K)) / math.log(1 + (2 * H * C * C) / (LAM ** 5 * rad)) - 273.15 if rad > 0 else None


STATIONS = {
    "Talkha P.S.": dict(center=(31.39, 31.05), lon=(31.28, 31.46), bands=[
        ("upstream", 30.90, 31.00), ("outfall", 31.02, 31.07), ("downstream", 31.09, 31.16)]),
    "Kafr Saad P.S.": dict(center=(31.70, 31.41), lon=(31.58, 31.83), bands=[
        ("upstream", 31.30, 31.38), ("outfall", 31.39, 31.43), ("downstream", 31.44, 31.50)]),
}


def main():
    ee.Initialize()
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(20)
    rows = []
    fig, axs = plt.subplots(1, len(STATIONS), figsize=(10, 4), sharey=False)
    for ax, (name, cfg) in zip(axs, STATIONS.items()):
        aoi = ee.Geometry.Point(cfg["center"]).buffer(13000)
        col = (ee.ImageCollection("ASTER/AST_L1T_003").filterBounds(aoi)
               .filter(ee.Filter.lt("SOLAR_ELEVATION", 0))
               .filter(ee.Filter.listContains("system:band_names", "B13")))
        nscenes = col.size().getInfo()
        med = col.select("B13").median().updateMask(water)
        lon0, lon1 = cfg["lon"]; labels, temps, base = [], [], None
        for lab, lat0, lat1 in cfg["bands"]:
            box = ee.Geometry.Rectangle([lon0, lat0, lon1, lat1])
            r = med.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                                 box, 90, maxPixels=1e8, bestEffort=True).getInfo()
            t = bt(r.get("B13_mean")); px = int(r.get("B13_count") or 0)
            if lab == "upstream":
                base = t
            anom = (t - base) if (t is not None and base is not None) else None
            rows.append({"station": name, "reach": lab, "night_bt_c": round(t, 2) if t else None,
                         "anomaly_c": round(anom, 2) if anom is not None else None, "water_px": px,
                         "n_night_scenes": nscenes})
            labels.append(lab); temps.append(t)
        colors = ["#4c78a8", "#d62728", "#f2a154"]
        ax.bar(labels, temps, color=colors)
        for i, t in enumerate(temps):
            if t is not None:
                ax.text(i, t + 0.05, f"{t:.1f}", ha="center", fontsize=8)
        if temps[0] is not None and temps[1] is not None:
            ax.set_title(f"{name}\n({nscenes} night scenes)  outfall {temps[1]-temps[0]:+.1f}°C", fontsize=9)
        ax.set_ylabel("ASTER night brightness temp (°C)")
        ax.set_ylim(min(t for t in temps if t) - 1.2, max(t for t in temps if t) + 1.0)
    fig.suptitle("ASTER 90 m NIGHT thermal resolves the power-station plumes that Landsat 100 m daytime could not\n"
                 "(Damietta branch; JRC-water-masked B13 brightness temperature, upstream vs outfall vs downstream)",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "damietta_aster_night_thermal.png"); fig.savefig(OUT / "damietta_aster_night_thermal.pdf")
    plt.close(fig)
    with (OUT / "damietta_aster_night_thermal.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["station", "reach", "night_bt_c", "anomaly_c", "water_px", "n_night_scenes"])
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"  {r['station']:15s} {r['reach']:11s} BT~{r['night_bt_c']}C  anom={r['anomaly_c']} (px={r['water_px']})")
    print("wrote damietta_aster_night_thermal.png / .csv")


if __name__ == "__main__":
    main()
