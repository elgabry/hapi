#!/usr/bin/env python
"""Damietta branch -- the AIR-SIDE signature of the industrial/thermal pollution.

The study's central limitation is that the branch's real pollution -- industrial
ammonia & organics from the Talkha fertilizer complex, and combustion from the
Talkha & Kafr Saad thermal power stations -- is INVISIBLE to optical WATER
sensors. But those sources emit into the AIR, and Sentinel-5P/TROPOMI (in GEE)
sees NO2, SO2 and HCHO. This makes the 'invisible' pollution observable from a
different sensor.

Outputs: a Nile-Delta NO2 map (2019-2024 mean) marking the industrial sites, an
SO2 (combustion-specific) map, per-site column means against a DESERT background
(the fair reference -- the whole Delta is a regional NO2 hotspot), and the
2019->2025 trend.

Output: docs/studies/damietta_branch/damietta_tropomi.png (+ .csv)
"""
from __future__ import annotations
import csv, urllib.request
from pathlib import Path
import numpy as np
import ee
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap

OUT = Path("docs/studies/damietta_branch")
BBOX = [30.0, 30.0, 32.3, 31.7]     # lon0,lat0,lon1,lat1 -- Cairo -> Mediterranean, both branches
SITES = {                            # lon, lat, label
    "Talkha fert.+PS": (31.385, 31.05), "Kafr Saad PS": (31.68, 31.40),
    "Mansoura": (31.38, 31.04), "Cairo": (31.24, 30.06), "Damietta": (31.81, 31.42),
}
REFS = {"Talkha fert.+PS": (31.385, 31.05), "Kafr Saad PS": (31.68, 31.40),
        "Mansoura city": (31.38, 31.04), "central-Delta": (31.05, 30.85),
        "DESERT (E) ref": (32.15, 30.70), "Mediterranean ref": (31.9, 31.85)}


def region_means(cid, band, scale=7000, t0="2019-01-01", t1="2025-01-01"):
    img = ee.ImageCollection(cid).select(band).filterDate(t0, t1).mean()
    out = {}
    for n, (lo, la) in REFS.items():
        out[n] = img.reduceRegion(ee.Reducer.mean(), ee.Geometry.Point(lo, la).buffer(6000),
                                  scale, bestEffort=True).get(band).getInfo()
    return out


def thumb(cid, band, vmin, vmax, palette, t0, t1, scale=1e6):
    """Server-rendered PNG (fast) instead of client-side sampleRectangle."""
    img = ee.ImageCollection(cid).select(band).filterDate(t0, t1).mean().multiply(scale)
    url = img.getThumbURL({"region": ee.Geometry.Rectangle(BBOX), "dimensions": 512,
                           "min": vmin, "max": vmax, "palette": palette, "format": "png"})
    fn = f"/tmp/tropomi_{band}.png"
    urllib.request.urlretrieve(url, fn)
    return mpimg.imread(fn)


def yearly(cid, band, site):
    lo, la = SITES[site]; g = ee.Geometry.Point(lo, la).buffer(6000); vals = []
    for y in range(2019, 2026):
        v = (ee.ImageCollection(cid).select(band).filterDate(f"{y}-01-01", f"{y+1}-01-01").mean()
             .reduceRegion(ee.Reducer.mean(), g, 7000, bestEffort=True).get(band).getInfo())
        vals.append((y, v))
    return vals


def main():
    ee.Initialize()
    NO2 = ("COPERNICUS/S5P/OFFL/L3_NO2", "tropospheric_NO2_column_number_density")
    SO2 = ("COPERNICUS/S5P/OFFL/L3_SO2", "SO2_column_number_density")

    print("== TROPOMI NO2 tropospheric column (2019-2024 mean, mol/m2) ==")
    no2 = region_means(*NO2); desert = no2["DESERT (E) ref"]
    rows = []
    for k, v in no2.items():
        print(f"  {k:20s}: {v:.3e}  x{v/desert:.2f} vs desert")
        rows.append({"gas": "NO2", "site": k, "column_mol_m2": v, "x_vs_desert": round(v / desert, 2)})
    print("== TROPOMI SO2 column (combustion tracer, mol/m2) ==")
    so2 = region_means(*SO2); sdes = so2["DESERT (E) ref"]
    for k, v in so2.items():
        print(f"  {k:20s}: {v:.3e}  x{v/sdes:.2f} vs desert")
        rows.append({"gas": "SO2", "site": k, "column_mol_m2": v, "x_vs_desert": round(v / sdes, 2) if sdes else None})
    print("== NO2 yearly at Talkha ==")
    for y, v in yearly(*NO2, "Talkha fert.+PS"):
        print(f"  {y}: {v:.3e}")

    # maps (server-rendered thumbnails; NO2 = 1-yr for speed, SO2 = 3-yr to beat noise)
    INF = ["#000004", "#420a68", "#932667", "#dd513a", "#fca50a", "#fcffa4"]
    CIV = ["#00224e", "#35456c", "#666970", "#958f78", "#cbb76a", "#f9e721"]
    ext = [BBOX[0], BBOX[2], BBOX[1], BBOX[3]]
    n2max, s2max = 120.0, 350.0     # µmol/m2 display ceilings
    imgs = [("TROPOMI NO$_2$ (tropospheric column, µmol/m², 2023 mean)",
             thumb(*NO2, 0, n2max, INF, "2023-01-01", "2024-01-01"), INF, n2max),
            ("TROPOMI SO$_2$ (column, µmol/m², 2022–24 mean) — combustion tracer",
             thumb(*SO2, 0, s2max, CIV, "2022-01-01", "2025-01-01"), CIV, s2max)]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, (tit, im_arr, pal, vmax) in zip(axs, imgs):
        ax.imshow(im_arr, extent=ext, origin="upper", aspect="auto")
        cmap = LinearSegmentedColormap.from_list("p", pal)
        plt.colorbar(ScalarMappable(Normalize(0, vmax), cmap), ax=ax, fraction=0.046, pad=0.04)
        for name, (lo, la) in SITES.items():
            mk = "*" if "PS" in name or "fert" in name else "o"
            ax.scatter([lo], [la], s=120 if mk == "*" else 45, c="cyan", marker=mk, edgecolor="k", linewidths=.6, zorder=5)
            ax.annotate(name, (lo, la), textcoords="offset points", xytext=(5, 4), fontsize=7.5, color="white", zorder=6)
        ax.set_title(tit, fontsize=9); ax.set_xlabel("lon"); ax.set_ylabel("lat")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    fig.suptitle("Making the invisible visible: Sentinel-5P/TROPOMI air-column pollution over the Nile Delta, 2019–2024\n"
                 "(the Damietta-branch industrial/thermal sources emit NO₂ & SO₂ that optical water sensors cannot see)",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "damietta_tropomi.png"); fig.savefig(OUT / "damietta_tropomi.pdf"); plt.close(fig)
    with (OUT / "damietta_tropomi.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["gas", "site", "column_mol_m2", "x_vs_desert"]); w.writeheader(); w.writerows(rows)
    print("wrote damietta_tropomi.png / .csv")


if __name__ == "__main__":
    main()
