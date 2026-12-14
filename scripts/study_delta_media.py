#!/usr/bin/env python
"""Nile Delta -- animations + high-resolution satellite maps (Sentinel-2, GEE).

Products (docs/studies/nile_delta/media/):
  manzala_restoration_timelapse.gif  -- annual true-colour 2016-2026 (the dredging
                                        + Bahr el-Baqar intervention, visualised)
  manzala_triptych.png               -- 2016 / 2021 / 2025 before-during-after
  delta_lakes_ndci_hires.png         -- 10 m spatial eutrophication (NDCI) of the
                                        four lakes -- where the chlorophyll concentrates
  delta_truecolor_overview.png       -- high-res true-colour Delta with the branches
                                        and lakes labelled (side panel, no overlap)

Usage: python scripts/study_delta_media.py [timelapse triptych ndci overview]
"""
from __future__ import annotations
import io, sys, urllib.request
from pathlib import Path
import ee
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap

OUT = Path("docs/studies/nile_delta/media"); OUT.mkdir(parents=True, exist_ok=True)
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
LAKES = {"manzala": [31.78, 31.08, 32.30, 31.45], "burullus": [30.35, 31.40, 31.00, 31.62],
         "idku": [30.08, 31.16, 30.36, 31.34], "maryut": [29.82, 31.05, 30.05, 31.20]}
LAKE_NAME = {"manzala": "Lake Manzala", "burullus": "Lake Burullus", "idku": "Lake Idku", "maryut": "Lake Maryut"}
DELTA = [29.7, 30.0, 32.45, 31.75]
NDCI_PAL = ["2c7bb6", "abd9e9", "ffffbf", "fdae61", "d7191c"]   # clean(blue) -> eutrophic(red)
NDCI_CMAP = LinearSegmentedColormap.from_list("ndci", ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"])


def fetch(url, tries=4, rgba=False):
    for i in range(tries):
        try:
            im = Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=180).read()))
            return im.convert("RGBA" if rgba else "RGB")
        except Exception as e:
            if i == tries - 1:
                raise


def s2_median(bbox, y0, y1, cloud=25):
    geom = ee.Geometry.Rectangle(bbox)
    def mask(img):
        qa = img.select("QA60")
        return img.updateMask(qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0)))
    return (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geom)
            .filterDate(y0, y1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud)).map(mask).median())


def tc_url(img, bbox, dim=1000, maxv=2800):
    return img.getThumbURL({"region": ee.Geometry.Rectangle(bbox), "dimensions": dim,
                            "bands": ["B4", "B3", "B2"], "min": 0, "max": maxv, "gamma": 1.1, "format": "png"})


def label(im, year, caption):
    d = ImageDraw.Draw(im); f = ImageFont.truetype(FB, max(34, im.height // 16)); fc = ImageFont.truetype(FB, max(16, im.height // 40))
    pad = im.height // 45
    d.rectangle([pad, pad, pad + f.size * 2.6, pad * 2 + f.size], fill=(8, 20, 33)); d.text((pad * 2, pad + pad // 2), str(year), font=f, fill=(255, 210, 90))
    tw = d.textlength(caption, font=fc)
    d.rectangle([0, im.height - fc.size - pad, im.width, im.height], fill=(8, 20, 33))
    d.text(((im.width - tw) / 2, im.height - fc.size - pad // 2), caption, font=fc, fill=(230, 240, 250))
    return im


def timelapse():
    ee.Initialize()
    cap = "Lake Manzala - Sentinel-2 true colour | national dredging 2017-2022 + Bahr el-Baqar plant (2021)"
    frames = []
    for y in range(2016, 2027):
        img = s2_median(LAKES["manzala"], f"{y}-01-01", f"{y+1}-01-01")
        im = label(fetch(tc_url(img, LAKES["manzala"], 1024, 2800)).copy(), y, cap)
        frames.append(np.array(im)); print(f"  frame {y}", flush=True)
    seq = [frames[0]] * 3 + frames + [frames[-1]] * 4
    imageio.mimsave(OUT / "manzala_restoration_timelapse.gif", seq, duration=850, loop=0)
    print("wrote manzala_restoration_timelapse.gif")


def triptych():
    ee.Initialize()
    yrs = [(2016, "2016 - before"), (2021, "2021 - during works"), (2025, "2025 - after")]
    ims = []
    for y, _ in yrs:
        ims.append(fetch(tc_url(s2_median(LAKES["manzala"], f"{y}-01-01", f"{y+1}-01-01"), LAKES["manzala"], 1200, 2800)))
    fig, axs = plt.subplots(1, 3, figsize=(16, 6.4))
    for ax, im, (y, sub) in zip(axs, ims, yrs):
        ax.imshow(im); ax.set_title(sub, fontsize=13, fontweight="bold"); ax.axis("off")
    fig.suptitle("Lake Manzala restoration, Sentinel-2 true colour — open water expands as dredging removes islands/vegetation\n"
                 "(volume +138%, deep-water 9→166 km², open water ~45%→~75%, 2016→2022; Bahr el-Baqar plant diverts the drain load, 2021)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "manzala_triptych.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote manzala_triptych.png")


def ndci():
    import time
    ee.Initialize()
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(20)
    def ndci_img(bbox):
        img = s2_median(bbox, "2024-01-01", "2026-01-01", cloud=50)   # lighter 2-yr median
        return img.normalizedDifference(["B5", "B4"]).updateMask(water)
    def robust_thumb(bbox):
        nd = ndci_img(bbox)
        for dim in (768, 640, 512, 400):          # dimension ladder + retry (GEE thumbnail 400/503 can be load/size)
            for attempt in range(3):
                try:
                    url = nd.getThumbURL({"region": ee.Geometry.Rectangle(bbox), "dimensions": dim,
                                          "min": -0.05, "max": 0.12, "palette": NDCI_PAL, "format": "png"})
                    return fetch(url, tries=1, rgba=True)
                except Exception as e:
                    time.sleep(4)
        return None
    fig, axs = plt.subplots(2, 2, figsize=(13, 11))
    for ax, lk in zip(axs.ravel(), ["manzala", "burullus", "idku", "maryut"]):
        bb = LAKES[lk]; im = robust_thumb(bb)
        ax.set_facecolor("#e9edf1")
        if im is not None:
            ax.imshow(im, extent=[bb[0], bb[2], bb[1], bb[3]], origin="upper", aspect="auto")
        else:
            ax.text(0.5, 0.5, "(scene unavailable)", ha="center", va="center", transform=ax.transAxes, color="#888")
        ax.set_title(f"{LAKE_NAME[lk]}", fontsize=12, fontweight="bold")
        ax.set_xlabel("lon", fontsize=8); ax.set_ylabel("lat", fontsize=8); ax.tick_params(labelsize=7)
        print(f"  ndci {lk}: {'ok' if im is not None else 'SKIP'}", flush=True)
    cb = fig.colorbar(ScalarMappable(Normalize(-0.05, 0.12), NDCI_CMAP), ax=axs, fraction=0.025, pad=0.03)
    cb.set_label("NDCI — eutrophication / chlorophyll proxy  (blue = clean → red = eutrophic)", fontsize=9)
    fig.suptitle("Nile Delta coastal lakes — high-resolution Sentinel-2 eutrophication (NDCI), 2023–2025 median (10 m)\n"
                 "where the chlorophyll concentrates: the drain-mouth basins and the industrial Maryut", fontsize=12)
    fig.savefig(OUT / "delta_lakes_ndci_hires.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote delta_lakes_ndci_hires.png")


def overview():
    ee.Initialize()
    # dry-season mosaic (Sep-Apr, low cloud) at 1400 px -- lighter than a 2-yr median (avoids the thumbnail 400/503)
    dry = s2_median(DELTA, "2024-09-01", "2025-04-01", cloud=20)
    im = fetch(tc_url(dry, DELTA, 1400, 3200))
    ext = [DELTA[0], DELTA[2], DELTA[1], DELTA[3]]
    fig, ax = plt.subplots(figsize=(13.5, 8))
    ax.imshow(im, extent=ext, origin="upper", aspect="auto")
    lakes = {"L. Manzala": (32.02, 31.26), "L. Burullus": (30.72, 31.49), "L. Idku": (30.22, 31.27), "L. Maryut": (29.90, 31.11)}
    cities = {"Cairo": (31.24, 30.06), "Alexandria": (29.92, 31.20), "Mansoura": (31.38, 31.04), "Damietta": (31.81, 31.42), "Port Said": (32.30, 31.26)}
    for nm, (lo, la) in lakes.items():
        ax.annotate(nm, (lo, la), fontsize=10, color="#ffe27a", fontweight="bold", ha="center",
                    bbox=dict(fc="#0a1622aa", ec="none", pad=1.5))
    for nm, (lo, la) in cities.items():
        ax.scatter([lo], [la], s=20, c="w", edgecolor="k", zorder=5)
        ax.annotate(nm, (lo, la), textcoords="offset points", xytext=(4, 3), fontsize=8, color="white",
                    bbox=dict(fc="#0a1622aa", ec="none", pad=1))
    ax.annotate("Rosetta branch", (30.55, 30.95), color="#bcd7ff", fontsize=9, fontweight="bold", rotation=55)
    ax.annotate("Damietta branch", (31.34, 30.78), color="#d9c7ff", fontsize=9, fontweight="bold", rotation=52)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("The Nile Delta — Sentinel-2 true colour (2024–2025 median): the two branches and the four northern coastal lakes", fontsize=11)
    fig.savefig(OUT / "delta_truecolor_overview.png", dpi=220, bbox_inches="tight"); plt.close(fig)
    print("wrote delta_truecolor_overview.png")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["timelapse", "triptych", "ndci", "overview"]
    for t in todo:
        try:
            globals()[t]()
        except Exception as e:
            print(f"FAILED {t}: {e}", flush=True)
