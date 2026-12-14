#!/usr/bin/env python
"""Rosetta & Damietta branch studies -- high-resolution satellite maps + a time-lapse.

  rosetta_channel_hires.png    -- true-colour Rosetta branch (Barrage -> Rasheed mouth)
  damietta_channel_hires.png   -- true-colour Damietta branch (Barrage -> Ras el-Bar)
  talkha_closeup_hires.png     -- 10 m close-up of the Talkha fertilizer complex +
                                  power station on the Damietta branch (the invisible/
                                  thermal load source that the study identified)
  damietta_peak_timelapse.gif  -- annual true-colour of the Damietta branch 2019-2026:
                                  the 2022-2024 GERD-filling turbidity peak, then recovery

Writes to docs/studies/{rosetta,damietta}_branch/media/.
"""
from __future__ import annotations
import io, sys, urllib.request
from pathlib import Path
import ee
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ROS_DIR = Path("docs/studies/rosetta_branch/media"); ROS_DIR.mkdir(parents=True, exist_ok=True)
DAM_DIR = Path("docs/studies/damietta_branch/media"); DAM_DIR.mkdir(parents=True, exist_ok=True)


def fetch(url, tries=4, rgba=False):
    for i in range(tries):
        try:
            im = Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=180).read()))
            return im.convert("RGBA" if rgba else "RGB")
        except Exception:
            if i == tries - 1:
                raise


def dry_mosaic(bbox, y0="2024-09-01", y1="2025-04-01", cloud=20):
    g = ee.Geometry.Rectangle(bbox)
    def m(i):
        qa = i.select("QA60")
        return i.updateMask(qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0)))
    return (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(g)
            .filterDate(y0, y1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud)).map(m).median())


def tc_url(img, bbox, dim=1400, maxv=3000):
    return img.getThumbURL({"region": ee.Geometry.Rectangle(bbox), "dimensions": dim,
                            "bands": ["B4", "B3", "B2"], "min": 0, "max": maxv, "gamma": 1.1, "format": "png"})


def channel_map(name, bbox, wp, sites, out, title):
    ee.Initialize()
    im = fetch(tc_url(dry_mosaic(bbox), bbox, 1500, 3000))
    ext = [bbox[0], bbox[2], bbox[1], bbox[3]]
    fig, ax = plt.subplots(figsize=(9, 11) if (bbox[3] - bbox[1]) > (bbox[2] - bbox[0]) else (12, 8))
    ax.imshow(im, extent=ext, origin="upper", aspect="auto")
    a = np.array(wp); ax.plot(a[:, 0], a[:, 1], color="#39d0e6", lw=1.6, alpha=.5)
    for label, (lo, la), kind in sites:
        c = {"barrage": "#ffffff", "drain": "#ff5a5a", "mouth": "#7fe0ff", "city": "#ffe27a", "ind": "#ff9d3a"}[kind]
        ax.scatter([lo], [la], s=42, c=c, edgecolor="k", linewidths=.6, zorder=5)
        ax.annotate(label, (lo, la), textcoords="offset points", xytext=(5, 4), fontsize=8.5, color=c,
                    fontweight="bold", zorder=6, bbox=dict(fc="#0a1622cc", ec="none", pad=1.3))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title(title, fontsize=11)
    fig.savefig(out, dpi=220, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def rosetta_map():
    wp = [[31.13, 30.18], [31.00, 30.36], [30.93, 30.52], [30.87, 30.68], [30.82, 30.82], [30.72, 30.97], [30.64, 31.13], [30.52, 31.25], [30.42, 31.40]]
    sites = [("Delta Barrage", (31.13, 30.18), "barrage"), ("El-Rahawy drain\n(Cairo sewage)", (31.10, 30.28), "drain"),
             ("Rasheed (Rosetta) mouth", (30.42, 31.42), "mouth")]
    channel_map("rosetta", [30.30, 30.12, 31.22, 31.50], wp, sites, ROS_DIR / "rosetta_channel_hires.png",
                "Rosetta (Rashid) branch — Sentinel-2 true colour (10 m): Delta Barrage → Rasheed mouth")


def damietta_map():
    wp = [[31.13, 30.18], [31.19, 30.46], [31.24, 30.60], [31.25, 30.72], [31.33, 30.90], [31.38, 31.04], [31.51, 31.19], [31.66, 31.35], [31.81, 31.42], [31.84, 31.52]]
    sites = [("Delta Barrage", (31.13, 30.18), "barrage"), ("Zifta Barrage", (31.25, 30.71), "city"),
             ("Mansoura/Talkha\n(fertilizer + power)", (31.38, 31.05), "ind"), ("Faraskour Dam", (31.66, 31.34), "barrage"),
             ("Damietta / Ras el-Bar", (31.82, 31.46), "mouth")]
    channel_map("damietta", [31.02, 30.10, 31.95, 31.58], wp, sites, DAM_DIR / "damietta_channel_hires.png",
                "Damietta (Dumyat) branch — Sentinel-2 true colour (10 m): Delta Barrage → Damietta / Ras el-Bar")


def talkha_closeup():
    ee.Initialize()
    bb = [31.30, 30.98, 31.47, 31.11]
    im = fetch(tc_url(dry_mosaic(bb), bb, 1300, 2600))
    ext = [bb[0], bb[2], bb[1], bb[3]]
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(im, extent=ext, origin="upper", aspect="auto")
    for label, (lo, la), c in [("Talkha fertilizer complex\n(ammonia + organics)", (31.375, 31.055), "#ff9d3a"),
                               ("Talkha power station\n(heated cooling water)", (31.39, 31.045), "#ff5a5a"),
                               ("Omar-Bek drain\n(coliform)", (31.31, 30.99), "#ff5a5a"),
                               ("Mansoura", (31.40, 31.04), "#ffe27a")]:
        ax.scatter([lo], [la], s=46, c=c, edgecolor="k", linewidths=.6, zorder=5)
        ax.annotate(label, (lo, la), textcoords="offset points", xytext=(6, 4), fontsize=9, color=c,
                    fontweight="bold", zorder=6, bbox=dict(fc="#0a1622cc", ec="none", pad=1.4))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("The Talkha industrial reach on the Damietta branch — Sentinel-2 true colour (~10 m)\n"
                 "the fertilizer complex, power station and Omar-Bek drain: the invisible/thermal load the optical water proxies miss", fontsize=10)
    fig.savefig(DAM_DIR / "talkha_closeup_hires.png", dpi=220, bbox_inches="tight"); plt.close(fig)
    print("wrote", DAM_DIR / "talkha_closeup_hires.png")


def damietta_peak_timelapse():
    ee.Initialize()
    bb = [31.02, 30.10, 31.95, 31.58]
    cap = "Damietta branch - Sentinel-2 true colour | the 2022-2024 GERD-filling turbidity peak, then recovery"
    frames = []
    for y in range(2019, 2027):
        img = dry_mosaic(bb, f"{y}-06-01", f"{y+1}-06-01", cloud=25)
        im = fetch(tc_url(img, bb, 900, 3000)).convert("RGB")
        d = ImageDraw.Draw(im); f = ImageFont.truetype(FB, max(30, im.height // 18)); fc = ImageFont.truetype(FB, max(14, im.height // 46))
        pad = im.height // 45
        d.rectangle([pad, pad, pad + f.size * 2.6, pad * 2 + f.size], fill=(8, 20, 33)); d.text((pad * 2, pad + pad // 2), str(y), font=f, fill=(255, 210, 90))
        tw = d.textlength(cap, font=fc); d.rectangle([0, im.height - fc.size - pad, im.width, im.height], fill=(8, 20, 33))
        d.text(((im.width - tw) / 2, im.height - fc.size - pad // 2), cap, font=fc, fill=(230, 240, 250))
        frames.append(np.array(im)); print(f"  peak frame {y}", flush=True)
    seq = [frames[0]] * 2 + frames + [frames[-1]] * 3
    imageio.mimsave(DAM_DIR / "damietta_peak_timelapse.gif", seq, duration=900, loop=0)
    print("wrote", DAM_DIR / "damietta_peak_timelapse.gif")


def _peak_timelapse(bbox, out, cap):
    ee.Initialize()
    frames = []
    for y in range(2019, 2027):
        img = dry_mosaic(bbox, f"{y}-06-01", f"{y+1}-06-01", cloud=25)
        im = fetch(tc_url(img, bbox, 900, 3000)).convert("RGB")
        d = ImageDraw.Draw(im); f = ImageFont.truetype(FB, max(30, im.height // 18)); fc = ImageFont.truetype(FB, max(14, im.height // 46))
        pad = im.height // 45
        d.rectangle([pad, pad, pad + f.size * 2.6, pad * 2 + f.size], fill=(8, 20, 33)); d.text((pad * 2, pad + pad // 2), str(y), font=f, fill=(255, 210, 90))
        tw = d.textlength(cap, font=fc); d.rectangle([0, im.height - fc.size - pad, im.width, im.height], fill=(8, 20, 33))
        d.text(((im.width - tw) / 2, im.height - fc.size - pad // 2), cap, font=fc, fill=(230, 240, 250))
        frames.append(np.array(im)); print(f"  peak frame {y}", flush=True)
    seq = [frames[0]] * 2 + frames + [frames[-1]] * 3
    imageio.mimsave(out, seq, duration=900, loop=0)
    print("wrote", out)


def damietta_peak_timelapse():
    _peak_timelapse([31.02, 30.10, 31.95, 31.58], DAM_DIR / "damietta_peak_timelapse.gif",
                    "Damietta branch - Sentinel-2 true colour | the 2022-2024 GERD-filling turbidity peak, then recovery")


def rosetta_peak_timelapse():
    _peak_timelapse([30.30, 30.12, 31.22, 31.50], ROS_DIR / "rosetta_peak_timelapse.gif",
                    "Rosetta branch - Sentinel-2 true colour | the 2022-2024 GERD-filling turbidity peak, then recovery")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["rosetta_map", "damietta_map", "talkha_closeup", "damietta_peak_timelapse"]
    for t in todo:
        try:
            globals()[t]()
        except Exception as e:
            print(f"FAILED {t}: {e}", flush=True)
