#!/usr/bin/env python
"""Nile Delta water-quality overview map -- the whole system on one figure.

Real JRC surface-water base with the two Nile branches, the four coastal lakes
(numbered, coloured by Sentinel-2 eutrophication) and the major drains (numbered
arrows). ALL descriptive text lives in a side-panel legend, so nothing overlaps
on the map itself. `--arabic` renders an Arabic-labelled version (حابي).

Output: docs/studies/nile_delta/delta_overview.png  (or _ar.png with --arabic)
"""
from __future__ import annotations
import sys, urllib.request
from pathlib import Path
import pandas as pd, numpy as np
import ee
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch

D = Path("docs/studies/nile_delta")
BBOX = [29.7, 30.0, 32.45, 31.75]
ROSETTA = [[31.13,30.18],[31.00,30.36],[30.93,30.52],[30.87,30.68],[30.82,30.82],[30.72,30.97],[30.64,31.13],[30.52,31.25],[30.42,31.40]]
DAMIETTA = [[31.13,30.18],[31.19,30.46],[31.24,30.60],[31.25,30.72],[31.33,30.90],[31.38,31.04],[31.51,31.19],[31.66,31.35],[31.81,31.42],[31.84,31.52]]
# lake: (lon, lat, id-number)
LAKES = {"manzala": (32.02, 31.26, 1), "burullus": (30.72, 31.48, 2), "idku": (30.22, 31.26, 3), "maryut": (29.90, 31.11, 4)}
# drain: number -> (outfall lon,lat, from lon,lat)
DRAINS = {1: (32.02, 31.12, 31.95, 30.80), 2: (31.86, 31.13, 31.80, 30.80),
          3: (30.92, 31.53, 30.96, 31.22), 4: (29.93, 31.07, 30.00, 30.85)}
CITIES = [  # lon, lat, en, ar, dx, dy  (label offset in points, chosen to avoid clashes)
    (31.24, 30.06, "Cairo", "القاهرة", 4, -9),
    (29.92, 31.20, "Alexandria", "الإسكندرية", -6, 6),
    (31.38, 31.04, "Mansoura", "المنصورة", 5, -8),
    (31.81, 31.42, "Damietta", "دمياط", 5, 3),
    (32.30, 31.26, "Port Said", "بورسعيد", 4, 5),
]
def _setup_arabic_fallback():
    """Register Arabic + Latin fonts and enable matplotlib glyph-level fallback
    (Arabic from Noto Naskh, Latin/digits/symbols from DejaVu Sans)."""
    for f in ["/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
              "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf"]:
        try:
            font_manager.fontManager.addfont(f)
        except Exception:
            pass
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Naskh Arabic", "DejaVu Sans"]


def make(arabic=False):
    ee.Initialize()
    if arabic:
        import arabic_reshaper
        from bidi.algorithm import get_display
        _setup_arabic_fallback()
        def R(t): return get_display(arabic_reshaper.reshape(t))
    else:
        def R(t): return t
    fk = {}

    occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    url = occ.getThumbURL({"region": ee.Geometry.Rectangle(BBOX), "dimensions": 900, "min": 0, "max": 100,
                           "palette": ["ffffff", "cfe8f3", "7fb9d8", "2b6ca3", "08306b"], "format": "png"})
    fn = "/tmp/delta_jrc_base.png"; urllib.request.urlretrieve(url, fn)
    base = mpimg.imread(fn)
    ndci = pd.read_csv(D / "delta_lakes_s2_monthly.csv").groupby("lake").ndci.mean().to_dict()
    ext = [BBOX[0], BBOX[2], BBOX[1], BBOX[3]]

    fig, (ax, axl) = plt.subplots(1, 2, figsize=(14.5, 7.4), gridspec_kw={"width_ratios": [4, 1.35]})
    ax.imshow(base, extent=ext, origin="upper", aspect="auto")
    # branches
    lab = {"rosetta": ("Rosetta br.", "فرع رشيد", "#08519c"), "damietta": ("Damietta br.", "فرع دمياط", "#6a51a3")}
    for wp, key in [(ROSETTA, "rosetta"), (DAMIETTA, "damietta")]:
        a = np.array(wp); en, ar, c = lab[key]
        ax.plot(a[:, 0], a[:, 1], color=c, lw=2.6, alpha=.9)
    ax.annotate(R("فرع رشيد" if arabic else "Rosetta br."), (30.66, 30.86), color="#08519c", fontsize=9,
                fontweight="bold", rotation=58, **fk,
                bbox=dict(fc="white", ec="none", alpha=.6, pad=0.5))
    ax.annotate(R("فرع دمياط" if arabic else "Damietta br."), (31.30, 30.74), color="#6a51a3", fontsize=9,
                fontweight="bold", rotation=52, **fk, bbox=dict(fc="white", ec="none", alpha=.6, pad=0.5))
    # lakes -- numbered coloured circles (numbers only; text in side panel)
    sm = ScalarMappable(Normalize(-0.02, 0.03), plt.get_cmap("YlOrRd"))
    for lk, (lo, la, num) in LAKES.items():
        ax.scatter([lo], [la], s=620, c=[sm.to_rgba(ndci.get(lk, 0))], edgecolor="k", linewidths=1.3, zorder=5)
        ax.text(lo, la, str(num), ha="center", va="center", fontsize=12, fontweight="bold", color="k", zorder=6)
    # drains -- numbered red arrows
    for num, (to_lo, to_la, fr_lo, fr_la) in DRAINS.items():
        ax.add_patch(FancyArrowPatch((fr_lo, fr_la), (to_lo, to_la), arrowstyle="-|>", mutation_scale=15,
                                     color="#b30000", lw=2.0, zorder=4))
        ax.scatter([fr_lo], [fr_la], s=150, c="#b30000", marker="D", edgecolor="white", linewidths=.8, zorder=5)
        ax.text(fr_lo, fr_la, f"D{num}", ha="center", va="center", fontsize=7, color="white", fontweight="bold", zorder=6)
    # cities -- small squares, pre-tuned offsets
    for lo, la, en, ar, dx, dy in CITIES:
        ax.scatter([lo], [la], s=22, c="k", marker="s", zorder=7)
        ax.annotate(R(ar if arabic else en), (lo, la), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.5, color="k", zorder=7, **fk, bbox=dict(fc="white", ec="none", alpha=.55, pad=0.4))
    cb = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label(R("تغذّي مغذّياتيّ للبحيرة (متوسط NDCI)" if arabic else "lake eutrophication (mean NDCI)"), fontsize=8, **fk)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel(R("خط الطول" if arabic else "longitude")); ax.set_ylabel(R("خط العرض" if arabic else "latitude"))
    ax.set_title(R("منظومة مياه دلتا النيل: فرعان (عكارة مُدارة) → أربع بحيرات ساحلية مفرطة التغذية"
                   if arabic else
                   "The Nile Delta water system: two branches (turbidity-managed) → four hypereutrophic coastal lakes")
                 , fontsize=10.5, **fk)

    # ---- side-panel legend (all descriptive text here -> no overlap on map) ----
    axl.axis("off")
    ha = "right" if arabic else "left"
    x0 = 0.98 if arabic else 0.02
    y = 0.98
    def line(txt, dy=0.045, color="k", size=9, bold=False):
        nonlocal y
        axl.text(x0, y, R(txt), ha=ha, va="top", fontsize=size, color=color,
                 fontweight=("bold" if bold else "normal"), transform=axl.transAxes, **fk)
        y -= dy
    lakes_hdr = "البحيرات (مرقّمة على الخريطة)" if arabic else "Lakes (numbered on map)"
    LK = {1: ("Manzala", "المنزلة", "manzala"), 2: ("Burullus", "البرلس", "burullus"),
          3: ("Idku", "إدكو", "idku"), 4: ("Maryut", "مريوط", "maryut")}
    line(lakes_hdr, bold=True, size=10)
    for num in [1, 2, 3, 4]:
        en, ar, key = LK[num]
        nm = ar if arabic else en
        line(f"{num} — {nm}  (NDCI {ndci.get(key,0):+.3f})", size=8.5)
    y -= 0.02
    line("المصارف (أسهم حمراء)" if arabic else "Drains (red arrows)", bold=True, size=10)
    DR = {1: ("D1 Bahr el-Baqar → Manzala (worst)", "D1 بحر البقر ← المنزلة (الأسوأ)"),
          2: ("D2 Bahr Hadous → Manzala", "D2 بحر حادوس ← المنزلة"),
          3: ("D3 Gharbia/Kitchener → Burullus/sea", "D3 الغربية/كتشنر ← البرلس/البحر"),
          4: ("D4 El-Qalaa/Umum → Maryut", "D4 القلعة/العموم ← مريوط")}
    for num in [1, 2, 3, 4]:
        line(DR[num][1] if arabic else DR[num][0], size=8.2, dy=0.05)
    y -= 0.02
    line("قراءة الخريطة" if arabic else "How to read", bold=True, size=10)
    guide = (["كلما احمرّت البحيرة زاد التغذّي المغذّياتي.", "الفرعان يخفيان الحِمل، المصارف تنقله،", "والبحيرات تكشفه."]
             if arabic else
             ["Redder lake = more eutrophic.", "Branches hide the load, drains carry it,", "lakes reveal it."])
    for g in guide:
        line(g, size=8.2, dy=0.042)
    line("حابي · المرصد الأفريقي للمياه — NRIAG/ADMiR" if arabic else "Hapi African Water Observatory — NRIAG/ADMiR",
         size=7.5, dy=0.04, color="#555")

    out = D / (f"delta_overview_ar.png" if arabic else "delta_overview.png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", out, "| lake NDCI:", {k: round(v, 3) for k, v in ndci.items()})


if __name__ == "__main__":
    make(arabic="--arabic" in sys.argv)
