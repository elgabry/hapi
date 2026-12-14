#!/usr/bin/env python
"""Build a <2 min bilingual (AR/EN) captioned walkthrough of the Hapi light site.

Composites each captured tab screenshot with a bottom caption band (English +
Arabic), plus a title and outro card, then assembles them into an MP4 with soft
crossfades via ffmpeg. Arabic is shaped with Pillow's RAQM (HarfBuzz) engine +
direction='rtl' (raw text, no manual reshaping). No audio.
"""
from __future__ import annotations
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "media" / "video" / "shots"
FR = ROOT / "media" / "video" / "frames"; FR.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "media" / "video" / "hapi_light_tour.mp4"

W, H = 1600, 900
BG = (8, 12, 20)
CYAN = (34, 211, 238)
INK = (231, 244, 255)
MUTED = (140, 165, 200)
AR_COL = (190, 220, 245)
FEN = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FEN_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FAR = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf"


def ef(sz): return ImageFont.truetype(FEN, sz)
def efr(sz): return ImageFont.truetype(FEN_R, sz)
def af(sz): return ImageFont.truetype(FAR, sz, layout_engine=ImageFont.Layout.RAQM)


def draw_ar(d, xy_right_top, text, f, fill):
    """Right-anchored RTL Arabic at (right_x, top_y)."""
    rx, ty = xy_right_top
    w = d.textlength(text, font=f, direction="rtl")
    d.text((rx - w, ty), text, font=f, fill=fill, direction="rtl")


def caption_band(img, label, en, arabic, accent=CYAN):
    band_h = 250
    grad = Image.new("RGBA", (W, band_h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(band_h):
        a = int(245 * (y / band_h) ** 1.3)
        gd.line([(0, y), (W, y)], fill=(6, 10, 18, a))
    img.paste(grad, (0, H - band_h), grad)
    d = ImageDraw.Draw(img)
    x0, y0 = 70, H - 172
    fl = ef(26)
    lw = d.textlength(label.upper(), font=fl)
    d.rounded_rectangle([x0, y0, x0 + lw + 34, y0 + 44], radius=9,
                        fill=(9, 20, 33), outline=accent, width=2)
    d.text((x0 + 17, y0 + 8), label.upper(), font=fl, fill=accent)
    d.text((x0, y0 + 62), en, font=ef(33), fill=INK)
    draw_ar(d, (W - 70, y0 + 114), arabic, af(34), AR_COL)


def tab_frame(shot, label, en, arabic, out):
    img = Image.open(SHOTS / shot).convert("RGB").resize((W, H))
    caption_band(img, label, en, arabic)
    img.save(FR / out)


def card(out, lines):
    """lines = [(text, kind in {'en','enr','ar'}, size, color)] centered."""
    img = Image.new("RGBA", (W, H), BG + (255,))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([W * 0.2, -H * 0.5, W * 0.8, H * 0.4],
                                 fill=(13, 24, 48, 130))
    img = Image.alpha_composite(img, glow).convert("RGB")
    d = ImageDraw.Draw(img)
    total = sum(sz + 24 for _, _, sz, _ in lines)
    y = (H - total) // 2
    for text, kind, sz, col in lines:
        if kind == "ar":
            f = af(sz)
            w = d.textlength(text, font=f, direction="rtl")
            d.text(((W - w) // 2, y), text, font=f, fill=col, direction="rtl")
        else:
            f = ef(sz) if kind == "en" else efr(sz)
            w = d.textlength(text, font=f)
            d.text(((W - w) // 2, y), text, font=f, fill=col)
        y += sz + 24
    d.line([(W // 2 - 90, y + 8), (W // 2 + 90, y + 8)], fill=CYAN, width=3)
    img.save(FR / out)


# ---- title + tabs + outro (Arabic lines are pure Arabic: Noto Naskh has no Latin)
card("00_title.png", [
    ("INWO — Nile Basin Water Observatory", "en", 58, INK),
    ("منصة حابي، الرصد المتكامل لمياه حوض النيل", "ar", 52, CYAN),
    ("Satellite monitoring of water quantity & quality · updated daily", "enr", 30, MUTED),
    ("رصد كمية ونوعية المياه بالأقمار الصناعية، يُحدَّث يومياً", "ar", 32, MUTED),
])

TABS = [
    ("1_kinematics.png", "Basin Kinematics",
     "Basin flow network — reservoir levels, % filled, storage & lag",
     "شبكة تدفق الحوض، مناسيب الخزانات ونسبة الامتلاء والتخزين وزمن الانتقال", "01_kinematics.png"),
    ("2_quantity.png", "Water Quantity",
     "Water levels & storage from satellite altimetry and surface area",
     "مناسيب وتخزين المياه من قياس الارتفاع الفضائي والمساحة السطحية", "02_quantity.png"),
    ("3_quality.png", "Water Quality",
     "Chlorophyll, turbidity & algal-bloom screening from Sentinel-2",
     "الكلوروفيل والعكارة وفحص الطحالب من الأقمار الصناعية", "03_quality.png"),
    ("4_alarms.png", "Alarms",
     "Automatic alerts on rapid storage change & water-quality thresholds",
     "تنبيهات تلقائية عند التغيّر السريع في التخزين وتجاوز حدود جودة المياه", "04_alarms.png"),
    ("5_climate.png", "Climate",
     "Precipitation & reanalysis — ERA5-Land, CHIRPS, IMERG",
     "الأمطار وإعادة التحليل المناخي من الأقمار الصناعية", "05_climate.png"),
]
for shot, label, en, arb, out in TABS:
    tab_frame(shot, label, en, arb, out)

card("07_outro.png", [
    ("Read-only · satellite-based · updated daily", "en", 46, INK),
    ("بيانات فضائية للعرض فقط، تُحدَّث يومياً، بلا بيانات مُختلقة", "ar", 40, CYAN),
    ("INWO · Hapi African Water Observatory", "enr", 30, MUTED),
    ("حابي، مرصد المياه الأفريقي", "ar", 32, MUTED),
])

# ---- assemble MP4 with crossfades ----------------------------------------
frames = ["00_title.png", "01_kinematics.png", "02_quantity.png", "03_quality.png",
          "04_alarms.png", "05_climate.png", "07_outro.png"]
durs = [6, 16, 16, 15, 14, 15, 8]
XF = 0.6

inputs = []
for f, d in zip(frames, durs):
    inputs += ["-loop", "1", "-t", str(d), "-i", str(FR / f)]

parts = [f"[{i}:v]scale={W}:{H},setsar=1,fps=30,format=yuv420p[v{i}]"
         for i in range(len(frames))]
chain = ""
prev = "[v0]"
offset = durs[0] - XF
for i in range(1, len(frames)):
    outl = f"[x{i}]" if i < len(frames) - 1 else "[vout]"
    chain += f"{prev}[v{i}]xfade=transition=fade:duration={XF}:offset={offset:.2f}{outl};"
    prev = outl
    offset += durs[i] - XF
filtergraph = ";".join(parts) + ";" + chain.rstrip(";")

cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", filtergraph,
       "-map", "[vout]", "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
       "-movflags", "+faststart", str(OUT)]
print("frames built; encoding...")
r = subprocess.run(cmd, capture_output=True, text=True)
print("wrote " + str(OUT) if r.returncode == 0 else "FFMPEG ERROR:\n" + r.stderr[-1500:])
