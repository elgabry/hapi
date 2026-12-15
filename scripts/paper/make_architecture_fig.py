"""Fig 2 — HAPI two-tier architecture schematic (rendered, not data-derived).

Clean vertical pipeline: open data -> engine -> database -> snapshot -> web -> portal.
Boxes auto-size to their text (nothing overflows); arrows sit in the gaps between
boxes (never over text); fonts are uniform (one weight/size for titles, one for body).
The two tiers are shown by colour (amber = on-premises compute, green = public serve)
and a tier tag in the relevant box titles.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[2] / "docs" / "paper" / "figures"
INK = "#14213d"
BLUE, AMBER, GREEN, PURPLE = "#eef4fb", "#fdf3e3", "#eef9ee", "#f4eefb"
BLUE_E, AMBER_E, GREEN_E, PURPLE_E = "#1f78b4", "#f5a623", "#2ca02c", "#7b4fab"

TITLE_SZ, BODY_SZ = 9.4, 7.1
PAD_T, PAD_B, TITLE_H, LINE_H = 1.6, 1.6, 3.4, 2.7
CX, W = 50, 70            # all boxes centred, same width
GAP = 3.2                 # vertical gap (holds the connecting arrow)

fig, ax = plt.subplots(figsize=(8.4, 8.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.text(CX, 97, "HAPI — two-tier open architecture", ha="center", va="center",
        fontsize=13, fontweight="bold", color=INK)

def box(y_top, title, body, fc, ec):
    """Draw an auto-sized box whose text is guaranteed to fit, return its bottom y."""
    h = PAD_T + TITLE_H + len(body) * LINE_H + PAD_B
    y_bot = y_top - h
    x = CX - W / 2
    ax.add_patch(FancyBboxPatch((x, y_bot), W, h, boxstyle="round,pad=0.5,rounding_size=1.6",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(CX, y_top - PAD_T - TITLE_H / 2, title, ha="center", va="center",
            fontsize=TITLE_SZ, fontweight="bold", color=INK)
    for i, line in enumerate(body):
        ax.text(CX, y_top - PAD_T - TITLE_H - LINE_H * (i + 0.5), line, ha="center",
                va="center", fontsize=BODY_SZ, color=INK)
    return y_bot

def arrow(y_from, y_to, label=""):
    ax.add_patch(FancyArrowPatch((CX, y_from), (CX, y_to), arrowstyle="-|>",
                 mutation_scale=15, lw=1.6, color=INK))
    if label:
        ax.text(CX + W / 2 - 1, (y_from + y_to) / 2, label, ha="right", va="center",
                fontsize=6.6, style="italic", color="#5b6b80")

# --- the pipeline, top to bottom (each box auto-sizes; arrows live in the GAPs) ---
y = 92
BOXES = [
    ("Open satellite & reanalysis data",
     ["Sentinel-1/-2/-3 · Landsat · GRACE/GRACE-FO · ICESat-2 · SWOT · DAHITI/Hydroweb/C3S",
      "CLMS · ERA5-Land · WaPOR · JRC Global Surface Water"], BLUE, BLUE_E, "acquire"),
    ("Observatory engine  —  Tier 1 (on-premises)",
     ["Google Earth Engine  +  direct mission ingestion",
      "retrieval under the no-synthetic-data · honest-gaps · cross-sensor guardrails"], AMBER, AMBER_E, ""),
    ("Authoritative observatory database",
     ["version-controlled SpatiaLite/SQLite · rebuilds from committed inputs (no network)"], AMBER, AMBER_E, "publish snapshot"),
    ("Read-only snapshot",
     ["full copy, or slim ~30 MB — all served tables at full fidelity"], GREEN, GREEN_E, ""),
    ("Public web tier  —  Tier 2 (public)",
     ["GEE-free · computation-free · FastAPI + MapLibre · serves, never recomputes"], GREEN, GREEN_E, "visualise"),
    ("HAPI continental portal",
     ["11 basins · ~60 waterbodies · open, auditable, reproducible",
      "https://hapi.africa-admir.org"], PURPLE, PURPLE_E, ""),
]
for title, body, fc, ec, lbl in BOXES:
    y_bot = box(y, title, body, fc, ec)
    y_next = y_bot - GAP
    arrow(y_bot, y_bot - GAP + 0.3, lbl)
    y = y_next

fig.savefig(OUT / "fig_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "fig_architecture.png")
