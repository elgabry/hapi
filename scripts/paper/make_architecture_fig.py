"""Fig 2 — HAPI two-tier architecture schematic (rendered, not data-derived).

Clean vertical flow with a left (on-premises compute) / right (public serve) split:
  open data -> Tier-1 engine -> authoritative DB -> snapshot -> Tier-2 web -> portal
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[2] / "docs" / "paper" / "figures"
INK = "#14213d"
CY, AM, GR, PU = "#1f78b4", "#f5a623", "#2ca02c", "#7b4fab"

fig, ax = plt.subplots(figsize=(8.6, 6.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

# on-premises / public background panels
ax.add_patch(FancyBboxPatch((1.5, 18), 55, 60, boxstyle="round,pad=0.4,rounding_size=1.5",
                            fc="#f7f3ea", ec="#e4d9bf", lw=1))
ax.add_patch(FancyBboxPatch((60, 18), 38.5, 60, boxstyle="round,pad=0.4,rounding_size=1.5",
                            fc="#eef7ee", ec="#cfe6cf", lw=1))
ax.text(29, 76.6, "TIER 1 — on-premises (compute)", ha="center", fontsize=8.2,
        color="#9a7b2e", fontweight="bold")
ax.text(79.2, 76.6, "TIER 2 — public (serve)", ha="center", fontsize=8.2,
        color="#2f7d32", fontweight="bold")

def box(x, y, w, h, title, body, fc, ec, tsize=9.3, bsize=7.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.8",
                                fc=fc, ec=ec, lw=1.5))
    ax.text(x + w/2, y + h - 2.6, title, ha="center", va="top", fontsize=tsize,
            fontweight="bold", color=INK)
    ax.text(x + w/2, y + h - 6.6, body, ha="center", va="top", fontsize=bsize, color=INK)

def arrow(x1, y1, x2, y2, txt="", color=INK, tx=0, ty=0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=15, lw=1.5, color=color,
                 connectionstyle="arc3,rad=0"))
    if txt:
        ax.text((x1+x2)/2 + tx, (y1+y2)/2 + ty, txt, ha="center", fontsize=6.9,
                color=color, style="italic")

ax.text(50, 97, "HAPI — two-tier open architecture", ha="center", fontsize=12.5,
        fontweight="bold", color=INK)

# top: open data (full width)
box(6, 83, 88, 11, "Open satellite & reanalysis data",
    "Sentinel-1/-2/-3 · Landsat · GRACE/GRACE-FO · ICESat-2 · SWOT · DAHITI/Hydroweb/C3S\n"
    "Copernicus Land Monitoring Service · ERA5-Land · WaPOR · JRC Global Surface Water",
    "#eef4fb", CY, tsize=9.6)

# Tier 1 engine
box(5, 47, 48, 26, "Observatory engine",
    "Google Earth Engine + direct mission ingestion\n"
    "(PO.DAAC · Copernicus Data Space · NASA Earthdata)\n\n"
    "Retrieval: hypsometric area→level inversion ·\n"
    "SAR/optical fusion · S2 water-quality proxies ·\n"
    "open-water evaporation · GRACE TWSA · kinematics\n\n"
    "Guardrails: no synthetic data · honest gaps ·\n"
    "independent cross-sensor validation",
    "#fdf3e3", AM, bsize=7.0)

# authoritative DB
box(5, 23, 48, 11, "Authoritative observatory database",
    "SpatiaLite/SQLite · version-controlled schema ·\n"
    "versioned migrations · rebuilds from committed\n"
    "inputs with no network access",
    "#eef4fb", CY)

# snapshot (bridge, right column top)
box(63, 60, 32, 10, "Read-only snapshot",
    "full copy OR slim ~30 MB\n(all dashboard tables, full fidelity)",
    "#eef9ee", GR, tsize=8.8)

# Tier 2 web
box(63, 37, 32, 18, "Public web tier",
    "GEE-free · computation-free\nlightweight deps only\n\n"
    "FastAPI + MapLibre dashboard\nautomatic TLS\n\nserves — never recomputes",
    "#eef9ee", GR, tsize=9.0)

# bottom: portal/users (full width)
box(6, 5, 88, 10, "HAPI continental portal",
    "riparian ministries · researchers · responders · the public  —  one open, auditable,\n"
    "reproducible platform   (11 basins · ~60 waterbodies · https://hapi.africa-admir.org)",
    "#f4eefb", PU, tsize=9.6)

# flow arrows (no text overlap: labels offset to clear sides)
arrow(50, 83, 29, 73, "acquire", tx=-5, ty=1.5)
arrow(29, 47, 29, 34)                                   # engine -> DB
arrow(53, 28.5, 63, 65, "publish\nsnapshot", tx=4.5, ty=-1)   # DB -> snapshot
arrow(79, 60, 79, 55)                                   # snapshot -> web tier
arrow(79, 37, 60, 15, "visualise", tx=5, ty=2)          # web tier -> portal
arrow(29, 23, 40, 15, "", color=INK)                    # engine/DB side -> portal

fig.savefig(OUT / "fig_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "fig_architecture.png")
