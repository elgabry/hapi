"""Generate HAPI paper figures & tables from REAL committed data.

Outputs to docs/paper/figures/. Every figure traces to a committed CSV or a basin
DB; nothing is synthetic. Run from repo root with the ai-gpu venv.
"""
from __future__ import annotations
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10,
    "font.family": "sans-serif", "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "figure.facecolor": "white",
})
CY, AM, GR, RD = "#1f78b4", "#f5a623", "#2ca02c", "#d62728"

BASINS = {  # basin -> (db, registry)
    "nile": ("data/inwo_observatory.sqlite", "reservoirs.yaml"),
    "rufiji": ("data/inwo_rufiji.sqlite", "config/reservoirs_rufiji.yaml"),
    "zambezi": ("data/inwo_zambezi.sqlite", "config/reservoirs_zambezi.yaml"),
    "volta": ("data/inwo_volta.sqlite", "config/reservoirs_volta.yaml"),
    "niger": ("data/inwo_niger.sqlite", "config/reservoirs_niger.yaml"),
    "senegal": ("data/inwo_senegal.sqlite", "config/reservoirs_senegal.yaml"),
    "orange": ("data/inwo_orange.sqlite", "config/reservoirs_orange.yaml"),
    "chad": ("data/inwo_chad.sqlite", "config/reservoirs_chad.yaml"),
    "congo": ("data/inwo_congo.sqlite", "config/reservoirs_congo.yaml"),
    "rift": ("data/inwo_rift.sqlite", "config/reservoirs_rift.yaml"),
    "limpopo": ("data/inwo_limpopo.sqlite", "config/reservoirs_limpopo.yaml"),
}
LABEL = {"nile": "Nile", "rufiji": "Rufiji", "zambezi": "Zambezi", "volta": "Volta",
         "niger": "Niger", "senegal": "Senegal", "orange": "Orange", "chad": "Lake Chad",
         "congo": "Congo", "rift": "E. Afr. Rift", "limpopo": "Limpopo"}


def _ro(p):
    c = sqlite3.connect(f"file:{ROOT/p}?mode=ro", uri=True); c.row_factory = sqlite3.Row
    return c


def to_md(df: pd.DataFrame) -> str:
    """Minimal GitHub-markdown table (avoids the optional 'tabulate' dep)."""
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body]) + "\n"


# ---------------------------------------------------------------- Table 2: coverage
def coverage_table():
    import yaml
    rows = []
    for b, (db, reg) in BASINS.items():
        if not (ROOT / db).exists():
            continue
        cfg = yaml.safe_load((ROOT / reg).read_text())["reservoirs"]
        con = _ro(db)
        kin = obs = area = conf = 0
        for rid in cfg:
            has_kin = con.execute("SELECT 1 FROM reservoir_kinematics WHERE asset_id=? LIMIT 1", (rid,)).fetchone()
            has_obs = con.execute("SELECT 1 FROM altimetry_readings a JOIN insitu_stations s ON s.id=a.station_id "
                                  "WHERE a.reservoir_id=? AND s.fusion_role='assimilation' LIMIT 1", (rid,)).fetchone()
            has_sar = con.execute("SELECT 1 FROM water_area_sar WHERE reservoir_id=? AND water_km2 IS NOT NULL LIMIT 1", (rid,)).fetchone()
            if has_kin: kin += 1
            elif has_obs: obs += 1
            elif has_sar: area += 1
            else: conf += 1
        con.close()
        rows.append({"Basin": LABEL[b], "Waterbodies": len(cfg), "Quantified": kin,
                     "Observed level": obs, "Area only": area, "Configured": conf})
    df = pd.DataFrame(rows)
    tot = {"Basin": "**Total**", "Waterbodies": df["Waterbodies"].sum(), "Quantified": df["Quantified"].sum(),
           "Observed level": df["Observed level"].sum(), "Area only": df["Area only"].sum(),
           "Configured": df["Configured"].sum()}
    df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
    df.to_csv(OUT / "table2_coverage.csv", index=False)
    (OUT / "table2_coverage.md").write_text(to_md(df))
    print("Table 2 coverage:\n", df.to_string(index=False))
    return df


# ---------------------------------------------------------------- Fig: GRACE TWSA (Nile)
def fig_grace():
    d = pd.read_csv(ROOT / "data/grace/podaac_regional_twsa.csv")
    d = d[(d.region_id == "nile_basin") & (d.coastline_resolution_improvement == True)].copy()
    if d.empty:
        d = pd.read_csv(ROOT / "data/grace/podaac_regional_twsa.csv")
        d = d[d.region_id == "nile_basin"].copy()
    d["t"] = pd.to_datetime(d.month + "-01")
    d = d.sort_values("t")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.axhline(0, color="k", lw=0.6, alpha=0.5)
    ax.fill_between(d.t, d.twsa_cm - d.uncertainty_cm, d.twsa_cm + d.uncertainty_cm,
                    color=CY, alpha=0.2, lw=0)
    ax.plot(d.t, d.twsa_cm, color=CY, lw=1.3)
    ax.set_ylabel("TWSA (cm equiv. water)")
    ax.set_title(f"GRACE/GRACE-FO total water storage anomaly — Nile basin (JPL mascon, CRI)  n={len(d)}")
    fig.savefig(OUT / "fig_grace_twsa_nile.png")
    plt.close(fig)
    print(f"Fig GRACE: {len(d)} months {d.month.min()}..{d.month.max()}")


# ---------------------------------------------------------------- Fig: Lake Chad area
def fig_chad():
    d = pd.read_csv(ROOT / "data/water_area_jrc/CHAD_jrc_monthly.csv")
    d = d[d.coverage >= 0.5].copy()
    d["t"] = pd.to_datetime(d.date)
    d = d[d.area_km2 > 0].sort_values("t")
    d["yr"] = d.t.dt.year
    ann = d.groupby("yr").area_km2.mean()
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(d.t, d.area_km2, color=CY, lw=0.5, alpha=0.4, label="monthly (JRC GSW)")
    ax.plot([pd.Timestamp(f"{y}-07-01") for y in ann.index], ann.values, color=RD, lw=1.8, label="annual mean")
    ax.set_ylabel("Open-water area (km²)")
    ax.set_title(f"Lake Chad open-water surface area, JRC Global Surface Water ({d.yr.min()}–{d.yr.max()})")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "fig_chad_area.png")
    plt.close(fig)
    print(f"Fig Chad: {len(d)} months {d.t.min().date()}..{d.t.max().date()}, area {d.area_km2.min():.0f}-{d.area_km2.max():.0f} km2")


# ---------------------------------------------------------------- Fig+Table: WQ turbidity validation
def wq_validation():
    try:
        from scipy.stats import spearmanr
        def spear(a, b): return spearmanr(a, b).correlation
    except Exception:
        def spear(a, b):
            ra = pd.Series(a).rank().values; rb = pd.Series(b).rank().values
            return np.corrcoef(ra, rb)[0, 1]
    arc = pd.read_csv(ROOT / "data/water_quality/clms_lwq300_archive_dekadal.csv")
    # turbidity variable, monthly mean per asset
    tv = arc[arc.variable.str.contains("turb", case=False, na=False)].copy()
    tv["ym"] = tv.month.astype(str).str[:7]
    clms = tv.groupby(["reservoir_id", "ym"]).value_mean.mean().reset_index()
    rows = []
    for f in sorted((ROOT / "data/water_quality").glob("*_s2_monthly.csv")):
        aid = f.name.replace("_s2_monthly.csv", "")
        s2 = pd.read_csv(f)
        if "red_mean" not in s2 or s2.red_mean.notna().sum() < 6:
            continue
        s2["ym"] = pd.to_datetime(s2.date).dt.strftime("%Y-%m")
        c = clms[clms.reservoir_id == aid]
        m = s2[["ym", "red_mean"]].merge(c[["ym", "value_mean"]], on="ym").dropna()
        if len(m) >= 8:
            rho = spear(m.red_mean.values, m.value_mean.values)
            rows.append({"asset": aid, "rho": round(float(rho), 2), "n_months": len(m)})
    df = pd.DataFrame(rows).sort_values("rho", ascending=False).reset_index(drop=True)
    df.to_csv(OUT / "table4_wq_turbidity_validation.csv", index=False)
    (OUT / "table4_wq_turbidity_validation.md").write_text(to_md(df))
    # figure: sorted bar, colored by strength
    def col(r): return GR if r >= 0.8 else (AM if r >= 0.4 else RD)
    fig, ax = plt.subplots(figsize=(7.2, max(3.0, 0.22 * len(df))))
    ax.barh(df.asset, df.rho, color=[col(r) for r in df.rho])
    ax.axvline(0.8, color=GR, ls=":", lw=1); ax.axvline(0.4, color=AM, ls=":", lw=1)
    ax.set_xlabel("Spearman ρ  (S2 red-band turbidity proxy vs CLMS turbidity)")
    ax.invert_yaxis(); ax.set_xlim(min(-0.1, df.rho.min() - 0.05), 1.0)
    ax.set_title(f"In-house S2 turbidity proxy validated vs CLMS ({len(df)} waterbodies)\n"
                 "green ≥0.8 strong · amber 0.4–0.8 moderate · red <0.4 weak (clear lakes)")
    ax.tick_params(axis="y", labelsize=6)
    fig.savefig(OUT / "fig_wq_turbidity_validation.png")
    plt.close(fig)
    nstr = (df.rho >= 0.8).sum(); nmod = ((df.rho >= 0.4) & (df.rho < 0.8)).sum()
    print(f"WQ validation: {len(df)} assets, {nstr} strong(>=0.8), {nmod} moderate, {len(df)-nstr-nmod} weak; "
          f"top {df.iloc[0].asset}={df.iloc[0].rho}")
    return df


# ---------------------------------------------------------------- Fig: GERD quantity example
def fig_gerd():
    con = _ro("data/inwo_observatory.sqlite")
    k = pd.read_sql("SELECT timestamp, fused_elevation_masl, percent_filled, calculated_volume_km3 "
                    "FROM reservoir_kinematics WHERE asset_id='GERD' ORDER BY timestamp", con)
    con.close()
    k["t"] = pd.to_datetime(k.timestamp)
    fig, ax1 = plt.subplots(figsize=(7.2, 3.3))
    ax1.plot(k.t, k.fused_elevation_masl, color=CY, lw=1.6, label="level (m a.s.l.)")
    ax1.set_ylabel("Water level (m a.s.l.)", color=CY); ax1.tick_params(axis="y", labelcolor=CY)
    ax2 = ax1.twinx(); ax2.grid(False)
    ax2.plot(k.t, k.calculated_volume_km3, color=AM, lw=1.6, ls="--", label="volume (km³)")
    ax2.set_ylabel("Storage volume (km³)", color=AM); ax2.tick_params(axis="y", labelcolor=AM)
    ax1.set_title(f"GERD filling trajectory from open sensors — hypsometric inversion (n={len(k)} months)")
    fig.savefig(OUT / "fig_gerd_quantity.png")
    plt.close(fig)
    print(f"Fig GERD: {len(k)} months, level {k.fused_elevation_masl.min():.0f}-{k.fused_elevation_masl.max():.0f} m, "
          f"vol {k.calculated_volume_km3.min():.1f}-{k.calculated_volume_km3.max():.1f} km3, "
          f"%full {k.percent_filled.min():.0f}-{k.percent_filled.max():.0f}")


if __name__ == "__main__":
    print("=== Table 2: coverage ==="); coverage_table()
    print("\n=== Fig: GRACE ==="); fig_grace()
    print("\n=== Fig: Lake Chad ==="); fig_chad()
    print("\n=== Fig+Table: WQ turbidity validation ==="); wq_validation()
    print("\n=== Fig: GERD quantity ==="); fig_gerd()
    print("\nDONE ->", OUT)
