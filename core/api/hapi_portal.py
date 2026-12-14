"""Hapi -- African Water Observatory: umbrella portal over the basin deployments.

Aggregates every basin in config/hapi_basins.yaml READ-ONLY: per-basin asset
summaries (kinematic state or latest observed level) and active alarm counts,
plus a spotlight asset detail with its altimetry history. Basin databases are
opened with mode=ro URIs -- the portal can never write observatory data.

Run:  uvicorn core.api.hapi_portal:app --port 8000
"""
from __future__ import annotations

import csv as _csv
import os
import sqlite3
from pathlib import Path
from typing import Optional

import yaml
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
# Which basin registry to aggregate. Defaults to the on-prem registry (full
# per-basin DBs); the public LIGHT deployment sets HAPI_BASINS_YAML to
# config/hapi_basins.light.yaml (slim DB paths + same-origin dashboard links),
# so one app_light process serves the whole African umbrella.
BASINS_YAML = Path(os.getenv("HAPI_BASINS_YAML", str(ROOT / "config" / "hapi_basins.yaml")))
STATIC = Path(__file__).resolve().parent / "static"

# The portal's data endpoints live on a router so the LIGHT app
# (core.api.app_light) can mount them into its single authenticated process;
# the FastAPI ``app`` below keeps the standalone `uvicorn hapi_portal:app` entry.
router = APIRouter()
app = FastAPI(title="Hapi -- African Water Observatory")


def _config() -> dict:
    return yaml.safe_load(BASINS_YAML.read_text())


def _ro(database: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


class AssetSummary(BaseModel):
    asset_id: str
    label: str
    river: Optional[str] = None
    status: str                      # 'kinematic' | 'observed' | 'area_only' | 'configured'
    latest_date: Optional[str] = None
    level_m: Optional[float] = None
    fsl_m: Optional[float] = None
    percent_filled: Optional[float] = None
    volume_km3: Optional[float] = None
    gross_capacity_km3: Optional[float] = None
    water_area_km2: Optional[float] = None       # latest SAR pool area (real even when level is unavailable)
    water_area_date: Optional[str] = None
    lon: Optional[float] = None                  # AOI centroid, for the continental map
    lat: Optional[float] = None


class BasinSummary(BaseModel):
    basin_id: str
    label: str
    description: Optional[str] = None
    dashboard_url: Optional[str] = None
    available: bool
    asset_count: int = 0
    kinematic_count: int = 0
    active_alarms: dict = {}
    assets: list[AssetSummary] = []


class SpotlightResponse(BaseModel):
    basin_id: str
    asset: AssetSummary
    display_name: str
    country: Optional[str] = None
    note: Optional[str] = None
    levels: list[dict] = []          # level history [{date, level_m}]
    level_source: str = "altimetry"  # 'altimetry' | 'dem_hypsometric' | 'none'


def _basin_summary(basin_id: str, basin: dict) -> BasinSummary:
    database = ROOT / basin["database"]
    registry = ROOT / basin["reservoirs"]
    summary = BasinSummary(
        basin_id=basin_id, label=basin.get("label", basin_id),
        description=basin.get("description"),
        dashboard_url=basin.get("dashboard_url"),
        available=database.exists() and registry.exists())
    if not summary.available:
        return summary
    cfg = yaml.safe_load(registry.read_text())["reservoirs"]
    conn = _ro(database)
    try:
        alarms = dict(conn.execute(
            "SELECT severity, COUNT(DISTINCT event_key) FROM alarm_event "
            "WHERE state IN ('NEW','ACTIVE','UPDATED') GROUP BY severity"))
        assets: list[AssetSummary] = []
        for rid, rc in cfg.items():
            h = rc.get("hypsometry") or {}
            bb = rc.get("bbox") or []
            clon = round((bb[0] + bb[2]) / 2, 4) if len(bb) == 4 else None
            clat = round((bb[1] + bb[3]) / 2, 4) if len(bb) == 4 else None
            row = conn.execute(
                "SELECT timestamp, fused_elevation_masl, percent_filled, calculated_volume_km3 "
                "FROM reservoir_kinematics WHERE asset_id=? ORDER BY timestamp DESC LIMIT 1",
                (rid,)).fetchone()
            if row:
                assets.append(AssetSummary(
                    asset_id=rid, label=str(rc.get("dag_label") or rid),
                    river=rc.get("river"), status="kinematic",
                    latest_date=row["timestamp"][:10],
                    level_m=round(row["fused_elevation_masl"], 2),
                    fsl_m=h.get("fsl_m"),
                    percent_filled=round(row["percent_filled"], 1),
                    volume_km3=round(row["calculated_volume_km3"], 3),
                    gross_capacity_km3=h.get("gross_capacity_km3"),
                    lon=clon, lat=clat))
                continue
            obs = conn.execute(
                "SELECT a.date, a.level_m + COALESCE(s.datum_offset_m, 0.0) AS level_m "
                "FROM altimetry_readings a "
                "JOIN insitu_stations s ON s.id=a.station_id "
                "WHERE a.reservoir_id=? AND s.fusion_role='assimilation' "
                "ORDER BY a.date DESC LIMIT 1", (rid,)).fetchone()
            # SAR pool area is a real quantity even where a pool-level source is
            # absent (e.g. Julius Nyerere: level pending SWOT, area monitored).
            sar = conn.execute(
                "SELECT date, water_km2 FROM water_area_sar WHERE reservoir_id=? "
                "AND water_km2 IS NOT NULL ORDER BY date DESC LIMIT 1", (rid,)).fetchone()
            if obs:
                status = "observed"
            elif sar:
                status = "area_only"
            else:
                status = "configured"
            assets.append(AssetSummary(
                asset_id=rid, label=str(rc.get("dag_label") or rid),
                river=rc.get("river"),
                status=status,
                latest_date=(str(obs["date"])[:10] if obs else None),
                level_m=(round(obs["level_m"], 2) if obs else None),
                fsl_m=h.get("fsl_m"),
                gross_capacity_km3=h.get("gross_capacity_km3"),
                water_area_km2=(round(sar["water_km2"], 1) if sar else None),
                water_area_date=(str(sar["date"])[:10] if sar else None),
                lon=clon, lat=clat))
        summary.assets = assets
        summary.asset_count = len(assets)
        summary.kinematic_count = sum(1 for a in assets if a.status == "kinematic")
        summary.active_alarms = alarms
    finally:
        conn.close()
    return summary


@router.get("/api/v1/hapi/platform")
def platform() -> dict:
    cfg = _config()
    return {"platform": cfg.get("platform", {}), "spotlight": cfg.get("spotlight", {})}


@router.get("/api/v1/hapi/basins", response_model=list[BasinSummary])
def basins() -> list[BasinSummary]:
    cfg = _config()
    return [_basin_summary(bid, b) for bid, b in (cfg.get("basins") or {}).items()]


@router.get("/api/v1/hapi/basin/{basin_id}", response_model=BasinSummary)
def basin_detail(basin_id: str) -> BasinSummary:
    cfg = _config()
    basin = (cfg.get("basins") or {}).get(basin_id)
    if basin is None:
        raise HTTPException(404, f"unknown basin '{basin_id}'")
    return _basin_summary(basin_id, basin)


@router.get("/api/v1/hapi/asset/{basin_id}/{asset_id}", response_model=SpotlightResponse)
def asset_detail(basin_id: str, asset_id: str) -> SpotlightResponse:
    cfg = _config()
    basin = (cfg.get("basins") or {}).get(basin_id)
    if basin is None:
        raise HTTPException(404, f"unknown basin '{basin_id}'")
    summary = _basin_summary(basin_id, basin)
    if not summary.available:
        raise HTTPException(503, f"basin '{basin_id}' database not available")
    match = [a for a in summary.assets if a.asset_id == asset_id]
    if not match:
        raise HTTPException(404, f"unknown asset '{asset_id}' in basin '{basin_id}'")
    registry = yaml.safe_load((ROOT / basin["reservoirs"]).read_text())["reservoirs"]
    rc = registry.get(asset_id, {})
    conn = _ro(ROOT / basin["database"])
    try:
        levels = [{"date": str(r["date"])[:10], "level_m": round(r["level_m"], 2)}
                  for r in conn.execute(
                      "SELECT a.date, a.level_m + COALESCE(s.datum_offset_m, 0.0) "
                      "AS level_m FROM altimetry_readings a "
                      "JOIN insitu_stations s ON s.id=a.station_id "
                      "WHERE a.reservoir_id=? AND s.fusion_role='assimilation' "
                      "ORDER BY a.date", (asset_id,))]
        level_source = "altimetry" if levels else "none"
        if not levels:
            # No validated pool-level altimetry: fall back to the derived level
            # history (e.g. Julius Nyerere's DEM-hypsometric filling arc).
            derived = [{"date": str(r["timestamp"])[:10], "level_m": round(r["fused_elevation_masl"], 2)}
                       for r in conn.execute(
                           "SELECT timestamp, fused_elevation_masl FROM reservoir_kinematics "
                           "WHERE asset_id=? ORDER BY timestamp", (asset_id,))]
            if derived:
                levels, level_source = derived, "dem_hypsometric"
    finally:
        conn.close()
    return SpotlightResponse(
        basin_id=basin_id, asset=match[0],
        display_name=rc.get("display_name", asset_id), country=rc.get("country"),
        note=(rc.get("quality") or {}).get("note"), levels=levels, level_source=level_source)


@router.get("/api/v1/hapi/asset/{basin_id}/{asset_id}/surface-area")
def surface_area(basin_id: str, asset_id: str) -> dict:
    """Surface-area history for a waterbody where AREA is the signal (Lake Chad,
    the Sudd): the long-term JRC Global Surface Water open-water record (committed
    monthly CSV, clean scenes) plus the recent Sentinel-1 SAR open-water area from
    the basin DB. Empty `has_data` when neither exists (nothing fabricated)."""
    cfg = _config()
    basin = (cfg.get("basins") or {}).get(basin_id)
    if basin is None:
        raise HTTPException(404, f"unknown basin '{basin_id}'")
    jrc: list[dict] = []
    jrc_path = ROOT / "data" / "water_area_jrc" / f"{asset_id}_jrc_monthly.csv"
    if jrc_path.exists():
        with jrc_path.open() as f:
            for row in _csv.DictReader(f):
                try:
                    if float(row.get("coverage") or 0) >= 0.85:
                        jrc.append({"date": row["date"][:10],
                                    "area_km2": round(float(row["area_km2"]), 1)})
                except (ValueError, KeyError):
                    continue
    sar: list[dict] = []
    database = ROOT / basin["database"]
    if database.exists():
        conn = _ro(database)
        try:
            has = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                               "AND name='water_area_sar'").fetchone()
            if has:
                sar = [{"date": str(r["date"])[:10], "area_km2": round(r["water_km2"], 1)}
                       for r in conn.execute(
                           "SELECT date, water_km2 FROM water_area_sar WHERE reservoir_id=? "
                           "AND water_km2 IS NOT NULL ORDER BY date", (asset_id,))]
        finally:
            conn.close()
    return {"asset_id": asset_id, "jrc": jrc, "sar": sar, "has_data": bool(jrc or sar)}


@router.get("/api/v1/hapi/asset/{basin_id}/{asset_id}/lwq_turbidity")
def asset_lwq_turbidity(basin_id: str, asset_id: str) -> dict:
    """External CLMS Lake Water Quality turbidity for a basin asset -- the SAME
    overlay the Nile Water Quality tab serves, but read from the basin's own
    (read-only) DB so the portal spotlight can show it for every basin. Monthly
    means of the clean (LWQ_OK) CLMS turbidity dekads (archive MERIS+OLCI + NRT),
    plus the rank correlation vs the in-house S2 ``red_mean`` proxy over their
    overlap. Empty when the CGLOPS lake mask excludes the asset (no overlay)."""
    from core.api.quality import _spearman          # pure numpy rank-corr (light-safe)
    cfg = _config()
    basin = (cfg.get("basins") or {}).get(basin_id)
    if basin is None:
        raise HTTPException(404, f"unknown basin '{basin_id}'")
    database = ROOT / basin["database"]
    if not database.exists():
        return {"asset_id": asset_id, "series": [], "n": 0, "validation": {"available": False}}
    conn = _ro(database)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='lwq_dekadal'").fetchone() is None:
            return {"asset_id": asset_id, "series": [], "n": 0,
                    "validation": {"available": False}}
        rows = conn.execute(
            "SELECT substr(period_start,1,7) AS month, AVG(value_median) AS turb, "
            "SUM(CASE WHEN quality_flags LIKE '%LWQ_OK%' THEN 1 ELSE 0 END) AS n_ok, "
            "(SELECT sensor FROM lwq_dekadal d2 WHERE d2.reservoir_id=lwq_dekadal.reservoir_id "
            " AND d2.variable='turbidity' AND substr(d2.period_start,1,7)=substr(lwq_dekadal.period_start,1,7) "
            " ORDER BY d2.quality_flags LIKE '%LWQ_OK%' DESC LIMIT 1) AS sensor "
            "FROM lwq_dekadal WHERE reservoir_id=? AND variable='turbidity' "
            "GROUP BY month ORDER BY month", (asset_id,)).fetchall()
        proxy = {r["date"][:7]: r["red_mean"] for r in conn.execute(
            "SELECT date, red_mean FROM water_quality WHERE reservoir_id=? "
            "AND red_mean IS NOT NULL", (asset_id,)).fetchall()}
    finally:
        conn.close()
    series, xs, ys = [], [], []
    for r in rows:
        if r["turb"] is None:
            continue
        low = r["n_ok"] == 0
        series.append({"month": r["month"], "turbidity": round(r["turb"], 3),
                       "sensor": r["sensor"] or "unknown", "low_coverage": low})
        if not low and r["month"] in proxy:
            xs.append(r["turb"]); ys.append(proxy[r["month"]])
    rho = _spearman(xs, ys)
    proxy_series = [{"month": m, "red_mean": round(v, 4)}
                    for m, v in sorted(proxy.items()) if v is not None]
    return {"asset_id": asset_id, "unit": "NTU/FNU (file tag '1')",
            "series": series, "proxy": proxy_series, "n": len(series),
            "validation": {"available": rho is not None, "spearman_vs_red_mean": rho,
                           "n_overlap_months": len(xs)}}


CLIMATE_CSV = ROOT / "data" / "climate_africa" / "era5_climate_monthly.csv"


def _load_climate() -> list[dict]:
    if not CLIMATE_CSV.exists():
        return []
    with CLIMATE_CSV.open() as f:
        return list(_csv.DictReader(f))


@router.get("/api/v1/hapi/climate")
def climate_index() -> dict:
    """Continental + per-basin ERA5-Land climate: the regions and variables
    available (from the committed data/climate_africa CSV)."""
    rows = _load_climate()
    regions: dict[str, str] = {}
    for r in rows:
        regions.setdefault(r["region_id"], r["region_name"])
    return {"available": bool(rows),
            "regions": [{"id": k, "name": v} for k, v in regions.items()],
            "variables": sorted({r["variable"] for r in rows}),
            "span": ([min(r["month"] for r in rows), max(r["month"] for r in rows)]
                     if rows else None)}


@router.get("/api/v1/hapi/climate/{region_id}")
def climate_region(region_id: str) -> dict:
    """Monthly ERA5-Land series for one basin (or the continental 'africa'
    region), grouped by variable. Real reanalysis aggregates; `coverage` is the
    in-region land fraction (ERA5-Land is land-only)."""
    rows = [r for r in _load_climate() if r["region_id"] == region_id]
    if not rows:
        raise HTTPException(404, f"no climate for region '{region_id}'")
    series: dict[str, list] = {}
    for r in rows:
        series.setdefault(r["variable"], []).append(
            {"month": r["month"], "value": float(r["value"]),
             "unit": r["unit"], "coverage": float(r["coverage"])})
    for v in series.values():
        v.sort(key=lambda p: p["month"])
    return {"region_id": region_id, "region_name": rows[0]["region_name"],
            "kind": rows[0].get("kind", "basin"), "series": series}


app.include_router(router)   # standalone entry: `uvicorn core.api.hapi_portal:app`


@app.get("/")
def index():
    return FileResponse(STATIC / "hapi.html")


ASSETS = ROOT / "assets"
if ASSETS.exists():                  # shared institutional branding (NRIAG / ADMiR)
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
