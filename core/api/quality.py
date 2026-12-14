"""FastAPI router: per-reservoir Water Quality (bloom / turbidity) dashboard.

Serves the Sentinel-2 monthly series and the turbidity-screening verdict that is
this project's key water-quality finding: on the Blue Nile reservoirs (GERD,
Roseires) the raw NDCI bloom signal is largely suspended-sediment false positives
that collapse once turbid pixels are screened (bloom_scr_frac).
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Optional

import yaml
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1", tags=["quality"])
DB_PATH = Path(os.getenv("INWO_DB", Path(__file__).resolve().parents[2] / "data" / "inwo_observatory.sqlite"))
YAML_PATH = Path(os.getenv("INWO_RESERVOIRS", str(Path(__file__).resolve().parents[2] / "reservoirs.yaml")))


class QualityPoint(BaseModel):
    date: str
    source: Optional[str] = None
    n_scenes: Optional[int] = None
    ndci_mean: Optional[float] = None
    bloom_frac: Optional[float] = None          # raw NDCI+FAI consensus
    bloom_scr_frac: Optional[float] = None       # turbidity-screened
    turbid_frac: Optional[float] = None
    red_mean: Optional[float] = None             # turbidity proxy
    max_local_bloom_density: Optional[float] = None   # 95th-pct screened NDCI (peak LOCAL hotspot)
    hotspot_area_km2: Optional[float] = None          # high-intensity screened bloom area
    # per-scene (resolution=observations) fields -- None on monthly rows
    scene_id: Optional[str] = None
    valid_fraction: Optional[float] = None       # scene water / month-composite water
    quality_flags: Optional[str] = None          # WQ_OK / WQ_LOW_COVERAGE / ...
    low_coverage: Optional[bool] = None
    water_km2: Optional[float] = None            # the scene's clear observed water


class ReservoirQuality(BaseModel):
    asset_id: str
    name: str
    river: Optional[str] = None
    ndci_bloom_threshold: Optional[float] = None
    turbidity_screen: bool = False
    latest: dict
    summary: dict
    n: int
    series: list[QualityPoint]
    # Resolution actually served + whether the per-scene layer exists here, so
    # the UI shows the toggle only when it is real (pre-v18 snapshots degrade).
    resolution: str = "monthly"
    observations_available: bool = False


def _conn():
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory DB not built; run build_observatory_db.py")
    c = sqlite3.connect(DB_PATH); c.row_factory = sqlite3.Row
    return c


@router.get("/reservoir/{asset_id}/quality", response_model=ReservoirQuality)
def reservoir_quality(
    asset_id: str,
    resolution: str = Query("monthly", pattern="^(monthly|observations)$"),
):
    """Water-quality series: monthly composite or per-scene observations.

    ``observations`` (schema v18) serves one row per real S2 granule at its
    real instant -- bloom onset/peak/decline instead of one composite value --
    with ``valid_fraction`` + WQ_LOW_COVERAGE marking scenes whose indices are
    not lake-representative. ``latest``/``summary`` and the verdict stay
    monthly-derived (the stable product); defaults to ``monthly`` so existing
    clients are unchanged.
    """
    resolution = resolution if isinstance(resolution, str) else "monthly"
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    if asset_id not in cfg:
        raise HTTPException(404, f"unknown reservoir '{asset_id}'")
    meta = cfg[asset_id]; q = meta.get("quality") or {}
    c = _conn()
    rows = c.execute(
        "SELECT date, source, n_scenes, ndci_mean, bloom_frac, bloom_scr_frac, turbid_frac, red_mean, "
        "max_local_bloom_density, hotspot_area_km2 "
        "FROM water_quality WHERE reservoir_id=? ORDER BY date", [asset_id]).fetchall()
    has_obs_table = c.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='water_quality_observation'").fetchone() is not None
    observations_available = bool(has_obs_table and c.execute(
        "SELECT 1 FROM water_quality_observation WHERE reservoir_id=? LIMIT 1",
        (asset_id,)).fetchone())
    serve_observations = resolution == "observations" and observations_available
    obs_rows = []
    if serve_observations:
        obs_rows = c.execute(
            "SELECT scene_id, acquisition_time, platform, water_km2, ndci_mean, "
            "bloom_frac, bloom_scr_frac, turbid_frac, red_mean, valid_fraction, "
            "quality_flags FROM water_quality_observation "
            "WHERE reservoir_id=? ORDER BY acquisition_time", (asset_id,)).fetchall()
    c.close()
    if not rows:
        raise HTTPException(503, f"no water_quality for {asset_id}; run build_water_quality.py")
    series = [QualityPoint(date=r["date"][:10], source=r["source"], n_scenes=r["n_scenes"],
                           ndci_mean=r["ndci_mean"], bloom_frac=r["bloom_frac"],
                           bloom_scr_frac=r["bloom_scr_frac"], turbid_frac=r["turbid_frac"],
                           red_mean=r["red_mean"], max_local_bloom_density=r["max_local_bloom_density"],
                           hotspot_area_km2=r["hotspot_area_km2"]) for r in rows]

    def mx(k):
        v = [getattr(p, k) for p in series if getattr(p, k) is not None]
        return max(v) if v else None

    def av(k):
        v = [getattr(p, k) for p in series if getattr(p, k) is not None]
        return sum(v) / len(v) if v else None

    raw_max, scr_max, turb_avg = mx("bloom_frac"), mx("bloom_scr_frac"), av("turbid_frac")
    collapse = (scr_max / raw_max) if (raw_max and raw_max > 0) else None
    if raw_max is None or raw_max < 0.08:
        verdict, sediment = "Minimal bloom signal", False
    elif collapse is not None and collapse < 0.5:
        verdict, sediment = ("Sediment-dominated — raw blooms are largely turbidity "
                             "false positives (collapse on screening)"), True
    else:
        verdict, sediment = "Bloom signal survives turbidity screening", False

    last = series[-1]
    # peak localized hotspot EVENT (max high-intensity area) -- the Wadi-Halfa case
    hs = [p for p in series if p.hotspot_area_km2]
    peak = max(hs, key=lambda p: p.hotspot_area_km2) if hs else None
    out_series = series
    if serve_observations:
        out_series = [QualityPoint(
            date=r["acquisition_time"], source=r["platform"] or "Sentinel-2",
            n_scenes=1, ndci_mean=r["ndci_mean"], bloom_frac=r["bloom_frac"],
            bloom_scr_frac=r["bloom_scr_frac"], turbid_frac=r["turbid_frac"],
            red_mean=r["red_mean"], scene_id=r["scene_id"],
            valid_fraction=r["valid_fraction"], quality_flags=r["quality_flags"],
            low_coverage=r["quality_flags"] != "WQ_OK",
            water_km2=r["water_km2"]) for r in obs_rows]
    return ReservoirQuality(
        asset_id=asset_id, name=meta.get("display_name"), river=meta.get("river"),
        ndci_bloom_threshold=q.get("ndci_bloom"), turbidity_screen=bool(q.get("turbidity_screen")),
        latest={"date": last.date, "ndci_mean": last.ndci_mean, "bloom_frac": last.bloom_frac,
                "bloom_scr_frac": last.bloom_scr_frac, "turbid_frac": last.turbid_frac,
                "max_local_bloom_density": last.max_local_bloom_density,
                "hotspot_area_km2": last.hotspot_area_km2},
        summary={"bloom_raw_max": raw_max, "bloom_scr_max": scr_max,
                 "turbid_avg": round(turb_avg, 3) if turb_avg else None,
                 "screen_collapse_ratio": round(collapse, 3) if collapse else None,
                 "verdict": verdict, "sediment_dominated": sediment,
                 "peak_local_density": mx("max_local_bloom_density"),
                 "peak_hotspot_area_km2": peak.hotspot_area_km2 if peak else None,
                 "peak_hotspot_date": peak.date if peak else None},
        n=len(out_series), series=out_series,
        resolution="observations" if serve_observations else "monthly",
        observations_available=observations_available)


class LwqTurbidityPoint(BaseModel):
    month: str
    turbidity: float                 # CLMS retrieval (file unit tag '1'; PUM: NTU/FNU)
    sensor: str                      # MERIS_L3_CALIMNOS | OLCI_AB_L3_CALIMNOS | OLCI_AB_L3 (NRT)
    low_coverage: bool = False


class LwqTurbidity(BaseModel):
    asset_id: str
    unit: str = "NTU/FNU (file tag '1')"
    series: list[LwqTurbidityPoint]
    n: int
    validation: dict                 # independent check vs the in-house S2 red-band proxy


def _spearman(x: list[float], y: list[float]) -> Optional[float]:
    """Spearman rank correlation with numpy only (no scipy -> light-build safe)."""
    import numpy as np
    if len(x) < 8:
        return None
    ax, ay = np.asarray(x, float), np.asarray(y, float)
    # Guard on the RAW inputs: a constant series has no rank order to correlate
    # (argsort would still hand ties sequential ranks and fabricate a result).
    if ax.std() == 0 or ay.std() == 0:
        return None
    rx = np.argsort(np.argsort(ax))
    ry = np.argsort(np.argsort(ay))
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)


@router.get("/reservoir/{asset_id}/lwq_turbidity", response_model=LwqTurbidity)
def reservoir_lwq_turbidity(asset_id: str):
    """External CLMS Lake Water Quality turbidity for the Water Quality overlay.

    The INDEPENDENT validation series for the in-house S2 red-band turbidity
    proxy: monthly means of the clean (LWQ_OK) CLMS turbidity dekads, pooled
    across the archive (MERIS 2002-2012 + OLCI 2016-2024) and NRT products --
    all real retrievals, never conflated with the in-house ``water_quality``.
    ``validation`` reports the rank correlation vs the in-house ``red_mean``
    over their monthly overlap (physical NTU vs a reflectance proxy -> rank, not
    value, agreement is the honest check). Empty series if the CGLOPS fixed lake
    mask excludes this asset (e.g. MEROWE) -- the UI simply shows no overlay.
    """
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    if asset_id not in cfg:
        raise HTTPException(404, f"unknown reservoir '{asset_id}'")
    c = _conn()
    if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                 "AND name='lwq_dekadal'").fetchone() is None:
        c.close()
        return LwqTurbidity(asset_id=asset_id, series=[], n=0,
                            validation={"available": False})
    # monthly mean of clean turbidity dekads; keep the dominant sensor per month
    rows = c.execute(
        "SELECT substr(period_start,1,7) AS month, "
        "AVG(value_median) AS turb, "
        "SUM(CASE WHEN quality_flags LIKE '%LWQ_OK%' THEN 1 ELSE 0 END) AS n_ok, "
        "COUNT(*) AS n_all, "
        "(SELECT sensor FROM lwq_dekadal d2 WHERE d2.reservoir_id=lwq_dekadal.reservoir_id "
        " AND d2.variable='turbidity' AND substr(d2.period_start,1,7)=substr(lwq_dekadal.period_start,1,7) "
        " ORDER BY d2.quality_flags LIKE '%LWQ_OK%' DESC LIMIT 1) AS sensor "
        "FROM lwq_dekadal WHERE reservoir_id=? AND variable='turbidity' "
        "GROUP BY month ORDER BY month", (asset_id,)).fetchall()
    # in-house proxy (red_mean) for the validation overlap
    proxy = {r["date"][:7]: r["red_mean"] for r in c.execute(
        "SELECT date, red_mean FROM water_quality WHERE reservoir_id=? "
        "AND red_mean IS NOT NULL", (asset_id,)).fetchall()}
    c.close()
    series, xs, ys = [], [], []
    for r in rows:
        if r["turb"] is None:
            continue
        low = r["n_ok"] == 0
        series.append(LwqTurbidityPoint(month=r["month"], turbidity=round(r["turb"], 3),
                                        sensor=r["sensor"] or "unknown", low_coverage=low))
        if not low and r["month"] in proxy:
            xs.append(r["turb"]); ys.append(proxy[r["month"]])
    rho = _spearman(xs, ys)
    return LwqTurbidity(
        asset_id=asset_id, series=series, n=len(series),
        validation={"available": rho is not None, "spearman_vs_red_mean": rho,
                    "n_overlap_months": len(xs),
                    "note": "rank correlation vs in-house S2 red_mean proxy (physical "
                            "NTU vs reflectance -> rank agreement)"})
