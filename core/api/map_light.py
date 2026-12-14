"""Light Map endpoints (GEE-free, computation-free) for the public build.

Serves the data the Map tab needs as plain DB reads + JSON shaping -- no Earth
Engine, no raster/COG rendering:

  /api/v1/map/grace-mascons?month=YYYY-MM
      GRACE mascon polygons (grace_mascon.geometry_geojson) with their monthly
      TWSA value (grace_mascon_monthly.twsa_cm) as a GeoJSON FeatureCollection --
      the honest mascon-resolution equivalent of the GRACE raster, coloured
      client-side on a fixed ±limit scale. No rasterio, no COGs.

  /api/v1/map/reservoirs
      Reservoir points (reservoirs.yaml bbox centroids) with their latest level
      and percent-filled (reservoir_kinematics). The Map tab colours these by
      alarm severity fetched separately from /api/v1/alarms.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/v1/map", tags=["map"])

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))
RES_YAML = Path(os.getenv("INWO_RESERVOIRS", str(ROOT / "reservoirs.yaml")))

GRACE_LIMIT_CM = 40.0                       # fixed symmetric scale (config/grace_tiles.yaml)
CRI = "grace_jpl_rl063m04_cri"              # PRIMARY GRACE product


def _conn():
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory DB not present")
    c = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def _round_coords(coords, nd=3):
    """Round GeoJSON coordinate arrays in place-ish (returns a new nested list).
    Mascons are ~0.5deg cells, so ~110 m (3 dp) precision is loss-free for display
    and roughly halves the geometry payload vs. full float64 text."""
    if isinstance(coords, (int, float)):
        return round(coords, nd)
    return [_round_coords(x, nd) for x in coords]


def _grace_months(c):
    return [r[0] for r in c.execute(
        "SELECT DISTINCT month FROM grace_mascon_monthly WHERE internal_product_id=? "
        "AND twsa_cm IS NOT NULL ORDER BY month", (CRI,))]


@router.get("/grace-mascons")
def grace_mascons(month: str | None = Query(None, description="YYYY-MM (default: latest)")):
    """Mascon polygons + TWSA for a month, as a GeoJSON FeatureCollection."""
    c = _conn()
    try:
        months = [r[0] for r in c.execute(
            "SELECT DISTINCT month FROM grace_mascon_monthly WHERE internal_product_id=? "
            "AND twsa_cm IS NOT NULL ORDER BY month", (CRI,))]
        if not months:
            raise HTTPException(503, "no GRACE mascon values in this database")
        m = month if month in months else months[-1]
        rows = c.execute(
            "SELECT g.mascon_id AS mid, g.geometry_geojson AS geom, v.twsa_cm AS twsa "
            "FROM grace_mascon g JOIN grace_mascon_monthly v "
            "ON v.internal_product_id=g.internal_product_id AND v.mascon_id=g.mascon_id "
            "WHERE g.internal_product_id=? AND v.month=?", (CRI, m)).fetchall()
    finally:
        c.close()
    feats = []
    for r in rows:
        try:
            geom = json.loads(r["geom"])
        except (TypeError, ValueError):
            continue
        feats.append({"type": "Feature", "geometry": geom,
                      "properties": {"mascon_id": r["mid"],
                                     "twsa_cm": (round(r["twsa"], 2)
                                                 if r["twsa"] is not None else None)}})
    return {"month": m, "months": months, "limit_cm": GRACE_LIMIT_CM,
            "unit": "cm_ewh", "n": len(feats),
            "featurecollection": {"type": "FeatureCollection", "features": feats},
            "note": ("GRACE Total Water Storage Anomaly at native mascon resolution "
                     "(~3° support); coloured on a fixed ±%.0f cm scale. Basin-scale "
                     "only -- never per-reservoir." % GRACE_LIMIT_CM)}


@router.get("/grace-geometry")
def grace_geometry():
    """Mascon polygons ONCE (no per-month values). The Map tab fetches this a
    single time and then only pulls the small /grace-values payload as the month
    slider moves -- so a slow client never re-downloads the ~1 MB geometry. Only
    mascons that carry at least one real TWSA value are included."""
    c = _conn()
    try:
        months = _grace_months(c)
        if not months:
            raise HTTPException(503, "no GRACE mascon values in this database")
        rows = c.execute(
            "SELECT g.mascon_id AS mid, g.geometry_geojson AS geom FROM grace_mascon g "
            "WHERE g.internal_product_id=? AND g.mascon_id IN "
            "(SELECT DISTINCT mascon_id FROM grace_mascon_monthly "
            " WHERE internal_product_id=? AND twsa_cm IS NOT NULL)",
            (CRI, CRI)).fetchall()
    finally:
        c.close()
    feats = []
    for r in rows:
        try:
            geom = json.loads(r["geom"])
        except (TypeError, ValueError):
            continue
        if "coordinates" in geom:
            geom["coordinates"] = _round_coords(geom["coordinates"])
        feats.append({"type": "Feature",
                      "geometry": geom,
                      "properties": {"mascon_id": r["mid"], "twsa_cm": None}})
    return {"months": months, "limit_cm": GRACE_LIMIT_CM, "unit": "cm_ewh",
            "n": len(feats),
            "featurecollection": {"type": "FeatureCollection", "features": feats},
            "note": ("GRACE mascon polygons at native resolution (~3 deg support); "
                     "values arrive per-month via /grace-values. Basin-scale only.")}


@router.get("/grace-values")
def grace_values(month: str | None = Query(None, description="YYYY-MM (default: latest)")):
    """Just {mascon_id: twsa_cm} for one month -- a few KB. Paired with the
    once-fetched /grace-geometry so the slider is cheap on any connection."""
    c = _conn()
    try:
        months = _grace_months(c)
        if not months:
            raise HTTPException(503, "no GRACE mascon values in this database")
        m = month if month in months else months[-1]
        rows = c.execute(
            "SELECT mascon_id AS mid, twsa_cm AS twsa FROM grace_mascon_monthly "
            "WHERE internal_product_id=? AND month=? AND twsa_cm IS NOT NULL",
            (CRI, m)).fetchall()
    finally:
        c.close()
    return {"month": m, "months": months, "unit": "cm_ewh", "limit_cm": GRACE_LIMIT_CM,
            "values": {str(r["mid"]): round(r["twsa"], 2) for r in rows}}


@router.get("/water-quality")
def water_quality(month: str | None = Query(
        None, description="YYYY-MM or YYYY-MM-01 (default: latest)")):
    """Satellite-derived water-quality HOTSPOTS (screened local turbidity / bloom
    anomalies) as points, plus a per-reservoir latest-month WQ summary. Real
    observations only -- reservoirs with no detected local anomaly simply have no
    points. Turbidity is a red-reflectance proxy, NOT calibrated SPM; hotspots are
    local anomaly foci, not field samples or bloom boundaries."""
    c = _conn()
    try:
        months = [r[0] for r in c.execute(
            "SELECT DISTINCT date FROM water_quality_hotspot "
            "WHERE longitude IS NOT NULL AND latitude IS NOT NULL ORDER BY date")]
        # dates are stored 'YYYY-MM-01'; accept either that or a bare 'YYYY-MM'.
        m = None
        if month:
            m = month if month in months else next(
                (d for d in months if d.startswith(month)), None)
        if m is None:
            m = months[-1] if months else None
        feats = []
        if m:
            for r in c.execute(
                "SELECT reservoir_id AS rid, hotspot_rank AS rk, longitude AS lon, "
                "latitude AS lat, local_score AS sc, area_km2 AS ar "
                "FROM water_quality_hotspot WHERE date=? AND longitude IS NOT NULL "
                "AND latitude IS NOT NULL ORDER BY local_score DESC", (m,)):
                feats.append({
                    "type": "Feature",
                    "geometry": {"type": "Point",
                                 "coordinates": [round(r["lon"], 4), round(r["lat"], 4)]},
                    "properties": {
                        "reservoir_id": r["rid"], "rank": r["rk"],
                        "local_score": (round(r["sc"], 4) if r["sc"] is not None else None),
                        "area_km2": (round(r["ar"], 3) if r["ar"] is not None else None)}})
        summary = {}
        for r in c.execute(
            "SELECT w.reservoir_id AS rid, w.date AS d, w.turbid_frac AS tf, "
            "w.bloom_scr_frac AS bs, w.ndci_mean AS nd, w.hotspot_area_km2 AS ha "
            "FROM water_quality w WHERE w.date=("
            "  SELECT MAX(date) FROM water_quality w2 WHERE w2.reservoir_id=w.reservoir_id)"):
            summary[r["rid"]] = {
                "date": r["d"],
                "turbid_frac": (round(r["tf"], 3) if r["tf"] is not None else None),
                "bloom_scr_frac": (round(r["bs"], 4) if r["bs"] is not None else None),
                "ndci_mean": (round(r["nd"], 3) if r["nd"] is not None else None),
                "hotspot_area_km2": (round(r["ha"], 2) if r["ha"] is not None else None)}
    finally:
        c.close()
    return {"month": m, "months": months, "n": len(feats),
            "featurecollection": {"type": "FeatureCollection", "features": feats},
            "reservoir_summary": summary,
            "note": ("Water-quality hotspots are satellite-derived local turbidity / "
                     "screened-bloom anomalies (unitless local score), not field samples "
                     "or bloom boundaries. Turbidity is a red-reflectance proxy, not SPM.")}


@router.get("/reservoirs")
def reservoirs():
    """Reservoir points (yaml bbox centroids) + latest level / percent-filled."""
    res = yaml.safe_load(RES_YAML.read_text()).get("reservoirs", {})
    c = _conn()
    feats = []
    try:
        for rid, cfg in res.items():
            bbox = cfg.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            lon = (bbox[0] + bbox[2]) / 2.0
            lat = (bbox[1] + bbox[3]) / 2.0
            k = c.execute(
                "SELECT fused_elevation_masl AS lvl, percent_filled AS pf "
                "FROM reservoir_kinematics WHERE asset_id=? ORDER BY timestamp DESC LIMIT 1",
                (rid,)).fetchone()
            feats.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 4), round(lat, 4)]},
                "properties": {
                    "id": rid, "name": cfg.get("display_name", rid),
                    "level_m": (round(k["lvl"], 2) if k and k["lvl"] is not None else None),
                    "percent_filled": (round(k["pf"], 1) if k and k["pf"] is not None else None),
                }})
    finally:
        c.close()
    return {"type": "FeatureCollection", "features": feats}
