"""FastAPI router: live GEE raster tiles + pixel sampling for the Spatial GIS tab.

Serves XYZ tile-URL templates (Earth Engine getMapId) for real calculated rasters
and a point-sample endpoint. NOTHING is synthetic: rasters are Sentinel-2
composites computed on demand; the "turbidity" layer is the red-reflectance
PROXY (not calibrated SPM mg/L). GEE is initialised lazily on first call.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import date
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/v1/gis", tags=["gis"])
ROOT = Path(__file__).resolve().parents[2]
YAML_PATH = Path(os.getenv("INWO_RESERVOIRS", str(ROOT / "reservoirs.yaml")))
DB_PATH = Path(os.getenv("INWO_DB", str(ROOT / "data" / "inwo_observatory.sqlite")))


def _month_start(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}-01"


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    idx = year * 12 + (month - 1) + delta
    return idx // 12, idx % 12 + 1


# Track the current month so the time slider always reaches the latest available
# Sentinel-2 month (recomputed at import; restart the server to advance a month).
# DEFAULT_END = first of the current month; the default tile composite is the two
# most recent months ending there.
_TODAY = date.today()
DEFAULT_END = _month_start(_TODAY.year, _TODAY.month)
DEFAULT_START = _month_start(*_shift_month(_TODAY.year, _TODAY.month, -2))
BASIN_BBOX = [28.8, 9.8, 36.2, 24.6]

_ee = None


def _init():
    global _ee
    if _ee is None:
        import ee
        try:
            ee.Initialize(project=os.getenv("GEE_PROJECT_ID")) if os.getenv("GEE_PROJECT_ID") else ee.Initialize()
        except Exception as e:
            raise HTTPException(503, f"Earth Engine unavailable: {e}")
        _ee = ee
    return _ee


def _monitoring_aoi(ee):
    """Union of configured reservoir monitoring areas; never the whole basin box.

    The map canvas spans the region, but water-quality rasters are meaningful
    only inside the active basin's reservoir monitoring AOIs.  Clipping at this
    stage prevents unrelated out-of-area water from appearing as algae.
    """
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    areas = [ee.Feature(ee.Geometry.Rectangle(meta["bbox"]))
             for meta in cfg.values()]
    return ee.FeatureCollection(areas).geometry()


@router.get("/reservoir-aois")
def reservoir_aois() -> dict:
    """GeoJSON AOI rectangles for the ACTIVE basin, straight from the registry.

    Replaces the static /gis/reservoir_assets.geojson (which was Nile-only and
    went stale as reservoirs were added). Registry-driven, so every basin
    (Nile, Rufiji, ...) shows exactly its own reservoirs, always current.
    """
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    features = []
    for rid, meta in cfg.items():
        lon0, lat0, lon1, lat1 = meta["bbox"]
        features.append({
            "type": "Feature",
            "properties": {"id": rid, "name": meta.get("display_name", rid),
                           "river": meta.get("river")},
            "geometry": {"type": "Polygon", "coordinates": [[
                [lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]]},
        })
    return {"type": "FeatureCollection", "features": features}


@router.get("/stations")
def stations() -> dict:
    """GeoJSON of the ACTIVE basin's in-situ / virtual stations (from its DB)."""
    features = []
    if DB_PATH.exists():
        conn = sqlite3.connect(f"file:{DB_PATH.resolve()}?mode=ro", uri=True)
        try:
            for row in conn.execute(
                "SELECT id, reservoir_id, station_type, lon, lat FROM insitu_stations "
                "WHERE lat IS NOT NULL AND lon IS NOT NULL"):
                features.append({
                    "type": "Feature",
                    "properties": {"id": row[0], "reservoir": row[1], "type": row[2]},
                    "geometry": {"type": "Point", "coordinates": [row[3], row[4]]},
                })
        finally:
            conn.close()
    return {"type": "FeatureCollection", "features": features}


def _s2(ee, roi, start, end):
    def mask(img):
        scl = img.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return img.updateMask(ok).divide(10000)
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi)
           .filterDate(start, end).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80)).map(mask))
    img = col.median().clip(roi)
    B3, B4, B5, B8, B11 = [img.select(b) for b in ["B3", "B4", "B5", "B8", "B11"]]
    water = B3.subtract(B11).divide(B3.add(B11)).gt(0.0)
    ndci = B5.subtract(B4).divide(B5.add(B4))
    fai = B8.subtract(B4.add(B11.subtract(B4).multiply((842.0 - 665) / (1610 - 665))))
    ndti = B4.subtract(B3).divide(B4.add(B3))
    turbid = B4.gt(0.08).Or(ndti.gt(0.0))
    ndci_scr = ndci.updateMask(water.And(turbid.Not()))          # true (sediment-screened) algae signal
    return {"roi": roi, "water": water, "ndci_scr": ndci_scr, "red": B4,
            "ndci": ndci, "turbid": turbid, "n": col.size()}


def _layers(ee, b):
    water = b["water"].selfMask()
    return {
        "water":     (water,               {"palette": ["1e90ff"], "min": 0, "max": 1}),
        "algae":     (b["ndci_scr"],        {"min": 0.0, "max": 0.35, "palette": ["114b2e", "2dd4bf", "eab308", "ef4444"]}),
        "turbidity": (b["red"].updateMask(b["water"]), {"min": 0.03, "max": 0.20, "palette": ["05233f", "8a6d3b", "d4a017"]}),
    }


@router.get("/tiles")
def raster_tiles(start: str = Query(DEFAULT_START), end: str = Query(DEFAULT_END)):
    """XYZ tiles clipped to configured reservoir monitoring areas only."""
    ee = _init()
    b = _s2(ee, _monitoring_aoi(ee), start, end)
    out = {"window": {"start": start, "end": end}, "source": "COPERNICUS/S2_SR_HARMONIZED (median)",
           "note": "turbidity = red-reflectance proxy, not calibrated SPM", "layers": {}}
    for name, (im, vis) in _layers(ee, b).items():
        out["layers"][name] = ee.Image(im).getMapId(vis)["tile_fetcher"].url_format
    return out


@router.get("/windows")
def month_windows(start: str = Query("2019-01-01"), end: str = Query(DEFAULT_END)):
    """List of monthly [start,end) windows for the time slider / animation (no GEE needed)."""
    from datetime import date

    def _d(s):
        y, m, _ = s.split("-")
        return date(int(y), int(m), 1)

    cur, stop, out = _d(start), _d(end), []
    while cur < stop:
        nm = date(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1)
        out.append({"start": cur.isoformat(), "end": nm.isoformat(), "label": cur.strftime("%Y-%m")})
        cur = nm
    return {"windows": out}


@router.get("/point-series")
def point_series(lon: float, lat: float, start: str = Query("2019-01-01"),
                 end: str = Query(DEFAULT_END)):
    """Monthly NDCI + red-reflectance (turbidity proxy) time series at a clicked point.

    Real Sentinel-2 only: each month is a median composite sampled at the 20 m pixel
    containing the point. Months with no clear S2 observation are omitted (no infill).
    """
    ee = _init()
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    hit = next((k for k, v in cfg.items() if v["bbox"][0] <= lon <= v["bbox"][2]
                and v["bbox"][1] <= lat <= v["bbox"][3]), None)
    pt = ee.Geometry.Point([lon, lat])
    n_months = ((int(end[:4]) - int(start[:4])) * 12 + (int(end[5:7]) - int(start[5:7])))
    start_d = ee.Date(start)

    def monthly(i):
        s = start_d.advance(ee.Number(i), "month")
        e = s.advance(1, "month")
        col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(pt)
               .filterDate(s, e).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80)))
        img = col.median().divide(10000)
        B3, B4, B5, B11 = [img.select(b) for b in ["B3", "B4", "B5", "B11"]]
        ndci = B5.subtract(B4).divide(B5.add(B4)).rename("ndci")
        water = B3.subtract(B11).divide(B3.add(B11)).rename("water")
        vals = ndci.addBands(B4.rename("red")).addBands(water).reduceRegion(
            ee.Reducer.first(), pt, 20)
        return ee.Feature(None, {"label": s.format("YYYY-MM"), "n": col.size(),
                                 "ndci": vals.get("ndci"), "red": vals.get("red"),
                                 "water": vals.get("water")})

    fc = ee.FeatureCollection(ee.List.sequence(0, n_months - 1).map(monthly))
    feats = fc.getInfo()["features"]
    num = lambda v: round(v, 4) if isinstance(v, (int, float)) else None
    series = [{"label": p["label"], "ndci": num(p.get("ndci")),
               "red": num(p.get("red")),
               "in_water": (p.get("water") or 0) > 0}
              for f in feats for p in [f["properties"]]
              if p.get("n") and p.get("ndci") is not None]
    latest = series[-1] if series else None
    return {"lon": lon, "lat": lat, "reservoir": hit, "n": len(series),
            "latest": latest, "series": series,
            "note": "NDCI (algae index) and red reflectance (turbidity proxy) at the pixel; "
                    "raw NDCI on the Blue Nile is sediment-biased"}


@router.get("/sample")
def sample_pixel(lon: float, lat: float, start: str = Query(DEFAULT_START), end: str = Query(DEFAULT_END)):
    """Sample the rasters at a clicked point + its deviation from the reservoir-wide mean."""
    ee = _init()
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    hit = next((k for k, v in cfg.items() if v["bbox"][0] <= lon <= v["bbox"][2]
                and v["bbox"][1] <= lat <= v["bbox"][3]), None)
    bbox = cfg[hit]["bbox"] if hit else BASIN_BBOX
    b = _s2(ee, ee.Geometry.Rectangle(bbox), start, end)
    pt = ee.Geometry.Point([lon, lat])
    ndci_r = b["ndci"].rename("ndci")
    stack = ndci_r.addBands(b["red"].rename("red")).addBands(b["water"].rename("water"))
    local = stack.reduceRegion(ee.Reducer.first(), pt, 20).getInfo()
    lm = ndci_r.updateMask(b["water"]).reduceRegion(
        ee.Reducer.mean(), ee.Geometry.Rectangle(bbox), 100, maxPixels=1e12).get("ndci").getInfo()
    ndci = local.get("ndci"); red = local.get("red")
    num = lambda v: round(v, 4) if isinstance(v, (int, float)) else None
    return {
        "lon": lon, "lat": lat, "reservoir": hit,
        "in_water": bool(local.get("water")),
        "local_ndci": num(ndci), "local_turbidity_red": num(red),
        "lake_wide_mean_ndci": num(lm),
        "deviation_ndci": num(ndci - lm) if isinstance(ndci, (int, float)) and isinstance(lm, (int, float)) else None,
    }
