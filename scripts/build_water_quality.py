#!/usr/bin/env python
"""Phase 2 -- real Sentinel-2 water-quality time series per reservoir.

Monthly, over the water surface (MNDWI mask), from COPERNICUS/S2_SR_HARMONIZED
with SCL cloud/shadow masking:
  - ndci   : (B5-B4)/(B5+B4)  chlorophyll-a / bloom proxy (red-edge)
  - fai    : floating-algae index  B8 - [B4 + (B11-B4)*(842-665)/(1610-665)]
  - red    : B4 surface reflectance -> turbidity/SPM proxy
  - bloom  : multi-index consensus  (ndci>0.10 AND fai>0), area & fraction
  - water_km2 : S2-derived water surface area (independent of JRC/altimetry)

Bloom threshold from Sudan_alge basin config (ndci_low=0.10, fai>0). Values are
real observations; months with no usable scenes are skipped, never imputed.

Output: data/water_quality/<reservoir>_s2_monthly.csv plus a separate
``*_s2_hotspots.csv`` artifact containing every current near-peak local cluster,
then in-place DB upserts. Bounded runs merge their real rows into the committed
history and never require or trigger a DB rebuild.
"""
import argparse
import sqlite3
import sys
import time
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.dates import month_window  # noqa: E402

from core.basin import db_path, reservoirs_path  # noqa: E402

OUT = ROOT / "data" / "water_quality"
DB = db_path()
SCALE = 100
NDCI_BLOOM, NDCI_INTENSE = 0.10, 0.20
LOCAL_FOCUS_RADIUS_M = 1500
LOCAL_HOTSPOT_SCORE_FRACTION = 0.75
DEFAULT_START = "2019-01-01"

# --- per-scene observation layer (per-observation Phase 3, schema v18) -------
# One row per real S2 granule; the monthly values above stay the median
# composite (they feed the area-level fallback calibrations + evaporation).
OBS_CSV_COLUMNS = ("scene_id", "acquisition_time", "month", "platform", "tile",
                   "cloudy_scene_pct", "water_km2", "ndci_mean", "fai_mean",
                   "red_mean", "bloom_frac", "bloom_scr_frac", "turbid_frac",
                   "valid_fraction", "quality_flags")
# valid_fraction = scene's clear observed water / month-composite water: cloud
# masking AND tile clipping both shrink it. Below FULL the scene's indices are
# not lake-representative (flagged, kept); below MIN the scene carries no
# information about the reservoir and gets NO row (GEE's sum returns identity
# 0, never null, for fully-clouded/clipped scenes -- the Phase-2 lesson).
WQ_FULL_FRACTION = 0.50
WQ_MIN_FRACTION = 0.01
# Scenes per server round-trip: ONE combined reduceRegion per scene, chunked to
# stay far below GEE's concurrent-aggregation cap (Phase-2 lesson).
SCENE_CHUNK = 8


def default_end() -> str:
    """Return tomorrow's UTC date (exclusive end bound).

    This includes all scenes available in the current month. The current
    composite is month-to-date and remains preliminary until the month closes.
    """
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def build_rois():
    """AOIs from reservoirs.yaml (single source of truth) -- one rectangle per bbox.

    NASSER_NUBIA keeps its hand-tuned L-shaped union (trims empty desert corners
    that a plain bbox would sweep in); every other reservoir is its yaml bbox.
    """
    import yaml
    cfg = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    rois = {k: ee.Geometry.Rectangle(v["bbox"]) for k, v in cfg.items()}
    if "NASSER_NUBIA" in rois:      # Nile registry only; other basins have no such asset
        rois["NASSER_NUBIA"] = ee.Geometry.Polygon(
            [[[31.0, 24.3], [33.6, 24.3], [33.6, 21.8], [31.0, 21.8], [31.0, 24.3]]]).union(
            ee.Geometry.Polygon([[[30.0, 22.3], [32.6, 22.3], [32.6, 20.3], [30.0, 20.3], [30.0, 22.3]]]), 1)
    return rois


def _sentinel2_collection(roi, start, end):
    def mask(img):
        scl = img.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        # .divide() is an arithmetic op that STRIPS all image properties; the
        # per-scene layer reads system:time_start / MGRS_TILE / SPACECRAFT_NAME /
        # CLOUDY_PIXEL_PERCENTAGE off each granule, so copy them back (the
        # monthly median() path drops properties anyway, so this is a no-op
        # there). propertyNames() includes system:* which plain copyProperties
        # skips by default.
        return ee.Image(img.updateMask(ok).divide(10000)
                        .copyProperties(img, img.propertyNames()))

    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi).filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80)).map(mask))


def _feature_list_or_empty(features):
    """Materialize vector features without issuing the invalid ``toList(0)`` call."""
    feature_count = int(features.size().getInfo() or 0)
    return features.toList(feature_count) if feature_count else ee.List([])


def _scene_features(col, roi):
    """Per-granule indices + areas, chunked server round-trips (Phase-3 layer).

    Applies the SAME index/screen math as the monthly composite to each
    SCL-masked granule and reduces everything in ONE combined mean+sum
    reduceRegion per scene: means of ndci/fai/red over the scene's clear water,
    sums of the water/bloom/screened-bloom/turbid areas. Scenes are mapped in
    SCENE_CHUNK batches to stay far below GEE's concurrent-aggregation cap.
    """
    px = ee.Image.pixelArea()

    def per(img):
        B3, B4, B5, B8, B11 = [img.select(b) for b in ["B3", "B4", "B5", "B8", "B11"]]
        water = B3.subtract(B11).divide(B3.add(B11)).gt(0.0)
        ndci = B5.subtract(B4).divide(B5.add(B4))
        fai = B8.subtract(B4.add(B11.subtract(B4).multiply((842.0 - 665) / (1610 - 665))))
        ndti = B4.subtract(B3).divide(B4.add(B3))
        turbid = B4.gt(0.08).Or(ndti.gt(0.0))
        bloom = ndci.gt(NDCI_BLOOM).And(fai.gt(0))
        stack = ee.Image.cat([
            ndci.updateMask(water).rename("ndci"),
            fai.updateMask(water).rename("fai"),
            B4.updateMask(water).rename("red"),
            water.unmask(0).multiply(px).rename("water_m2"),
            bloom.And(water).unmask(0).multiply(px).rename("bloom_m2"),
            bloom.And(turbid.Not()).And(water).unmask(0).multiply(px).rename("bloom_scr_m2"),
            turbid.And(water).unmask(0).multiply(px).rename("turbid_m2"),
        ])
        sums = stack.reduceRegion(
            ee.Reducer.mean().combine(ee.Reducer.sum(), "", True),
            roi, SCALE, maxPixels=1e13)
        return ee.Feature(None, {
            "scene_id": img.get("system:index"),
            "t": img.get("system:time_start"),
            "tile": img.get("MGRS_TILE"),
            "platform": img.get("SPACECRAFT_NAME"),
            "cloudy_scene_pct": img.get("CLOUDY_PIXEL_PERCENTAGE"),
            "ndci_mean": sums.get("ndci_mean"), "fai_mean": sums.get("fai_mean"),
            "red_mean": sums.get("red_mean"),
            "water_m2": sums.get("water_m2_sum"),
            "bloom_m2": sums.get("bloom_m2_sum"),
            "bloom_scr_m2": sums.get("bloom_scr_m2_sum"),
            "turbid_m2": sums.get("turbid_m2_sum")})
    scene_ids = col.aggregate_array("system:index").getInfo() or []
    features: list[dict] = []
    for i in range(0, len(scene_ids), SCENE_CHUNK):
        chunk = col.filter(ee.Filter.inList("system:index",
                                            scene_ids[i:i + SCENE_CHUNK]))
        features.extend(
            ee.FeatureCollection(chunk.map(per)).getInfo()["features"])
    return features


def _scene_rows(features, month_water_km2) -> list[dict]:
    """Client-side assembly of per-scene observation rows (absence stays absent)."""
    rows = []
    for feature in features:
        p = feature.get("properties", {})
        if p.get("t") is None or p.get("water_m2") is None:
            continue                       # no retrieval for this granule: no row
        scene_water_km2 = float(p["water_m2"]) / 1e6
        valid = (scene_water_km2 / month_water_km2
                 if month_water_km2 and month_water_km2 > 0 else None)
        # A single clear scene can see MORE water than the month-median
        # composite (intra-month filling/drawdown; the composite mask is MNDWI
        # of median bands, not the median of per-scene masks). Coverage cannot
        # meaningfully exceed 100%, so cap it -- the excess is mask/temporal
        # disagreement, not extra information, and such scenes are fully OK.
        if valid is not None:
            valid = min(valid, 1.0)
        if valid is not None and valid < WQ_MIN_FRACTION:
            # Fully clouded/clipped granule: saw effectively none of the water
            # surface -- the scene carries no information, same as no retrieval.
            continue
        if valid is None:
            flags = "WQ_COVERAGE_UNKNOWN"
        elif valid < WQ_FULL_FRACTION:
            flags = "WQ_LOW_COVERAGE"
        else:
            flags = "WQ_OK"
        acquired = pd.Timestamp(int(p["t"]), unit="ms", tz="UTC")
        platform = p.get("platform")       # 'Sentinel-2A' straight from GEE
        rows.append({
            "scene_id": str(p.get("scene_id")),
            "acquisition_time": acquired.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "month": acquired.strftime("%Y-%m"),
            "platform": platform,
            "tile": p.get("tile"),
            "cloudy_scene_pct": (round(float(p["cloudy_scene_pct"]), 2)
                                 if p.get("cloudy_scene_pct") is not None else None),
            "water_km2": round(scene_water_km2, 2),
            "ndci_mean": (round(float(p["ndci_mean"]), 4)
                          if p.get("ndci_mean") is not None else None),
            "fai_mean": (round(float(p["fai_mean"]), 4)
                         if p.get("fai_mean") is not None else None),
            "red_mean": (round(float(p["red_mean"]), 4)
                         if p.get("red_mean") is not None else None),
            "bloom_frac": (round(float(p["bloom_m2"]) / float(p["water_m2"]), 4)
                           if p.get("bloom_m2") is not None and float(p["water_m2"]) > 0
                           else None),
            "bloom_scr_frac": (round(float(p["bloom_scr_m2"]) / float(p["water_m2"]), 4)
                               if p.get("bloom_scr_m2") is not None and float(p["water_m2"]) > 0
                               else None),
            "turbid_frac": (round(float(p["turbid_m2"]) / float(p["water_m2"]), 4)
                            if p.get("turbid_m2") is not None and float(p["water_m2"]) > 0
                            else None),
            "valid_fraction": round(valid, 4) if valid is not None else None,
            "quality_flags": flags,
        })
    return rows


def month_wq(roi, start, end, with_observations=False):
    col = _sentinel2_collection(roi, start, end)
    scene_count = int(col.size().getInfo() or 0)
    if scene_count == 0:
        return {"n_scenes": 0}

    img = col.median()
    B3, B4, B5, B8, B11 = [img.select(b) for b in ["B3", "B4", "B5", "B8", "B11"]]
    water = B3.subtract(B11).divide(B3.add(B11)).gt(0.0)
    ndci = B5.subtract(B4).divide(B5.add(B4)).rename("ndci")
    fai = B8.subtract(B4.add(B11.subtract(B4).multiply((842.0 - 665) / (1610 - 665)))).rename("fai")
    ndti = B4.subtract(B3).divide(B4.add(B3))
    # sediment/turbid pixel: high red reflectance OR red>green (Blue Nile SPM)
    turbid = B4.gt(0.08).Or(ndti.gt(0.0))
    bloom = ndci.gt(NDCI_BLOOM).And(fai.gt(0)).rename("bloom")
    bloom_scr = bloom.And(turbid.Not()).rename("bloom_scr")   # turbidity-screened bloom
    clean = water.And(turbid.Not())                            # sediment-screened water surface
    # high-intensity localized bloom (Wadi-Halfa-type hotspot): screened + NDCI over intense cutoff
    hotspot = ndci.gt(NDCI_INTENSE).And(fai.gt(0)).And(clean).rename("hotspot")
    stack = ndci.addBands(fai).addBands(B4.rename("red")).updateMask(water)
    px = ee.Image.pixelArea()
    stats = stack.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.percentile([90]), "", True),
                               roi, SCALE, maxPixels=1e13)
    # 95th-pct NDCI over the screened water surface = peak LOCAL bloom density (not washed out by the mean)
    p95 = ndci.updateMask(clean).reduceRegion(ee.Reducer.percentile([95]), roi, SCALE, maxPixels=1e13).get("ndci")
    # Locate an actual LOCAL anomaly, not the centroid of a lake-wide mask.
    # The score rewards both intensity above the high-bloom cutoff and a dense
    # 1.5 km neighbourhood of such pixels.  Its near-maximum core is therefore
    # a measured, spatially concentrated signal rather than a configured place.
    anomaly_excess = ndci.subtract(NDCI_INTENSE).max(0).multiply(hotspot.unmask(0))
    local_anomaly_score = anomaly_excess.focalMean(
        radius=LOCAL_FOCUS_RADIUS_M, units="meters")
    score_max = local_anomaly_score.reduceRegion(
        ee.Reducer.max(), roi, SCALE, maxPixels=1e13).get("ndci")
    focus_cutoff = ee.Number(ee.Algorithms.If(
        score_max, ee.Number(score_max).multiply(0.95), 99))
    hotspot_core = hotspot.And(local_anomaly_score.gte(focus_cutoff))
    hotspot_centroid = ee.Image.pixelLonLat().updateMask(hotspot_core).reduceRegion(
        ee.Reducer.mean(), roi, SCALE, maxPixels=1e13)
    # Keep every separate, near-peak local-anomaly component.  The first band
    # identifies contiguous components; the second yields each component's
    # measured local score.  Centroids are calculated per component, never by
    # averaging distant spots across a reservoir.
    cluster_cutoff = ee.Number(ee.Algorithms.If(
        score_max, ee.Number(score_max).multiply(LOCAL_HOTSPOT_SCORE_FRACTION), 99))
    hotspot_components = hotspot.And(local_anomaly_score.gte(cluster_cutoff))
    component_image = (hotspot_components.selfMask().toInt().rename("component")
                       .addBands(local_anomaly_score.rename("local_score")))
    component_vectors = component_image.reduceToVectors(
        reducer=ee.Reducer.mean(), geometry=roi, scale=SCALE,
        geometryType="polygon", eightConnected=True, labelProperty="component",
        bestEffort=True, maxPixels=1e13)

    def component_feature(feature):
        geom = feature.geometry()
        center = geom.centroid(1).coordinates()
        return feature.set({
            "longitude": center.get(0), "latitude": center.get(1),
            "area_km2": geom.area(1).divide(1e6),
            "local_score": feature.get("mean"),
        })

    hotspot_features = component_vectors.map(component_feature).sort("local_score", False)

    def area(m):
        return ee.Number(m.updateMask(water).multiply(px)
                         .reduceRegion(ee.Reducer.sum(), roi, SCALE, maxPixels=1e13).values().get(0)).divide(1e6)
    warea = water.multiply(px).reduceRegion(ee.Reducer.sum(), roi, SCALE, maxPixels=1e13).get("B3")
    result = ee.Dictionary({
        "n_scenes": scene_count, "ndci_mean": stats.get("ndci_mean"),
        "ndci_p90": stats.get("ndci_p90"), "fai_mean": stats.get("fai_mean"),
        "red_mean": stats.get("red_mean"),
        "water_km2": ee.Number(warea).divide(1e6),
        "bloom_km2": area(bloom),
        "bloom_scr_km2": area(bloom_scr),
        "turbid_km2": area(turbid.rename("turbid")),
        "max_local_bloom_density": p95,                        # 95th-pct screened NDCI
        "hotspot_area_km2": area(hotspot),                     # high-intensity screened bloom area
        "hotspot_lon": hotspot_centroid.get("longitude"),
        "hotspot_lat": hotspot_centroid.get("latitude"),
        "hotspots": _feature_list_or_empty(hotspot_features),
    }).getInfo()
    # Per-scene observation layer (Phase 3): computed AFTER the composite so the
    # month's water area is the client-side valid_fraction denominator. Wrapped
    # so a per-scene round-trip failure NEVER propagates into the retry loop
    # (which would recompute the already-successful, expensive composite) nor
    # poisons the monthly row -- a bad obs month simply yields no obs rows.
    if with_observations and result.get("water_km2"):
        try:
            result["observations"] = _scene_rows(
                _scene_features(col, roi), float(result["water_km2"]))
        except Exception as exc:                 # noqa: BLE001 - isolate obs failure
            result["observations"] = []
            result["observations_error"] = str(exc)[:80]
    return result


def _merged_rows(path: Path, rows: list[dict], key: str = "date") -> list[dict]:
    """Merge a bounded source batch into a committed artifact, keyed by *key*.

    Scheduled polling asks for a narrow tail window.  Retaining the prior rows
    here prevents a one-month run from replacing the historical S2 record.
    """
    old = []
    if path.exists():
        try:
            old = pd.read_csv(path).to_dict("records")
        except pd.errors.EmptyDataError:
            old = []                      # recover from a headerless artifact
    merged = {str(row[key]): row for row in old}
    merged.update({str(row[key]): row for row in rows})
    return [merged[k] for k in sorted(merged)]


def _upsert_observations(conn: sqlite3.Connection, reservoir_id: str,
                         rows: list[dict]) -> None:
    """Apply freshly computed per-scene observations to the live DB (idempotent)."""
    if not rows:
        return
    conn.executemany(
        "INSERT INTO water_quality_observation("
        "reservoir_id,scene_id,acquisition_time,month,platform,tile,"
        "cloudy_scene_pct,water_km2,ndci_mean,fai_mean,red_mean,bloom_frac,"
        "bloom_scr_frac,turbid_frac,valid_fraction,quality_flags,source) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(reservoir_id,scene_id) DO UPDATE SET "
        "acquisition_time=excluded.acquisition_time,month=excluded.month,"
        "platform=excluded.platform,tile=excluded.tile,"
        "cloudy_scene_pct=excluded.cloudy_scene_pct,water_km2=excluded.water_km2,"
        "ndci_mean=excluded.ndci_mean,fai_mean=excluded.fai_mean,"
        "red_mean=excluded.red_mean,bloom_frac=excluded.bloom_frac,"
        "bloom_scr_frac=excluded.bloom_scr_frac,turbid_frac=excluded.turbid_frac,"
        "valid_fraction=excluded.valid_fraction,"
        "quality_flags=excluded.quality_flags,source=excluded.source",
        [(reservoir_id, r["scene_id"], r["acquisition_time"], r["month"],
          _none(r.get("platform")), _none(r.get("tile")),
          _none(r.get("cloudy_scene_pct")), r["water_km2"],
          _none(r.get("ndci_mean")), _none(r.get("fai_mean")),
          _none(r.get("red_mean")), _none(r.get("bloom_frac")),
          _none(r.get("bloom_scr_frac")), _none(r.get("turbid_frac")),
          _none(r.get("valid_fraction")), r["quality_flags"],
          "Sentinel-2 SR") for r in rows])


def _none(value):
    return None if pd.isna(value) else value


def _merged_hotspot_rows(path: Path, rows: list[dict], refreshed_dates: set[str]) -> list[dict]:
    """Replace only refreshed months in the persisted multi-hotspot artifact."""
    old = pd.read_csv(path).to_dict("records") if path.exists() else []
    kept = [row for row in old if str(row["date"]) not in refreshed_dates]
    return sorted([*kept, *rows], key=lambda row: (str(row["date"]), int(row["hotspot_rank"])))


def _upsert_database(conn: sqlite3.Connection, reservoir_id: str,
                     rows: list[dict]) -> None:
    """Apply only the freshly computed reservoir-months to the live DB."""
    if not rows:
        return
    cols = (
        "reservoir_id,date,n_scenes,water_km2,ndci_mean,ndci_p90,fai_mean,"
        "red_mean,bloom_km2,bloom_frac,bloom_scr_frac,turbid_frac,"
        "max_local_bloom_density,hotspot_area_km2,hotspot_lon,hotspot_lat,source")
    updates = (
        "n_scenes=excluded.n_scenes,water_km2=excluded.water_km2,"
        "ndci_mean=excluded.ndci_mean,ndci_p90=excluded.ndci_p90,"
        "fai_mean=excluded.fai_mean,red_mean=excluded.red_mean,"
        "bloom_km2=excluded.bloom_km2,bloom_frac=excluded.bloom_frac,"
        "bloom_scr_frac=excluded.bloom_scr_frac,turbid_frac=excluded.turbid_frac,"
        "max_local_bloom_density=excluded.max_local_bloom_density,"
        "hotspot_area_km2=excluded.hotspot_area_km2,"
        "hotspot_lon=excluded.hotspot_lon,hotspot_lat=excluded.hotspot_lat,"
        "source=excluded.source")
    values = []
    for row in rows:
        values.append((
            reservoir_id, row["date"], int(row["n_scenes"]),
            *(_none(row.get(k)) for k in (
                "water_km2", "ndci_mean", "ndci_p90", "fai_mean", "red_mean",
                "bloom_km2", "bloom_frac", "bloom_scr_frac", "turbid_frac",
                "max_local_bloom_density", "hotspot_area_km2", "hotspot_lon", "hotspot_lat")),
            "Sentinel-2 SR"))
    conn.executemany(
        f"INSERT INTO water_quality({cols}) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        f"ON CONFLICT(reservoir_id,date) DO UPDATE SET {updates}", values)


def _upsert_hotspots(conn: sqlite3.Connection, reservoir_id: str, rows: list[dict],
                     refreshed_dates: set[str]) -> None:
    """Replace only newly evaluated component rows; retain every prior month."""
    if not refreshed_dates:
        return
    conn.executemany(
        "DELETE FROM water_quality_hotspot WHERE reservoir_id=? AND date=?",
        [(reservoir_id, day) for day in sorted(refreshed_dates)],
    )
    if rows:
        conn.executemany(
            """INSERT INTO water_quality_hotspot(
                   reservoir_id,date,hotspot_rank,longitude,latitude,local_score,area_km2)
               VALUES(?,?,?,?,?,?,?)""",
            [(reservoir_id, row["date"], row["hotspot_rank"], row["longitude"],
              row["latitude"], row["local_score"], row["area_km2"])
             for row in rows],
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reservoirs", nargs="*", default=None,
                    help="subset of reservoir ids (default: all)")
    ap.add_argument("--start", default=DEFAULT_START,
                    help="first monthly composite date, YYYY-MM-DD (inclusive)")
    ap.add_argument("--end", default=None,
                    help="exclusive end date, YYYY-MM-DD (default: tomorrow UTC)")
    ap.add_argument("--no-observations", action="store_true",
                    help="skip the per-scene observation layer (monthly only)")
    args = ap.parse_args()

    ee.Initialize()
    if not DB.exists():
        raise SystemExit(f"observatory DB not found: {DB}")
    OUT.mkdir(parents=True, exist_ok=True)
    # Long busy timeout: the per-reservoir upsert may land while the nightly
    # orchestrator holds the write lock -- wait rather than crash mid-run
    # after real GEE work ('database is locked', seen 2026-11-11).
    conn = sqlite3.connect(DB, timeout=1200)
    with_observations = not args.no_observations
    if with_observations and conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='water_quality_observation'").fetchone() is None:
        raise SystemExit("water_quality_observation table missing (schema v18) "
                         "-- run scripts/migrate_observatory_db.py first, or pass "
                         "--no-observations")
    rois = build_rois()
    unknown = [a for a in (args.reservoirs or []) if a not in rois]
    if unknown:
        raise SystemExit(
            f"unknown reservoir id(s): {', '.join(unknown)} "
            f"(valid: {', '.join(sorted(rois))})")
    if args.reservoirs:
        rois = {k: rois[k] for k in args.reservoirs}   # subset, e.g. ROSEIRES MEROWE
    start_bound = pd.Timestamp(args.start)
    # Clamp to the current month: month_window refuses future months, and a
    # future --end must not crash the run mid-loop after real GEE work.
    end_bound = min(pd.Timestamp(args.end or default_end()),
                    pd.Timestamp(default_end()))
    if start_bound >= end_bound:
        raise SystemExit("--start must be earlier than --end")
    months = pd.date_range(start_bound, end_bound, freq="MS", inclusive="left")
    provider_errors = []
    print(f"[water-quality] monthly window {start_bound:%Y-%m-%d}.."
          f"{end_bound:%Y-%m-%d} (exclusive end)", flush=True)
    for name, roi in rois.items():
        rows = []
        hotspot_rows = []
        obs_rows: list[dict] = []
        out = OUT / f"{name}_s2_monthly.csv"
        obs_out = OUT / f"{name}_s2_observations.csv"
        print(f"=== {name}: {len(months)} months ===", flush=True)
        for i, m in enumerate(months):
            start = m.strftime("%Y-%m-%d")
            for t in range(5):
                try:
                    _, end = month_window(int(m.year), int(m.month))
                    d = month_wq(roi, start, end,
                                 with_observations=with_observations)
                    if d.get("water_km2") and d.get("ndci_mean") is not None:
                        wk, bk = d["water_km2"], d.get("bloom_km2") or 0.0
                        bsk, tk = d.get("bloom_scr_km2") or 0.0, d.get("turbid_km2") or 0.0
                        record = {"date": m.strftime("%Y-%m-%d"), "n_scenes": d["n_scenes"],
                                     "water_km2": round(wk, 2), "ndci_mean": round(d["ndci_mean"], 4),
                                     "ndci_p90": round(d["ndci_p90"], 4) if d.get("ndci_p90") is not None else None,
                                     "fai_mean": round(d["fai_mean"], 4) if d.get("fai_mean") is not None else None,
                                     "red_mean": round(d["red_mean"], 4) if d.get("red_mean") is not None else None,
                                     "bloom_km2": round(bk, 2), "bloom_frac": round(bk / wk, 4) if wk else None,
                                     "bloom_scr_frac": round(bsk / wk, 4) if wk else None,
                                     "turbid_frac": round(tk / wk, 4) if wk else None,
                                     "max_local_bloom_density": round(d["max_local_bloom_density"], 4)
                                        if d.get("max_local_bloom_density") is not None else None,
                                     "hotspot_area_km2": round(d.get("hotspot_area_km2") or 0.0, 3),
                                     "hotspot_lon": round(d["hotspot_lon"], 5)
                                        if d.get("hotspot_lon") is not None else None,
                                     "hotspot_lat": round(d["hotspot_lat"], 5)
                                        if d.get("hotspot_lat") is not None else None}
                        rows.append(record)
                        obs_rows.extend(d.get("observations") or [])
                        if d.get("observations_error"):
                            print(f"  WARN {start}: per-scene obs skipped "
                                  f"({d['observations_error']}); monthly row kept",
                                  flush=True)
                        for rank, feature in enumerate(d.get("hotspots") or [], start=1):
                            props = feature.get("properties") or {}
                            values = (props.get("longitude"), props.get("latitude"),
                                      props.get("local_score"), props.get("area_km2"))
                            if all(value is not None for value in values):
                                hotspot_rows.append({
                                    "date": record["date"], "hotspot_rank": rank,
                                    "longitude": round(props["longitude"], 5),
                                    "latitude": round(props["latitude"], 5),
                                    "local_score": round(props["local_score"], 6),
                                    "area_km2": round(props["area_km2"], 3),
                                })
                    break
                except Exception as e:
                    if t == 4:
                        provider_errors.append(f"{name}:{start}:{e}")
                        print(f"  SKIP {start}: {str(e)[:70]}", flush=True)
                    else:
                        time.sleep(1.5 * (t + 1))
            if i % 12 == 0:
                print(f"  ... {start} ({len(rows)} rows)", flush=True)
        stored = _merged_rows(out, rows)
        df = pd.DataFrame(stored)
        df.to_csv(out, index=False)
        _upsert_database(conn, name, rows)
        if with_observations:
            stored_obs = _merged_rows(obs_out, obs_rows, key="scene_id")
            obs_df = pd.DataFrame(stored_obs, columns=OBS_CSV_COLUMNS)
            if not obs_df.empty:
                obs_df = obs_df.sort_values("acquisition_time")
            obs_df.to_csv(obs_out, index=False)
            _upsert_observations(conn, name, obs_rows)
        refreshed_dates = {row["date"] for row in rows}
        hotspot_out = OUT / f"{name}_s2_hotspots.csv"
        stored_hotspots = _merged_hotspot_rows(hotspot_out, hotspot_rows, refreshed_dates)
        pd.DataFrame(stored_hotspots, columns=(
            "date", "hotspot_rank", "longitude", "latitude", "local_score", "area_km2"
        )).to_csv(hotspot_out, index=False)
        _upsert_hotspots(conn, name, hotspot_rows, refreshed_dates)
        # Commit per reservoir: the CSV artifact above is already on disk, so a
        # later reservoir's failure must not roll the DB behind the committed
        # CSVs (one persistently failing month would otherwise starve every
        # reservoir's DB progress indefinitely).
        conn.commit()
        if df.empty:
            maxima = "no valid observations"
        else:
            maxima = (
                f"bloom max {df.bloom_frac.max():.3f}, "
                f"ndci max {df.ndci_mean.max():.3f}"
            )
        if with_observations:
            maxima += f"; +{len(obs_rows)} per-scene obs"
        print(
            f"  wrote {out} ({len(df)} total months; +{len(rows)} refreshed, {maxima})",
            flush=True,
        )
    conn.close()
    if provider_errors:
        raise SystemExit(
            f"water-quality provider failed for {len(provider_errors)} reservoir-month(s): "
            + "; ".join(provider_errors[:3])
        )


if __name__ == "__main__":
    main()
