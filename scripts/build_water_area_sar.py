#!/usr/bin/env python
"""Sentinel-1 SAR monthly water area per reservoir -- all lakes.

A second, independent water-area record next to the optical (MNDWI)
``water_quality.water_km2``. SAR is cloud- and turbidity-independent, so it
cross-checks the S2 areas exactly where they fail (sediment-laden flood
months) and feeds the ``sentinel1_cross_calibrated_area`` level fallback.

Method (ported from the audited GERD engine, src/sar/preprocessing.py):
  - monthly median composite of COPERNICUS/S1_GRD IW dual-pol (VV+VH, dB)
    with per-image 3x3 focal-median speckle filtering
  - per-band threshold from an edge-buffered Otsu histogram (Donchyts et al.
    2016; audit H2) with the fixed dB fallback when the histogram is not
    bimodal (quality < OTSU_MIN_QUALITY); threshold, method and quality are
    recorded per band per month
  - water = VV AND VH below threshold (intersection; union inflated area,
    audit H1), masked to slopes < 25 deg (SRTM; radar shadow mimics water,
    audit H1) and to the JRC GSW maximum-extent prior, dilated per reservoir
    by ``sar_water_prior_dilation_km`` from reservoirs.yaml (0 = strict for
    desert reservoirs where radar-dark sand mimics water; GERD gets 5 km for
    its post-2021, beyond-GSW-record pool)

Values are real observations; months with no S1 scenes are skipped, never
imputed. A month with scenes but zero detected water is kept as a real 0.0
observation (its thresholds/quality columns document the detection state); a
month whose area reduction fails is reported and skipped, never zeroed.

PER-PASS OBSERVATION LAYER (per-observation Phase 2, schema v17): alongside
each monthly composite the builder now emits one row per real S1 acquisition
-- the MONTHLY-STABLE thresholds applied to the single speckle-filtered pass
(per-scene Otsu is unstable; threshold provenance is recorded) -- so
within-month dynamics (flood pulses, rapid drawdown) stop being averaged
away. ``coverage_fraction`` records how much of the reservoir's valid prior
the scene footprint observed: a half-footprint pass reports roughly half the
water and is flagged SAR_PARTIAL_COVERAGE, never presented as a
whole-reservoir area. The MONTHLY values stay the composite product and are
NOT recomputed from passes (the median composite has better noise properties
and feeds the CALIBRATED_SAR_AREA level calibrations, which must not shift).

Output: data/water_area_sar/<reservoir>_s1_monthly.csv and
<reservoir>_s1_observations.csv plus in-place DB upserts into water_area_sar
and water_area_sar_observation, committed PER RESERVOIR so the CSV artifacts
and the live DB never diverge and no multi-hour write lock is held.
"""
import argparse
import sqlite3
import sys
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.dates import month_window  # noqa: E402

from core.basin import db_path, reservoirs_path  # noqa: E402

OUT = ROOT / "data" / "water_area_sar"
DB = db_path()
SCALE = 100
DEFAULT_START = "2019-01-01"          # matches the committed S2 record
VV_FALLBACK_DB = -15.0                # SARConfig fixed thresholds (audit H2)
VH_FALLBACK_DB = -22.0
OTSU_MIN_QUALITY = 0.60               # below: histogram not bimodal -> fallback
OTSU_EDGE_BUFFER_PX = 5               # ~500 m at the 100 m computation scale
SLOPE_MASK_DEG = 25.0                 # radar shadow exclusion (audit H1)
SOURCE = "Sentinel-1 GRD"

CSV_COLUMNS = ("date", "n_scenes", "water_km2",
               "vv_threshold_db", "vv_threshold_method", "vv_otsu_quality",
               "vh_threshold_db", "vh_threshold_method", "vh_otsu_quality")

# Per-pass observation artifact (merge key: scene_id).
OBS_CSV_COLUMNS = ("scene_id", "acquisition_time", "month", "platform",
                   "orbit_pass", "relative_orbit", "water_km2",
                   "coverage_fraction", "vv_threshold_db", "vh_threshold_db",
                   "threshold_source", "quality_flags")
# Below this observed fraction of the valid prior, the pass saw too little of
# the reservoir for its area to read as a whole-reservoir value.
FULL_COVERAGE_FRACTION = 0.95
# Below THIS floor the pass effectively did not observe the reservoir at all
# (an IW footprint clipping a bbox corner away from the prior): GEE's sum
# reducer returns identity 0 -- not null -- over such scenes, which would
# otherwise land as spurious 'water_km2=0.0' observation rows. No row instead.
MIN_COVERAGE_FRACTION = 0.01


def default_end() -> str:
    """Tomorrow's UTC date (exclusive end bound); current month stays preliminary."""
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def build_rois():
    """AOIs + SAR prior dilation from reservoirs.yaml (single source of truth).

    ROIs kept identical to build_water_quality.build_rois so the SAR and
    optical areas share the same spatial support, including NASSER_NUBIA's
    hand-tuned L-shaped union. ``sar_water_prior_dilation_km`` is per
    reservoir: 0 = strict JRC GSW max-extent (desert reservoirs, where
    radar-dark sand beyond the historical extent mimics water); >0 widens the
    prior for pools that outgrew the GSW record (GERD's post-2021 filling).
    """
    import yaml
    cfg = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    rois = {k: ee.Geometry.Rectangle(v["bbox"]) for k, v in cfg.items()}
    if "NASSER_NUBIA" in rois:      # Nile registry only; other basins have no such asset
        rois["NASSER_NUBIA"] = ee.Geometry.Polygon(
            [[[31.0, 24.3], [33.6, 24.3], [33.6, 21.8], [31.0, 21.8], [31.0, 24.3]]]).union(
            ee.Geometry.Polygon([[[30.0, 22.3], [32.6, 22.3], [32.6, 20.3], [30.0, 20.3], [30.0, 22.3]]]), 1)
    dilation_km = {k: float(v.get("sar_water_prior_dilation_km", 0.0))
                   for k, v in cfg.items()}
    return rois, dilation_km


def static_mask(dilation_km: float):
    """Gentle-slope + JRC max-extent prior mask (built once per reservoir).

    fastDistanceTransform is a separable pass, far cheaper than a large
    circular focal_max over Nasser-scale AOIs. Its neighborhood must EXCEED
    the dilation radius: beyond-neighborhood pixels receive the clamped
    distance, and with neighborhood == radius that clamp passes .lte(radius),
    silently admitting the whole scene into the prior.
    """
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003").select("elevation"))
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("max_extent").unmask(0)
    if dilation_km > 0:
        radius_px = dilation_km * 1000.0 / SCALE
        prior = (jrc.fastDistanceTransform(int(4 * radius_px)).sqrt()
                 .lte(radius_px))
    else:
        prior = jrc.gt(0)
    return slope.lt(SLOPE_MASK_DEG).And(prior)


def _s1_collection(roi, start, end):
    return (ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(roi).filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))


def _speckle(img):
    kernel = ee.Kernel.square(radius=1, units="pixels")
    return (img.addBands(img.select("VV").focal_median(kernel=kernel), overwrite=True)
               .addBands(img.select("VH").focal_median(kernel=kernel), overwrite=True))


def _edge_buffer_mask(composite, band, fallback_db):
    """Buffer around the rough land/water edge (Donchyts et al. 2016).

    Sampling the histogram only near the edge guarantees a roughly 50/50
    bimodal water/land mixture regardless of the water fraction of the ROI.
    """
    rough = composite.select(band).lt(fallback_db)
    edge = rough.focal_max(1, "circle", "pixels").And(
        rough.focal_min(1, "circle", "pixels").Not())
    return edge.focal_max(OTSU_EDGE_BUFFER_PX, "circle", "pixels")


def _edge_histograms(composite, roi):
    """Both bands' edge-buffered histograms in ONE server round-trip."""
    stack = ee.Image.cat([
        composite.select("VV").updateMask(
            _edge_buffer_mask(composite, "VV", VV_FALLBACK_DB)),
        composite.select("VH").updateMask(
            _edge_buffer_mask(composite, "VH", VH_FALLBACK_DB)),
    ])
    return stack.reduceRegion(
        reducer=ee.Reducer.histogram(255, 0.1), geometry=roi,
        scale=SCALE, maxPixels=1e13).getInfo()


def _otsu_from_histogram(histogram, fallback_db):
    """(threshold_db, method, quality) via client-side Otsu on one histogram."""
    if not histogram or not histogram.get("histogram"):
        return fallback_db, "fallback", 0.0
    counts = np.array(histogram["histogram"], dtype=float)
    means = np.array(histogram["bucketMeans"], dtype=float)
    total = counts.sum()
    if total < 100 or len(counts) < 3:   # too few samples to threshold
        return fallback_db, "fallback", 0.0
    w = counts / total
    mu = (w * means).sum()
    omega = np.cumsum(w)
    mu_k = np.cumsum(w * means)
    with np.errstate(divide="ignore", invalid="ignore"):
        bcv = (mu * omega - mu_k) ** 2 / (omega * (1.0 - omega))
    bcv = np.nan_to_num(bcv)
    k = int(np.argmax(bcv[:-1]))
    threshold = float((means[k] + means[k + 1]) / 2.0)
    total_var = float((w * (means - mu) ** 2).sum())
    quality = float(bcv[k] / total_var) if total_var > 0 else 0.0
    if quality < OTSU_MIN_QUALITY:
        return fallback_db, "fallback", quality
    return threshold, "otsu", quality


# Scenes per server round-trip in _scene_features. Each scene costs exactly ONE
# reduceRegion (a single 2-band sum), and GEE rejects requests fanning out into
# too many concurrent aggregations (~20): 8 leaves a wide margin even if the
# platform tightens the limit (a full month's 16-20 Nile scenes in one request
# was refused with 'Too many concurrent aggregations').
SCENE_CHUNK = 8


def _scene_features(col, roi, valid_mask, vv_thr, vh_thr):
    """Per-pass water area + observed-footprint area, chunked server round-trips.

    The MONTHLY-STABLE thresholds are applied to each speckle-filtered pass:
    per-scene Otsu is unstable on single acquisitions (fewer looks, wind
    patches), so the month's threshold pair -- whose provenance the monthly row
    records -- is the honest per-pass detector. ``observed_m2`` is the scene
    footprint's overlap with the valid prior (slope+GSW mask): the denominator
    for coverage_fraction. Both sums ride ONE 2-band reduceRegion per scene,
    and scenes are mapped in SCENE_CHUNK batches to stay far below GEE's
    concurrent-aggregation cap.
    """
    def per(img):
        img = _speckle(img)
        water = (img.select("VV").lt(vv_thr)
                 .And(img.select("VH").lt(vh_thr)).And(valid_mask))
        observed = img.select("VV").mask().And(valid_mask)
        sums = (ee.Image.cat([water.unmask(0).rename("water_m2"),
                              observed.unmask(0).rename("observed_m2")])
                .multiply(ee.Image.pixelArea())
                .reduceRegion(ee.Reducer.sum(), roi, SCALE, maxPixels=1e13))
        return ee.Feature(None, {
            "scene_id": img.get("system:index"),
            "t": img.get("system:time_start"),
            "orbit_pass": img.get("orbitProperties_pass"),
            "relative_orbit": img.get("relativeOrbitNumber_start"),
            "area_m2": sums.get("water_m2"),
            "observed_m2": sums.get("observed_m2")})
    scene_ids = col.aggregate_array("system:index").getInfo() or []
    features: list[dict] = []
    for i in range(0, len(scene_ids), SCENE_CHUNK):
        chunk = col.filter(ee.Filter.inList("system:index",
                                            scene_ids[i:i + SCENE_CHUNK]))
        features.extend(
            ee.FeatureCollection(chunk.map(per)).getInfo()["features"])
    return features


def _platform_from_scene_id(scene_id: str) -> str | None:
    """'S1A_IW_GRDH_...' -> 'Sentinel-1A' (provenance from the id itself)."""
    if isinstance(scene_id, str) and scene_id[:2] == "S1" and len(scene_id) > 2:
        return f"Sentinel-1{scene_id[2]}"
    return None


def _scene_rows(features, prior_valid_m2, vv_thr, vh_thr,
                vv_method, vh_method) -> list[dict]:
    """Client-side assembly of per-pass observation rows (absence stays absent)."""
    if vv_method == "otsu" and vh_method == "otsu":
        threshold_source = "monthly_otsu"
    elif vv_method == "fallback" and vh_method == "fallback":
        threshold_source = "monthly_fallback"
    else:
        threshold_source = "monthly_mixed"
    rows = []
    for feature in features:
        p = feature.get("properties", {})
        if p.get("area_m2") is None or p.get("t") is None:
            continue                      # no retrieval for this pass: no row
        coverage = (float(p["observed_m2"]) / prior_valid_m2
                    if p.get("observed_m2") is not None and prior_valid_m2 > 0
                    else None)
        if coverage is not None and coverage < MIN_COVERAGE_FRACTION:
            # The footprint clipped the bbox away from the valid prior (GEE's
            # sum returns 0, not null, for such scenes): the pass carries no
            # information about the reservoir -- same treatment as no retrieval.
            continue
        if coverage is None:
            # No denominator (empty valid prior): the fraction is UNKNOWN, which
            # must never be presented as a clean whole-reservoir observation.
            flags = ["SAR_COVERAGE_UNKNOWN"]
        elif coverage < FULL_COVERAGE_FRACTION:
            flags = ["SAR_PARTIAL_COVERAGE"]
        else:
            flags = ["SAR_OK"]
        if threshold_source != "monthly_otsu":
            flags.append("SAR_FALLBACK_THRESHOLD")
        acquired = pd.Timestamp(int(p["t"]), unit="ms", tz="UTC")
        rows.append({
            "scene_id": str(p.get("scene_id")),
            "acquisition_time": acquired.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "month": acquired.strftime("%Y-%m"),
            "platform": _platform_from_scene_id(str(p.get("scene_id"))),
            "orbit_pass": p.get("orbit_pass"),
            "relative_orbit": (int(p["relative_orbit"])
                               if p.get("relative_orbit") is not None else None),
            "water_km2": round(float(p["area_m2"]) / 1e6, 2),
            "coverage_fraction": (round(coverage, 4)
                                  if coverage is not None else None),
            "vv_threshold_db": round(vv_thr, 2),
            "vh_threshold_db": round(vh_thr, 2),
            "threshold_source": threshold_source,
            "quality_flags": ",".join(flags),
        })
    return rows


def month_sar_area(roi, start, end, valid_mask, prior_valid_m2=None,
                   with_observations=False):
    col = _s1_collection(roi, start, end)
    scene_count = int(col.size().getInfo() or 0)
    if scene_count == 0:
        return {"n_scenes": 0}
    composite = col.map(_speckle).select(["VV", "VH"]).median().clip(roi)
    histograms = _edge_histograms(composite, roi)
    vv_thr, vv_method, vv_quality = _otsu_from_histogram(
        histograms.get("VV"), VV_FALLBACK_DB)
    vh_thr, vh_method, vh_quality = _otsu_from_histogram(
        histograms.get("VH"), VH_FALLBACK_DB)

    water = (composite.select("VV").lt(vv_thr)
             .And(composite.select("VH").lt(vh_thr)).And(valid_mask))
    area_m2 = water.selfMask().multiply(ee.Image.pixelArea()).reduceRegion(
        ee.Reducer.sum(), roi, SCALE, maxPixels=1e13).get("VV").getInfo()
    observations: list[dict] = []
    if with_observations and area_m2 is not None:
        features = _scene_features(col, roi, valid_mask, vv_thr, vh_thr)
        observations = _scene_rows(features, prior_valid_m2 or 0.0,
                                   vv_thr, vh_thr, vv_method, vh_method)
    return {
        # n_scenes is the REAL acquisition count even when the area reduction
        # yields nothing -- 'scenes but no area' must stay distinguishable
        # from 'no coverage'. 0.0 km2 is a real observation and is kept.
        "n_scenes": scene_count,
        "water_km2": float(area_m2) / 1e6 if area_m2 is not None else None,
        "vv_threshold_db": vv_thr, "vv_threshold_method": vv_method,
        "vv_otsu_quality": vv_quality,
        "vh_threshold_db": vh_thr, "vh_threshold_method": vh_method,
        "vh_otsu_quality": vh_quality,
        "observations": observations,
    }


def _merged_rows(path: Path, rows: list[dict], key: str = "date") -> list[dict]:
    """Merge a bounded source batch into a committed artifact, keyed by *key*."""
    old = []
    if path.exists():
        try:
            old = pd.read_csv(path).to_dict("records")
        except pd.errors.EmptyDataError:
            old = []                      # recover from a previously poisoned file
    merged = {str(row[key]): row for row in old}
    merged.update({str(row[key]): row for row in rows})
    return [merged[k] for k in sorted(merged)]


def _none(value):
    return None if pd.isna(value) else value


def _upsert_database(conn: sqlite3.Connection, reservoir_id: str,
                     rows: list[dict]) -> None:
    """Apply only the freshly computed reservoir-months to the live DB."""
    if not rows:
        return
    cols = ("reservoir_id,date,n_scenes,water_km2,"
            "vv_threshold_db,vv_threshold_method,vv_otsu_quality,"
            "vh_threshold_db,vh_threshold_method,vh_otsu_quality,source")
    updates = (
        "n_scenes=excluded.n_scenes,water_km2=excluded.water_km2,"
        "vv_threshold_db=excluded.vv_threshold_db,"
        "vv_threshold_method=excluded.vv_threshold_method,"
        "vv_otsu_quality=excluded.vv_otsu_quality,"
        "vh_threshold_db=excluded.vh_threshold_db,"
        "vh_threshold_method=excluded.vh_threshold_method,"
        "vh_otsu_quality=excluded.vh_otsu_quality,source=excluded.source")
    values = [(reservoir_id, row["date"], int(row["n_scenes"]),
               *(_none(row.get(k)) for k in (
                   "water_km2", "vv_threshold_db", "vv_threshold_method",
                   "vv_otsu_quality", "vh_threshold_db", "vh_threshold_method",
                   "vh_otsu_quality")),
               SOURCE) for row in rows]
    conn.executemany(
        f"INSERT INTO water_area_sar({cols}) VALUES(?,?,?,?,?,?,?,?,?,?,?) "
        f"ON CONFLICT(reservoir_id,date) DO UPDATE SET {updates}", values)


def _upsert_observations(conn: sqlite3.Connection, reservoir_id: str,
                         rows: list[dict]) -> None:
    """Apply freshly computed per-pass observations to the live DB (idempotent)."""
    if not rows:
        return
    conn.executemany(
        "INSERT INTO water_area_sar_observation("
        "reservoir_id,scene_id,acquisition_time,month,platform,orbit_pass,"
        "relative_orbit,water_km2,coverage_fraction,vv_threshold_db,"
        "vh_threshold_db,threshold_source,quality_flags,source) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(reservoir_id,scene_id) DO UPDATE SET "
        "acquisition_time=excluded.acquisition_time,month=excluded.month,"
        "platform=excluded.platform,orbit_pass=excluded.orbit_pass,"
        "relative_orbit=excluded.relative_orbit,water_km2=excluded.water_km2,"
        "coverage_fraction=excluded.coverage_fraction,"
        "vv_threshold_db=excluded.vv_threshold_db,"
        "vh_threshold_db=excluded.vh_threshold_db,"
        "threshold_source=excluded.threshold_source,"
        "quality_flags=excluded.quality_flags,source=excluded.source",
        [(reservoir_id, row["scene_id"], row["acquisition_time"], row["month"],
          _none(row.get("platform")), _none(row.get("orbit_pass")),
          _none(row.get("relative_orbit")), row["water_km2"],
          _none(row.get("coverage_fraction")), _none(row.get("vv_threshold_db")),
          _none(row.get("vh_threshold_db")), _none(row.get("threshold_source")),
          row["quality_flags"], SOURCE) for row in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reservoirs", nargs="*", default=None,
                    help="subset of reservoir ids (default: all)")
    ap.add_argument("--start", default=DEFAULT_START,
                    help="first monthly composite date, YYYY-MM-DD (inclusive)")
    ap.add_argument("--end", default=None,
                    help="exclusive end date, YYYY-MM-DD (default: tomorrow UTC)")
    ap.add_argument("--no-observations", action="store_true",
                    help="skip the per-pass observation layer (monthly only)")
    args = ap.parse_args()

    ee.Initialize()
    if not DB.exists():
        raise SystemExit(f"observatory DB not found: {DB}")
    OUT.mkdir(parents=True, exist_ok=True)
    # Long busy timeout: the per-reservoir upsert may land while the nightly
    # orchestrator holds the write lock -- wait rather than crash mid-run
    # after real GEE work ('database is locked', seen 2026-11-11).
    conn = sqlite3.connect(DB, timeout=1200)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='water_area_sar'").fetchone() is None:
        raise SystemExit("water_area_sar table missing -- run scripts/migrate_observatory_db.py first")
    with_observations = not args.no_observations
    if with_observations and conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='water_area_sar_observation'").fetchone() is None:
        raise SystemExit("water_area_sar_observation table missing (schema v17) "
                         "-- run scripts/migrate_observatory_db.py first, or pass "
                         "--no-observations")
    rois, dilation_km = build_rois()
    unknown = [a for a in (args.reservoirs or []) if a not in rois]
    if unknown:
        raise SystemExit(
            f"unknown reservoir id(s): {', '.join(unknown)} "
            f"(valid: {', '.join(sorted(rois))})")
    if args.reservoirs:
        rois = {k: rois[k] for k in args.reservoirs}
    start_bound = pd.Timestamp(args.start)
    # Clamp to the current month: month_window refuses future months, and a
    # future --end must not crash the run mid-loop after real GEE work.
    end_bound = min(pd.Timestamp(args.end or default_end()),
                    pd.Timestamp(default_end()))
    if start_bound >= end_bound:
        raise SystemExit("--start must be earlier than --end")
    months = pd.date_range(start_bound, end_bound, freq="MS", inclusive="left")
    provider_errors = []
    print(f"[water-area-sar] monthly window {start_bound:%Y-%m-%d}.."
          f"{end_bound:%Y-%m-%d} (exclusive end)", flush=True)
    for name, roi in rois.items():
        rows = []
        obs_rows: list[dict] = []
        valid_mask = static_mask(dilation_km[name])
        out = OUT / f"{name}_s1_monthly.csv"
        obs_out = OUT / f"{name}_s1_observations.csv"
        # Denominator for per-pass coverage_fraction: the valid prior's area
        # within the AOI (slope + dilated GSW mask), computed once per
        # reservoir -- the scene-footprint overlap is measured against THIS,
        # not the raw bbox, so open desert never dilutes the fraction.
        prior_valid_m2 = 0.0
        if with_observations:
            # Retried like the month loop below: a transient GEE failure on this
            # one-off round-trip must not abort the whole reservoir run.
            for attempt in range(3):
                try:
                    prior_valid_m2 = float(
                        valid_mask.selfMask().multiply(ee.Image.pixelArea())
                        .reduceRegion(ee.Reducer.sum(), roi, SCALE, maxPixels=1e13)
                        .get("slope").getInfo() or 0.0)
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise
                    print(f"  prior-area retry {attempt + 1}: {str(exc)[:60]}",
                          flush=True)
                    time.sleep(1.5 * (attempt + 1))
        print(f"=== {name}: {len(months)} months "
              f"(prior dilation {dilation_km[name]:g} km"
              + (f", prior area {prior_valid_m2/1e6:.0f} km2"
                 if with_observations else "") + ") ===", flush=True)
        for i, m in enumerate(months):
            start = m.strftime("%Y-%m-%d")
            for t in range(5):
                try:
                    _, end = month_window(int(m.year), int(m.month))
                    d = month_sar_area(roi, start, end, valid_mask,
                                       prior_valid_m2=prior_valid_m2,
                                       with_observations=with_observations)
                    if d["n_scenes"] and d.get("water_km2") is None:
                        print(f"  WARN {start}: {d['n_scenes']} scenes but no "
                              "area value; month skipped", flush=True)
                    elif d.get("water_km2") is not None:
                        rows.append({
                            "date": m.strftime("%Y-%m-%d"),
                            "n_scenes": d["n_scenes"],
                            "water_km2": round(d["water_km2"], 2),
                            "vv_threshold_db": round(d["vv_threshold_db"], 2),
                            "vv_threshold_method": d["vv_threshold_method"],
                            "vv_otsu_quality": round(d["vv_otsu_quality"], 4),
                            "vh_threshold_db": round(d["vh_threshold_db"], 2),
                            "vh_threshold_method": d["vh_threshold_method"],
                            "vh_otsu_quality": round(d["vh_otsu_quality"], 4),
                        })
                        obs_rows.extend(d.get("observations") or [])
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
        # Explicit columns keep the header even for an empty artifact so later
        # reads (merge, no-network rebuild ingest) never hit EmptyDataError.
        df = pd.DataFrame(stored, columns=CSV_COLUMNS)
        df.to_csv(out, index=False)
        _upsert_database(conn, name, rows)
        if with_observations:
            stored_obs = _merged_rows(obs_out, obs_rows, key="scene_id")
            obs_df = pd.DataFrame(stored_obs, columns=OBS_CSV_COLUMNS)
            if not obs_df.empty:
                obs_df = obs_df.sort_values("acquisition_time")
                # Keep the orbit number integral across CSV round-trips (a
                # NaN-bearing float64 read would re-write '50.0').
                obs_df["relative_orbit"] = obs_df["relative_orbit"].astype("Int64")
            obs_df.to_csv(obs_out, index=False)
            _upsert_observations(conn, name, obs_rows)
        # Commit per reservoir: keeps CSV and DB in sync even if a later
        # reservoir fails, and never holds the write lock across GEE work.
        conn.commit()
        if df.empty:
            summary = "no valid observations"
        else:
            summary = (f"area {df.water_km2.min():.0f}..{df.water_km2.max():.0f} km2, "
                       f"otsu months {int((df.vv_threshold_method == 'otsu').sum())}/{len(df)}")
        if with_observations:
            summary += f"; +{len(obs_rows)} per-pass obs"
        print(f"  wrote {out} ({len(df)} total months; +{len(rows)} refreshed, {summary})",
              flush=True)
    conn.close()
    if provider_errors:
        raise SystemExit(
            f"water-area-sar provider failed for {len(provider_errors)} reservoir-month(s): "
            + "; ".join(provider_errors[:3])
        )


if __name__ == "__main__":
    main()
