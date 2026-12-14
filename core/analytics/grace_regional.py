"""Regional aggregation + derived metrics for GRACE/GRACE-FO TWSA (INWO-GRACE-003).

Turns the ingested GRACE mascon TWSA (see core/ingestion/grace.py) into, per
EXPOSED region (config/grace_regions.yaml -- basin + major subbasins ONLY):

  1. a monthly AREA-WEIGHTED-MEAN TWSA series (cm EWH anomaly), re-baselined to
     the approved window 2004-01/2009-12 -- this is a spatial aggregate of a
     retrieval, so it stays ``SATELLITE_RETRIEVAL`` (same variable/unit as the
     source);
  2. DERIVED metrics over that series: linear TREND (cm/yr + 1-sigma), seasonal
     CLIMATOLOGY + ANOMALY, 12-MONTH CHANGE, and HISTORICAL PERCENTILE of the
     latest value. These combine >=2 monthly values, so they are ``DERIVED``
     (``derived_from=['grace_twsa']``).

Scientific integrity (binding, mirrors the ingestion adapter):
  - Regional TWSA is TOTAL water storage -- NEVER groundwater.
  - A spatial mean does NOT sharpen resolution: ``spatial_support`` stays
    ``mascon``. If a region is small relative to the mascon footprint we flag it
    (``effective_support_note``); we never imply per-reservoir resolution.
  - No gap-fill / interpolation in the observational layer: a region-month with
    no GRACE observation has NO value row (absence is first-class). Metrics are
    computed only over the months that DO exist.
  - Uncertainty is propagated honestly from the provider (NULL if the provider
    publishes none) -- never fabricated to 0.

The pure-python parts here (area-weighted mean over a labelled grid+mask, trend,
climatology/anomaly, 12-month change, and the re-baselining math) import NO
earth-engine and are unit-tested GEE-free. Only the GEE reduction primitive
``reduce_region_window`` touches ``ee`` (lazily, via the shared ``GraceProvider``);
``regional_mean_series`` orchestrates it and takes the reducer as an injectable
argument so the output-vs-baseline window separation is proven GEE-free.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from core.ingestion.grace import (
    BASELINE_PERIOD, SOURCE_CLASS, SPATIAL_SUPPORT, UNIT, VARIABLE,
    GraceProvider, enumerate_expected_months, month_bounds, parse_period,
)

# ---------------------------------------------------------------------------
# source_class discipline for the products this module emits.
# ---------------------------------------------------------------------------
# The monthly regional MEAN is a spatial aggregate of a satellite retrieval:
# same variable / unit / physical support -> stays SATELLITE_RETRIEVAL.
MEAN_SOURCE_CLASS = SOURCE_CLASS                    # "SATELLITE_RETRIEVAL"
# Trend / anomaly / 12-mo-change / percentile combine >=2 monthly values -> DERIVED.
METRIC_SOURCE_CLASS = "DERIVED"
METRIC_DERIVED_FROM = ("grace_twsa",)              # the parent product id

# The metric names this module computes (stable identifiers for the DB).
METRIC_TREND = "trend_cm_per_yr"
METRIC_LATEST_ANOMALY = "seasonal_anomaly_latest_cm"
METRIC_CHANGE_12MO = "change_12mo_cm"
METRIC_PERCENTILE = "percentile_latest"
METRIC_NAMES = (METRIC_TREND, METRIC_LATEST_ANOMALY, METRIC_CHANGE_12MO,
                METRIC_PERCENTILE)


# ---------------------------------------------------------------------------
# 1. Area-weighted spatial mean over a labelled grid + mask (GEE-free core).
# ---------------------------------------------------------------------------
def area_weighted_mean(values: np.ndarray, weights: np.ndarray,
                       mask: np.ndarray | None = None) -> tuple[float, float]:
    """Area-weighted mean of a grid over a mask, plus the covered weight fraction.

    ``values`` and ``weights`` are same-shaped arrays: ``values`` is the pixel
    TWSA (cm EWH), ``weights`` the pixel area (or any area-proportional weight).
    ``mask`` (bool/0-1, same shape) selects the region pixels; if None, every
    finite-valued pixel participates. NaN values are treated as ABSENT (excluded
    from both numerator and denominator -- never counted as 0).

    Returns (mean, coverage) where coverage = (weight of finite, in-mask pixels)
    / (weight of all in-mask pixels). coverage < 1 means some in-region pixels
    had no valid value. Raises ValueError if NO valid weight remains (never
    invent a 0-mean).
    """
    v = np.asarray(values, dtype="float64")
    w = np.asarray(weights, dtype="float64")
    if v.shape != w.shape:
        raise ValueError(f"values{v.shape} and weights{w.shape} must match")
    if mask is None:
        m = np.ones_like(v, dtype=bool)
    else:
        m = np.asarray(mask).astype(bool)
        if m.shape != v.shape:
            raise ValueError(f"mask{m.shape} must match values{v.shape}")
    in_mask_w = np.where(m, w, 0.0)
    total_mask_w = float(np.nansum(in_mask_w))
    if total_mask_w <= 0:
        raise ValueError("no in-mask weight -- cannot area-weight (never fabricate 0)")
    valid = m & np.isfinite(v) & np.isfinite(w)
    vw = float(np.nansum(v[valid] * w[valid]))
    valid_w = float(np.nansum(w[valid]))
    if valid_w <= 0:
        raise ValueError("no valid in-mask pixel value -- region-month is ABSENT")
    coverage = valid_w / total_mask_w
    return vw / valid_w, coverage


# ---------------------------------------------------------------------------
# 2. Monthly regional-mean series contract + re-baselining.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RegionMonth:
    """One region-month area-weighted-mean TWSA observation (internal contract).

    ``twsa_cm`` is re-baselined (approved window) by ``rebaseline_region``.
    ``coverage`` is the valid-weight fraction (1.0 = whole region observed);
    ``uncertainty_cm`` propagates the provider formal error (or None).
    """
    region_id: str
    month: str
    twsa_cm: float
    uncertainty_cm: float | None
    coverage: float
    time_start: str
    time_end: str
    spatial_support: str = SPATIAL_SUPPORT

    def with_value(self, twsa_cm: float) -> "RegionMonth":
        return RegionMonth(
            region_id=self.region_id, month=self.month, twsa_cm=twsa_cm,
            uncertainty_cm=self.uncertainty_cm, coverage=self.coverage,
            time_start=self.time_start, time_end=self.time_end,
            spatial_support=self.spatial_support)


def region_baseline_mean(baseline_months: Sequence[RegionMonth],
                         period: str = BASELINE_PERIOD) -> float:
    """Mean region-mean TWSA over the months falling inside the baseline window.

    Mirrors core.ingestion.grace.baseline_mean but for the regional-mean series.
    ``baseline_months`` must be a reduction of the FULL baseline window fetched
    INDEPENDENTLY of any output window (SCI-01: the anomaly baseline is always the
    2004-01/2009-12 mean regardless of the run's start/end). Raises loudly if NO
    region-month lands in the window (a loud, unusable baseline -- never a silent
    0, never a partial-window baseline).
    """
    lo, hi = parse_period(period)
    vals = [m.twsa_cm for m in baseline_months if lo <= m.month <= hi]
    if not vals:
        raise ValueError(
            f"no region-months inside baseline window {period}; cannot re-reference")
    return sum(vals) / len(vals)


def rebaseline_region(months: Sequence[RegionMonth],
                      baseline_months: Sequence[RegionMonth] | None = None,
                      period: str = BASELINE_PERIOD
                      ) -> tuple[list[RegionMonth], float]:
    """Re-reference a region's monthly means to the baseline-window mean.

    The baseline mean is derived from ``baseline_months`` -- a reduction of the
    FULL baseline window, fetched INDEPENDENTLY of ``months`` (the output window).
    This honours SCI-01: the subtracted baseline is always the 2004-01/2009-12
    mean, never a partial baseline scraped from whichever months the output window
    happens to include. If ``baseline_months`` is None the baseline is taken from
    ``months`` themselves -- only valid when ``months`` already covers the whole
    baseline window (kept for the pure re-baselining unit tests).

    Returns (rebaselined, baseline_mean_cm). Raises if NO region-month lands in
    the window (a loud, unusable baseline -- never a silent 0). No month added or
    dropped from the output series: absence stays absence.
    """
    src = months if baseline_months is None else baseline_months
    b = region_baseline_mean(src, period)
    return [m.with_value(m.twsa_cm - b) for m in months], b


# ---------------------------------------------------------------------------
# 3. Derived metrics over a region's monthly series (GEE-free).
# ---------------------------------------------------------------------------
def _decimal_year(month: str) -> float:
    """Decimal year for a 'YYYY-MM' key (mid-month), for a stable trend x-axis."""
    y, m = (int(x) for x in month.split("-"))
    return y + (m - 0.5) / 12.0


def linear_trend(months: Sequence[str], values: Sequence[float]) -> dict:
    """OLS linear trend of TWSA vs time (cm/yr) with a 1-sigma slope uncertainty.

    x = decimal year, y = TWSA (cm). Returns dict with slope_cm_per_yr,
    slope_sigma_cm_per_yr (standard error of the slope; None if n<3 so it cannot
    be estimated), intercept_cm, n, r2. Requires >=2 points for a slope; raises
    ValueError below that (never fabricate a trend from one point).
    """
    x = np.array([_decimal_year(m) for m in months], dtype="float64")
    y = np.asarray(values, dtype="float64")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(x.size)
    if n < 2:
        raise ValueError("need >=2 observed months for a trend")
    if np.ptp(x) == 0:
        raise ValueError("degenerate time axis (all months identical)")
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept
    resid = y - yhat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    # standard error of the slope (needs a residual dof -> n>=3)
    if n >= 3:
        sxx = float(np.sum((x - x.mean()) ** 2))
        sigma = math.sqrt(ss_res / (n - 2) / sxx) if sxx > 0 else None
    else:
        sigma = None
    return {
        "slope_cm_per_yr": float(slope),
        "slope_sigma_cm_per_yr": (float(sigma) if sigma is not None else None),
        "intercept_cm": float(intercept),
        "n": n,
        "r2": (float(r2) if not math.isnan(r2) else None),
    }


def seasonal_climatology(months: Sequence[str], values: Sequence[float]
                         ) -> dict[int, float]:
    """Mean TWSA per calendar month (1..12) over the record -- the seasonal cycle.

    Only calendar months that actually have >=1 observation get an entry (no
    fabricated month). Used to compute anomalies (value - climatology[month]).
    """
    buckets: dict[int, list[float]] = {}
    for mk, v in zip(months, values):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        cm = int(mk.split("-")[1])
        buckets.setdefault(cm, []).append(float(v))
    return {cm: (sum(vs) / len(vs)) for cm, vs in buckets.items() if vs}


def seasonal_anomaly(month: str, value: float, climatology: dict[int, float]
                     ) -> float | None:
    """value minus that calendar month's climatological mean (cm).

    Returns None if the calendar month has no climatology entry (never assume 0).
    """
    cm = int(month.split("-")[1])
    base = climatology.get(cm)
    if base is None:
        return None
    return float(value) - float(base)


def change_12mo(months: Sequence[str], values: Sequence[float],
                latest_month: str | None = None) -> float | None:
    """TWSA change over the trailing 12 months: value[t] - value[t-12].

    Uses the actual observation exactly 12 calendar months earlier. Returns None
    if that month is ABSENT (no gap-fill, no nearest-neighbour substitution).
    """
    idx = {m: v for m, v in zip(months, values)}
    t = latest_month or (max(months) if months else None)
    if t is None:
        return None
    y, mm = (int(x) for x in t.split("-"))
    prior = f"{y - 1:04d}-{mm:02d}"
    if t not in idx or prior not in idx:
        return None
    a, b = idx[t], idx[prior]
    if a is None or b is None:
        return None
    return float(a) - float(b)


def historical_percentile(values: Sequence[float], latest: float | None = None
                          ) -> float | None:
    """Percentile rank (0..100) of ``latest`` within the observed distribution.

    Uses the mid-rank ("mean") convention: fraction below + half the ties. If
    ``latest`` is None the last finite value is used. Returns None if there is no
    comparison sample. Reflects only the OBSERVED months (absence excluded).
    """
    xs = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not xs:
        return None
    val = float(latest) if latest is not None else xs[-1]
    n = len(xs)
    below = sum(1 for v in xs if v < val)
    equal = sum(1 for v in xs if v == val)
    return 100.0 * (below + 0.5 * equal) / n


def compute_region_metrics(series: Sequence[RegionMonth]) -> dict:
    """All DERIVED metrics for one region's (re-baselined) monthly series.

    Returns a dict keyed by metric-name (METRIC_* constants); each value is a
    small dict with at least ``value`` (+ ``uncertainty``/``unit``/context) or
    None. Any metric that cannot be computed from the OBSERVED months is None --
    never fabricated. ``series`` may be unsorted; only real observed
    region-months should be present (absence already excluded upstream).
    """
    obs = [m for m in series if m.twsa_cm is not None and np.isfinite(m.twsa_cm)]
    obs = sorted(obs, key=lambda m: m.month)
    out: dict[str, dict | None] = {k: None for k in METRIC_NAMES}
    if not obs:
        return out
    mkeys = [m.month for m in obs]
    vals = [m.twsa_cm for m in obs]
    latest_month, latest_val = mkeys[-1], vals[-1]

    # trend
    if len(obs) >= 2:
        tr = linear_trend(mkeys, vals)
        out[METRIC_TREND] = {
            "value": tr["slope_cm_per_yr"],
            "uncertainty": tr["slope_sigma_cm_per_yr"],
            "unit": "cm/yr",
            "n": tr["n"], "r2": tr["r2"],
            "as_of_month": latest_month,
        }

    # seasonal anomaly of the latest value
    clim = seasonal_climatology(mkeys, vals)
    anom = seasonal_anomaly(latest_month, latest_val, clim)
    if anom is not None:
        out[METRIC_LATEST_ANOMALY] = {
            "value": anom, "uncertainty": None, "unit": UNIT,
            "as_of_month": latest_month,
            "climatology_n_months": len(clim),
        }

    # 12-month change
    ch = change_12mo(mkeys, vals, latest_month)
    if ch is not None:
        out[METRIC_CHANGE_12MO] = {
            "value": ch, "uncertainty": None, "unit": UNIT,
            "as_of_month": latest_month,
            "from_month": f"{int(latest_month[:4]) - 1:04d}-{latest_month[5:7]}",
        }

    # historical percentile of the latest value
    pct = historical_percentile(vals, latest_val)
    if pct is not None:
        out[METRIC_PERCENTILE] = {
            "value": pct, "uncertainty": None, "unit": "percentile",
            "as_of_month": latest_month, "n": len(obs),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Region geometry loading (GEE-free) + effective-support check.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Region:
    """One exposed GRACE region: id, name, effective support, GeoJSON geometry."""
    region_id: str
    name: str
    effective_support: str
    geometry: dict          # GeoJSON geometry dict (Polygon/MultiPolygon)


def load_regions(regions_yaml: Path, basin_geojson: Path,
                 subbasins_geojson: Path) -> list[Region]:
    """Load the exposed regions from config + the two GeoJSON files.

    Basin geometry comes from ``basin_geojson`` (single feature); each subbasin
    from the matching feature (by id) in ``subbasins_geojson``. Enforces the
    policy that config ids match the GeoJSON ids (no silent geometry drop).
    """
    import yaml

    cfg = yaml.safe_load(Path(regions_yaml).read_text())
    basin_fc = json.loads(Path(basin_geojson).read_text())
    sub_fc = json.loads(Path(subbasins_geojson).read_text())

    basin_feat = basin_fc["features"][0]
    b = cfg["basin"]
    if basin_feat["properties"]["id"] != b["id"]:
        raise ValueError(
            f"basin geojson id {basin_feat['properties']['id']!r} != config "
            f"{b['id']!r}")
    regions = [Region(region_id=b["id"], name=b.get("name", b["id"]),
                      effective_support=b["effective_support"],
                      geometry=basin_feat["geometry"])]

    sub_by_id = {f["properties"]["id"]: f for f in sub_fc["features"]}
    for s in cfg["subbasins"]:
        feat = sub_by_id.get(s["id"])
        if feat is None:
            raise ValueError(f"subbasin {s['id']!r} has no geometry in "
                             f"{subbasins_geojson}")
        regions.append(Region(region_id=s["id"], name=s.get("name", s["id"]),
                              effective_support=s["effective_support"],
                              geometry=feat["geometry"]))
    return regions


# Approximate GRACE mascon footprint (JPL RL06 mascons are 3-degree ~ few 1e5
# km2). If a region's area is not comfortably larger than a single mascon, a
# regional mean rests on ~1 mascon and does NOT gain resolution -- flag it.
MASCON_FOOTPRINT_KM2 = 3.0e5


def effective_support_note(region_area_km2: float | None) -> str | None:
    """Flag when a region approaches the mascon footprint (resolution caveat).

    Returns a short note string if the region is <= ~2x a single mascon (so its
    mean rests on essentially one mascon), else None. NEVER claims better than
    mascon support -- spatial_support stays 'mascon' regardless.
    """
    if region_area_km2 is None:
        return None
    if region_area_km2 <= 2.0 * MASCON_FOOTPRINT_KM2:
        return ("region area ~<= a few mascon footprints; regional mean rests on "
                "~1 mascon -- effective support is mascon, not finer")
    return None


# ---------------------------------------------------------------------------
# 5. GEE reducer: monthly area-weighted mean over a region mask (touches ee).
# ---------------------------------------------------------------------------
def reduce_region_window(provider: GraceProvider, region: Region,
                         start: str | None = None, end: str | None = None,
                         ) -> list[RegionMonth]:
    """RAW (un-rebaselined) monthly area-weighted-mean TWSA over ``region`` (GEE).

    Reduces the SAME GRACE source collection (via ``provider``) with
    ``ee.Reducer.mean()`` over the region polygon for the ``[start, end]`` window
    -- GEE's ``reduceRegion`` mean is area-weighted by pixel within the geometry.
    Absent months are simply not returned (no infill). Values carry the provider's
    own anomaly baseline; re-referencing to the approved window is a SEPARATE step
    (``regional_mean_series``) so the baseline reduction is independent of the
    output window. This is the single GEE reduction primitive; it is injected as a
    fake in the GEE-free tests to prove baseline-window independence.
    """
    from datetime import datetime, timezone

    from core.ingestion.grace import _month_exclusive_end, month_key

    ee = provider._init()
    geom = ee.Geometry(region.geometry, geodesic=False)

    col = provider.collection().sort("system:time_start")
    if start:
        col = col.filterDate(f"{start}-01", _month_exclusive_end(end or start))
    scale = col.first().select(VARIABLE).projection().nominalScale()

    def reduce_img(img):
        img = ee.Image(img)
        band = img.select(VARIABLE)
        # area-weighted mean + valid-pixel count over the region
        stats = band.reduceRegion(
            reducer=ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
            geometry=geom, scale=scale, maxPixels=int(1e9), bestEffort=True)
        unc = img.select("uncertainty").reduceRegion(
            reducer=ee.Reducer.mean(), geometry=geom, scale=scale,
            maxPixels=int(1e9), bestEffort=True).get("uncertainty")
        # denominator: total pixels the region holds (mask-independent)
        total = band.unmask(0).reduceRegion(
            reducer=ee.Reducer.count(), geometry=geom, scale=scale,
            maxPixels=int(1e9), bestEffort=True).get(VARIABLE)
        return ee.Feature(None, {
            "t": img.get("system:time_start"),
            "mean": stats.get(f"{VARIABLE}_mean"),
            "valid": stats.get(f"{VARIABLE}_count"),
            "total": total,
            "unc": unc})

    feats = ee.FeatureCollection(col.map(reduce_img)).getInfo()["features"]
    raw: list[RegionMonth] = []
    seen: set[str] = set()
    for f in feats:
        p = f["properties"]
        if p.get("mean") is None or p.get("t") is None:
            continue                       # month ABSENT over this region -> skip
        d = datetime.fromtimestamp(p["t"] / 1000.0, tz=timezone.utc)
        mk = month_key(d)
        if mk in seen:
            continue
        seen.add(mk)
        ts, te = month_bounds(mk)
        valid = float(p.get("valid") or 0.0)
        total = float(p.get("total") or 0.0)
        coverage = (valid / total) if total > 0 else 1.0
        raw.append(RegionMonth(
            region_id=region.region_id, month=mk, twsa_cm=float(p["mean"]),
            uncertainty_cm=(float(p["unc"]) if p.get("unc") is not None else None),
            coverage=float(min(1.0, coverage)),
            time_start=ts, time_end=te))
    return raw


def regional_mean_series(provider: GraceProvider, region: Region,
                         start: str | None = None, end: str | None = None,
                         baseline: str = BASELINE_PERIOD,
                         reducer=reduce_region_window,
                         ) -> tuple[list[RegionMonth], float, float | None]:
    """Monthly AREA-WEIGHTED-MEAN TWSA over ``region``, re-baselined (GEE call).

    Aggregates the GRACE source over the region polygon (via ``reducer``, default
    :func:`reduce_region_window`) for TWO windows fetched SEPARATELY:

      1. the OUTPUT window ``[start, end]`` -- the months returned to the caller;
      2. the FULL baseline window (``baseline``, ratified 2004-01/2009-12 per
         SCI-01) -- reduced INDEPENDENTLY of ``start``/``end``.

    The single baseline mean from (2) is subtracted from every output-window month
    in (1). The baseline is therefore ALWAYS the 2004-2009 mean regardless of the
    run window: e.g. ``--start 2019-01 --end 2020-12`` succeeds and is referenced
    to the 2004-2009 mean (it does NOT scrape a partial baseline from 2019-2020 or
    crash). This mirrors the raster ingestion (scripts/build_grace.py, which fetches
    the baseline window independently), so basin/subbasin/raster all share one
    reference. Absent months are not returned (no infill). Raises loudly only if
    the baseline WINDOW itself has zero region-months.

    ``reducer(provider, region, start, end) -> list[RegionMonth]`` is injectable so
    the pure re-baselining path is unit-tested GEE-free.

    Returns (rebaselined_months, baseline_mean_cm, region_area_km2).
    """
    ee = provider._init()
    geom = ee.Geometry(region.geometry, geodesic=False)
    region_area_km2 = float(ee.Number(geom.area(maxError=1000)).divide(1e6).getInfo())

    b_lo, b_hi = parse_period(baseline)

    # (1) output window -- the months returned to the caller.
    raw = reducer(provider, region, start, end)
    if not raw:
        raise ValueError(
            f"no GRACE months over region {region.region_id!r} in window "
            f"{start}..{end} -- nothing to aggregate (no infill)")

    # (2) baseline window -- reduced INDEPENDENTLY of start/end (SCI-01). Reuse
    # any months already present in the output reduction so we never double-fetch,
    # but ALWAYS reduce the full baseline window separately if it is not fully
    # covered by the output window.
    have = {m.month for m in raw}
    baseline_expected = enumerate_expected_months(b_lo, b_hi)
    if all(m in have for m in baseline_expected):
        baseline_months = [m for m in raw if b_lo <= m.month <= b_hi]
    else:
        baseline_months = reducer(provider, region, b_lo, b_hi)

    rebased, b = rebaseline_region(raw, baseline_months, baseline)
    return rebased, b, region_area_km2
