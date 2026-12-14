"""FAO WaPOR v3 open-water evaporation ingestion (independent E cross-check).

Roadmap P1 (2026-11): an INDEPENDENT, energy-balance-based open-water
evaporation estimate (ETLook model on satellite inputs) beside the in-house
Penman engineering baseline -- adopted to BRACKET the baseline, never to
replace it or to target-match (the Nasser evaporation-attribution decision).

VERIFIED live in GEE (2026-11-09):
  - ``FAO/WAPOR/3/L1_E_D`` (soil/water evaporation), ``L1_AETI_D`` (actual
    ET+interception), ``L1_T_D`` (transpiration): 318 dekads each,
    2018-01-01 .. 2026-10-21 (read FROM THE COLLECTIONS), ~300 m, band values
    are DAILY-MEAN RATES for the dekad stored as ints with SCALE 0.1 mm/day
    (Nasser 2025-07 E raw 103.3 -> 10.3 mm/day, matching the known value).
  - The WaPOR v3 land-cover collection is NOT in GEE, so the water gate is
    self-contained (below) instead of LCC-based.

Scientific integrity (binding):
  - source_class = DERIVED: ETLook is a two-source energy-balance MODEL driven
    by satellite retrievals + meteo forcing -- never an observation of E.
  - Pixel selection: JRC GSW occurrence>=50 within the asset bbox (an
    INDEPENDENT water mask). CAVEAT: the JRC record ends 2021, so post-2021
    pools are under-masked -- which the gate below catches anyway.
  - THE WATER GATE (found empirically): over true open water ETLook puts the
    flux into E with T~0 (Nasser/Victoria/Tana T/AETI = 0.006..0.017); where
    WaPOR's internal land cover treats a pool as vegetated the flux moves to T
    (GERD T/AETI = 0.21, E biased LOW). An asset-month with
    T/AETI > T_FRACTION_MAX or fewer than MIN_WATER_PIXELS JRC pixels yields
    NO row and an explicit data_gap -- WaPOR E is NEVER served for pools the
    model does not know are water (GERD, JNR).
  - Months with no dekad stay ABSENT; a month with 1-2 dekads is a
    month-to-date PARTIAL (is_partial; never extrapolated).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.ingestion.climate import (
    REVISION_FINAL,
    REVISION_PRELIMINARY,
    ClimateMonth,
    ClimateRegion,
    enumerate_expected_months,
    month_bounds,
    month_exclusive_end,
    month_key,
)

DATASET_ID = "wapor_l1_evap_monthly"
DATASET_VERSION = "WAPOR_V3_L1_DEKADAL"
PROVIDER = "FAO WaPOR"
SOURCE_CLASS = "DERIVED"                 # ETLook energy-balance model output
SCALE_FACTOR = 0.1                       # raw int -> mm/day (verified live)

COLLECTIONS = {"E": "FAO/WAPOR/3/L1_E_D",
               "AETI": "FAO/WAPOR/3/L1_AETI_D",
               "T": "FAO/WAPOR/3/L1_T_D"}
JRC_IMAGE = "JRC/GSW1_4/GlobalSurfaceWater"
JRC_OCCURRENCE_MIN = 50                  # % occurrence -> water pixel
REDUCE_SCALE_M = 300

T_FRACTION_MAX = 0.10                    # T/AETI above this = vegetation-classified pool
MIN_WATER_PIXELS = 100                   # < ~9 km2 of JRC water -> not representative
GAP_VEGETATION = "wapor_vegetation_dominated_pool"
GAP_NO_WATER = "wapor_insufficient_jrc_water_mask"

# variable name in climate_monthly -> source collection key
VARIABLES = {"open_water_evaporation": "E",
             "actual_evapotranspiration": "AETI"}
UNIT = "mm/day"
PRELIMINARY_TRAILING_MONTHS = 1          # trailing month may gain/revise dekads


def passes_water_gate(mean_t: float | None, mean_aeti: float | None,
                      n_water_px: int) -> tuple[bool, str | None]:
    """(ok, gap_reason) for one asset-month (pure; unit-tested)."""
    if n_water_px < MIN_WATER_PIXELS:
        return False, GAP_NO_WATER
    if mean_aeti is None or mean_t is None or mean_aeti <= 0:
        return False, GAP_NO_WATER
    if mean_t / mean_aeti > T_FRACTION_MAX:
        return False, GAP_VEGETATION
    return True, None


def month_value_mm_day(dekad_raw_means: list[float]) -> float:
    """Month-mean rate from the dekad daily-mean raws (scale applied; pure)."""
    return SCALE_FACTOR * sum(dekad_raw_means) / len(dekad_raw_means)


@dataclass
class WaporProvider:
    """Monthly JRC-masked WaPOR E/AETI/T aggregates per reservoir region (GEE)."""
    _ee: object | None = field(default=None, repr=False)

    def _init(self):
        if self._ee is None:
            import os

            import ee
            ee.Initialize(project=os.getenv("GEE_PROJECT_ID") or None)
            self._ee = ee
        return self._ee

    def endpoint_bounds(self) -> tuple[str, str, int]:
        ee = self._init()
        col = ee.ImageCollection(COLLECTIONS["E"]).sort("system:time_start")
        n = int(col.size().getInfo())
        first_t = col.first().get("system:time_start").getInfo()
        last_t = (ee.ImageCollection(COLLECTIONS["E"])
                  .sort("system:time_start", False).first()
                  .get("system:time_start").getInfo())
        to_mk = lambda t: month_key(datetime.fromtimestamp(t / 1000.0, tz=timezone.utc))  # noqa: E731
        return to_mk(first_t), to_mk(last_t), n

    def reduce_region_months(self, region: ClimateRegion, start: str, end: str,
                             last_month: str) -> tuple[list[ClimateMonth], list[tuple]]:
        """(rows, gaps) for [start, end]; gaps carry (month, reason).

        One server round-trip per variable-set: per month, the dekads' daily
        -mean rates are averaged (never extrapolated past observed dekads),
        JRC-masked, and spatially meaned over the region.
        """
        ee = self._init()
        geom = ee.Geometry(region.geometry, geodesic=False)
        water = ee.Image(JRC_IMAGE).select("occurrence").gte(JRC_OCCURRENCE_MIN)
        months = enumerate_expected_months(start, end)
        cols = {k: ee.ImageCollection(cid).select(0)
                for k, cid in COLLECTIONS.items()}

        def month_feature(mk):
            # ONE reduceRegion per month: E/AETI/T stacked + a combined
            # mean+count reducer ("Too many concurrent aggregations" counts
            # the per-request reductions, so this is the complexity budget).
            mk = ee.String(mk)
            d0 = ee.Date(mk.cat("-01"))
            d1 = d0.advance(1, "month")
            subs = {k: c.filterDate(d0, d1) for k, c in cols.items()}
            n_dekads = subs["E"].size()

            def mean_img(sub, name):
                return ee.Image(ee.Algorithms.If(
                    n_dekads.gt(0), sub.mean(),
                    ee.Image.constant(0).selfMask())).rename(name)

            stack = (mean_img(subs["E"], "E")
                     .addBands(mean_img(subs["AETI"], "AETI"))
                     .addBands(mean_img(subs["T"], "T"))
                     .updateMask(water))
            stats = stack.reduceRegion(
                reducer=ee.Reducer.mean().combine(ee.Reducer.count(),
                                                  sharedInputs=True),
                geometry=geom, scale=REDUCE_SCALE_M,
                maxPixels=int(1e10), bestEffort=True)
            return ee.Feature(None, {
                "month": mk, "n_dekads": n_dekads,
                "E": stats.get("E_mean"), "AETI": stats.get("AETI_mean"),
                "T": stats.get("T_mean"), "n_water": stats.get("E_count")})

        # Chunked server round-trips: "Too many concurrent aggregations" is a
        # PER-REQUEST complexity limit (each mapped month evaluates its 4
        # reduceRegions in parallel server-side), so keep chunks small (6
        # months = ~24 aggregations/request) and retry transient 429s.
        import time
        feats = []
        CHUNK = 12
        for i in range(0, len(months), CHUNK):
            chunk = months[i:i + CHUNK]
            for attempt in range(1, 7):
                try:
                    feats.extend(ee.FeatureCollection(
                        ee.List(chunk).map(month_feature)).getInfo()["features"])
                    break
                except Exception as exc:    # noqa: BLE001 (bounded retry)
                    transient = ("429" in str(exc)
                                 or "Too many concurrent" in str(exc)
                                 or "Computation timed out" in str(exc))
                    if attempt == 6 or not transient:
                        raise
                    time.sleep(20 * attempt)

        rows: list[ClimateMonth] = []
        gaps: list[tuple] = []
        for f in feats:
            p = f["properties"]
            mk = p["month"]
            n_dekads = int(p.get("n_dekads") or 0)
            if n_dekads == 0:
                continue                      # collection has no dekads: ABSENT
            n_water = int(p.get("n_water") or 0)
            ok, reason = passes_water_gate(p.get("T"), p.get("AETI"), n_water)
            if not ok:
                gaps.append((mk, reason))
                continue
            is_partial = n_dekads < 3
            # the collection's last month may still gain/revise dekads
            rev = (REVISION_PRELIMINARY if (mk >= last_month or is_partial)
                   else REVISION_FINAL)
            ts, te = month_bounds(mk)
            for var, key in VARIABLES.items():
                raw = p.get(key)
                if raw is None:
                    continue
                rows.append(ClimateMonth(
                    region_id=region.region_id, variable=var, month=mk,
                    value=SCALE_FACTOR * float(raw), unit=UNIT,
                    source_class=SOURCE_CLASS, dataset_id=DATASET_ID,
                    dataset_version=DATASET_VERSION, provider=PROVIDER,
                    revision_state=rev, coverage=1.0, uncertainty=None,
                    region_kind=region.kind, time_start=ts, time_end=te,
                    is_partial=is_partial,
                    days_observed=n_dekads * 10 if is_partial else None,
                    days_in_month=None if not is_partial else 30,
                    observed_through=None))
        return rows, gaps


def regions_from_registry(registry: dict) -> list[ClimateRegion]:
    """Reservoir ClimateRegions from the ACTIVE registry (basin-portable)."""
    out = []
    for rid, r in registry.items():
        w, s, e, n = r["bbox"]
        out.append(ClimateRegion(
            region_id=rid, kind="reservoir", name=r.get("display_name") or rid,
            geometry={"type": "Polygon",
                      "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}))
    return out
