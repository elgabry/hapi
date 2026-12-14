"""CHIRPS daily precipitation ingestion adapter -- PRIMARY precip (INWO-M2-PRECIP-001).

A concrete ``ClimateProvider`` (core/ingestion/climate.py) for the PRIMARY Nile
precipitation product: CHIRPS v2.0 daily rainfall, aggregated to a MONTHLY TOTAL
depth (mm/month) over the Nile basin / 4 subbasins / 5 reservoir AOIs.

VERIFIED live in GEE (INWO-M2-PRECIP-001, run 2026-07):
  - collection ``UCSB-CHG/CHIRPS/DAILY``: 16587 daily images, FIRST month 1981-01,
    LAST month 2026-05 (read FROM THE COLLECTION, not the wall-clock date),
    EPSG:4326, native ~0.05deg (~5.5 km). Band ``precipitation`` in mm/day.

Precipitation reducer (documented, BINDING):
  - Precipitation is a FLUX summed over TIME to a depth. The per-cell monthly
    total = TEMPORAL SUM of the daily mm/day images (in GEE, per cell) -> a
    per-cell mm/month depth image.
  - The SPATIAL aggregate over a region is the area-weighted MEAN of those
    per-cell monthly totals (basin-mean rainfall DEPTH, mm/month) -- NOT a spatial
    sum (which would scale with region area, not a depth). So: SUM in time, MEAN
    in space. This is distinct from ERA5's per-image spatial mean because CHIRPS
    is DAILY and must be temporally summed to a monthly total first.

Scientific integrity (binding):
  - source_class = SATELLITE_RETRIEVAL (infrared cold-cloud-duration rainfall
    retrieval; CHIRPS BLENDS station gauge data in the algorithm, noted in
    metadata -- but it is NOT a gauge/observation product and is NEVER labelled
    OBSERVATION or groundwater).
  - CHIRPS is the PRIMARY precipitation product; IMERG (core/ingestion/imerg.py)
    is the comparison. They carry DISTINCT dataset_ids/versions/providers and are
    never conflated.
  - Units explicit + validated: daily mm/day SUMMED to mm/month (temporal sum),
    then area-weighted spatial mean. No fabricated months (absent stays absent).
  - CHIRPS-prelim vs final: recent trailing months may be the CHIRPS-prelim
    product blended into the DAILY collection. The GEE collection exposes no
    per-image prelim flag, so we conservatively flag the trailing months as
    preliminary (honest, over-cautious). NULL uncertainty stays NULL (CHIRPS
    publishes no per-value formal error here -- never fabricated).

Only ``reduce_region_months`` / ``available_months`` / ``endpoint_bounds`` touch
``ee`` (lazily). The variable spec + unit conversion are GEE-free and unit-tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.ingestion.climate import (
    ClimateMonth, ClimateProvider, ClimateRegion, ClimateVariable,
    REVISION_FINAL, REVISION_PRELIMINARY,
    days_in_month, enumerate_expected_months, mm_per_day_sum_to_mm_month,
    month_bounds, month_exclusive_end, month_key,
)

# ---------------------------------------------------------------------------
# Collection identity (VERIFIED from the collection; see module docstring).
# ---------------------------------------------------------------------------
COLLECTION_ID = "UCSB-CHG/CHIRPS/DAILY"
DATASET_ID = "chirps_precip_monthly"
DATASET_VERSION = "CHIRPS_DAILY_V2P0"
PROVIDER = "UCSB-CHG"                        # Climate Hazards Group, UC Santa Barbara
SOURCE_CLASS = "SATELLITE_RETRIEVAL"        # IR rainfall retrieval (blends stations); NEVER gauge/groundwater
RAW_BAND = "precipitation"                   # mm/day daily total

# Nile-basin AOI bbox (lon_min, lat_min, lon_max, lat_max), EPSG:4326 -- shared
# basin footprint (matches core/ingestion/era5.NILE_BASIN_BBOX). Clips the
# collection before the per-region reduction.
NILE_BASIN_BBOX = (28.8, 9.8, 36.2, 24.6)

# CHIRPS-prelim: the trailing ~1-2 months of the DAILY collection can be the
# preliminary CHIRPS-prelim product (not yet consolidated with final station
# data). No per-image consolidation flag is exposed, so we flag the trailing N
# months (relative to the collection's LAST month) as preliminary -- an HONEST,
# over-cautious flag (never marks a consolidated month preliminary the other way).
PRELIMINARY_TRAILING_MONTHS = 2


# ---------------------------------------------------------------------------
# The single precipitation variable: raw mm/day -> monthly-total mm/month.
# The temporal SUM (daily -> monthly) happens in GEE (reduce_region_months); the
# `convert` here documents/validates the mm/day-summed -> mm/month unit identity.
# reducer='sum' records that precip is SUMMED in time (distinct from ERA5 'mean').
# ---------------------------------------------------------------------------
PRECIPITATION = ClimateVariable(
    name="precipitation", unit="mm/month",
    raw_bands=(RAW_BAND,),
    convert=lambda vals, m: mm_per_day_sum_to_mm_month(vals[0]),
    reducer="sum", is_flux=True,
    note="CHIRPS PRIMARY precip; daily mm/day SUMMED over the month (temporal sum) "
         "to a per-cell mm/month depth, then area-weighted spatial MEAN over the "
         "region (basin-mean rainfall depth). SATELLITE_RETRIEVAL (blends stations).")

VARIABLES: tuple[ClimateVariable, ...] = (PRECIPITATION,)


def revision_state_for_month(month: str, last_month: str,
                             trailing: int = PRELIMINARY_TRAILING_MONTHS) -> str:
    """preliminary (CHIRPS-prelim) for the trailing ``trailing`` months, else final.

    Deterministic + GEE-free. Mirrors era5.revision_state_for_month.
    """
    grid = enumerate_expected_months(month, last_month) if month <= last_month else []
    return REVISION_PRELIMINARY if 0 < len(grid) <= trailing else REVISION_FINAL


@dataclass
class ChirpsProvider(ClimateProvider):
    """CHIRPS daily precipitation -> monthly total over the Nile basin (GEE)."""
    collection_id: str = COLLECTION_ID
    dataset_id: str = DATASET_ID
    dataset_version: str = DATASET_VERSION
    provider: str = PROVIDER
    source_class: str = SOURCE_CLASS
    variables: tuple[ClimateVariable, ...] = VARIABLES
    bbox: tuple[float, float, float, float] = NILE_BASIN_BBOX
    _ee: object | None = field(default=None, repr=False)

    def collection(self):
        ee = self._init()
        return ee.ImageCollection(self.collection_id)

    def endpoint_bounds(self) -> tuple[str, str, int]:
        """VERIFIED (first_month, last_month, n_images) FROM THE COLLECTION (GEE).

        Reads the actual temporal extent from the collection metadata (never
        assumes 'now'). n_images is the DAILY image count.
        """
        col = self.collection().sort("system:time_start")
        n = int(col.size().getInfo())
        first_t = col.first().get("system:time_start").getInfo()
        last_t = (self.collection().sort("system:time_start", False)
                  .first().get("system:time_start").getInfo())
        first = month_key(datetime.fromtimestamp(first_t / 1000.0, tz=timezone.utc))
        last = month_key(datetime.fromtimestamp(last_t / 1000.0, tz=timezone.utc))
        return first, last, n

    def _last_month(self) -> str:
        return self.endpoint_bounds()[1]

    def available_months(self, start: str | None = None, end: str | None = None
                         ) -> list[dict]:
        """Months for which the DAILY collection has at least one image in [start,end]."""
        col = self.collection().sort("system:time_start")
        if start:
            col = col.filterDate(f"{start}-01", month_exclusive_end(end or start))
        times = col.aggregate_array("system:time_start").getInfo()
        out, seen = [], set()
        for t in times:
            mk = month_key(datetime.fromtimestamp(t / 1000.0, tz=timezone.utc))
            if mk in seen:
                continue
            seen.add(mk)
            out.append({"month": mk})
        return out

    def reduce_region_months(self, region: ClimateRegion,
                             start: str | None = None, end: str | None = None,
                             last_month: str | None = None
                             ) -> list[ClimateMonth]:
        """Region-reduced monthly-TOTAL precip (mm/month) rows (GEE).

        For each month in [start,end]:
          1. TEMPORAL SUM of the daily mm/day images over the month -> a per-cell
             mm/month depth image (precip flux summed in time);
          2. area-weighted SPATIAL MEAN of that per-cell total over ``region``
             (basin-mean rainfall depth) + a valid-pixel count for coverage.
        Months with no daily image, or whose region mean is null, yield NO row
        (absent stays absent; no infill). ``last_month`` (defaults to the
        collection's last month) drives the preliminary/final flag.
        """
        ee = self._init()
        geom = ee.Geometry(region.geometry, geodesic=False)
        if last_month is None:
            last_month = self._last_month()

        col_all = self.collection().select([RAW_BAND])
        # nominal scale of a source pixel (for the spatial reducer)
        scale = col_all.first().projection().nominalScale()

        s = start or "1981-01"
        e = end or last_month
        months = enumerate_expected_months(s, e)

        # Build one per-month per-cell-total image (temporal SUM), then reduce
        # each spatially in a single server round-trip via a FeatureCollection.
        def month_feature(mk):
            mk = ee.String(mk)
            m_start = mk.cat("-01")
            # first day of the month AFTER mk (exclusive end)
            d0 = ee.Date(m_start)
            d1 = d0.advance(1, "month")
            sub = col_all.filterDate(d0, d1)
            n_days = sub.size()
            # per-cell monthly TOTAL depth (mm/month) = temporal SUM of daily mm/day
            total = ee.Image(
                ee.Algorithms.If(n_days.gt(0), sub.sum(),
                                 ee.Image.constant(0).selfMask().rename(RAW_BAND)))
            total = ee.Image(total).rename(RAW_BAND)
            mean = total.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BAND)
            valid = total.reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BAND)
            totpix = total.unmask(0).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BAND)
            return ee.Feature(None, {
                "month": mk, "n_days": n_days,
                "last_ms": sub.aggregate_max("system:time_start"),
                "mean": mean, "valid": valid, "total": totpix})

        feats = ee.FeatureCollection(
            ee.List(months).map(month_feature)).getInfo()["features"]

        out: list[ClimateMonth] = []
        for f in feats:
            p = f["properties"]
            mk = p["month"]
            if not p.get("n_days"):          # no daily image this month -> ABSENT
                continue
            if p.get("mean") is None:        # region has no valid CHIRPS pixel -> ABSENT
                continue
            valid = float(p.get("valid") or 0.0)
            total = float(p.get("total") or 0.0)
            coverage = min(1.0, valid / total) if total > 0 else 1.0
            value = PRECIPITATION.apply([float(p["mean"])], mk)
            # Temporal completeness: n_days is the daily-image count (CHIRPS DAILY
            # is one image per day), so a month with fewer images than calendar
            # days is a month-to-date TOTAL of only its real elapsed days -- never
            # extrapolated to a full month. A partial precipitation SUM can never
            # be a final month, so it is forced preliminary.
            n_days = int(p.get("n_days") or 0)
            dim = days_in_month(mk)
            is_partial = n_days < dim
            last_ms = p.get("last_ms")
            observed_through = (
                datetime.fromtimestamp(last_ms / 1000.0, tz=timezone.utc)
                .strftime("%Y-%m-%d") if last_ms is not None else None)
            rev = revision_state_for_month(mk, last_month)
            if is_partial:
                rev = REVISION_PRELIMINARY
            ts, te = month_bounds(mk)
            out.append(ClimateMonth(
                region_id=region.region_id, variable=PRECIPITATION.name, month=mk,
                value=value, unit=PRECIPITATION.unit, source_class=SOURCE_CLASS,
                dataset_id=self.dataset_id, dataset_version=self.dataset_version,
                provider=self.provider, revision_state=rev,
                coverage=coverage, uncertainty=None,
                region_kind=region.kind, time_start=ts, time_end=te,
                is_partial=is_partial, days_observed=n_days,
                days_in_month=dim, observed_through=observed_through))
        return out
