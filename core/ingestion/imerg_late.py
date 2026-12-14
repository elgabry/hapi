"""IMERG-Late near-real-time monthly precipitation (INWO-M2-PRECIP-002).

A THIRD precipitation producer for the hydroclimate scaffolding
(core/ingestion/climate.py), DISTINCT from both CHIRPS (primary) and the IMERG
Final monthly (comparison). It exists to give a NEAR-REAL-TIME precipitation
tail: the IMERG Final monthly (core/ingestion/imerg.py) is gauge-adjusted and
lags months behind, so it cannot cover the in-progress or most-recent months.
The IMERG **Late** run reaches the current month within ~half a day.

Source (VERIFIED read FROM THE COLLECTION, never 'now'):
  - collection ``NASA/GPM_L3/IMERG_V07`` -- the HALF-HOURLY GPM IMERG V07
    product. Its ``precipitation`` band is the calibrated precipitation RATE in
    mm/hr for each 30-minute window. Near-real-time images are the Late run;
    older windows are reprocessed toward Final in place.

Aggregation (documented, BINDING):
  - Each half-hourly image is a RATE (mm/hr) over a 30-minute window, so its
    depth contribution is ``rate * 0.5 h`` (mm). The per-cell month(-to-date)
    TOTAL depth is the TEMPORAL SUM of those contributions; the region value is
    the area-weighted SPATIAL MEAN of the per-cell totals (basin-mean rainfall
    depth, mm/month). SUM in time, MEAN in space -- identical discipline to
    CHIRPS/IMERG-Final.

Scientific integrity (binding):
  - source_class = SATELLITE_RETRIEVAL (multi-satellite PMW+IR retrieval). The
    Late run is NOT gauge-adjusted (unlike the Final monthly) -- NEVER an
    observation/gauge/groundwater. DISTINCT dataset_id / dataset_version /
    provenance from ``imerg_precip_monthly``; the two are NEVER conflated.
  - revision_state is ALWAYS 'preliminary': the Late run is inherently
    provisional and is superseded by the Final monthly product months later. We
    never label a Late value 'final'.
  - A still-in-progress month is a month-to-date PARTIAL of only its real
    elapsed days (is_partial=1, days_observed<days_in_month); nothing is
    extrapolated to a full month. Absent months stay ABSENT (no infill); NULL
    uncertainty stays NULL.
  - This is the NEAR-REAL-TIME tail, not a historical archive: IMERG-Final
    covers the consolidated record. Default window is recent.

Only ``reduce_region_months`` / ``available_months`` / ``endpoint_bounds`` touch
``ee`` (lazily); the variable spec + unit contract are GEE-free and unit-tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.ingestion.climate import (
    REVISION_PRELIMINARY,
    ClimateMonth,
    ClimateProvider,
    ClimateRegion,
    ClimateVariable,
    days_in_month,
    enumerate_expected_months,
    month_bounds,
    month_exclusive_end,
    month_key,
)

# ---------------------------------------------------------------------------
# Collection identity.
# ---------------------------------------------------------------------------
COLLECTION_ID = "NASA/GPM_L3/IMERG_V07"      # HALF-HOURLY V07 (Late-latency tail)
DATASET_ID = "imerg_late_precip_monthly"
DATASET_VERSION = "IMERG_V07_LATE"           # Late run; superseded by Final monthly
PROVIDER = "NASA GPM"                        # NASA Global Precipitation Measurement
SOURCE_CLASS = "SATELLITE_RETRIEVAL"        # multi-sat PMW+IR retrieval; NOT gauge-adjusted
RAW_BAND = "precipitation"                   # 30-min RATE, mm/hr
HALF_HOUR_H = 0.5                            # each image covers a 0.5-hour window

NILE_BASIN_BBOX = (28.8, 9.8, 36.2, 24.6)


# ---------------------------------------------------------------------------
# The single precipitation variable. The half-hourly rate->depth SUM happens in
# GEE (reduce_region_months); this documents the received per-cell monthly total
# (already mm) as an explicit, testable identity (not a silent passthrough).
# ---------------------------------------------------------------------------
PRECIPITATION = ClimateVariable(
    name="precipitation", unit="mm/month",
    raw_bands=(RAW_BAND,),
    convert=lambda vals, m: float(vals[0]),
    reducer="sum", is_flux=True,
    note="IMERG-Late NEAR-REAL-TIME precip (CHIRPS primary; IMERG-Final "
         "comparison); half-hourly mm/hr x 0.5 h SUMMED over the month(-to-date) "
         "-> per-cell mm depth, then area-weighted spatial MEAN. "
         "SATELLITE_RETRIEVAL (Late run, NOT gauge-adjusted).")

VARIABLES: tuple[ClimateVariable, ...] = (PRECIPITATION,)


class ImergLateSourceSchemaChangedError(RuntimeError):
    """Raised when the configured IMERG-Late collection no longer exposes precipitation."""

    status = "SOURCE_SCHEMA_CHANGED"

    def __init__(self, actual_bands: list[str]) -> None:
        self.actual_bands = actual_bands
        super().__init__(
            f"{COLLECTION_ID} is missing required band {RAW_BAND!r}; "
            f"actual bands: {actual_bands!r}"
        )


@dataclass
class ImergLateProvider(ClimateProvider):
    """IMERG-Late half-hourly -> monthly(-to-date) total over the Nile basin (GEE)."""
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
        return (ee.ImageCollection(self.collection_id)
                .filterBounds(ee.Geometry.Rectangle(list(self.bbox))))

    def endpoint_bounds(self) -> tuple[str, str, int]:
        """VERIFIED (first_month, last_month, n_images) FROM THE COLLECTION (GEE)."""
        ee = self._init()
        col = self.collection().sort("system:time_start")
        n = int(col.size().getInfo())
        if n == 0:
            raise RuntimeError(f"UPSTREAM_DATA_NOT_AVAILABLE: {self.collection_id} is empty")
        first_t = ee.Image(col.first()).get("system:time_start").getInfo()
        last_t = ee.Image(
            self.collection().sort("system:time_start", False).first()
        ).get("system:time_start").getInfo()
        first = month_key(datetime.fromtimestamp(first_t / 1000.0, tz=timezone.utc))
        last = month_key(datetime.fromtimestamp(last_t / 1000.0, tz=timezone.utc))
        return first, last, n

    def _last_month(self) -> str:
        return self.endpoint_bounds()[1]

    def available_months(self, start: str | None = None, end: str | None = None
                         ) -> list[dict]:
        """Months for which the half-hourly collection has at least one image."""
        ee = self._init()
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
        """Region-reduced monthly(-to-date)-TOTAL precip (mm/month) rows (GEE).

        Per month in [start,end], processed one at a time (memory-safe: a month
        holds ~1,440 half-hourly images):
          1. TEMPORAL SUM of ``rate(mm/hr) * 0.5 h`` over the month's half-hourly
             images -> per-cell mm depth (month-to-date if the month is still in
             progress -- only its REAL elapsed windows contribute);
          2. area-weighted SPATIAL MEAN over ``region`` + a valid-pixel coverage;
          3. temporal completeness from the DISTINCT observed days (is_partial if
             fewer than the calendar days; never extrapolated).
        Months with no image, or a null region mean, yield NO row (no infill).
        revision_state is always preliminary (Late run).
        """
        ee = self._init()
        geom = ee.Geometry(region.geometry, geodesic=False)
        col_all = self.collection().select([RAW_BAND])
        scale = col_all.first().projection().nominalScale()

        s = start or "2024-01"
        e = end or last_month or self._last_month()
        months = enumerate_expected_months(s, e)

        out: list[ClimateMonth] = []
        for mk in months:
            d0 = ee.Date(f"{mk}-01")
            d1 = d0.advance(1, "month")
            sub = col_all.filterDate(d0, d1)
            n_img = int(sub.size().getInfo())
            if n_img == 0:                       # no image this month -> ABSENT
                continue
            # per-cell month(-to-date) TOTAL depth (mm) = SUM of rate * 0.5 h
            depth = sub.map(lambda i: ee.Image(i).multiply(HALF_HOUR_H)).sum().rename(RAW_BAND)
            stats = depth.reduceRegion(
                reducer=ee.Reducer.mean().combine(ee.Reducer.count(), "", True),
                geometry=geom, scale=scale, maxPixels=int(1e10), bestEffort=True
            ).getInfo()
            mean = stats.get(f"{RAW_BAND}_mean")
            if mean is None:                     # region has no valid pixel -> ABSENT
                continue
            valid = float(stats.get(f"{RAW_BAND}_count") or 0.0)
            totpix = float(depth.unmask(0).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BAND).getInfo() or 0.0)
            coverage = min(1.0, valid / totpix) if totpix > 0 else 1.0
            # DISTINCT observed days (server-side) + last observed timestamp
            days_observed = int(ee.List(sub.aggregate_array("system:time_start"))
                                .map(lambda t: ee.Date(ee.Number(t)).format("YYYY-MM-dd"))
                                .distinct().size().getInfo())
            last_ms = sub.aggregate_max("system:time_start").getInfo()
            dim = days_in_month(mk)
            observed_through = (
                datetime.fromtimestamp(last_ms / 1000.0, tz=timezone.utc)
                .strftime("%Y-%m-%d") if last_ms is not None else None)
            value = PRECIPITATION.apply([float(mean)], mk)
            ts, te = month_bounds(mk)
            out.append(ClimateMonth(
                region_id=region.region_id, variable=PRECIPITATION.name, month=mk,
                value=value, unit=PRECIPITATION.unit, source_class=SOURCE_CLASS,
                dataset_id=self.dataset_id, dataset_version=self.dataset_version,
                provider=self.provider, revision_state=REVISION_PRELIMINARY,
                coverage=coverage, uncertainty=None,
                region_kind=region.kind, time_start=ts, time_end=te,
                is_partial=days_observed < dim, days_observed=days_observed,
                days_in_month=dim, observed_through=observed_through))
        return out
