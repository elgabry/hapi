"""IMERG monthly precipitation ingestion adapter -- COMPARISON precip (INWO-M2-PRECIP-001).

A concrete ``ClimateProvider`` (core/ingestion/climate.py) for the COMPARISON Nile
precipitation product: GPM IMERG Final monthly precipitation (V07), aggregated to
a MONTHLY TOTAL depth (mm/month) over the Nile basin / 4 subbasins / 5 reservoir
AOIs. CHIRPS (core/ingestion/chirps.py) is the PRIMARY; IMERG is kept distinct.

VERIFIED live in GEE (INWO-M2-PRECIP-001, run 2026-07):
  - collection ``NASA/GPM_L3/IMERG_MONTHLY_V07``: 333 monthly images, FIRST month
    1998-01, LAST month 2025-09 (read FROM THE COLLECTION, not the wall-clock
    date), EPSG:4326, native ~0.1deg (~11 km). Band ``precipitation`` is the
    month-mean rate in mm/hr; band ``randomError`` is the random-error estimate
    in mm/hr (propagated to a mm/month uncertainty).

RECORD FROZEN (documented 2026-11-08): V07 Final production ended with the
2025-09 month and will not extend (``V07_FINAL_RECORD_END``); the daily poll is
now a stall notice + V08 release watch (``v08_release_probe``). The V08 Final
release (expected winter 2026/27) backfills 1998->present and will be brought up
as a NEW lineage, never an in-place switch.

Precipitation reducer (documented, BINDING):
  - Precipitation is a FLUX summed over TIME to a depth. IMERG_MONTHLY already
    accumulates the sub-daily field to a MONTHLY-MEAN RATE (mm/hr), so the
    per-cell monthly TOTAL depth = mm/hr x hours_in_month (month-length aware).
  - The SPATIAL aggregate over a region is the area-weighted MEAN of those
    per-cell monthly totals (basin-mean rainfall DEPTH, mm/month) -- NOT a spatial
    sum. So: the native monthly accumulation gives the temporal total; MEAN in
    space.

Scientific integrity (binding):
  - source_class = SATELLITE_RETRIEVAL (multi-satellite passive-microwave + IR
    precipitation retrieval; the monthly Final run is gauge-ADJUSTED but is a
    RETRIEVAL product, NEVER labelled OBSERVATION or groundwater).
  - IMERG is the COMPARISON precipitation product; CHIRPS is the PRIMARY. They
    carry DISTINCT dataset_ids/versions/providers and are never conflated.
  - Units explicit + validated: mm/hr -> mm/month via hours_in_month (never a
    nominal 720 h). No fabricated months (absent stays absent).
  - Early/Late/Final: the MONTHLY V07 product IS the FINAL run -> revision_state
    'final'. (There is no Early/Late at monthly cadence; the half-hourly Early/Late
    runs are separate collections we do NOT ingest here.) uncertainty comes from
    the product's own ``randomError`` band (mm/hr -> mm/month), NOT fabricated;
    NULL only if the band is absent for a region-month.

Only ``reduce_region_months`` / ``available_months`` / ``endpoint_bounds`` touch
``ee`` (lazily). The variable spec + unit conversion are GEE-free and unit-tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.ingestion.climate import (
    REVISION_FINAL,
    ClimateMonth,
    ClimateProvider,
    ClimateRegion,
    ClimateVariable,
    mm_per_hour_to_mm_month,
    month_bounds,
    month_exclusive_end,
    month_key,
)

# ---------------------------------------------------------------------------
# Collection identity (VERIFIED from the collection; see module docstring).
# ---------------------------------------------------------------------------
COLLECTION_ID = "NASA/GPM_L3/IMERG_MONTHLY_V07"
DATASET_ID = "imerg_precip_monthly"
DATASET_VERSION = "IMERG_MONTHLY_V07_FINAL"
PROVIDER = "NASA GPM"                        # NASA Global Precipitation Measurement
SOURCE_CLASS = "SATELLITE_RETRIEVAL"        # multi-sat PMW+IR retrieval; NEVER gauge/groundwater
RAW_BAND = "precipitation"                   # month-mean RATE, mm/hr
ERROR_BAND = "randomError"                    # random-error estimate, mm/hr

NILE_BASIN_BBOX = (28.8, 9.8, 36.2, 24.6)

# V07 Final production has ENDED: the record is frozen at 2025-09 (GPM
# production-schedule update, 2026-08-06 -- V07 Final stopped 2025-09-30 and
# will NOT extend; the V08 Final reprocessing backfills the whole 1998->present
# record when released, "fall 2026" per the same update). Months after this are
# a documented provider END-OF-PRODUCTION, not a pollable publication lag. The
# daily poll therefore degrades to a RELEASE WATCH (v08_release_probe below):
# honest stall notice + loud announcement when the V08 collection appears.
V07_FINAL_RECORD_END = "2025-09"

# Candidate GEE collection ids for the V08 Final monthly release. V08 is a NEW
# lineage -- new dataset_id/version and a full deliberate re-ingest (the CHIRPS
# v2->v3 migration pattern), NEVER an in-place switch of this dataset.
V08_CANDIDATE_COLLECTIONS = ("NASA/GPM_L3/IMERG_MONTHLY_V08",)


def v08_release_probe() -> str | None:
    """First V08 monthly collection present in GEE with >=1 image, else None.

    A probe, not an assertion: unknown/empty collections are swallowed. Lazy
    ``ee`` import; the caller's provider has already initialized the session.
    """
    import ee
    for cid in V08_CANDIDATE_COLLECTIONS:
        try:
            if int(ee.ImageCollection(cid).limit(1).size().getInfo()) > 0:
                return cid
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# The single precipitation variable: raw mm/hr -> monthly-total mm/month.
# reducer='sum' records precip is a time-summed FLUX (the monthly product already
# carries the temporal accumulation as a mean rate; convert applies the hours).
# ---------------------------------------------------------------------------
PRECIPITATION = ClimateVariable(
    name="precipitation", unit="mm/month",
    raw_bands=(RAW_BAND,),
    convert=lambda vals, m: mm_per_hour_to_mm_month(vals[0], m),
    reducer="sum", is_flux=True,
    note="IMERG COMPARISON precip (CHIRPS is primary); month-mean mm/hr x "
         "hours_in_month -> per-cell mm/month depth, then area-weighted spatial "
         "MEAN over the region. SATELLITE_RETRIEVAL (gauge-adjusted Final run).")

VARIABLES: tuple[ClimateVariable, ...] = (PRECIPITATION,)


class ImergSourceSchemaChangedError(RuntimeError):
    """Raised when the configured IMERG collection no longer exposes precipitation."""

    status = "SOURCE_SCHEMA_CHANGED"

    def __init__(self, actual_bands: list[str]) -> None:
        self.actual_bands = actual_bands
        super().__init__(
            f"{COLLECTION_ID} is missing required band {RAW_BAND!r}; "
            f"actual bands: {actual_bands!r}"
        )


def validate_imerg_source_bands(band_sets: list[list[str]]) -> bool:
    """Validate every selected monthly image and report optional error-band support."""
    normalized = [[str(value) for value in bands] for bands in band_sets]
    missing = [bands for bands in normalized if RAW_BAND not in bands]
    if missing:
        actual = sorted({band for bands in normalized for band in bands})
        raise ImergSourceSchemaChangedError(actual)
    return bool(normalized) and all(ERROR_BAND in bands for bands in normalized)


@dataclass
class ImergProvider(ClimateProvider):
    """IMERG Final monthly precipitation -> monthly total over the Nile basin (GEE)."""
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
            out.append({"month": mk, "time_start_ms": t})
        return out

    def reduce_region_months(self, region: ClimateRegion,
                             start: str | None = None, end: str | None = None,
                             last_month: str | None = None
                             ) -> list[ClimateMonth]:
        """Region-reduced monthly-TOTAL precip (mm/month) rows (GEE).

        For each monthly image in [start,end] the region area-weighted MEAN of the
        month-mean RATE (mm/hr) is taken, then converted to a monthly TOTAL depth
        (mm/hr x hours_in_month). The ``randomError`` band (mm/hr) is reduced the
        same way and converted to a mm/month uncertainty. Absent months / null
        region means yield NO row (no infill). ``last_month`` is unused for the
        prelim flag (monthly V07 is Final -> always 'final') but accepted for a
        uniform provider signature.
        """
        ee = self._init()
        geom = ee.Geometry(region.geometry, geodesic=False)
        col = self.collection().sort("system:time_start")
        if start:
            col = col.filterDate(f"{start}-01", month_exclusive_end(end or last_month or start))
        image_count = int(col.size().getInfo())
        if image_count == 0:
            return []
        schema_property = "__inwo_band_names"

        def attach_schema(image):
            image = ee.Image(image)
            return image.set(schema_property, image.bandNames())

        band_sets = col.map(attach_schema).aggregate_array(schema_property).getInfo()
        has_error_band = validate_imerg_source_bands(band_sets)
        first = ee.Image(col.first())
        selected_bands = [RAW_BAND, *([ERROR_BAND] if has_error_band else [])]
        col = col.select(selected_bands)
        scale = first.select(RAW_BAND).projection().nominalScale()

        def reduce_img(img):
            img = ee.Image(img)
            mean = img.select(RAW_BAND).reduceRegion(
                reducer=ee.Reducer.mean(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BAND)
            valid = img.select(RAW_BAND).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BAND)
            total = img.select(RAW_BAND).unmask(0).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BAND)
            properties = {
                "t": img.get("system:time_start"),
                "mean": mean,
                "valid": valid,
                "total": total,
            }
            if has_error_band:
                properties["err"] = img.select(ERROR_BAND).reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=geom, scale=scale,
                    maxPixels=int(1e10), bestEffort=True,
                ).get(ERROR_BAND)
            return ee.Feature(None, properties)

        feats = ee.FeatureCollection(col.map(reduce_img)).getInfo()["features"]
        out: list[ClimateMonth] = []
        seen: set[str] = set()
        for f in feats:
            p = f["properties"]
            if p.get("t") is None:
                continue
            mk = month_key(datetime.fromtimestamp(p["t"] / 1000.0, tz=timezone.utc))
            if mk in seen or p.get("mean") is None:
                continue
            seen.add(mk)
            valid = float(p.get("valid") or 0.0)
            total = float(p.get("total") or 0.0)
            coverage = min(1.0, valid / total) if total > 0 else 1.0
            value = PRECIPITATION.apply([float(p["mean"])], mk)
            # randomError (mm/hr) -> mm/month, same time conversion; NULL if absent
            unc = (mm_per_hour_to_mm_month(float(p["err"]), mk)
                   if p.get("err") is not None else None)
            ts, te = month_bounds(mk)
            out.append(ClimateMonth(
                region_id=region.region_id, variable=PRECIPITATION.name, month=mk,
                value=value, unit=PRECIPITATION.unit, source_class=SOURCE_CLASS,
                dataset_id=self.dataset_id, dataset_version=self.dataset_version,
                provider=self.provider, revision_state=REVISION_FINAL,
                coverage=coverage, uncertainty=unc,
                region_kind=region.kind, time_start=ts, time_end=te))
        return out
