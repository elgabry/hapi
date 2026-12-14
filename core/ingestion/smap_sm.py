"""SMAP L4 soil moisture monthly means -- TWSA-partition context (roadmap P2).

NASA SMAP L4 Global 3-hourly 9-km surface + root-zone soil moisture
(``NASA/SMAP/SPL4SMGP/008`` in GEE, 2015-03 -> present, ~3-day latency,
public domain). L4 is a land-model DATA-ASSIMILATION product (Catchment model
assimilating SMAP brightness temperatures) -- source_class
**ASSIMILATED_MODEL**, never an observation.

Fit: monthly basin/subbasin/reservoir-AOI means of ``sm_surface`` and
``sm_rootzone`` (m3/m3) beside ERA5-Land's volumetric soil water -- the soil
compartment context for partitioning GRACE TWSA (soil wetness vs
surface/groundwater) and antecedent-wetness context for the rainfall-runoff
picture. Never a storage source.

GEE mechanics mirror the WaPOR adapter: per month, the 3-hourly images are
temporally MEANED, both bands stacked, and reduced over the region in ONE
combined mean+count reduceRegion (the per-request aggregation budget), with
months chunked per getInfo and bounded retries. Months with no images stay
absent; the in-progress month is a month-to-date partial.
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
    month_key,
)

DATASET_ID = "smap_l4_sm_monthly"
DATASET_VERSION = "SPL4SMGP_008"
PROVIDER = "NASA SMAP L4"
SOURCE_CLASS = "ASSIMILATED_MODEL"
COLLECTION_ID = "NASA/SMAP/SPL4SMGP/008"
BANDS = ("sm_surface", "sm_rootzone")
UNIT = "m3/m3"
REDUCE_SCALE_M = 11000


@dataclass
class SmapProvider:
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
        col = ee.ImageCollection(COLLECTION_ID)
        n = int(col.limit(1).size().getInfo())        # existence probe only
        first_t = (col.sort("system:time_start").first()
                   .get("system:time_start").getInfo())
        last_t = (col.sort("system:time_start", False).first()
                  .get("system:time_start").getInfo())
        to_mk = lambda t: month_key(datetime.fromtimestamp(t / 1000.0, tz=timezone.utc))  # noqa: E731
        return to_mk(first_t), to_mk(last_t), n

    def reduce_region_months(self, region: ClimateRegion, start: str, end: str,
                             last_month: str) -> list[ClimateMonth]:
        ee = self._init()
        geom = ee.Geometry(region.geometry, geodesic=False)
        months = enumerate_expected_months(start, end)
        col = ee.ImageCollection(COLLECTION_ID).select(list(BANDS))

        def month_feature(mk):
            mk = ee.String(mk)
            d0 = ee.Date(mk.cat("-01"))
            d1 = d0.advance(1, "month")
            sub = col.filterDate(d0, d1)
            n_img = sub.size()
            img = ee.Image(ee.Algorithms.If(
                n_img.gt(0), sub.mean(), ee.Image.constant(0).selfMask()))
            stats = img.reduceRegion(
                reducer=ee.Reducer.mean().combine(ee.Reducer.count(),
                                                  sharedInputs=True),
                geometry=geom, scale=REDUCE_SCALE_M,
                maxPixels=int(1e10), bestEffort=True)
            return ee.Feature(None, {
                "month": mk, "n_img": n_img,
                "surface": stats.get("sm_surface_mean"),
                "rootzone": stats.get("sm_rootzone_mean"),
                "n_px": stats.get("sm_surface_count")})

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
                except Exception as exc:  # noqa: BLE001 (bounded retry)
                    transient = ("429" in str(exc) or "Too many" in str(exc)
                                 or "timed out" in str(exc).lower())
                    if attempt == 6 or not transient:
                        raise
                    time.sleep(20 * attempt)

        rows: list[ClimateMonth] = []
        for f in feats:
            p = f["properties"]
            mk = p["month"]
            n_img = int(p.get("n_img") or 0)
            if n_img == 0 or p.get("surface") is None:
                continue                      # absent stays absent
            # 3-hourly cadence: a complete month has ~8 images/day
            expected = 8 * 28
            is_partial = n_img < expected
            rev = (REVISION_PRELIMINARY if (mk >= last_month or is_partial)
                   else REVISION_FINAL)
            ts, te = month_bounds(mk)
            for var, key in (("soil_moisture_surface", "surface"),
                             ("soil_moisture_rootzone", "rootzone")):
                rows.append(ClimateMonth(
                    region_id=region.region_id, variable=var, month=mk,
                    value=round(float(p[key]), 5), unit=UNIT,
                    source_class=SOURCE_CLASS, dataset_id=DATASET_ID,
                    dataset_version=DATASET_VERSION, provider=PROVIDER,
                    revision_state=rev, coverage=1.0, uncertainty=None,
                    region_kind=region.kind, time_start=ts, time_end=te,
                    is_partial=is_partial,
                    days_observed=(n_img // 8) if is_partial else None,
                    days_in_month=30 if is_partial else None,
                    observed_through=None))
        return rows
