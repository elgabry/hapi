"""ERA5-Land monthly reanalysis ingestion adapter (INWO-M2-ERA5-001).

The first concrete ``ClimateProvider`` (core/ingestion/climate.py). Normalizes the
GEE monthly-aggregated ERA5-Land collection ``ECMWF/ERA5_LAND/MONTHLY_AGGR`` into
standard-unit ``ClimateMonth`` records over the Nile basin / 4 subbasins / 5
reservoir AOIs, with explicit per-variable unit conversions and the correct
spatial reducer.

VERIFIED live in GEE (INWO-M2-ERA5-001, run 2026-07):
  - collection ``ECMWF/ERA5_LAND/MONTHLY_AGGR``: 917 monthly images,
    FIRST month 1950-02, LAST month 2026-06 (read FROM THE COLLECTION, not the
    wall-clock date), EPSG:4326, native ~0.1deg (~9 km).

Scientific integrity (binding):
  - source_class = REANALYSIS. ERA5-Land is model output constrained by data
    assimilation of OTHER observations -- NEVER an observation of the target
    variable (Rule 11). This is stamped on every row.
  - ERA5-Land is NOT the primary precipitation source (that is a separate CHIRPS
    packet). ``total_precipitation`` is ingested here ONLY as a clearly-labelled
    REANALYSIS comparison variable (variable name ``precip_reanalysis``).
  - Units are explicit + validated (K->degC, Pa->hPa, m->mm/day, J/m2->W/m2, VPD
    from T/Td, wind from u/v). Flux ``*_sum`` bands are MONTHLY ACCUMULATIONS in
    the GEE MONTHLY_AGGR product; they are converted to standard RATES using the
    real length of THIS month (never a nominal 30 days). See the unit checks:
      * SSRD 2020-07 ~4.67e8 J/m2 over the month / (31*86400 s) ~= 174 W/m2 (a
        physically-correct month-mean irradiance), confirming the accumulation
        interpretation.
  - Missing months stay ABSENT (no infill); near-real-time months are ERA5T =
    preliminary, flagged via revision_state.

Only ``reduce_region_months`` / ``available_months`` touch ``ee`` (lazily). The
variable specs + unit conversions are GEE-free and unit-tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.ingestion.climate import (
    ClimateMonth, ClimateProvider, ClimateRegion, ClimateVariable,
    REVISION_FINAL, REVISION_PRELIMINARY,
    _next_month, days_in_month, enumerate_expected_months,
    joules_per_m2_to_wm2, kelvin_to_celsius, m_month_to_mm_per_day,
    month_bounds, month_exclusive_end, month_key, net_radiation_wm2,
    pa_to_hpa, vpd_kpa, wind_speed,
)

# ---------------------------------------------------------------------------
# Collection identity (VERIFIED from the collection; see module docstring).
# ---------------------------------------------------------------------------
COLLECTION_ID = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
# The in-progress month does NOT exist in MONTHLY_AGGR (consolidated ~2-3 months
# behind). Its month-to-date value comes from the DAILY_AGGR product (ERA5T,
# ~5-day latency), aggregated over ONLY the month's real elapsed days.
DAILY_COLLECTION_ID = "ECMWF/ERA5_LAND/DAILY_AGGR"
DATASET_ID = "era5_land_monthly"
DATASET_VERSION = "ERA5_LAND_MONTHLY_AGGR"
DAILY_DATASET_ID = "era5_land_daily"             # Phase-4 daily FORCING layer
DAILY_DATASET_VERSION = "ERA5_LAND_DAILY_AGGR"   # month-to-date partial + daily layer
# Days mapped per server round-trip in reduce_region_days: ONE combined
# reduceRegion per day. Tuned LIVE 2026-11-16 -- a full year (366) in one
# request succeeds (ERA5-Land's per-pixel reduce over a reservoir bbox is tiny,
# so the Phase-2 SAR concurrent-aggregation cap is not reached); 366 is both
# correct and fastest, so the 1950+ backfill is ~77 requests/reservoir.
DAILY_CHUNK_DAYS = 366
PROVIDER = "ECMWF"
SOURCE_CLASS = "REANALYSIS"                 # NEVER an observation (Rule 11)

# Nile-basin AOI bbox (lon_min, lat_min, lon_max, lat_max), EPSG:4326 -- shared
# basin footprint (matches core/ingestion/grace.NILE_BASIN_BBOX). Used only to
# clip the collection before the polygon/bbox region reduction.
NILE_BASIN_BBOX = (28.8, 9.8, 36.2, 24.6)

# ERA5-Land MONTHLY_AGGR is consolidated after ~2-3 months; the trailing months
# are ERA5T (preliminary). Without a per-image consolidation flag in the GEE
# product, we flag the trailing N months of the collection as preliminary. This
# is a HONEST over-cautious flag (never marks a consolidated month preliminary
# silently the other way -- see revision_state_for_month).
PRELIMINARY_TRAILING_MONTHS = 3


# ---------------------------------------------------------------------------
# Per-variable specs: the SINGLE home of "raw band -> standard unit + reducer".
# Every ERA5 monthly variable here uses the area-weighted MEAN spatial reducer
# (both the state variables T/Td/wind/pressure/radiation/soil-moisture AND the
# per-area flux intensities): a monthly ERA5 field is a per-area intensity, so
# the correct SPATIAL aggregate over a region is the mean, not a sum. The
# accumulation-band (m or J/m2 over the month) -> rate conversion is applied AFTER
# the spatial mean, using the real month length.
# ---------------------------------------------------------------------------
VARIABLES: tuple[ClimateVariable, ...] = (
    ClimateVariable(
        name="air_temperature_2m", unit="degC",
        raw_bands=("temperature_2m",),
        convert=lambda vals, m: kelvin_to_celsius(vals[0]),
        reducer="mean",
        note="2 m air temperature, K->degC"),
    ClimateVariable(
        name="dewpoint_temperature_2m", unit="degC",
        raw_bands=("dewpoint_temperature_2m",),
        convert=lambda vals, m: kelvin_to_celsius(vals[0]),
        reducer="mean",
        note="2 m dewpoint temperature, K->degC"),
    ClimateVariable(
        name="vapour_pressure_deficit", unit="kPa",
        raw_bands=("temperature_2m", "dewpoint_temperature_2m"),
        convert=lambda vals, m: vpd_kpa(kelvin_to_celsius(vals[0]),
                                        kelvin_to_celsius(vals[1])),
        reducer="mean",
        note="DERIVED VPD = e_s(T) - e_s(Td) (FAO-56); from region-mean T,Td"),
    ClimateVariable(
        name="wind_speed_10m", unit="m/s",
        raw_bands=("u_component_of_wind_10m", "v_component_of_wind_10m"),
        convert=lambda vals, m: wind_speed(vals[0], vals[1]),
        reducer="mean",
        note="10 m wind speed = sqrt(u^2+v^2) from region-mean u,v"),
    ClimateVariable(
        name="surface_pressure", unit="hPa",
        raw_bands=("surface_pressure",),
        convert=lambda vals, m: pa_to_hpa(vals[0]),
        reducer="mean",
        note="surface pressure, Pa->hPa"),
    ClimateVariable(
        name="surface_solar_radiation_down", unit="W/m2",
        raw_bands=("surface_solar_radiation_downwards_sum",),
        convert=lambda vals, m: joules_per_m2_to_wm2(vals[0], m),
        reducer="mean", is_flux=True,
        note="surface downward shortwave radiation; monthly J/m2 -> W/m2 (/ seconds_in_month)"),
    ClimateVariable(
        name="surface_thermal_radiation_down", unit="W/m2",
        raw_bands=("surface_thermal_radiation_downwards_sum",),
        convert=lambda vals, m: joules_per_m2_to_wm2(vals[0], m),
        reducer="mean", is_flux=True,
        note="surface downward longwave radiation; monthly J/m2 -> W/m2 (/ seconds_in_month)"),
    ClimateVariable(
        name="net_radiation", unit="W/m2",
        raw_bands=("surface_net_solar_radiation_sum",
                   "surface_net_thermal_radiation_sum"),
        convert=lambda vals, m: net_radiation_wm2(
            joules_per_m2_to_wm2(vals[0], m), joules_per_m2_to_wm2(vals[1], m)),
        reducer="mean", is_flux=True,
        note="all-component R_n = net_SW + net_LW from ERA5-Land's TRUE net bands "
             "(surface_net_solar_radiation_sum + surface_net_thermal_radiation_sum); "
             "each monthly J/m2 -> W/m2 (/ seconds_in_month). No albedo assumption, "
             "no omitted LW_up -- physically correct, not an approximation"),
    ClimateVariable(
        name="total_evaporation", unit="mm/day",
        raw_bands=("total_evaporation_sum",),
        convert=lambda vals, m: m_month_to_mm_per_day(vals[0], m),
        reducer="mean", is_flux=True,
        note="total evaporation; monthly m -> mm/day (negative = upward/actual ET, ERA5 sign)"),
    ClimateVariable(
        name="volumetric_soil_water_layer_1", unit="m3/m3",
        raw_bands=("volumetric_soil_water_layer_1",),
        convert=lambda vals, m: float(vals[0]),
        reducer="mean",
        note="top-layer volumetric soil water (0-7 cm), m3/m3 (dimensionless volume fraction)"),
    ClimateVariable(
        name="runoff", unit="mm/day",
        raw_bands=("runoff_sum",),
        convert=lambda vals, m: m_month_to_mm_per_day(vals[0], m),
        reducer="mean", is_flux=True,
        note="total runoff (surface+sub-surface); monthly m -> mm/day"),
    # REANALYSIS precip -- COMPARISON only; CHIRPS is the primary precip packet.
    ClimateVariable(
        name="precip_reanalysis", unit="mm/day",
        raw_bands=("total_precipitation_sum",),
        convert=lambda vals, m: m_month_to_mm_per_day(vals[0], m),
        reducer="mean", is_flux=True,
        note="ERA5-Land total precipitation (REANALYSIS COMPARISON only, NOT primary "
             "precip); monthly m -> mm/day"),
)

# All raw bands we need to pull from each image (deduplicated, stable order).
RAW_BANDS: tuple[str, ...] = tuple(dict.fromkeys(
    b for v in VARIABLES for b in v.raw_bands))


def revision_state_for_month(month: str, last_month: str,
                             trailing: int = PRELIMINARY_TRAILING_MONTHS) -> str:
    """preliminary (ERA5T) for the trailing ``trailing`` months, else final.

    ERA5-Land near-real-time months are ERA5T and only consolidated after ~2-3
    months. The GEE MONTHLY_AGGR product exposes no per-image consolidation flag,
    so we conservatively flag the last ``trailing`` months (relative to the
    collection's LAST month) as preliminary. Deterministic + GEE-free.
    """
    grid = enumerate_expected_months(month, last_month) if month <= last_month else []
    # months from `month` to last_month inclusive; if within the trailing window
    # (<= `trailing` months from the end), it is still ERA5T/preliminary.
    return REVISION_PRELIMINARY if 0 < len(grid) <= trailing else REVISION_FINAL


def partial_value(var: ClimateVariable, region_means: dict, month: str) -> float:
    """Month-to-date standard value from ELAPSED-day region means (GEE-free, testable).

    ``region_means`` maps each raw band to the area-weighted region mean of the
    DAILY_AGGR temporal MEAN over the month's ELAPSED days. A flux variable's raw
    bands are per-DAY accumulations (``*_sum``), so each is multiplied by
    ``days_in_month`` before the SAME month-length ``convert``. Algebraically that
    cancels to the mean daily RATE over the elapsed days (radiation W/m2,
    precip/evaporation/runoff mm/day) -- e.g. ``joules_per_m2_to_wm2(mean_daily_J
    * dim, month) = mean_daily_J / 86400``. It is NOT a full-month value with the
    un-elapsed days zero-filled: only the real elapsed days contribute (the
    no-infill rule preserved for rates). State variables carry no month-length
    term, so their mean-of-daily-means passes straight through.
    """
    scale = days_in_month(month) if var.is_flux else 1.0
    raw = [float(region_means[b]) * scale for b in var.raw_bands]
    return var.apply(raw, month)


@dataclass
class Era5Provider(ClimateProvider):
    """ERA5-Land monthly-aggregated provider over the Nile basin (GEE)."""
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

        Reads the actual temporal extent from the collection metadata -- never
        assumes 'now'. This is what the ingest records as the endpoint.
        """
        col = self.collection().sort("system:time_start")
        n = int(col.size().getInfo())
        first_t = col.first().get("system:time_start").getInfo()
        last_t = (self.collection().sort("system:time_start", False)
                  .first().get("system:time_start").getInfo())
        first = month_key(datetime.fromtimestamp(first_t / 1000.0, tz=timezone.utc))
        last = month_key(datetime.fromtimestamp(last_t / 1000.0, tz=timezone.utc))
        return first, last, n

    def available_months(self, start: str | None = None, end: str | None = None
                         ) -> list[dict]:
        """Months the collection actually has in [start,end] (metadata only, GEE)."""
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
        """Region-reduced standard-unit ClimateMonth rows for every variable (GEE).

        For each month in [start,end] the raw bands are reduced over ``region``
        with ``ee.Reducer.mean()`` (area-weighted within the geometry) + a valid
        pixel count for coverage; each ClimateVariable then converts the region
        -mean raw value(s) to its standard unit. Absent months yield no rows.
        ``last_month`` (defaults to the collection's last month) drives the
        preliminary/final flag; pass it in to avoid re-querying per region.
        """
        ee = self._init()
        geom = ee.Geometry(region.geometry, geodesic=False)

        if last_month is None:
            last_month = self.endpoint_bounds()[1]
        # A single-month request (end omitted) means end == start throughout:
        # the monthly filterDate already uses `end or start`, and the daily
        # partial branch below must see the SAME window -- otherwise a start
        # beyond MONTHLY_AGGR with end=None would skip both branches and
        # silently return [] instead of the month-to-date partial.
        end = end or start

        # The window may lie entirely beyond MONTHLY_AGGR (the ERA5T daily tail,
        # e.g. refreshing the in-progress month): the monthly collection filters
        # to empty and col.first() is null, so skip straight to the daily partial.
        monthly_window = not (start and start > last_month)
        col = self.collection().sort("system:time_start")
        if start:
            col = col.filterDate(f"{start}-01", month_exclusive_end(end or start))
        col = col.select(list(RAW_BANDS))
        scale = (col.first().select(RAW_BANDS[0]).projection().nominalScale()
                 if monthly_window else None)

        def reduce_img(img):
            img = ee.Image(img)
            means = img.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True)
            # valid (unmasked) pixel count of the primary band over the region
            valid = img.select([RAW_BANDS[0]]).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BANDS[0])
            # total pixels the region holds (unmask -> denominator for coverage)
            total = img.select([RAW_BANDS[0]]).unmask(0).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BANDS[0])
            props = {b: means.get(b) for b in RAW_BANDS}
            props["t"] = img.get("system:time_start")
            props["valid"] = valid
            props["total"] = total
            return ee.Feature(None, props)

        feats = (ee.FeatureCollection(col.map(reduce_img)).getInfo()["features"]
                 if monthly_window else [])
        out: list[ClimateMonth] = []
        seen: set[str] = set()
        for f in feats:
            p = f["properties"]
            if p.get("t") is None:
                continue
            mk = month_key(datetime.fromtimestamp(p["t"] / 1000.0, tz=timezone.utc))
            if mk in seen:
                continue
            # a month is ABSENT for this region if the primary raw band is null
            if any(p.get(b) is None for b in RAW_BANDS):
                continue
            seen.add(mk)
            valid = float(p.get("valid") or 0.0)
            total = float(p.get("total") or 0.0)
            coverage = min(1.0, valid / total) if total > 0 else 1.0
            rev = revision_state_for_month(mk, last_month)
            ts, te = month_bounds(mk)
            for var in self.variables:
                raw = [float(p[b]) for b in var.raw_bands]
                value = var.apply(raw, mk)
                out.append(ClimateMonth(
                    region_id=region.region_id, variable=var.name, month=mk,
                    value=value, unit=var.unit, source_class=SOURCE_CLASS,
                    dataset_id=self.dataset_id, dataset_version=self.dataset_version,
                    provider=self.provider, revision_state=rev,
                    coverage=coverage, uncertainty=None,
                    region_kind=region.kind, time_start=ts, time_end=te))

        # In-progress month(s) beyond the MONTHLY_AGGR record: fill from
        # DAILY_AGGR as a month-to-date PARTIAL (only elapsed days; no zero-fill).
        # MONTHLY_AGGR handles every completed month it has; DAILY_AGGR extends
        # only past its last month, so no month is produced by both.
        if end and last_month and end > last_month:
            partial_start = _next_month(last_month)
            if start and start > partial_start:
                partial_start = start
            if partial_start <= end:
                out.extend(self._reduce_region_daily_partial(
                    region, enumerate_expected_months(partial_start, end)))
        return out

    def daily_endpoint_bounds(self) -> tuple[str, str, int]:
        """VERIFIED (first_day, last_day, n_images) of DAILY_AGGR, read FROM GEE."""
        ee = self._init()
        col = ee.ImageCollection(DAILY_COLLECTION_ID).sort("system:time_start")
        n = int(col.size().getInfo())
        first = ee.Date(col.first().get("system:time_start")).format("YYYY-MM-dd").getInfo()
        last = (ee.ImageCollection(DAILY_COLLECTION_ID).sort("system:time_start", False)
                .first().get("system:time_start"))
        last = ee.Date(last).format("YYYY-MM-dd").getInfo()
        return first, last, n

    def reduce_region_days(self, region: ClimateRegion, start_date: str, end_date: str,
                           chunk_days: int = DAILY_CHUNK_DAYS,
                           last_month: str | None = None) -> list[dict]:
        """Per-DAY standard-unit climate rows from DAILY_AGGR (GEE) -- Phase 4.

        The daily sibling of ``reduce_region_months``: each day's raw bands are
        region-reduced (area-weighted MEAN + valid COUNT, one combined
        reduceRegion per day) and converted to standard units by ``partial_value``
        -- the SAME flux-scaling the month-to-date partial uses, so each ``*_sum``
        accumulation band becomes a mean daily RATE (W/m2, mm/day) and state
        variables pass through. Days are mapped in ``chunk_days`` batches to stay
        under GEE's concurrent-aggregation cap. A day with no image or a null
        region mean yields NO rows (ABSENT; no infill). Always REANALYSIS.

        revision_state mirrors the monthly path: DAILY_AGGR carries the ERA5T
        near-real-time tail (~5-day latency), and ERA5T values ARE revised when
        ERA5-Land consolidates (~2 months later). So a day whose month is within
        the trailing ERA5T window of the collection's last month is 'preliminary'
        (like ``revision_state_for_month``); older days are 'final'. ``last_month``
        (the DAILY collection's last month) defaults to a one-shot GEE read.
        Returns list[dict] with the climate_daily columns.
        """
        ee = self._init()
        if last_month is None:
            last_month = self.daily_last_month()
        geom = ee.Geometry(region.geometry, geodesic=False)
        daily = ee.ImageCollection(DAILY_COLLECTION_ID).select(list(RAW_BANDS))
        window = daily.filterDate(start_date, end_date)
        times = sorted(window.aggregate_array("system:time_start").getInfo() or [])
        if not times:
            return []
        # Coverage denominator (region total pixel count), computed ONCE.
        sample = ee.Image(window.first())
        scale = sample.select(RAW_BANDS[0]).projection().nominalScale()
        total = float(sample.select([RAW_BANDS[0]]).unmask(0).reduceRegion(
            reducer=ee.Reducer.count(), geometry=geom, scale=scale,
            maxPixels=int(1e10), bestEffort=True).get(RAW_BANDS[0]).getInfo() or 0.0)
        combined = ee.Reducer.mean().combine(ee.Reducer.count(), "", True)

        def reduce_img(img):
            img = ee.Image(img)
            red = img.reduceRegion(reducer=combined, geometry=geom, scale=scale,
                                   maxPixels=int(1e10), bestEffort=True)
            props = {f"{b}_mean": red.get(f"{b}_mean") for b in RAW_BANDS}
            props["t"] = img.get("system:time_start")
            props["valid"] = red.get(f"{RAW_BANDS[0]}_count")
            return ee.Feature(None, props)

        rows: list[dict] = []
        for i in range(0, len(times), chunk_days):
            lo = times[i]
            hi = times[min(i + chunk_days, len(times)) - 1] + 1  # inclusive upper ms
            feats = ee.FeatureCollection(
                daily.filter(ee.Filter.rangeContains("system:time_start", lo, hi))
                .map(reduce_img)).getInfo()["features"]
            for f in feats:
                p = f["properties"]
                if p.get("t") is None:
                    continue
                means = {b: p.get(f"{b}_mean") for b in RAW_BANDS}
                if any(means[b] is None for b in RAW_BANDS):     # region unresolved -> ABSENT
                    continue
                day = datetime.fromtimestamp(p["t"] / 1000.0, tz=timezone.utc)
                date_str = day.strftime("%Y-%m-%d")
                mk = date_str[:7]
                valid = float(p.get("valid") or 0.0)
                coverage = min(1.0, valid / total) if total > 0 else 1.0
                rev = revision_state_for_month(mk, last_month)  # ERA5T tail -> preliminary
                for var in self.variables:
                    rows.append({
                        "region_id": region.region_id, "region_kind": region.kind,
                        "dataset_id": DAILY_DATASET_ID,
                        "dataset_version": DAILY_DATASET_VERSION,
                        "date": date_str, "variable": var.name,
                        "value": partial_value(var, means, mk), "unit": var.unit,
                        "source_class": SOURCE_CLASS, "coverage": round(coverage, 4),
                        "uncertainty": None, "revision_state": rev,
                        "provider": self.provider})
        return rows

    def daily_last_month(self) -> str:
        """Last month present in ERA5_LAND/DAILY_AGGR (ERA5T tail), read FROM GEE."""
        ee = self._init()
        last_t = (ee.ImageCollection(DAILY_COLLECTION_ID)
                  .sort("system:time_start", False).first()
                  .get("system:time_start").getInfo())
        return month_key(datetime.fromtimestamp(last_t / 1000.0, tz=timezone.utc))

    def _reduce_region_daily_partial(self, region: ClimateRegion, months: list[str]
                                     ) -> list[ClimateMonth]:
        """Month-to-date PARTIAL ClimateMonth rows from DAILY_AGGR (GEE).

        Per month: temporal MEAN over its ELAPSED days, region-reduced, then
        ``partial_value`` per variable (flux scaled to a mean daily rate). Months
        with no daily image, or a null region mean, yield NO rows (no infill).
        Always REANALYSIS + preliminary (ERA5T); is_partial iff fewer daily images
        than calendar days. Carries the distinct DAILY_AGGR dataset_version so the
        provenance is never conflated with the consolidated monthly product; a
        later monthly consolidation of the same month replaces it via the
        month-window re-poll.

        CONTRACT (validate on the first live run): this reuses RAW_BANDS (the
        MONTHLY_AGGR band names) against DAILY_AGGR, and the flux algebra in
        ``partial_value`` assumes each ``*_sum`` band is a per-DAY accumulation
        (so days_in_month * mean-daily-sum / seconds_in_month = mean daily rate).
        A renamed/dropped band fails loudly at ``.select`` below; a changed
        accumulation window would be a silent factor error, so the first live
        DAILY_AGGR poll must be sanity-checked against the MONTHLY_AGGR value for
        an overlapping completed month.
        """
        ee = self._init()
        geom = ee.Geometry(region.geometry, geodesic=False)
        daily = ee.ImageCollection(DAILY_COLLECTION_ID)
        out: list[ClimateMonth] = []
        for mk in months:
            d0 = ee.Date(f"{mk}-01")
            d1 = d0.advance(1, "month")
            sub = daily.filterDate(d0, d1).select(list(RAW_BANDS))
            n_days = int(sub.size().getInfo())
            if n_days == 0:                       # DAILY has no day this month -> ABSENT
                continue
            mean_img = sub.mean()                 # temporal mean over ELAPSED days
            scale = mean_img.select(RAW_BANDS[0]).projection().nominalScale()
            means = mean_img.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).getInfo()
            if any(means.get(b) is None for b in RAW_BANDS):   # region unresolved -> ABSENT
                continue
            valid = float(mean_img.select([RAW_BANDS[0]]).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BANDS[0]).getInfo() or 0.0)
            total = float(mean_img.select([RAW_BANDS[0]]).unmask(0).reduceRegion(
                reducer=ee.Reducer.count(), geometry=geom, scale=scale,
                maxPixels=int(1e10), bestEffort=True).get(RAW_BANDS[0]).getInfo() or 0.0)
            coverage = min(1.0, valid / total) if total > 0 else 1.0
            last_ms = sub.aggregate_max("system:time_start").getInfo()
            dim = days_in_month(mk)
            observed_through = (
                datetime.fromtimestamp(last_ms / 1000.0, tz=timezone.utc)
                .strftime("%Y-%m-%d") if last_ms is not None else None)
            ts, te = month_bounds(mk)
            for var in self.variables:
                value = partial_value(var, means, mk)
                out.append(ClimateMonth(
                    region_id=region.region_id, variable=var.name, month=mk,
                    value=value, unit=var.unit, source_class=SOURCE_CLASS,
                    dataset_id=self.dataset_id, dataset_version=DAILY_DATASET_VERSION,
                    provider=self.provider, revision_state=REVISION_PRELIMINARY,
                    coverage=coverage, uncertainty=None,
                    region_kind=region.kind, time_start=ts, time_end=te,
                    is_partial=n_days < dim, days_observed=n_days,
                    days_in_month=dim, observed_through=observed_through))
        return out
