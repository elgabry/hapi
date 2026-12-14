"""Provider-independent hydroclimate ingestion scaffolding (INWO-M2-ERA5-001).

Generic, provider-agnostic foundation for monthly hydroclimate ingestion over the
Nile basin / subbasins / reservoir AOIs. ERA5-Land is the first provider
(core/ingestion/era5.py); a second provider (CHIRPS/IMERG precip, thermal) plugs
in by implementing the small ``ClimateProvider`` interface + declaring its
``ClimateVariable`` specs -- NO schema change and NO change here.

What lives here (all GEE-free and unit-tested):
  - ``ClimateVariable``: the per-variable spec (raw band, standard variable name,
    standard unit, region REDUCER, and a pure unit-conversion callable). This is
    the single place the "correct reducer per variable" + "explicit unit
    conversion" rules are encoded.
  - Unit conversions (K->degC, Pa->hPa, m->mm over a month, J/m2->W/m2 over a
    month, VPD from T/Td, wind from u/v). Each is a small pure function tested
    against hand-computed values (no silent unit errors).
  - ``ClimateMonth``: the normalized internal contract (one region-month-variable
    value, standard unit, source_class, revision_state, coverage, provenance).
  - ``ClimateRegion`` + ``load_climate_regions``: basin + 4 subbasins (polygon
    masks) and the 5 reservoir AOIs (bboxes) as one region list.
  - ``ClimateProvider``: the abstract adapter interface + a GEE lifecycle mixin
    (mirrors core/ingestion/grace.py::GraceProvider._init).
  - month helpers (``seconds_in_month``, ``days_in_month``, month keys/bounds)
    that make the flux->rate conversions honest and month-length aware.

Scientific integrity (binding):
  - source_class is carried on every value and is provider-declared; ERA5-Land is
    REANALYSIS, NEVER an observation.
  - Units are explicit + validated; a flux band's monthly total is converted to a
    standard rate using THIS month's real length (seconds/days), never a nominal
    30 days.
  - No synthetic infill: a region-month a provider does not return simply has no
    ``ClimateMonth`` (absence is first-class; caller records a data_gap / drops it).
  - preliminary vs final (revision_state) is provider-declared per month; we never
    upgrade a preliminary month to final.
"""
from __future__ import annotations

import calendar
import json
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

# ---------------------------------------------------------------------------
# Controlled vocabulary anchors (mirror config/source_class.yaml).
# ---------------------------------------------------------------------------
# The two revision states the M0 schema exposes for a near-real-time reanalysis.
REVISION_PRELIMINARY = "preliminary"     # ERA5T (not yet consolidated)
REVISION_FINAL = "final"                 # consolidated ERA5-Land

# Region kinds (for provenance / effective support, NOT a resolution claim).
REGION_BASIN = "basin"
REGION_SUBBASIN = "subbasin"
REGION_RESERVOIR = "reservoir"


# ===========================================================================
# 1. Month helpers (flux->rate conversions must be month-length aware).
# ===========================================================================
def _validate_month(m: str) -> None:
    y, mm = m.split("-")
    if len(y) != 4 or not (1 <= int(mm) <= 12):
        raise ValueError(f"bad month {m!r} (want YYYY-MM)")


def month_key(d: date | datetime) -> str:
    """Calendar-month key 'YYYY-MM' for a date/datetime."""
    return f"{d.year:04d}-{d.month:02d}"


def days_in_month(month: str) -> int:
    """Number of days in a 'YYYY-MM' calendar month (leap-aware)."""
    _validate_month(month)
    y, m = (int(x) for x in month.split("-"))
    return calendar.monthrange(y, m)[1]


def seconds_in_month(month: str) -> float:
    """Exact seconds in a 'YYYY-MM' calendar month (leap-aware).

    This is the denominator for converting an ERA5 monthly ACCUMULATION (J/m2 or
    m over the month) into a standard RATE (W/m2 or mm/day-equivalent). Using the
    real month length (never a nominal 30 d) keeps the conversion honest.
    """
    return days_in_month(month) * 86400.0


def month_bounds(month: str) -> tuple[str, str]:
    """ISO-8601 UTC (start, end) instants for a 'YYYY-MM' month (STAC-lite convention)."""
    _validate_month(month)
    y, m = (int(x) for x in month.split("-"))
    start = datetime(y, m, 1, tzinfo=timezone.utc)
    nm_y, nm_m = (y + 1, 1) if m == 12 else (y, m + 1)
    last = datetime(nm_y, nm_m, 1, tzinfo=timezone.utc) - timedelta(days=1)
    return (start.strftime("%Y-%m-%dT%H:%M:%SZ"), last.strftime("%Y-%m-%dT%H:%M:%SZ"))


def month_exclusive_end(month: str) -> str:
    """First day of the month AFTER `month` (exclusive end for GEE filterDate)."""
    _validate_month(month)
    y, m = (int(x) for x in month.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{ny:04d}-{nm:02d}-01"


def enumerate_expected_months(start: str, end: str) -> list[str]:
    """Every calendar month 'YYYY-MM' from start..end inclusive (the NOMINAL grid).

    Fabricates NO data -- only says which months a complete record would contain,
    so absence is derivable and honest (mirrors grace.enumerate_expected_months).
    """
    _validate_month(start)
    _validate_month(end)
    sy, sm = (int(x) for x in start.split("-"))
    ey, em = (int(x) for x in end.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _next_month(month: str) -> str:
    y, m = (int(x) for x in month.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{ny:04d}-{nm:02d}"


def find_missing_months(present: Iterable[str], start: str, end: str) -> list[str]:
    """Months in the expected [start,end] grid that are genuinely ABSENT."""
    have = set(present)
    return [m for m in enumerate_expected_months(start, end) if m not in have]


def contiguous_gaps(missing: list[str]) -> list[tuple[str, str]]:
    """Collapse a sorted missing-month list into contiguous (start, end) runs."""
    ms = sorted(set(missing))
    if not ms:
        return []
    runs: list[tuple[str, str]] = []
    run_start = prev = ms[0]
    for m in ms[1:]:
        if _next_month(prev) == m:
            prev = m
            continue
        runs.append((run_start, prev))
        run_start = prev = m
    runs.append((run_start, prev))
    return runs


def partial_state(month: str, observed_days: Iterable
                  ) -> tuple[bool, int, int, str | None]:
    """Temporal completeness of a month from its REAL observed day-dates.

    ``observed_days`` is the iterable of days actually aggregated for the month --
    either 'YYYY-MM-DD' day keys or day-of-month ints. Returns
    ``(is_partial, days_observed, days_in_month, observed_through)`` where:

      * ``days_observed``   = count of DISTINCT observed days in the month;
      * ``days_in_month``   = calendar length (leap-aware);
      * ``is_partial``      = ``days_observed < days_in_month`` -- DATA-DRIVEN, with
                              NO wall-clock: a still-in-progress month is partial
                              precisely because its later days do not exist yet, and
                              nothing is invented to fill them (the "no synthetic
                              infill" rule made explicit and measurable);
      * ``observed_through`` = the latest observed day as 'YYYY-MM-DD' (None if none).

    A dense historical month (CHIRPS/ERA5 daily collections are day-complete) has
    days_observed == days_in_month, so is_partial is False -- only the genuinely
    incomplete tail (or a real multi-day source outage) is ever flagged.
    """
    _validate_month(month)
    dim = days_in_month(month)
    days: set[str] = set()
    for d in observed_days:
        ds = str(d).strip()
        if len(ds) >= 10 and ds[:7] == month:            # 'YYYY-MM-DD...'
            days.add(ds[:10])
        elif ds.isdigit() and 1 <= int(ds) <= dim:       # day-of-month int
            days.add(f"{month}-{int(ds):02d}")
    n = len(days)
    return (n < dim, n, dim, (max(days) if days else None))


# ===========================================================================
# 2. Unit conversions (pure; each tested against hand-computed values).
# ===========================================================================
def kelvin_to_celsius(k: float) -> float:
    """Kelvin -> degrees Celsius."""
    return float(k) - 273.15


def pa_to_hpa(pa: float) -> float:
    """Pascals -> hectopascals (millibars)."""
    return float(pa) / 100.0


def m_to_mm(m: float) -> float:
    """Metres of water -> millimetres (x1000). Used for monthly-total depths."""
    return float(m) * 1000.0


def joules_per_m2_to_wm2(j_per_m2: float, month: str) -> float:
    """Monthly-accumulated radiation (J/m2 over the month) -> mean flux (W/m2).

    ERA5-Land MONTHLY_AGGR ``*_sum`` radiation bands are the ACCUMULATED energy
    over the whole month (J/m2). Dividing by the real seconds in THIS month gives
    the month-mean flux in W/m2 (1 W = 1 J/s). Month-length aware (never 30 d).
    """
    return float(j_per_m2) / seconds_in_month(month)


def m_month_to_mm_per_day(m_over_month: float, month: str) -> float:
    """Monthly-accumulated depth (m over the month) -> mean daily rate (mm/day).

    ERA5-Land MONTHLY_AGGR ``*_sum`` water bands (precip, evaporation, runoff) are
    the ACCUMULATED depth over the whole month in metres. mm/day = mm_total /
    days_in_month. Month-length aware (never 30 d).
    """
    return m_to_mm(m_over_month) / days_in_month(month)


def hours_in_month(month: str) -> int:
    """Number of hours in a 'YYYY-MM' calendar month (leap-aware)."""
    return days_in_month(month) * 24


def mm_per_hour_to_mm_month(mm_per_hr: float, month: str) -> float:
    """Mean precipitation RATE (mm/hr) -> monthly TOTAL depth (mm/month).

    IMERG ``NASA/GPM_L3/IMERG_MONTHLY_V07`` publishes ``precipitation`` as the
    month-mean rate in mm/hr (VERIFIED from the collection band units). The
    monthly total rainfall depth is that mean rate x the real number of hours in
    THIS month (mm/month = mm/hr * hours_in_month). Month-length aware (never a
    nominal 30 d / 720 h). Precipitation is a FLUX summed over time to a depth.
    """
    return float(mm_per_hr) * hours_in_month(month)


def mm_per_day_sum_to_mm_month(mm_per_day_total: float) -> float:
    """CHIRPS monthly depth passthrough (mm/month), identity by contract.

    CHIRPS ``UCSB-CHG/CHIRPS/DAILY`` ``precipitation`` is a DAILY total in mm/day.
    The monthly total is the TEMPORAL SUM of the daily images (done in GEE, per
    cell), so by the time this receives the per-cell monthly-total value it is
    ALREADY a mm/month depth: this is an explicit, named identity so the unit
    contract (daily-mm summed -> monthly-mm) is documented and testable, not a
    silent passthrough. The temporal SUM (not mean) is the correct reducer for a
    precipitation flux -> depth.
    """
    return float(mm_per_day_total)


def wind_speed(u: float, v: float) -> float:
    """10 m wind speed magnitude from u/v components (m/s): sqrt(u^2 + v^2)."""
    return math.hypot(float(u), float(v))


def saturation_vapour_pressure_kpa(temp_c: float) -> float:
    """Saturation vapour pressure e_s(T) in kPa (Tetens/FAO-56 over water).

    e_s = 0.6108 * exp(17.27*T / (T + 237.3)), T in degC. This is the FAO-56
    (Allen et al. 1998) form used for VPD. Returns kPa.
    """
    t = float(temp_c)
    return 0.6108 * math.exp((17.27 * t) / (t + 237.3))


def vpd_kpa(temp_c: float, dewpoint_c: float) -> float:
    """Vapour Pressure Deficit (kPa) = e_s(T) - e_s(Td) (FAO-56).

    Actual vapour pressure e_a is the saturation pressure at the dewpoint. VPD is
    clamped at 0 (never negative -- a numerically tiny negative from Td>T rounding
    is not a real supersaturation signal we invent).
    """
    es = saturation_vapour_pressure_kpa(temp_c)
    ea = saturation_vapour_pressure_kpa(dewpoint_c)
    return max(0.0, es - ea)


def net_radiation_wm2(net_sw_wm2: float, net_lw_wm2: float) -> float:
    """All-component net radiation R_n (W/m2) = net SW + net LW.

    ERA5-Land provides the TRUE net radiation components directly:
      * ``surface_net_solar_radiation_sum``   -> net SW (down - up), normally >= 0
      * ``surface_net_thermal_radiation_sum`` -> net LW (down - up), normally < 0
    so the all-component net radiation is simply their sum (after each is
    converted from monthly-accumulated J/m2 to a month-mean W/m2). NO albedo
    assumption and NO omitted upward-longwave term -- this is the physically
    correct net radiation, not an approximation. (Both inputs are already in
    W/m2; see ``joules_per_m2_to_wm2``.)
    """
    return float(net_sw_wm2) + float(net_lw_wm2)


# ===========================================================================
# 3. Region aggregation over a labelled grid + mask (GEE-free core).
# ===========================================================================
def masked_reduce(values, weights, mask, reducer: str = "mean") -> tuple[float, float]:
    """Reduce a labelled grid over a mask with the given reducer; report coverage.

    Mirrors the state/flux reducer discipline: ``reducer`` in {"mean","sum"}.
    - "mean": area(weight)-weighted mean over finite in-mask pixels.
    - "sum": weighted sum is not meaningful for a spatial climate aggregate here;
      we still support an (unweighted) plain sum for completeness/tests. State AND
      flux variables in ERA5 monthly aggregates are per-area intensities, so the
      correct SPATIAL reducer is the area-weighted MEAN for BOTH; "sum" exists for
      test coverage only and is not used by the ERA5 variable specs.

    NaN values are ABSENT (excluded from numerator and denominator -- never 0).
    Returns (value, coverage) where coverage = valid-in-mask-weight / total-in-mask
    -weight. Raises ValueError if no valid in-mask pixel remains (never fabricate 0).
    """
    import numpy as np
    v = np.asarray(values, dtype="float64")
    w = np.asarray(weights, dtype="float64")
    if v.shape != w.shape:
        raise ValueError(f"values{v.shape} and weights{w.shape} must match")
    m = np.asarray(mask).astype(bool)
    if m.shape != v.shape:
        raise ValueError(f"mask{m.shape} must match values{v.shape}")
    in_mask_w = np.where(m, w, 0.0)
    total_mask_w = float(np.nansum(in_mask_w))
    if total_mask_w <= 0:
        raise ValueError("no in-mask weight -- cannot aggregate (never fabricate 0)")
    valid = m & np.isfinite(v) & np.isfinite(w)
    valid_w = float(np.nansum(w[valid]))
    if valid_w <= 0:
        raise ValueError("no valid in-mask pixel value -- region-month is ABSENT")
    coverage = valid_w / total_mask_w
    if reducer == "mean":
        val = float(np.nansum(v[valid] * w[valid])) / valid_w
    elif reducer == "sum":
        val = float(np.nansum(v[valid]))
    else:
        raise ValueError(f"unknown reducer {reducer!r} (want 'mean' or 'sum')")
    return val, coverage


# ===========================================================================
# 4. Per-variable spec: the single home of reducer + unit-conversion policy.
# ===========================================================================
# A conversion maps (raw_values, month) -> standard_value. Most conversions ignore
# month; flux conversions use it for the month-length-aware rate.
Conversion = Callable[[Sequence[float], str], float]


@dataclass(frozen=True)
class ClimateVariable:
    """One climate variable: raw band(s) -> standard variable/unit + reducer.

    ``raw_bands`` are the provider band names the value derives from (1 for a
    direct convert, 2 for VPD/wind/net-radiation). ``convert`` is a pure callable
    (raw_values:Sequence[float], month:str)->float applied AFTER region reduction
    of each raw band (the reduction of a per-area intensity commutes with the
    linear unit scale; VPD/wind are computed from the region-reduced components,
    which is the standard ERA5 practice). ``reducer`` is the SPATIAL reducer for
    the raw band(s): 'mean' for every ERA5 monthly variable here (both state
    variables and the per-area flux intensities). ``is_flux`` flags accumulation
    bands so the provenance can note the month-length-aware rate conversion.
    """
    name: str                       # standard variable name (stored)
    unit: str                       # standard unit (stored)
    raw_bands: tuple[str, ...]      # provider band name(s)
    convert: Conversion
    reducer: str = "mean"           # spatial reducer for the raw band(s)
    is_flux: bool = False           # accumulation band -> rate conversion
    note: str = ""                  # short provenance note (units/assumptions)

    def apply(self, raw_values: Sequence[float], month: str) -> float:
        """Convert the region-reduced raw band value(s) to the standard unit."""
        if len(raw_values) != len(self.raw_bands):
            raise ValueError(
                f"{self.name}: expected {len(self.raw_bands)} raw value(s) for "
                f"bands {self.raw_bands}, got {len(raw_values)}")
        return float(self.convert(raw_values, month))


# ===========================================================================
# 5. Normalized value contract.
# ===========================================================================
@dataclass(frozen=True)
class ClimateMonth:
    """One normalized region-month-variable climate value (internal contract).

    Everything the DB row needs, provider-independent. ``value``/``unit`` are the
    STANDARD converted value; ``source_class`` is provider-declared (REANALYSIS
    for ERA5-Land); ``revision_state`` is preliminary (ERA5T) or final; ``coverage``
    is the valid in-region fraction; ``uncertainty`` is None unless the provider
    publishes one (never fabricated).
    """
    region_id: str
    variable: str
    month: str
    value: float
    unit: str
    source_class: str
    dataset_id: str
    dataset_version: str
    provider: str
    revision_state: str = REVISION_FINAL
    coverage: float = 1.0
    uncertainty: float | None = None
    region_kind: str = REGION_BASIN
    time_start: str = ""
    time_end: str = ""
    # Temporal completeness (orthogonal to coverage=spatial and
    # revision_state=provider-consolidation). Defaults describe a complete month;
    # only a month-to-date value sets is_partial=1 with the day counts below.
    is_partial: bool = False
    days_observed: int | None = None
    days_in_month: int | None = None
    observed_through: str | None = None

    def with_bounds(self) -> "ClimateMonth":
        ts, te = month_bounds(self.month)
        return ClimateMonth(**{**self.__dict__, "time_start": ts, "time_end": te})


# ===========================================================================
# 6. Regions: basin + subbasins (polygon masks) + reservoir AOIs (bboxes).
# ===========================================================================
@dataclass(frozen=True)
class ClimateRegion:
    """One aggregation region: id, kind, name, and geometry.

    ``geometry`` is a GeoJSON geometry dict for basin/subbasins (polygon masks) or
    a rectangle built from a reservoir bbox. ``kind`` is basin/subbasin/reservoir
    -- provenance only, NOT a resolution claim (ERA5-Land native ~9 km).
    """
    region_id: str
    kind: str
    name: str
    geometry: dict


def _bbox_polygon(bbox: Sequence[float]) -> dict:
    lo_x, lo_y, hi_x, hi_y = bbox
    return {"type": "Polygon", "coordinates": [[
        [lo_x, lo_y], [hi_x, lo_y], [hi_x, hi_y], [lo_x, hi_y], [lo_x, lo_y]]]}


def load_climate_regions(basin_geojson: Path, subbasins_geojson: Path,
                         reservoirs_yaml: Path) -> list[ClimateRegion]:
    """Load basin + 4 subbasins (polygons) + 5 reservoir AOIs (bboxes) as regions.

    Reuses the SAME GeoJSON masks GRACE uses (data/gis/nile_{basin,subbasins}.geojson)
    and the reservoir bboxes from reservoirs.yaml (geometry NOT re-hardcoded).
    Reservoir AOIs are the yaml bbox rectangles -- honest to the reservoir
    footprint, NOT a claim ERA5 resolves a single reservoir.
    """
    import yaml

    regions: list[ClimateRegion] = []
    basin_fc = json.loads(Path(basin_geojson).read_text())
    bf = basin_fc["features"][0]
    regions.append(ClimateRegion(
        region_id=bf["properties"]["id"], kind=REGION_BASIN,
        name=bf["properties"].get("name", bf["properties"]["id"]),
        geometry=bf["geometry"]))

    sub_fc = json.loads(Path(subbasins_geojson).read_text())
    for f in sub_fc["features"]:
        regions.append(ClimateRegion(
            region_id=f["properties"]["id"], kind=REGION_SUBBASIN,
            name=f["properties"].get("name", f["properties"]["id"]),
            geometry=f["geometry"]))

    cfg = yaml.safe_load(Path(reservoirs_yaml).read_text())["reservoirs"]
    for rid, r in cfg.items():
        bbox = r["bbox"]
        regions.append(ClimateRegion(
            region_id=rid, kind=REGION_RESERVOIR,
            name=r.get("display_name", rid),
            geometry=_bbox_polygon(bbox)))
    return regions


# ===========================================================================
# 7. Provider interface (abstract adapter) + GEE lifecycle mixin.
# ===========================================================================
@dataclass
class ClimateProvider:
    """Abstract monthly-climate provider adapter.

    A concrete provider (ERA5-Land here; CHIRPS/IMERG/thermal later) declares its
    ``variables`` (ClimateVariable specs), its ``source_class`` (ERA5 = REANALYSIS),
    ``provider``/``dataset_id``/``dataset_version``, and implements ``available_months``
    + ``reduce_region_months``. The GEE lifecycle (_init) mirrors GraceProvider so
    every provider initialises earth-engine identically and lazily. Because the
    per-variable reducer + unit-conversion policy lives in ClimateVariable, a new
    provider reuses the SAME climate_monthly table + region utility WITHOUT any
    schema or scaffolding change.
    """
    collection_id: str = ""
    dataset_id: str = ""
    dataset_version: str = ""
    provider: str = ""
    source_class: str = ""
    variables: tuple[ClimateVariable, ...] = ()
    _ee: object | None = field(default=None, repr=False)

    # -- GEE lifecycle (mirrors core/ingestion/grace.py::GraceProvider._init) --
    def _init(self):
        if self._ee is None:
            import ee
            project = os.getenv("GEE_PROJECT_ID")
            ee.Initialize(project=project) if project else ee.Initialize()
            self._ee = ee
        return self._ee

    def variable(self, name: str) -> ClimateVariable:
        for v in self.variables:
            if v.name == name:
                return v
        raise KeyError(f"{name!r} not a declared variable of {self.dataset_id!r}")

    # -- abstract contract concrete providers implement ---------------------
    def available_months(self, start: str | None = None, end: str | None = None
                         ) -> list[dict]:
        raise NotImplementedError

    def reduce_region_months(self, region: ClimateRegion,
                             start: str | None = None, end: str | None = None
                             ) -> list[ClimateMonth]:
        raise NotImplementedError
