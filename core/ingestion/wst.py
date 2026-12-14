"""Water-surface-temperature (WST) ingestion framework (INWO-M3-THERMAL-001).

Provider-independent scaffolding for ingesting OBSERVED reservoir water-surface
temperature (satellite thermal retrievals) over the reservoir WATER SURFACE ONLY.
This packet ingests observations only; evaporation, heat-storage and
modelled/interpolated WST are LATER, SEPARATE packets (and a SEPARATE source
class for the modelled case) -- nothing here interpolates or models WST.

The first concrete producer is Landsat Collection-2 Level-2 Surface Temperature
(core/ingestion/wst_landsat.py). A second thermal provider (e.g. a direct-source
Sentinel-3 SLSTR / Copernicus lake-WST ingester) plugs in by implementing the
small ``WSTProvider`` interface -- NO schema change and NO change here.

What lives here (all GEE-free and unit-tested):
  - Landsat C2 L2 ST scale/offset -> Kelvin -> degC (the single home of the
    thermal DN conversion), tested against a hand value.
  - ``mask_and_aggregate``: the pure water+cloud masking + aggregation core. Given
    per-pixel scene temperature (degC), a valid-water boolean mask, a clear
    (cloud-screened) boolean mask, and the reservoir water-pixel denominator, it
    returns mean/median/std over valid-water-AND-clear pixels, n_valid_pixels, and
    valid_water_fraction = valid-water-clear / reservoir-water pixels. NaN pixels
    are ABSENT (never coerced to 0). Raises (never fabricates) when no valid pixel
    remains.
  - ``WSTObservation``: the normalized per-overpass record (one scene over one
    reservoir), carrying sensor/product/version/time/overpass/valid_water_fraction
    /quality + provenance. source_class is SATELLITE_RETRIEVAL (observed).
  - ``low_coverage``: the configured valid_water_fraction gate; scenes below it are
    flagged ``WST_LOW_COVERAGE`` and MUST NOT be presented as reservoir-wide WST.
  - ``monthly_summary``: a monthly roll-up (n_observations, mean-of-means, coverage)
    computed ONLY over months that actually have a valid overpass (no infill).
  - ``WSTProvider``: the abstract adapter + the GEE lifecycle mixin (mirrors
    core/ingestion/climate.py::ClimateProvider._init).

Scientific integrity (binding):
  - WST is SATELLITE_RETRIEVAL (observed). A modelled/interpolated WST would be a
    DIFFERENT source class + method id -- never produced here.
  - A cloud-contaminated / low-water-fraction scene is NEVER presented as
    reservoir-wide WST: it is flagged WST_LOW_COVERAGE (kept, flagged; the monthly
    summary and any "reservoir WST" consumer excludes flagged scenes).
  - No fabricated observations: only a real overpass with >=1 valid-water-clear
    pixel produces a row. A date without a valid retrieval has NO row (absence is
    first-class; the month is a data_gap, never fabricated).
  - Units are explicit (degC). Day vs night overpass is retained.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Sequence

# ---------------------------------------------------------------------------
# Controlled vocabulary anchors (mirror config/source_class.yaml).
# ---------------------------------------------------------------------------
SOURCE_CLASS = "SATELLITE_RETRIEVAL"   # OBSERVED thermal retrieval (NEVER modelled)

# Quality flags carried per observation (comma-joined in the DB `quality_flags`).
FLAG_LOW_COVERAGE = "WST_LOW_COVERAGE"  # valid_water_fraction below the gate
FLAG_OK = "WST_OK"                       # clean reservoir-wide WST

# Default gate: a scene must resolve >= this fraction of the reservoir water
# surface (valid-water AND clear) to be treated as reservoir-wide WST. Below it
# the row is KEPT but flagged WST_LOW_COVERAGE and excluded from the monthly
# summary / any "reservoir WST" consumer. Mirrors config/source_class.yaml
# defaults.min_coverage (0.5) but is WST-specific + explicit here.
DEFAULT_MIN_WATER_FRACTION = 0.5

# Overpass tokens (retained; day vs night thermal differs materially).
OVERPASS_DAY = "day"
OVERPASS_NIGHT = "night"


# ===========================================================================
# 1. Landsat C2 L2 Surface Temperature DN -> Kelvin -> degC (single home).
# ===========================================================================
# USGS Landsat Collection-2 Level-2 Surface Temperature product scaling
# (LANDSAT/LC08|LC09/C02/T1_L2 band ST_B10; LE07 band ST_B6). The stored DN is a
# scaled Kelvin: temperature_K = DN * SCALE + OFFSET. Documented + VERIFIED from
# the collection band metadata (scale 0.00341802, offset 149.0).
LANDSAT_ST_SCALE = 0.00341802
LANDSAT_ST_OFFSET = 149.0


def landsat_st_dn_to_kelvin(dn: float) -> float:
    """Landsat C2 L2 ST digital number -> Kelvin (DN*scale + offset)."""
    return float(dn) * LANDSAT_ST_SCALE + LANDSAT_ST_OFFSET


def kelvin_to_celsius(k: float) -> float:
    """Kelvin -> degrees Celsius."""
    return float(k) - 273.15


def landsat_st_dn_to_celsius(dn: float) -> float:
    """Landsat C2 L2 ST digital number -> degrees Celsius (single conversion)."""
    return kelvin_to_celsius(landsat_st_dn_to_kelvin(dn))


# ===========================================================================
# 2. Month helpers (mirror climate.py; kept local so wst has no climate import).
# ===========================================================================
def month_key(d: datetime) -> str:
    """Calendar-month key 'YYYY-MM' for a datetime."""
    return f"{d.year:04d}-{d.month:02d}"


def _validate_month(m: str) -> None:
    y, mm = m.split("-")
    if len(y) != 4 or not (1 <= int(mm) <= 12):
        raise ValueError(f"bad month {m!r} (want YYYY-MM)")


def month_bounds(month: str) -> tuple[str, str]:
    """ISO-8601 UTC (start, end) instants for a 'YYYY-MM' month."""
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
    """Every calendar month 'YYYY-MM' in [start,end] (the NOMINAL grid; no data)."""
    _validate_month(start)
    _validate_month(end)
    sy, sm = (int(x) for x in start.split("-"))
    ey, em = (int(x) for x in end.split("-"))
    out, (y, m) = [], (sy, sm)
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _next_month(month: str) -> str:
    y, m = (int(x) for x in month.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{ny:04d}-{nm:02d}"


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


# ===========================================================================
# 3. Water + cloud masking + aggregation core (GEE-free; the tested heart).
# ===========================================================================
@dataclass(frozen=True)
class SceneAggregate:
    """Result of aggregating one scene's valid-water-clear pixels.

    ``wst_*`` are degC statistics over valid-water AND clear pixels; ``n_valid``
    is that pixel count; ``valid_water_fraction`` is n_valid / reservoir-water
    pixels; ``cloud_fraction`` is 1 - (clear-water / reservoir-water) over the
    reservoir water surface. Everything is honest to the real scene: NaN pixels
    are excluded, never 0-filled.
    """
    wst_mean_c: float
    wst_median_c: float
    wst_std_c: float
    n_valid: int
    valid_water_fraction: float
    cloud_fraction: float
    reservoir_water_pixels: int


def mask_and_aggregate(temp_c, water_mask, clear_mask,
                       reservoir_water_pixels: int | None = None) -> SceneAggregate:
    """Aggregate one scene's WST over valid-water AND clear (cloud-screened) pixels.

    Parameters (all same-shape arrays; temp in degC):
      - ``temp_c``       : per-pixel surface temperature (degC); NaN = no retrieval.
      - ``water_mask``   : boolean, True where the pixel is reservoir water (JRC/GSW
                           occurrence or an NDWI/MNDWI water test intersected with
                           the reservoir AOI).
      - ``clear_mask``   : boolean, True where the pixel is clear (cloud/shadow
                           screened, e.g. QA_PIXEL).
      - ``reservoir_water_pixels``: the water-surface denominator (count of
                           reservoir water pixels in the AOI). Defaults to the
                           number of True cells in ``water_mask`` (the scene's own
                           water extent). Pass a fixed reservoir footprint count to
                           make valid_water_fraction comparable across scenes.

    Returns a ``SceneAggregate``: mean/median/std over the valid-water-clear pixels
    (those that are water AND clear AND have a finite temperature),
    ``n_valid``, ``valid_water_fraction`` = n_valid / reservoir_water_pixels, and
    ``cloud_fraction`` = 1 - (clear-water pixels / reservoir_water_pixels).

    Raises ValueError if there is no reservoir water pixel or no valid-water-clear
    pixel with a finite temperature -- the scene is then ABSENT (never a fabricated
    0). A LOW valid_water_fraction is NOT raised here (the caller flags it
    WST_LOW_COVERAGE); only the total absence of a usable pixel raises.
    """
    import numpy as np
    t = np.asarray(temp_c, dtype="float64")
    w = np.asarray(water_mask).astype(bool)
    c = np.asarray(clear_mask).astype(bool)
    if not (t.shape == w.shape == c.shape):
        raise ValueError(f"temp{t.shape}, water{w.shape}, clear{c.shape} must match")

    n_water = int(w.sum()) if reservoir_water_pixels is None else int(reservoir_water_pixels)
    if n_water <= 0:
        raise ValueError("no reservoir water pixel -- cannot aggregate (never fabricate 0)")

    valid = w & c & np.isfinite(t)
    n_valid = int(valid.sum())
    if n_valid <= 0:
        raise ValueError("no valid-water-clear pixel with a retrieval -- scene ABSENT")

    vals = t[valid]
    # clear-water pixels (water AND clear) over the reservoir water surface -> the
    # cloud_fraction complement. A finite-temp requirement is NOT imposed on the
    # clear count (a clear water pixel that simply lacks a retrieval is still not
    # cloud); n_clear_water is bounded by the denominator.
    n_clear_water = int((w & c).sum())
    valid_water_fraction = min(1.0, n_valid / n_water)
    cloud_fraction = max(0.0, 1.0 - min(1.0, n_clear_water / n_water))

    return SceneAggregate(
        wst_mean_c=float(np.mean(vals)),
        wst_median_c=float(np.median(vals)),
        wst_std_c=float(np.std(vals)),   # population std (ddof=0)
        n_valid=n_valid,
        valid_water_fraction=valid_water_fraction,
        cloud_fraction=cloud_fraction,
        reservoir_water_pixels=n_water,
    )


def low_coverage(valid_water_fraction: float,
                 min_fraction: float = DEFAULT_MIN_WATER_FRACTION) -> bool:
    """True if the scene fails the reservoir-wide-WST water-fraction gate."""
    return float(valid_water_fraction) < float(min_fraction)


def quality_flag_for(valid_water_fraction: float,
                     min_fraction: float = DEFAULT_MIN_WATER_FRACTION) -> str:
    """WST_LOW_COVERAGE if below the gate, else WST_OK (documented rule: KEEP+flag)."""
    return FLAG_LOW_COVERAGE if low_coverage(valid_water_fraction, min_fraction) else FLAG_OK


# ===========================================================================
# 4. Normalized per-overpass observation contract.
# ===========================================================================
@dataclass(frozen=True)
class WSTObservation:
    """One reservoir-scene water-surface-temperature observation (internal contract).

    Everything the ``wst_observation`` row needs, provider-independent. Units are
    explicit (degC). ``source_class`` is SATELLITE_RETRIEVAL (observed).
    ``quality_flags`` carries WST_OK / WST_LOW_COVERAGE (+ any provider flags),
    comma-joined. ``overpass`` is day|night. ``observation_uncertainty_c`` is None
    unless the provider publishes a per-scene error (never fabricated).
    """
    reservoir_id: str
    sensor: str                     # e.g. LANDSAT_8_TIRS
    product_id: str                 # dataset id (e.g. landsat_c2_l2_st)
    product_version: str            # collection/version token
    acquisition_time: str           # ISO-8601 UTC scene acquisition instant
    overpass: str                   # day | night
    valid_water_fraction: float
    cloud_fraction: float
    quality_flags: str              # comma-joined tokens (WST_OK / WST_LOW_COVERAGE)
    spatial_aggregation_method: str
    wst_mean_c: float
    wst_median_c: float
    wst_std_c: float
    n_valid_pixels: int
    provider: str
    scene_id: str = ""              # provider scene/image id (provenance)
    source_class: str = SOURCE_CLASS
    observation_uncertainty_c: float | None = None
    month: str = ""                 # 'YYYY-MM' of the acquisition (roll-up key)

    def __post_init__(self):
        if self.overpass not in (OVERPASS_DAY, OVERPASS_NIGHT):
            raise ValueError(f"overpass {self.overpass!r} must be day|night")
        if self.source_class != SOURCE_CLASS:
            raise ValueError(f"WST source_class must be {SOURCE_CLASS} (observed), "
                             f"got {self.source_class!r}")


# ===========================================================================
# 5. Monthly roll-up (over months with a real overpass; no infill).
# ===========================================================================
@dataclass(frozen=True)
class WSTMonthly:
    """Per-reservoir monthly WST summary (a downstream handle for evaporation).

    Computed ONLY over the CLEAN (non-low-coverage) observations that actually
    exist in the month. Months with no valid overpass are ABSENT (no row; a
    data_gap). ``mean_of_means`` is the simple mean of the per-scene wst_mean_c;
    ``coverage`` is the mean per-scene valid_water_fraction (a plain honesty
    handle, NOT a resolution claim).
    """
    reservoir_id: str
    product_id: str
    product_version: str
    month: str
    n_observations: int
    wst_mean_of_means_c: float
    wst_min_c: float
    wst_max_c: float
    coverage: float
    provider: str
    source_class: str = SOURCE_CLASS


# Monthly roll-up overpass policies (how day vs night scenes are combined).
#   "mixed"     : day + night pooled into one monthly mean (LEGACY default;
#                 documented as such -- retained so the Landsat provider is
#                 unchanged; only valid when a provider's clean scenes are one
#                 regime, or when the caller explicitly accepts a mixed mean).
#   "night_only": aggregate NIGHT clean scenes only; day scenes are dropped from
#                 the roll-up (SLSTR SL_2_LST is a LAND retrieval that runs warm
#                 over water in daytime -- night is the cleaner water regime). The
#                 per-overpass day rows still exist in wst_observation.
#   "separate"  : emit one monthly row PER overpass regime (product_version is
#                 suffixed ':day' / ':night' so day and night are NEVER pooled).
OVERPASS_POLICY_MIXED = "mixed"
OVERPASS_POLICY_NIGHT_ONLY = "night_only"
OVERPASS_POLICY_SEPARATE = "separate"


def monthly_summary(observations: Sequence[WSTObservation], *,
                    include_low_coverage: bool = False,
                    overpass_policy: str = OVERPASS_POLICY_MIXED) -> list[WSTMonthly]:
    """Roll per-scene WST observations up to per-reservoir monthly summaries.

    By default EXCLUDES WST_LOW_COVERAGE scenes (they are not reservoir-wide WST).
    A month with no CLEAN observation yields NO summary row (absence is
    first-class; the caller records a data_gap). Deterministic.

    ``overpass_policy`` DOCUMENTS how day and night scenes are combined (day vs
    night thermal differs materially, so mixing them is a decision, never silent):
      - ``mixed``     : day+night pooled into one monthly mean (LEGACY default;
                        kept so the Landsat provider is unchanged).
      - ``night_only``: keep only NIGHT clean scenes (SLSTR SL_2_LST runs warm over
                        water in daytime -- night is the cleaner water retrieval).
      - ``separate``  : one monthly row PER regime, with ``product_version`` suffixed
                        ``:day`` / ``:night`` so the two are NEVER pooled.
    The per-overpass ``wst_observation`` rows always retain their own ``overpass``;
    this only governs the monthly roll-up. Deterministic.
    """
    if overpass_policy not in (OVERPASS_POLICY_MIXED, OVERPASS_POLICY_NIGHT_ONLY,
                               OVERPASS_POLICY_SEPARATE):
        raise ValueError(f"unknown overpass_policy {overpass_policy!r}")

    groups: dict[tuple, list[WSTObservation]] = {}
    for o in observations:
        if not include_low_coverage and FLAG_LOW_COVERAGE in o.quality_flags.split(","):
            continue
        if overpass_policy == OVERPASS_POLICY_NIGHT_ONLY and o.overpass != OVERPASS_NIGHT:
            continue                       # drop day scenes from the roll-up
        mo = o.month or o.acquisition_time[:7]
        # under "separate", the overpass regime is folded into the grouping key so a
        # month yields up to two rows (day, night) that are never pooled together.
        ver = (f"{o.product_version}:{o.overpass}"
               if overpass_policy == OVERPASS_POLICY_SEPARATE else o.product_version)
        key = (o.reservoir_id, o.product_id, ver, mo)
        groups.setdefault(key, []).append(o)

    out: list[WSTMonthly] = []
    for (rid, pid, ver, mo), obs in sorted(groups.items()):
        means = [o.wst_mean_c for o in obs]
        fracs = [o.valid_water_fraction for o in obs]
        out.append(WSTMonthly(
            reservoir_id=rid, product_id=pid, product_version=ver, month=mo,
            n_observations=len(obs),
            wst_mean_of_means_c=float(sum(means) / len(means)),
            wst_min_c=float(min(means)), wst_max_c=float(max(means)),
            coverage=float(sum(fracs) / len(fracs)),
            provider=obs[0].provider))
    return out


# ===========================================================================
# 6. Provider interface (abstract adapter) + GEE lifecycle mixin.
# ===========================================================================
@dataclass
class WSTProvider:
    """Abstract observed-WST provider adapter.

    A concrete provider (Landsat C2 L2 ST here; a direct-source Sentinel-3 SLSTR /
    Copernicus lake-WST ingester later) declares its identity + implements
    ``endpoint_bounds`` (VERIFIED record span read FROM THE COLLECTION) and
    ``observe_reservoir`` (real overpasses -> WSTObservation rows over the water
    surface only). The GEE lifecycle (_init) mirrors ClimateProvider so every
    provider initialises earth-engine identically + lazily. Because the aggregation
    + persistence live in this module + wst_store, a new provider reuses the SAME
    wst_observation table WITHOUT any schema change.
    """
    collection_id: str = ""
    dataset_id: str = ""
    dataset_version: str = ""
    provider: str = ""
    source_class: str = SOURCE_CLASS
    min_water_fraction: float = DEFAULT_MIN_WATER_FRACTION
    _ee: object | None = field(default=None, repr=False)

    def _init(self):
        import os
        if self._ee is None:
            import ee
            project = os.getenv("GEE_PROJECT_ID")
            ee.Initialize(project=project) if project else ee.Initialize()
            self._ee = ee
        return self._ee

    def endpoint_bounds(self) -> tuple[str, str, int]:
        raise NotImplementedError

    def observe_reservoir(self, reservoir_id: str, bbox, start: str, end: str
                          ) -> list[WSTObservation]:
        raise NotImplementedError
