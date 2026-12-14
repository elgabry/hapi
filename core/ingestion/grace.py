"""Provider-independent GRACE / GRACE-FO TWSA ingestion adapter (INWO-GRACE-001).

Normalizes a real JPL GRACE/GRACE-FO **mascon** product into a small internal
contract so the ingestion entrypoint (scripts/build_grace.py) never touches a
provider-specific API directly. The default provider is the Google Earth Engine
ImageCollection ``NASA/GRACE/MASS_GRIDS_V04/MASCON`` (JPL RL06.x mascon,
CRI-uncorrected), which carries both GRACE (2002-2017) and GRACE-FO (2018-)
months as a single monthly series.

Scientific integrity (binding):
  - The variable is **liquid water equivalent thickness** = Total Water Storage
    Anomaly (TWSA). It is ``SATELLITE_RETRIEVAL`` -- NEVER groundwater.
  - The product is an ANOMALY; every value must be re-referenced to an approved
    baseline window (default 2004-01/2009-12) before it means anything.
  - Effective ``spatial_support`` (mascon) is kept SEPARATE from any display
    grid (0.5deg here) so display resolution never implies physical resolution.
  - Missing months (notably the 2017-2018 GRACE->GRACE-FO gap and single
    dropouts) stay ABSENT. No synthetic infill, no interpolation. Absence is a
    first-class value.

The pure-python parts (contract dataclasses, month enumeration, baseline
re-referencing math, gap detection) import NO earth-engine and are unit-tested
GEE-free. Only ``GraceProvider.fetch_*`` touches ``ee`` and is lazily imported.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterable

# ---------------------------------------------------------------------------
# Approved scientific parameters (ratified by the Scientific Advisor).
# ---------------------------------------------------------------------------
BASELINE_PERIOD = "2004-01/2009-12"          # anomaly reference window
VARIABLE = "lwe_thickness"                    # CF-ish short name (TWSA)
UNIT = "cm_ewh"                               # centimetres equivalent water height
SOURCE_CLASS = "SATELLITE_RETRIEVAL"          # NEVER groundwater
PROVIDER = "JPL"                              # issuing centre
# Effective/native support of the product (mascon), NOT the display grid.
SPATIAL_SUPPORT = "mascon"
# Basin + major-subbasins ONLY -- never per-reservoir (below GRACE resolution).
SPATIAL_SUPPORT_POLICY = "basin-scale-only"

# Default provider collection: JPL RL06.x mascon (GRACE + GRACE-FO combined).
# VERIFIED live in GEE (INWO-GRACE-001): 238 monthly images, span 2002-04..2024-09,
# bands ['lwe_thickness','uncertainty'], 0.5deg display grid, EPSG:4326.
DEFAULT_COLLECTION = "NASA/GRACE/MASS_GRIDS_V04/MASCON"
# The dataset_version we stamp on lineage/STAC for this provider release.
DEFAULT_DATASET_VERSION = "JPL_RL06_V04_MASCON"
DISPLAY_GRID_DEG = 0.5                        # resampled display grid (SEPARATE from support)

# Nile-basin AOI (lon_min, lat_min, lon_max, lat_max), EPSG:4326. Basin-scale
# footprint spanning the observatory reservoirs; NOT a per-reservoir clip.
NILE_BASIN_BBOX = (28.8, 9.8, 36.2, 24.6)


def _validate_month(m: str) -> None:
    y, mm = m.split("-")
    if len(y) != 4 or not (1 <= int(mm) <= 12):
        raise ValueError(f"bad month {m!r} (want YYYY-MM)")


def parse_period(period: str) -> tuple[str, str]:
    """Parse a 'YYYY-MM/YYYY-MM' baseline window into (start_month, end_month)."""
    try:
        lo, hi = period.split("/")
        _validate_month(lo)
        _validate_month(hi)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"bad baseline period {period!r}: {e}")
    if hi < lo:
        raise ValueError(f"baseline end {hi} precedes start {lo}")
    return lo, hi


def month_key(d: date | datetime) -> str:
    """Calendar-month key 'YYYY-MM' for a date/datetime (its month bucket)."""
    return f"{d.year:04d}-{d.month:02d}"


def month_bounds(month: str) -> tuple[str, str]:
    """ISO-8601 UTC (start, end) instants for a 'YYYY-MM' calendar month.

    start = first day 00:00:00Z (inclusive); end = last day 00:00:00Z (inclusive
    of the day, per the STAC-lite convention in the M0 design). The GRACE month
    is a ~30-day solution centred in the month; we bucket it by calendar month
    and record the calendar-month extent.
    """
    y, m = (int(x) for x in month.split("-"))
    start = datetime(y, m, 1, tzinfo=timezone.utc)
    nm_y, nm_m = (y + 1, 1) if m == 12 else (y, m + 1)
    last = datetime(nm_y, nm_m, 1, tzinfo=timezone.utc) - timedelta(days=1)
    return (start.strftime("%Y-%m-%dT%H:%M:%SZ"), last.strftime("%Y-%m-%dT%H:%M:%SZ"))


def enumerate_expected_months(start: str, end: str) -> list[str]:
    """Every calendar month 'YYYY-MM' from start..end inclusive (the NOMINAL grid).

    This is the *expected* grid against which real (present) months define the
    missing set. It fabricates NO data -- it only says which months a complete
    record would contain, so absence is derivable and honest.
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


@dataclass(frozen=True)
class GraceMonth:
    """One normalized GRACE monthly TWSA observation (the internal contract).

    ``lwe_cm`` is the RAW provider value in cm EWH (the provider's own baseline).
    Re-referencing to the approved window happens in ``rebaseline`` and is what
    gets persisted, so the raw contract stays faithful to the source.
    """
    month: str                       # 'YYYY-MM' calendar-month key
    lwe_cm: float                    # raw liquid water equivalent thickness (cm EWH)
    uncertainty_cm: float | None     # provider formal uncertainty (cm EWH) or None
    time_start: str                  # ISO-8601 UTC inclusive
    time_end: str                    # ISO-8601 UTC inclusive
    provider: str = PROVIDER
    dataset_version: str = DEFAULT_DATASET_VERSION
    variable: str = VARIABLE
    unit: str = UNIT
    spatial_support: str = SPATIAL_SUPPORT

    def with_value(self, lwe_cm: float) -> "GraceMonth":
        """Copy with a re-referenced value (used by rebaseline)."""
        return GraceMonth(
            month=self.month, lwe_cm=lwe_cm, uncertainty_cm=self.uncertainty_cm,
            time_start=self.time_start, time_end=self.time_end,
            provider=self.provider, dataset_version=self.dataset_version,
            variable=self.variable, unit=self.unit,
            spatial_support=self.spatial_support)


def baseline_mean(months: Iterable[GraceMonth], period: str) -> float:
    """Mean raw ``lwe_cm`` over the months falling inside the baseline window.

    Raises ValueError if NO month lands in the window (never silently pick 0 --
    an unusable baseline must be loud, not fabricated).
    """
    lo, hi = parse_period(period)
    vals = [m.lwe_cm for m in months if lo <= m.month <= hi]
    if not vals:
        raise ValueError(
            f"no GRACE months inside baseline window {period}; cannot re-reference")
    return sum(vals) / len(vals)


def rebaseline(months: list[GraceMonth], period: str = BASELINE_PERIOD
               ) -> tuple[list[GraceMonth], float]:
    """Re-reference every month's TWSA to the mean over the baseline window.

    Returns (rebaselined_months, baseline_mean_cm). The provider's own anomaly
    baseline is removed and replaced by the approved window's mean, so all
    persisted values share one common, documented reference. Uncertainty is left
    untouched (a shift does not change the formal per-month error). No month is
    added or dropped here -- absence stays absence upstream.
    """
    b = baseline_mean(months, period)
    return [m.with_value(m.lwe_cm - b) for m in months], b


def find_missing_months(present: Iterable[str], start: str, end: str) -> list[str]:
    """Months in the expected [start,end] grid that are genuinely ABSENT.

    ``present`` is the set of 'YYYY-MM' keys for months that DID return a real
    observation. The result is the honest missing set -- never infilled.
    """
    have = set(present)
    return [m for m in enumerate_expected_months(start, end) if m not in have]


def contiguous_gaps(missing: list[str]) -> list[tuple[str, str]]:
    """Collapse a sorted missing-month list into contiguous (start, end) runs.

    Used to write ``data_gap`` rows: e.g. the 2017-2018 GRACE->GRACE-FO gap
    becomes one run rather than ~13 individual rows. Purely combinatorial;
    fabricates nothing.
    """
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


def gap_reason(gap_start: str, gap_end: str) -> str:
    """Human/machine reason tag for a contiguous missing-month run.

    The canonical GRACE->GRACE-FO transition (mid-2017 into mid-2018) is tagged
    distinctly; everything else is a routine monthly dropout (instrument
    safe-mode / no valid solution).
    """
    if gap_start <= "2018-05" and gap_end >= "2017-07":
        span = len(enumerate_expected_months(gap_start, gap_end))
        if span >= 6:
            return "grace_to_gracefo_transition_gap_2017_2018"
    return "grace_monthly_dropout_no_solution"


def _month_exclusive_end(month: str) -> str:
    """First day of the month AFTER `month` (exclusive end for filterDate)."""
    y, m = (int(x) for x in month.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{ny:04d}-{nm:02d}-01"


@dataclass
class GraceProvider:
    """Adapter over a GEE GRACE mascon ImageCollection.

    Normalizes provider images into ``GraceMonth`` records. Only the fetch
    methods touch ``ee`` (lazily initialised, matching gis_tiles._init: project
    from GEE_PROJECT_ID env). All contract/normalization helpers above are
    GEE-free and unit-tested without a network.
    """
    collection_id: str = DEFAULT_COLLECTION
    dataset_version: str = DEFAULT_DATASET_VERSION
    bbox: tuple[float, float, float, float] = NILE_BASIN_BBOX
    display_grid_deg: float = DISPLAY_GRID_DEG
    _ee: object | None = field(default=None, repr=False)

    # -- GEE lifecycle (mirrors core/api/gis_tiles.py::_init) ---------------
    def _init(self):
        if self._ee is None:
            import ee
            project = os.getenv("GEE_PROJECT_ID")
            ee.Initialize(project=project) if project else ee.Initialize()
            self._ee = ee
        return self._ee

    def collection(self):
        ee = self._init()
        return ee.ImageCollection(self.collection_id)

    def available_months(self, start: str | None = None, end: str | None = None
                         ) -> list[dict]:
        """List the months the provider actually has (metadata only, no rasters).

        Returns dicts with keys: month, time_start_ms, so the caller can define
        the expected grid + present set without downloading pixels. GEE call.
        """
        col = self.collection().sort("system:time_start")
        if start:
            col = col.filterDate(f"{start}-01", _month_exclusive_end(end or start))
        times = col.aggregate_array("system:time_start").getInfo()
        out, seen = [], set()
        for t in times:
            d = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc)
            mk = month_key(d)
            if mk in seen:
                continue
            seen.add(mk)
            out.append({"month": mk, "time_start_ms": t})
        return out

    def basin_mean_series(self, start: str | None = None, end: str | None = None
                          ) -> list[GraceMonth]:
        """Basin-mean RAW TWSA per available month (for the baseline math + QA).

        Reduces each image's ``lwe_thickness`` (and ``uncertainty``) to the mean
        over the basin bbox. This is a basin-scale reduction -- honest to the
        mascon support; it is NOT a per-reservoir value. GEE call.
        """
        ee = self._init()
        col = self.collection().sort("system:time_start")
        if start:
            col = col.filterDate(f"{start}-01", _month_exclusive_end(end or start))
        region = ee.Geometry.Rectangle(list(self.bbox))
        scale = col.first().select(VARIABLE).projection().nominalScale()

        def reduce_img(img):
            img = ee.Image(img)
            stats = img.select([VARIABLE, "uncertainty"]).reduceRegion(
                reducer=ee.Reducer.mean(), geometry=region, scale=scale,
                maxPixels=int(1e9), bestEffort=True)
            return ee.Feature(None, {
                "t": img.get("system:time_start"),
                "lwe": stats.get(VARIABLE),
                "unc": stats.get("uncertainty")})

        feats = ee.FeatureCollection(col.map(reduce_img)).getInfo()["features"]
        out, seen = [], set()
        for f in feats:
            p = f["properties"]
            if p.get("lwe") is None or p.get("t") is None:
                continue
            d = datetime.fromtimestamp(p["t"] / 1000.0, tz=timezone.utc)
            mk = month_key(d)
            if mk in seen:
                continue
            seen.add(mk)
            ts, te = month_bounds(mk)
            out.append(GraceMonth(
                month=mk, lwe_cm=float(p["lwe"]),
                uncertainty_cm=(float(p["unc"]) if p.get("unc") is not None else None),
                time_start=ts, time_end=te,
                provider=PROVIDER, dataset_version=self.dataset_version))
        return out

    def month_image(self, month: str):
        """The provider ``lwe_thickness`` image for one calendar month (GEE).

        Returns an ee.Image (single band, cm EWH) clipped to the basin, or None
        if the month is genuinely absent (caller records a data_gap; no infill).
        """
        col = self.collection().filterDate(f"{month}-01", _month_exclusive_end(month))
        if col.size().getInfo() == 0:
            return None
        ee = self._ee
        region = ee.Geometry.Rectangle(list(self.bbox))
        return col.first().select(VARIABLE).clip(region)
