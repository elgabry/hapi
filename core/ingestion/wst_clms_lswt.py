"""CLMS/CGLOPS Lake Surface Water Temperature (LSWT) dekadal ingestion.

The DEDICATED lake-WST product (roadmap P1, 2026-11): Sentinel-3 A+B SLSTR run
through the CCI SST processor adapted for lakes -- the instrument-level answer
to the documented warm bias of the SL_2_LST *Land* product over water. Global
L3C 10-day composites on the fixed ~2000-lake CGLOPS 1/120-degree mask,
delivered ~3 days after each dekad via the CDSE catalogue
(``c_gls_LSWT_<YYYYMMDD>0000_GLOBE_SLSTRAB_v<ver>_nc``).

VERIFIED from a live product (2026-11-08, c_gls_LSWT_202610210000_..._v1.2.1):
  - dims (time=1, lat=21600, lon=43200); lat descending 90->-90, lon -180->180;
  - ``lake_surface_water_temperature`` int16, scale 0.01, offset 273.15 K
    (netCDF4 auto-decodes to kelvin); ``lswt_uncertainty`` (uncorrelated, K),
    ``lswt_standard_deviation`` (K), ``quality_level`` int8 (GHRSST-style:
    0 no_data, 1 bad, 2 worst, 3 low, 4 acceptable, 5 best), ``n_lswt``;
  - time_coverage_start/end carry the dekad period FROM THE FILE.

Scientific integrity (binding):
  - SATELLITE_RETRIEVAL, observed only -- never modelled/interpolated WST.
  - FIXED MASK: assets off the CGLOPS mask yield no lake pixels and NO rows
    (absence stays absent); of the registry assets only VICTORIA, NASSER_NUBIA,
    TANA, ROSEIRES, JEBEL_AULIA are on the mask.
  - Quality gate: ``quality_level >= MIN_QUALITY`` (4 = acceptable; 5 = best),
    the CCI-recommended threshold for quantitative use. Coverage honesty:
    ``valid_fraction`` = gated pixels / any-quality lake pixels in the bbox;
    low-coverage dekads are flagged ``LSWT_LOW_COVERAGE``, never hidden.
  - A dekad is a PERIOD composite: rows carry period_start/period_end from the
    file and live in ``wst_dekadal`` (schema v14), never in the per-instant
    ``wst_observation`` table. Every row carries ``DEKADAL_COMPOSITE``.

Only ``discover`` and the builder's download touch the network; the decode /
dekad math / aggregation helpers are network-free and unit-tested.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

DATASET_ID = "clms_lswt_dekadal"
PROVIDER = "Copernicus Global Land (CGLOPS)"
SOURCE_CLASS = "SATELLITE_RETRIEVAL"
CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"

MIN_QUALITY = 4                      # GHRSST acceptable(4)/best(5) only
LOW_COVERAGE_FRACTION = 0.2          # mirror of the WST_LOW_COVERAGE convention
MIN_VALID_PIXELS = 3                 # fewer gated pixels -> low-coverage flag
# Large-sample escape hatch: on a Victoria-sized lake a dekad with 2% clear sky
# still gates >500 one-km pixels (>500 km^2 sampled) -- a robust lake mean even
# at a low FRACTION (spatial-bias risk accepted and documented). Fraction-based
# flagging alone would exclude most dekads of the largest lakes.
LARGE_SAMPLE_PIXELS = 500
FLAG_COMPOSITE = "DEKADAL_COMPOSITE"
FLAG_OK = "LSWT_OK"
FLAG_LOW = "LSWT_LOW_COVERAGE"

_NAME_RE = re.compile(
    r"c_gls_LSWT_(\d{8})0000_GLOBE_(\w+?)_v([\d.]+?)_nc", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Pure helpers (network-free; unit-tested)
# --------------------------------------------------------------------------- #
def dekad_start_for(day: date) -> date:
    """The dekad (1/11/21) a calendar day belongs to."""
    return day.replace(day=1 if day.day <= 10 else 11 if day.day <= 20 else 21)


def dekad_starts(start: date, end: date) -> list[date]:
    """Every dekad start (01/11/21) in [start, end], inclusive."""
    out, d = [], dekad_start_for(start)
    while d <= end:
        if d >= start or dekad_start_for(start) == d:
            out.append(d)
        if d.day == 21:
            d = (d.replace(day=1) + timedelta(days=32)).replace(day=1)
        else:
            d = d.replace(day=d.day + 10)
    return [x for x in out if x <= end]


def parse_lswt_name(name: str) -> dict | None:
    """{'dekad_start','sensor','version'} from a c_gls_LSWT product name."""
    m = _NAME_RE.search(name)
    if not m:
        return None
    raw, sensor, version = m.groups()
    return {"dekad_start": f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}",
            "sensor": sensor.upper(), "version": f"v{version}"}


@dataclass
class DekadStats:
    """Quality-gated aggregate of one asset bbox in one dekad file."""
    wst_mean_c: float
    wst_median_c: float
    wst_std_c: float
    uncertainty_c: float | None
    n_valid: int
    n_lake: int

    @property
    def valid_fraction(self) -> float:
        return self.n_valid / self.n_lake if self.n_lake else 0.0

    @property
    def flags(self) -> str:
        low = (self.n_valid < MIN_VALID_PIXELS
               or (self.valid_fraction < LOW_COVERAGE_FRACTION
                   and self.n_valid < LARGE_SAMPLE_PIXELS))
        return ",".join([FLAG_COMPOSITE, FLAG_LOW if low else FLAG_OK])


def aggregate_lswt(lswt_k: np.ma.MaskedArray, quality: np.ndarray,
                   uncertainty_k: np.ma.MaskedArray | None,
                   min_quality: int = MIN_QUALITY) -> DekadStats | None:
    """Gate + aggregate one bbox window; None when the mask holds no lake here.

    ``lswt_k`` arrives auto-decoded in kelvin (masked where fill); quality 0 is
    no_data (off-mask or unobserved). degC = K - 273.15.
    """
    lake = quality > 0
    n_lake = int(lake.sum())
    if n_lake == 0:
        return None
    good = (quality >= min_quality) & ~np.ma.getmaskarray(lswt_k)
    n_valid = int(good.sum())
    if n_valid == 0:
        return DekadStats(float("nan"), float("nan"), float("nan"),
                          None, 0, n_lake)
    vals = np.asarray(lswt_k[good], dtype=float) - 273.15
    unc = None
    if uncertainty_k is not None:
        u = uncertainty_k[good]
        u = np.asarray(u[~np.ma.getmaskarray(u)], dtype=float)
        if u.size and np.isfinite(u).all() and (u > 0).all():
            unc = float(u.mean())
    return DekadStats(float(vals.mean()), float(np.median(vals)),
                      float(vals.std()), unc, n_valid, n_lake)


def bbox_window(lat: np.ndarray, lon: np.ndarray,
                bbox: tuple[float, float, float, float]) -> tuple[slice, slice]:
    """Index slices covering bbox (lat may be descending; handled)."""
    w, s, e, n = bbox
    if lat[0] > lat[-1]:                       # descending (90 -> -90)
        i0 = int(np.searchsorted(-lat, -n))
        i1 = int(np.searchsorted(-lat, -s)) + 1
    else:
        i0 = int(np.searchsorted(lat, s))
        i1 = int(np.searchsorted(lat, n)) + 1
    j0 = int(np.searchsorted(lon, w))
    j1 = int(np.searchsorted(lon, e)) + 1
    return slice(max(i0, 0), i1), slice(max(j0, 0), j1)


# --------------------------------------------------------------------------- #
# Network / file access
# --------------------------------------------------------------------------- #
def discover(session, start: date, end: date) -> dict[str, dict]:
    """CDSE catalogue products (public discovery) keyed by dekad-start date."""
    out: dict[str, dict] = {}
    params = {
        "$filter": ("contains(Name,'c_gls_LSWT_') and endswith(Name,'_nc') "
                    f"and ContentDate/Start ge {start.isoformat()}T00:00:00Z "
                    f"and ContentDate/Start le {end.isoformat()}T23:59:59Z"),
        "$top": "200", "$orderby": "ContentDate/Start"}
    url = CATALOGUE_URL
    for _ in range(10):                        # bounded paging
        r = session.get(url, params=params, timeout=90)
        r.raise_for_status()
        body = r.json()
        for it in body.get("value", []):
            meta = parse_lswt_name(it["Name"])
            if meta:
                out[meta["dekad_start"]] = {**meta, "id": it["Id"],
                                            "name": it["Name"],
                                            "bytes": it.get("ContentLength"),
                                            "period_start": it["ContentDate"]["Start"][:10],
                                            "period_end": it["ContentDate"]["End"][:10]}
        url, params = body.get("@odata.nextLink"), None
        if not url:
            break
    return out


def extract_assets(nc_path: Path, assets: dict[str, tuple[float, float, float, float]],
                   min_quality: int = MIN_QUALITY) -> dict[str, DekadStats]:
    """Per-asset gated aggregates from one global dekad file (windowed reads)."""
    import netCDF4
    out: dict[str, DekadStats] = {}
    ds = netCDF4.Dataset(nc_path)
    try:
        lat = ds.variables["lat"][:]
        lon = ds.variables["lon"][:]
        v_lswt = ds.variables["lake_surface_water_temperature"]
        v_q = ds.variables["quality_level"]
        v_unc = ds.variables.get("lswt_uncertainty")
        for asset_id, bbox in assets.items():
            si, sj = bbox_window(np.asarray(lat), np.asarray(lon), bbox)
            lswt = v_lswt[0, si, sj]
            # quality_level uses _FillValue=0 == no_data: read unmasked ints
            q = np.ma.filled(v_q[0, si, sj], 0).astype(np.int8)
            unc = v_unc[0, si, sj] if v_unc is not None else None
            stats = aggregate_lswt(lswt, q, unc, min_quality)
            if stats is not None:
                out[asset_id] = stats
    finally:
        ds.close()
    return out


def period_from_file(nc_path: Path) -> tuple[str, str]:
    """(period_start, period_end) ISO dates FROM THE FILE metadata."""
    import netCDF4
    ds = netCDF4.Dataset(nc_path)
    try:
        s, e = ds.time_coverage_start, ds.time_coverage_end
    finally:
        ds.close()

    def _d(t: str) -> str:
        t = str(t)
        return f"{t[:4]}-{t[4:6]}-{t[6:8]}"
    return _d(s), _d(e)
