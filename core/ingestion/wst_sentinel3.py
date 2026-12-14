"""Sentinel-3 SLSTR L2 LST -> reservoir WST provider (INWO-M3-THERMAL-002).

A SECOND concrete ``WSTProvider`` (core/ingestion/wst.py), DIRECT-source from the
Copernicus Data Space Ecosystem (CDSE). Ingests OBSERVED reservoir water-surface
temperature from the ESA/Copernicus Sentinel-3 SLSTR Level-2 Land Surface
Temperature product (product type ``SL_2_LST___``), over the reservoir WATER
SURFACE ONLY. Coverage is 2016+ (Sentinel-3A launched 2016-02; 3B 2018) -- this
packet does NOT backfill pre-2016 (Advisor policy: no air-temp-as-WST).

It reuses the SAME wst_observation / wst_monthly tables + the GEE-free aggregation
core (core/ingestion/wst.py::mask_and_aggregate + WSTObservation + monthly_summary)
+ wst_store CSV persistence as the Landsat provider -- NO schema change. It writes
a NEW product (sensor Sentinel-3A/3B SLSTR, product_id ``s3_slstr_l2_lst``,
product_version from the granule baseline collection, source_class
SATELLITE_RETRIEVAL).

Per real SLSTR acquisition intersecting a reservoir AOI:
  1. discover the granule via the CDSE OData catalogue (public; no auth) and
     ATOMICALLY download the product zip with the OAuth bearer (token from
     ~/.netrc machine identity.dataspace.copernicus.eu; NEVER logged);
  2. read the SLSTR L2 LST netCDF: ``LST`` (K) + ``LST_uncertainty`` (K) from
     ``LST_in.nc``; geodetic ``latitude_in``/``longitude_in`` from
     ``geodetic_in.nc``; ``cloud_in`` + ``confidence_in`` + LST ``exception``
     flags from ``flags_in.nc`` / ``LST_in.nc``;
  3. build the reservoir WATER mask from the SAME JRC/GSW reference the
     observatory area product uses (GSW occurrence >= threshold), sampled onto the
     SLSTR 1 km pixel lat/lon (nearest) within the reservoir AOI bbox;
  4. build the CLEAR mask from the SLSTR cloud + confidence flags (no summary
     cloud, no thin cirrus / gross cloud, valid LST exception);
  5. K -> degC, aggregate the valid-water-clear pixels to mean/median/std +
     n_valid_pixels + valid_water_fraction (valid-water-clear / GSW-water pixels
     in AOI) + cloud_fraction, retaining acquisition_time, day/night overpass
     (from the SLSTR ``confidence_in`` day bit), sensor (3A/3B), product version,
     and the per-scene LST_uncertainty (mean over valid-water-clear pixels).

Scenes below the configured valid_water_fraction gate are flagged
WST_LOW_COVERAGE (kept, flagged; excluded from wst_monthly). NO fabricated WST:
an acquisition with no valid-water-clear pixel yields NO row.

FULL-RECORD ingest (INWO-WST-FULL-001): ``observe_month`` is the RESUMABLE unit
(one calendar month per call) and ``observe_reservoir`` enumerates every month in
[start,end], SKIPPING an optional ``skip_months`` set (months already ingested/
probed) and calling an optional ``on_month`` checkpoint hook after each -- so a
2016->present record is built incrementally, a bounded ``max_per_month`` budget can
stop early, and a re-run only fetches the missing tail. Idempotent (the committed
CSV re-ingest keys on the acquisition), no duplicate rows. ``already_ingested_
months`` computes the resume skip set from committed CSV rows.

Only the token / catalogue / download / GSW-mask fetch touch the network (or GEE);
everything else (K->degC, SLSTR flag decoding, water/cloud masking, aggregation,
product-version parsing, OData filter building, day/night) is GEE-/network-FREE and
unit-tested on labelled fixtures.

Scientific integrity (binding):
  - source_class = SATELLITE_RETRIEVAL (OBSERVED retrieval); a modelled /
    interpolated WST is a DIFFERENT source class + packet (never produced here).
  - Only real acquisitions over valid-water-clear pixels produce a row (no infill).
  - Units explicit (degC). Day vs night overpass retained.
  - Pre-2016 is NEVER ingested (assert_no_pre_2016).
  - Credentials/token are NEVER printed or logged.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from core.ingestion.wst import (
    OVERPASS_DAY, OVERPASS_NIGHT, SOURCE_CLASS, WSTObservation, WSTProvider,
    enumerate_expected_months, mask_and_aggregate, month_exclusive_end,
    month_key, quality_flag_for,
)

# ---------------------------------------------------------------------------
# Product identity.
# ---------------------------------------------------------------------------
DATASET_ID = "s3_slstr_l2_lst"
COLLECTION = "SENTINEL-3"
PRODUCT_TYPE = "SL_2_LST___"          # SLSTR L2 Land Surface Temperature
PROVIDER = "ESA/Copernicus (Sentinel-3 SLSTR L2 LST via CDSE)"

# Sentinel-3 SLSTR mission start (3A launched 2016-02-16). No pre-2016 backfill.
MISSION_FIRST_MONTH = "2016-01"

# JRC Global Surface Water: a pixel is reservoir "water" if long-term occurrence
# >= this percent (the SAME reference the Landsat WST provider + area product use).
GSW_OCCURRENCE_MIN = 50.0
GSW_ASSET = "JRC/GSW1_4/GlobalSurfaceWater"

# SLSTR 1 km nadir thermal grid.
SLSTR_NOMINAL_RES_M = 1000

# ---------------------------------------------------------------------------
# SLSTR L2 flag bit positions (from the product flag_meanings, VERIFIED from a
# real granule's flags_in.nc / LST_in.nc; bit position = index in flag_meanings).
# ---------------------------------------------------------------------------
# confidence_in (uint16):
#   coastline ocean tidal land inland_water unfilled spare spare cosmetic
#   duplicate day twilight sun_glint snow summary_cloud summary_pointing
CONF_INLAND_WATER = 1 << 4     # pixel classified inland water
CONF_DAY = 1 << 10             # solar day (else night)
CONF_TWILIGHT = 1 << 11
CONF_SUMMARY_CLOUD = 1 << 14   # SLSTR summary cloud flag
CONF_SUMMARY_POINTING = 1 << 15

# cloud_in (uint16): any nonzero bit => a cloud test tripped. We treat the whole
# cloud_in word as "not clear if nonzero" (conservative), which subsumes
# visible / 1.37 / gross_cloud / thin_cirrus / fog_low_stratus / thermal etc.
# LST_in.nc exception (int16): any nonzero bit => the LST retrieval is invalid
# (ISP_absent, no_signal, saturation, invalid_radiance, no_parameters,
#  LST_underflow/overflow, ...). A clear-water pixel with a nonzero exception has
# no usable LST and is excluded.

SPATIAL_AGG_METHOD = (
    "SLSTR 1 km LST over reservoir AOI; keep pixels that are JRC/GSW "
    f"occurrence>={int(GSW_OCCURRENCE_MIN)}% water (nearest-sampled) AND SLSTR "
    "inland_water-classified AND clear (SLSTR cloud_in==0 AND confidence "
    "summary_cloud==0 AND LST exception==0); per-acquisition mean/median/std "
    "(degC, K->degC); valid_water_fraction = valid-water-clear / "
    "(GSW-and-SLSTR-inland) water pixels in AOI")

# CDSE endpoints.
_IDENTITY_HOST = "identity.dataspace.copernicus.eu"
_TOKEN_URL = (f"https://{_IDENTITY_HOST}/auth/realms/CDSE/protocol/"
              "openid-connect/token")
_CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
_CLIENT_ID = "cdse-public"


# ===========================================================================
# 1. Pure (network-free) helpers: product version, day/night, OData filter.
# ===========================================================================
def parse_product_version(name: str) -> str:
    """Baseline collection token (e.g. '004') from an SL_2_LST granule name.

    Name tail is ``..._PS2_O_NT_004.SEN3``; the trailing NNN before ``.SEN3`` is
    the baseline collection. Falls back to 'unknown' (never fabricated) if absent.
    """
    m = re.search(r"_(\d{3})\.SEN3", name)
    return f"C{m.group(1)}" if m else "Cunknown"


def sensor_from_name(name: str) -> str:
    """'Sentinel-3A' / 'Sentinel-3B' SLSTR sensor label from the granule name."""
    if name.startswith("S3A"):
        return "Sentinel-3A SLSTR"
    if name.startswith("S3B"):
        return "Sentinel-3B SLSTR"
    return "Sentinel-3 SLSTR"


def acquisition_time_from_name(name: str) -> str:
    """ISO-8601 UTC acquisition start instant from the granule name.

    ``S3B_SL_2_LST____YYYYMMDDThhmmss_...`` -> the first timestamp (start).
    """
    m = re.search(r"_(\d{8}T\d{6})_", name)
    if not m:
        raise ValueError(f"no acquisition timestamp in {name!r}")
    dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def already_ingested_months(existing_obs_rows, reservoir_id: str) -> set[str]:
    """Months 'YYYY-MM' already ingested for a reservoir (for RESUMABLE skipping).

    ``existing_obs_rows`` is the list of committed-CSV observation dict rows (as read
    by csv.DictReader). A month counts as ingested if ANY observation row (clean OR
    low-coverage) exists for that reservoir -- so a re-run does NOT re-download a
    month that was already probed, even if it produced only flagged/absent scenes.
    Absence of a row for a month means it was never fetched (fetch it), NOT that the
    month has no data (which stays a documented data_gap, never fabricated).
    """
    out: set[str] = set()
    for r in existing_obs_rows or ():
        if r.get("reservoir_id") != reservoir_id:
            continue
        mo = (r.get("month") or (r.get("acquisition_time") or "")[:7]).strip()
        if mo:
            out.add(mo)
    return out


def assert_no_pre_2016(month_or_iso: str) -> None:
    """Guard: refuse any date before the SLSTR mission (Advisor: no pre-2016)."""
    year = int(month_or_iso[:4])
    if year < 2016:
        raise ValueError(
            f"pre-2016 date {month_or_iso!r} refused: Sentinel-3 SLSTR starts 2016 "
            "and this packet does NOT backfill pre-2016 (no air-temp-as-WST)")


def _flag_array(values):
    """Return uint16 SLSTR flags plus a validity mask.

    NetCDF decoders may promote an integer flag variable to float when a fill
    value is masked.  Bitwise operations then fail even though the finite values
    are valid flag words.  Invalid/fill pixels remain invalid (never silently
    treated as clear water).
    """
    import numpy as np
    raw = np.asarray(values)
    if np.issubdtype(raw.dtype, np.integer):
        return raw.astype(np.uint16, copy=False), np.ones(raw.shape, dtype=bool)
    valid = np.isfinite(raw)
    flags = np.where(valid, raw, 0).astype(np.uint16)
    return flags, valid


def clear_mask_from_flags(cloud_in, confidence_in, lst_exception):
    """Boolean CLEAR mask from the SLSTR L2 flags (True = usable clear pixel).

    A pixel is clear iff: no cloud bit set in ``cloud_in``; the confidence
    ``summary_cloud`` bit is not set; and the LST ``exception`` word is 0 (a valid
    retrieval). All three arrays are same-shape integer flag rasters.
    """
    import numpy as np
    cloud, cloud_valid = _flag_array(cloud_in)
    conf, conf_valid = _flag_array(confidence_in)
    exc, exc_valid = _flag_array(lst_exception)
    clear = (cloud_valid & conf_valid & exc_valid & (cloud == 0)
             & ((conf & CONF_SUMMARY_CLOUD) == 0) & (exc == 0))
    return clear.astype(bool)


def slstr_inland_water_mask(confidence_in):
    """Boolean mask of SLSTR-classified inland-water pixels (confidence bit 4).

    Intersecting the JRC/GSW water mask with this SLSTR per-pixel water
    classification restricts the WST retrieval to pixels BOTH references call
    water, sharply reducing 1 km shore mixed-pixel contamination (a large
    reservoir's shoreline otherwise pulls hot desert-land LST into the aggregate).
    """
    import numpy as np
    conf, valid = _flag_array(confidence_in)
    return valid & ((conf & CONF_INLAND_WATER) > 0)


def overpass_from_confidence(confidence_in, water_mask=None) -> str:
    """day|night for the acquisition from the SLSTR confidence ``day`` bit.

    Uses the majority day/night over the reservoir-water pixels (or the whole
    scene if no mask); a single SLSTR acquisition is one solar regime over a
    reservoir-sized AOI. Retained explicitly (thermal differs day vs night).
    """
    import numpy as np
    conf, valid = _flag_array(confidence_in)
    if water_mask is not None:
        m = np.asarray(water_mask).astype(bool)
        if m.any():
            conf = conf[m]
            valid = valid[m]
    if conf.size == 0 or not valid.any():
        return OVERPASS_DAY
    day_frac = float(((conf[valid] & CONF_DAY) > 0).mean())
    return OVERPASS_DAY if day_frac >= 0.5 else OVERPASS_NIGHT


def build_odata_filter(lon: float, lat: float, start_iso: str, end_iso: str) -> str:
    """OData $filter for SL_2_LST products intersecting a point in a time window.

    ``start_iso``/``end_iso`` are ISO-8601 instants (inclusive-exclusive on
    ContentDate/Start). The point is a representative interior point of the
    reservoir AOI (SLSTR swaths are ~1400 km wide, so a single interior point
    reliably selects every acquisition covering the reservoir).
    """
    return (f"Collection/Name eq '{COLLECTION}' and contains(Name,'SL_2_LST') "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;"
            f"POINT({lon} {lat})') "
            f"and ContentDate/Start gt {start_iso} "
            f"and ContentDate/Start lt {end_iso}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ===========================================================================
# 2. netCDF read + per-acquisition aggregation (GEE-free; the tested heart).
# ===========================================================================
@dataclass(frozen=True)
class SLSTRScene:
    """Decoded SLSTR L2 LST scene arrays over a reservoir AOI subset."""
    lst_c: object              # per-pixel LST in degC (NaN where no retrieval)
    lst_uncertainty_k: object  # per-pixel LST 1-sigma (K); NaN where absent
    lat: object
    lon: object
    cloud_in: object
    confidence_in: object
    exception: object


def read_slstr_lst(sen3_dir: Path):
    """Read a SLSTR L2 LST .SEN3 directory into an ``SLSTRScene`` (degC LST).

    Reads ``LST_in.nc`` (LST K, LST_uncertainty K, exception), ``geodetic_in.nc``
    (latitude_in/longitude_in), ``flags_in.nc`` (cloud_in, confidence_in). LST is
    Kelvin -> degC here (the single home of the SLSTR thermal unit conversion).
    """
    import numpy as np
    import xarray as xr
    sen3_dir = Path(sen3_dir)
    lst = xr.open_dataset(sen3_dir / "LST_in.nc", decode_times=False)
    geo = xr.open_dataset(sen3_dir / "geodetic_in.nc", decode_times=False)
    flg = xr.open_dataset(sen3_dir / "flags_in.nc", decode_times=False)
    try:
        lst_k = lst["LST"].values.astype("float64")
        unc = (lst["LST_uncertainty"].values.astype("float64")
               if "LST_uncertainty" in lst else np.full_like(lst_k, np.nan))
        exc = lst["exception"].values
        lat = geo["latitude_in"].values.astype("float64")
        lon = geo["longitude_in"].values.astype("float64")
        cloud = flg["cloud_in"].values
        conf = flg["confidence_in"].values
    finally:
        lst.close(); geo.close(); flg.close()
    lst_c = lst_k - 273.15                        # K -> degC (array; 0 K == 273.15 degC)
    return SLSTRScene(lst_c=lst_c, lst_uncertainty_k=unc, lat=lat, lon=lon,
                      cloud_in=cloud, confidence_in=conf, exception=exc)


def aggregate_scene(scene: SLSTRScene, water_mask, reservoir_water_pixels: int, *,
                    require_slstr_inland_water: bool = True):
    """Aggregate one SLSTR scene's valid-water-clear WST (degC) + mean uncertainty.

    ``water_mask`` is a same-shape boolean (True = JRC/GSW reservoir water within
    the AOI). When ``require_slstr_inland_water`` (default), the effective water
    mask is GSW-water AND the SLSTR per-pixel ``inland_water`` classification --
    both references must agree, which removes 1 km shore mixed pixels that
    otherwise pull hot desert-land LST into the aggregate. Clear is derived from
    the SLSTR cloud/confidence/exception flags. Returns
    (SceneAggregate, overpass, mean_uncertainty_c_or_None). Raises (never
    fabricates) when no valid-water-clear pixel remains.
    """
    import numpy as np
    water = np.asarray(water_mask).astype(bool)
    denom = reservoir_water_pixels
    if require_slstr_inland_water:
        water = water & slstr_inland_water_mask(scene.confidence_in)
        # the denominator is the intersection water-surface pixel count for THIS
        # acquisition (both references agree) -> valid_water_fraction is honest to
        # the actual retrievable water surface, not the full GSW polygon.
        denom = int(water.sum())
        if denom <= 0:
            raise ValueError("no GSW-and-SLSTR-inland water pixel -- scene ABSENT")
    clear = clear_mask_from_flags(scene.cloud_in, scene.confidence_in,
                                  scene.exception)
    agg = mask_and_aggregate(scene.lst_c, water, clear,
                             reservoir_water_pixels=denom)
    overpass = overpass_from_confidence(scene.confidence_in, water)
    # per-scene observation uncertainty: mean LST_uncertainty (K == degC step) over
    # the valid-water-clear pixels; None if the product carried no uncertainty.
    valid = water & clear & np.isfinite(scene.lst_c)
    unc = np.asarray(scene.lst_uncertainty_k, dtype="float64")
    uvals = unc[valid & np.isfinite(unc)]
    mean_unc = float(uvals.mean()) if uvals.size else None
    return agg, overpass, mean_unc


# ===========================================================================
# 3. GSW water mask sampled onto the SLSTR pixel grid (GEE fetch, gated).
# ===========================================================================
def gsw_water_mask_for_pixels(ee, lat, lon, bbox, gsw_occurrence_min: float):
    """Nearest-sample the JRC/GSW occurrence>=thr water mask onto SLSTR pixels.

    Fetches the GSW occurrence raster over the reservoir AOI from GEE at a coarse
    scale, then classifies each SLSTR pixel (its geodetic lat/lon) as water by
    nearest lookup into that grid. Pixels outside the AOI bbox are NOT water.
    Returns (water_mask boolean same-shape as lat, reservoir_water_pixels count of
    GSW-water cells in the AOI at the SLSTR footprint density).

    The reservoir_water_pixels denominator is the count of SLSTR pixels inside the
    AOI that fall on GSW water -- the honest per-acquisition water-surface
    denominator (comparable across acquisitions of the same reservoir).
    """
    import numpy as np
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    lon_min, lat_min, lon_max, lat_max = bbox
    in_aoi = ((lon >= lon_min) & (lon <= lon_max)
              & (lat >= lat_min) & (lat <= lat_max) & np.isfinite(lat)
              & np.isfinite(lon))

    # Sample GSW occurrence at every in-AOI SLSTR pixel via ee reduceRegions on a
    # FeatureCollection of points would be huge; instead pull the GSW occurrence
    # as a coarse numpy grid over the AOI and index into it (nearest).
    grid = _fetch_gsw_grid(ee, bbox)
    water = np.zeros(lat.shape, dtype=bool)
    ys, xs = np.where(in_aoi)
    if ys.size:
        occ = grid["occurrence"]
        gh, gw = occ.shape
        # map each pixel lon/lat to a grid cell (nearest)
        gi = np.clip(((lat_max - lat[ys, xs]) / (lat_max - lat_min) * gh).astype(int),
                     0, gh - 1)
        gj = np.clip(((lon[ys, xs] - lon_min) / (lon_max - lon_min) * gw).astype(int),
                     0, gw - 1)
        vals = occ[gi, gj]
        is_water = np.isfinite(vals) & (vals >= gsw_occurrence_min)
        water[ys[is_water], xs[is_water]] = True
    reservoir_water_pixels = int(water.sum())
    return water, reservoir_water_pixels


def _fetch_gsw_grid(ee, bbox, *, target_scale_m: int = SLSTR_NOMINAL_RES_M,
                    max_cells: int = 262144):
    """Fetch the JRC/GSW occurrence raster over the AOI as a coarse numpy grid (GEE).

    Reprojects GSW occurrence to ~SLSTR footprint resolution (default 1 km, the
    SLSTR thermal pixel size) and pulls it via ``sampleRectangle``. The grid scale
    is coarsened as needed so the sampled array stays under GEE's 262144-pixel
    ``sampleRectangle`` cap; a MAX-reduce over each coarse cell preserves any water
    occurrence within the cell (no water lost by coarsening).
    """
    import numpy as np
    lon_min, lat_min, lon_max, lat_max = bbox
    aoi = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max],
                                proj="EPSG:4326", geodesic=False)
    w_m = (lon_max - lon_min) * 111320.0 * max(0.1, float(np.cos(np.radians(
        (lat_min + lat_max) / 2.0))))
    h_m = (lat_max - lat_min) * 111320.0
    scale = int(target_scale_m)
    while (w_m / scale) * (h_m / scale) > max_cells:
        scale *= 2
    occ = ee.Image(GSW_ASSET).select("occurrence").unmask(0)
    occ_c = occ.reduceResolution(
        reducer=ee.Reducer.max(), maxPixels=4096).reproject(
        crs="EPSG:4326", scale=scale)
    rect = occ_c.clip(aoi).sampleRectangle(region=aoi, defaultValue=0)
    arr = np.array(_getinfo_retry(rect.get("occurrence")), dtype="float64")
    return {"occurrence": arr, "scale_m": scale}


def _getinfo_retry(obj, *, attempts: int = 5, base_delay: float = 8.0):
    """getInfo() with backoff on transient GEE rate limits (mirror Landsat provider)."""
    last = None
    for i in range(attempts):
        try:
            return obj.getInfo()
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            transient = ("too many" in msg or "concurrent" in msg
                         or "rate limit" in msg or "429" in msg
                         or "timed out" in msg or "timeout" in msg
                         or "quota" in msg)
            if not transient or i == attempts - 1:
                raise
            last = e
            time.sleep(base_delay * (2 ** i))
    raise last  # pragma: no cover


# ===========================================================================
# 4. CDSE OAuth token (from ~/.netrc; NEVER logged) + catalogue + download.
# ===========================================================================
class CDSEClient:
    """CDSE access: OAuth token from ~/.netrc, catalogue query, atomic download.

    The password is read from ~/.netrc (machine identity.dataspace.copernicus.eu)
    and NEVER printed/logged; the bearer token is held in memory only and refreshed
    on 401. Downloads are atomic (to .part, size-checked, checksummed, renamed),
    bounded (per-call byte cap), and retried with backoff.
    """

    def __init__(self, *, timeout: int = 300, max_bytes: int = 500 * 1024 * 1024):
        self._token = None
        self._timeout = timeout
        self._max_bytes = max_bytes
        self._session = None

    def _requests(self):
        import requests
        if self._session is None:
            self._session = requests.Session()
        return self._session

    def _creds(self):
        import netrc
        auth = netrc.netrc().authenticators(_IDENTITY_HOST)
        if not auth or not auth[0] or not auth[2]:
            raise RuntimeError(
                f"no CDSE credentials in ~/.netrc for machine {_IDENTITY_HOST}")
        return auth[0], auth[2]           # (login, password) -- NEVER logged

    def token(self, *, force: bool = False) -> str:
        if self._token and not force:
            return self._token
        user, pw = self._creds()
        r = self._requests().post(
            _TOKEN_URL,
            data={"grant_type": "password", "username": user, "password": pw,
                  "client_id": _CLIENT_ID},
            timeout=60)
        if r.status_code != 200:
            # NEVER echo the body (may contain sensitive detail); status only.
            raise RuntimeError(f"CDSE token request failed: HTTP {r.status_code}")
        tok = r.json().get("access_token")
        if not tok:
            raise RuntimeError("CDSE token response had no access_token")
        self._token = tok
        return tok

    def search(self, lon: float, lat: float, start_iso: str, end_iso: str, *,
               top: int = 200) -> list[dict]:
        """Catalogue query (public; no auth) -> list of product dicts (with attrs)."""
        flt = build_odata_filter(lon, lat, start_iso, end_iso)
        out: list[dict] = []
        params = {"$filter": flt, "$top": top, "$expand": "Attributes",
                  "$orderby": "ContentDate/Start"}
        url = _CATALOGUE_URL
        for _page in range(20):           # bounded paging
            r = self._requests().get(url, params=params, timeout=90)
            r.raise_for_status()
            body = r.json()
            out.extend(body.get("value", []))
            nxt = body.get("@odata.nextLink")
            if not nxt:
                break
            url, params = nxt, None
        return out

    def download(self, product_id: str, dest: Path, *, expect_bytes: int | None = None,
                 retries: int = 4, backoff_s: float = 5.0) -> str:
        """ATOMIC bounded download of a product zip by id (bearer, follow redirect).

        Streams to ``dest.part`` re-attaching the bearer across the CDSE
        catalogue->download host redirect (requests drops Authorization on a
        cross-host redirect), enforces the byte cap, fsyncs, then atomically
        renames. Returns the sha256. Rejects a partial/oversize download.
        """
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{_CATALOGUE_URL}({product_id})/$value"
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                self._stream_atomic(url, dest, expect_bytes)
                return sha256_file(dest)
            except Exception as e:        # noqa: BLE001  (bounded retry)
                last_err = e
                if "401" in str(e):        # token expired -> refresh once
                    self.token(force=True)
                if attempt == retries:
                    raise
                time.sleep(backoff_s * attempt)
        raise RuntimeError(f"download failed: {last_err}")  # pragma: no cover

    def _stream_atomic(self, url: str, dest: Path, expect_bytes: int | None) -> None:
        sess = self._requests()
        tok = self.token()
        headers = {"Authorization": f"Bearer {tok}"}
        cur = url
        for _hop in range(6):             # manual redirect w/ bearer re-attach
            r = sess.get(cur, headers=headers, stream=True,
                         allow_redirects=False, timeout=self._timeout)
            if r.status_code in (301, 302, 303, 307, 308):
                cur = r.headers["Location"]
                r.close()
                continue
            if r.status_code == 401:
                r.close()
                raise RuntimeError("CDSE download HTTP 401 (token refresh needed)")
            if r.status_code != 200:
                r.close()
                raise RuntimeError(f"CDSE download HTTP {r.status_code}")
            part = dest.with_suffix(dest.suffix + ".part")
            if part.exists():
                part.unlink()
            n = 0
            with part.open("wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    if not chunk:
                        continue
                    n += len(chunk)
                    if n > self._max_bytes:
                        fh.close(); part.unlink(missing_ok=True); r.close()
                        raise RuntimeError(
                            f"download exceeded cap {self._max_bytes} bytes")
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            r.close()
            if expect_bytes is not None and abs(n - expect_bytes) > max(
                    65536, int(0.02 * expect_bytes)):
                part.unlink(missing_ok=True)
                raise RuntimeError(
                    f"incomplete download: {n} bytes vs expected ~{expect_bytes}")
            part.replace(dest)
            return
        raise RuntimeError("too many redirects on CDSE download")  # pragma: no cover


def extract_sen3(zip_path: Path, out_dir: Path) -> Path:
    """Extract a SLSTR product zip; return the .SEN3 directory path."""
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        sen3 = None
        for nm in names:
            top = nm.split("/", 1)[0]
            if top.endswith(".SEN3"):
                sen3 = top
                break
        if sen3 is None:
            raise RuntimeError(f"no .SEN3 dir in {zip_path.name}")
        zf.extractall(out_dir)
    return out_dir / sen3


# ===========================================================================
# 5. The provider (mirrors LandsatWSTProvider surface; CDSE + GEE gated).
# ===========================================================================
@dataclass
class Sentinel3WSTProvider(WSTProvider):
    """Sentinel-3 SLSTR L2 LST -> reservoir WST provider (CDSE direct source)."""
    dataset_id: str = DATASET_ID
    dataset_version: str = ""          # baseline collection from the granule
    provider: str = PROVIDER
    source_class: str = SOURCE_CLASS
    gsw_occurrence_min: float = GSW_OCCURRENCE_MIN
    max_per_month: int = 6             # bounded ingest: N clear acqs/month/reservoir
    max_scene_cloud_cover: float = 60.0  # pre-filter catalogue by scene cloudCover
    work_dir: Path = field(default_factory=lambda: Path("/tmp/inwo_s3_slstr"))
    keep_downloads: bool = False
    _client: CDSEClient | None = field(default=None, repr=False)
    _ee: object | None = field(default=None, repr=False)

    def _cdse(self) -> CDSEClient:
        if self._client is None:
            self._client = CDSEClient()
        return self._client

    def endpoint_bounds(self) -> tuple[str, str, int]:
        """VERIFIED first/last SL_2_LST month over the Nile domain (from CDSE).

        Queries the catalogue for the earliest and latest SL_2_LST acquisition over
        a representative Nile point. Count is opt-in / -1 (never fabricated).
        """
        client = self._cdse()
        lon, lat = 31.8, 22.3            # Lake Nasser interior point
        firsts = client.search(lon, lat, "2016-01-01T00:00:00.000Z",
                               "2016-12-31T00:00:00.000Z", top=1)
        now = datetime.now(timezone.utc)
        recent_start = f"{now.year:04d}-01-01T00:00:00.000Z"
        lasts = client.search(lon, lat, recent_start,
                              now.strftime("%Y-%m-%dT00:00:00.000Z"), top=200)
        first = (acquisition_time_from_name(firsts[0]["Name"])[:7]
                 if firsts else MISSION_FIRST_MONTH)
        last = (acquisition_time_from_name(sorted(
            lasts, key=lambda p: p["Name"])[-1]["Name"])[:7]
            if lasts else now.strftime("%Y-%m"))
        return first, last, -1

    def _select_products(self, products: list[dict]) -> list[dict]:
        """Bounded, representative selection: cap per month, prefer low cloud +
        both day and night, drop pre-2016."""
        by_month: dict[str, list[dict]] = {}
        for p in products:
            name = p["Name"]
            try:
                acq = acquisition_time_from_name(name)
                assert_no_pre_2016(acq)
            except ValueError:
                continue
            attrs = {a["Name"]: a.get("Value") for a in p.get("Attributes", [])}
            cc = attrs.get("cloudCover")
            if cc is not None and float(cc) > self.max_scene_cloud_cover:
                continue
            p["_acq"] = acq
            p["_cloud"] = float(cc) if cc is not None else 100.0
            p["_orbit"] = attrs.get("orbitDirection") or ""
            by_month.setdefault(acq[:7], []).append(p)
        chosen: list[dict] = []
        for mo, items in by_month.items():
            items.sort(key=lambda q: q["_cloud"])   # clearest first
            # diversify orbit direction (proxy for day/night geometry) if possible
            asc = [q for q in items if q["_orbit"] == "ASCENDING"]
            desc = [q for q in items if q["_orbit"] == "DESCENDING"]
            pick: list[dict] = []
            i = j = 0
            while len(pick) < self.max_per_month and (i < len(desc) or j < len(asc)):
                if i < len(desc):
                    pick.append(desc[i]); i += 1
                if len(pick) < self.max_per_month and j < len(asc):
                    pick.append(asc[j]); j += 1
            if not pick:
                pick = items[: self.max_per_month]
            chosen.extend(pick)
        return chosen

    def _ingest_product(self, ee, client, reservoir_id: str, bbox, p: dict,
                        work: Path) -> WSTObservation | None:
        """Download+read+aggregate ONE catalogue product -> a WSTObservation | None.

        Returns None (no row, no fabrication) when the scene has no GSW-and-SLSTR
        water pixel or no valid-water-clear retrieval. Cleans up the downloaded zip
        + extraction dir unless ``keep_downloads``.
        """
        name = p["Name"]
        pid = p["Id"]
        expect = int(p.get("ContentLength") or 0) or None
        zip_path = work / f"{pid}.zip"
        try:
            client.download(pid, zip_path, expect_bytes=expect)
            sen3 = extract_sen3(zip_path, work / pid)
            scene = read_slstr_lst(sen3)
            water, n_water = gsw_water_mask_for_pixels(
                ee, scene.lat, scene.lon, bbox, self.gsw_occurrence_min)
            if n_water <= 0:
                return None
            agg, overpass, mean_unc = aggregate_scene(scene, water, n_water)
        except ValueError:
            return None                    # scene ABSENT over water (no row)
        finally:
            if not self.keep_downloads:
                _cleanup(work / pid, zip_path)
        flag = quality_flag_for(agg.valid_water_fraction, self.min_water_fraction)
        version = parse_product_version(name)
        return WSTObservation(
            reservoir_id=reservoir_id, sensor=sensor_from_name(name),
            product_id=self.dataset_id, product_version=version,
            acquisition_time=acquisition_time_from_name(name),
            overpass=overpass,
            valid_water_fraction=float(agg.valid_water_fraction),
            cloud_fraction=float(agg.cloud_fraction), quality_flags=flag,
            spatial_aggregation_method=SPATIAL_AGG_METHOD,
            wst_mean_c=float(agg.wst_mean_c),
            wst_median_c=float(agg.wst_median_c),
            wst_std_c=float(agg.wst_std_c),
            n_valid_pixels=int(agg.n_valid), provider=self.provider,
            scene_id=name, observation_uncertainty_c=mean_unc,
            month=month_key(datetime.fromisoformat(
                acquisition_time_from_name(name).replace("Z", "+00:00"))))

    def observe_month(self, reservoir_id: str, bbox, month: str
                      ) -> list[WSTObservation]:
        """Per-acquisition reservoir-water WST for ONE month 'YYYY-MM' (CDSE + GEE).

        The RESUMABLE ingest unit: discovers SL_2_LST products intersecting the
        reservoir AOI in this single month, bounded-selects a representative set
        (<= max_per_month, low-cloud, day+night), downloads+reads+aggregates each.
        Scenes with no valid-water-clear pixel yield NO row (no fabrication). Never
        pre-2016. A caller iterates months and can SKIP already-ingested ones, so a
        crash mid-record loses at most the in-flight month.
        """
        assert_no_pre_2016(month)
        ee = self._init()
        client = self._cdse()
        lon_min, lat_min, lon_max, lat_max = bbox
        clon = (lon_min + lon_max) / 2.0
        clat = (lat_min + lat_max) / 2.0
        start_iso = f"{month}-01T00:00:00.000Z"
        end_iso = f"{month_exclusive_end(month)}T00:00:00.000Z"

        products = client.search(clon, clat, start_iso, end_iso)
        chosen = self._select_products(products)

        work = Path(self.work_dir) / reservoir_id
        work.mkdir(parents=True, exist_ok=True)
        obs: list[WSTObservation] = []
        for p in chosen:
            o = self._ingest_product(ee, client, reservoir_id, bbox, p, work)
            if o is not None:
                obs.append(o)
        obs.sort(key=lambda o: (o.acquisition_time, o.sensor))
        return obs

    def observe_reservoir(self, reservoir_id: str, bbox, start: str, end: str, *,
                          skip_months: set[str] | None = None,
                          on_month=None) -> list[WSTObservation]:
        """Per-acquisition reservoir-water WST over [start,end] (CDSE + GEE).

        RESUMABLE + IDEMPOTENT full-record driver: enumerates every calendar month
        in [start,end] and calls ``observe_month`` on each, SKIPPING any month in
        ``skip_months`` (e.g. months already present in the committed CSV) so a
        re-run only fetches the missing tail (bounded download budget). ``on_month``,
        if given, is called ``on_month(month, month_obs)`` after each month so the
        caller can persist incrementally (checkpoint). Scenes with no valid-water
        -clear pixel yield NO row (no fabrication). Never ingests pre-2016.
        """
        assert_no_pre_2016(start)
        skip = set(skip_months or ())
        obs: list[WSTObservation] = []
        for month in enumerate_expected_months(start, end):
            if month in skip:
                continue
            month_obs = self.observe_month(reservoir_id, bbox, month)
            obs.extend(month_obs)
            if on_month is not None:
                on_month(month, month_obs)
        obs.sort(key=lambda o: (o.acquisition_time, o.sensor))
        return obs


def _cleanup(*paths) -> None:
    import shutil
    for p in paths:
        p = Path(p)
        try:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()
        except OSError:
            pass
