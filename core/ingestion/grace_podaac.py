"""Authoritative PO.DAAC GRACE/GRACE-FO mascon adapter (INWO-GRACE-RASTER-001a).

DIRECT PO.DAAC source (via ``earthaccess`` + ``~/.netrc``) for the JPL RL06.3Mv04
mascon products. This is the PRODUCTION source; the GEE mirror
(``core.ingestion.grace.GraceProvider``) is a legacy fallback ONLY and MUST NOT
set the authoritative record endpoint (it stalls at 2024-09).

Two products are ingested, both fully traceable, but **CRI is PRIMARY**
(SCI-GRACE-RASTER-001):

  * PRIMARY (default): ``TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4``
        internal product id ``grace_jpl_rl063m04_cri``,
        ``coastline_resolution_improvement = True``.
  * COMPARISON (expert): ``TELLUS_GRAC-GRFO_MASCON_GRID_RL06.3_V4``
        internal product id ``grace_jpl_rl063m04_standard``,
        ``coastline_resolution_improvement = False``.

Scientific integrity (binding):
  - The variable is TWSA = **Total Water Storage Anomaly**
    (``lwe_thickness``), ``source_class = SATELLITE_RETRIEVAL``, unit
    **cm equivalent water thickness**. NEVER groundwater / reservoir / surface
    water storage.
  - The anomaly baseline is the JPL **2004.0-2009.999 time-mean** (read from the
    NetCDF ``time_mean_removed`` attribute; NOT re-derived, NOT re-baselined).
  - CRI is a coastal **leakage correction**, NOT spatial downscaling or
    higher-resolution GRACE. ``display_grid_degrees = 0.5`` and
    ``effective_support_degrees ~= 3.0`` are DISTINCT and recorded separately.
  - Native 0.5deg grid + source ``mascon_ID`` are preserved verbatim. No
    interpolation / smoothing / sharpening / resampling of EITHER product
    (nearest only, elsewhere). The standard product is NEVER recreated by
    transforming CRI -- both are read independently from their own granule.
  - Missing months stay ABSENT (no raster, recorded in availability). Provider
    ``uncertainty`` (cm) is carried as-is (both variants publish it); never
    fabricated.

The pure-python parts here (product config, month keys, lon/lat orientation,
Africa clipping window, checksum) import NO earthaccess/xarray and are unit-tested
offline. Only :func:`ensure_granule` touches the network (earthaccess) and is
gated to skip when offline / credential-less.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

# ---------------------------------------------------------------------------
# Ratified scientific constants (do NOT re-derive from today's date).
# ---------------------------------------------------------------------------
VARIABLE = "lwe_thickness"                      # TWSA short name
TWSA_LONG = "Total Water Storage Anomaly"
UNIT = "cm_ewh"                                 # cm equivalent water thickness
SOURCE_CLASS = "SATELLITE_RETRIEVAL"            # NEVER groundwater
PROVIDER = "JPL"                                # issuing centre (PO.DAAC archive)
SOURCE_ARCHIVE = "PO.DAAC"
# Effective mascon support ~3deg; the display grid is a SEPARATE 0.5deg field.
DISPLAY_GRID_DEG = 0.5
EFFECTIVE_SUPPORT_DEG = 3.0
SPATIAL_SUPPORT = "mascon"
# The ratified anomaly baseline; ALSO verified against the NetCDF
# ``time_mean_removed`` attribute at ingest (do NOT re-baseline).
BASELINE_PERIOD = "2004-01/2009-12"
BASELINE_ATTR_EXPECTED = "2004.000 to 2009.999"

# Continental Africa clip window (lon_min, lat_min, lon_max, lat_max),
# EPSG:4326. Hapi is an all-Africa platform, so the GRACE TWSA raster covers
# the whole continent (incl. Madagascar) rather than only the Nile basin.
# Padded to whole 0.5deg cells. Longitude is expressed in the -180..180 frame
# we store; the 0-360 source frame is handled at read time. The GRACE mascons
# are global, so this is purely a wider (not resampled) window.
AFRICA_CLIP_BBOX = (-20.0, -38.0, 55.0, 40.0)
# Back-compat alias; historical callers/tests referenced NILE_CLIP_BBOX.
NILE_CLIP_BBOX = AFRICA_CLIP_BBOX


@dataclass(frozen=True)
class GraceProduct:
    """One PO.DAAC mascon product identity (the binding product-identity block).

    Every backend output MUST carry these fields so switching products is never
    ambiguous.
    """
    internal_id: str                 # grace_jpl_rl063m04_cri / _standard
    collection_id: str               # PO.DAAC ShortName
    coastline_resolution_improvement: bool
    is_primary: bool
    product_version: str = "v3.0"           # from the NetCDF product_version attr
    processing_version: str = "RL06.3Mv04"  # RL / mascon release
    baseline_period: str = BASELINE_PERIOD
    unit: str = UNIT
    source_class: str = SOURCE_CLASS
    dataset_version: str = ""        # DB dataset_version stamp (defaults to internal_id)

    def identity(self) -> dict:
        """The self-identifying product block stamped on every artifact."""
        return {
            "internal_product_id": self.internal_id,
            "collection_id": self.collection_id,
            "coastline_resolution_improvement": bool(self.coastline_resolution_improvement),
            "product_version": self.product_version,
            "processing_version": self.processing_version,
            "baseline_period": self.baseline_period,
            "unit": self.unit,
            "source_class": self.source_class,
            "source_archive": SOURCE_ARCHIVE,
            "is_primary": bool(self.is_primary),
        }

    @property
    def stamp_version(self) -> str:
        return self.dataset_version or self.internal_id


# The two ratified products. CRI is PRIMARY (default), standard is comparison.
CRI = GraceProduct(
    internal_id="grace_jpl_rl063m04_cri",
    collection_id="TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4",
    coastline_resolution_improvement=True,
    is_primary=True,
    dataset_version="grace_jpl_rl063m04_cri",
)
STANDARD = GraceProduct(
    internal_id="grace_jpl_rl063m04_standard",
    collection_id="TELLUS_GRAC-GRFO_MASCON_GRID_RL06.3_V4",
    coastline_resolution_improvement=False,
    is_primary=False,
    dataset_version="grace_jpl_rl063m04_standard",
)
PRODUCTS = {CRI.internal_id: CRI, STANDARD.internal_id: STANDARD}
PRIMARY_PRODUCT = CRI


def product_by_id(internal_id: str) -> GraceProduct:
    try:
        return PRODUCTS[internal_id]
    except KeyError:
        raise ValueError(f"unknown GRACE product id {internal_id!r}; "
                         f"known: {sorted(PRODUCTS)}")


# ---------------------------------------------------------------------------
# Durable source layout (raw granule gitignored; manifest committed).
# ---------------------------------------------------------------------------
def source_root(root: Path) -> Path:
    return Path(root) / "data" / "grace" / "source"


def granule_path(root: Path, product: GraceProduct, filename: str) -> Path:
    return source_root(root) / product.internal_id / filename


def manifest_path(root: Path, product: GraceProduct) -> Path:
    """The RICH committed manifest (source snapshot + raster refs + product id)."""
    return source_root(root) / f"{product.internal_id}.manifest.json"


def snapshot_sidecar_path(root: Path, product: GraceProduct) -> Path:
    """The small source-snapshot sidecar ensure_granule reads for idempotency.

    Kept SEPARATE from the rich manifest (which write_manifest owns) so the two
    formats never collide on one path.
    """
    return source_root(root) / f"{product.internal_id}.snapshot.json"


def sha256_file(path: Path, _bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(_bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Month keys / gap helpers (pure; mirror core.ingestion.grace conventions).
# ---------------------------------------------------------------------------
def month_key(ts: datetime) -> str:
    return f"{ts.year:04d}-{ts.month:02d}"


def enumerate_expected_months(start: str, end: str) -> list[str]:
    sy, sm = (int(x) for x in start.split("-"))
    ey, em = (int(x) for x in end.split("-"))
    out, y, m = [], sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def find_missing_months(present: Iterable[str], start: str, end: str) -> list[str]:
    have = set(present)
    return [m for m in enumerate_expected_months(start, end) if m not in have]


def _next_month(month: str) -> str:
    y, m = (int(x) for x in month.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{ny:04d}-{nm:02d}"


def contiguous_gaps(missing: list[str]) -> list[tuple[str, str]]:
    ms = sorted(set(missing))
    if not ms:
        return []
    runs, run_start, prev = [], ms[0], ms[0]
    for m in ms[1:]:
        if _next_month(prev) == m:
            prev = m
            continue
        runs.append((run_start, prev))
        run_start = prev = m
    runs.append((run_start, prev))
    return runs


def gap_reason(gap_start: str, gap_end: str) -> str:
    if gap_start <= "2018-05" and gap_end >= "2017-07":
        span = len(enumerate_expected_months(gap_start, gap_end))
        if span >= 6:
            return "grace_to_gracefo_transition_gap_2017_2018"
    return "grace_monthly_dropout_no_solution"


# ---------------------------------------------------------------------------
# Longitude convention + Africa clip (pure; 0-360 <-> -180..180).
# ---------------------------------------------------------------------------
def to_180(lon: float) -> float:
    """Fold a 0-360 longitude into the -180..180 frame."""
    return lon - 360.0 if lon > 180.0 else lon


def clip_indices(lat_asc, lon_0360, bbox=NILE_CLIP_BBOX):
    """Row/col index arrays selecting the Africa clip from a global 0.5deg grid.

    ``lat_asc`` is the ascending source latitude (S->N); ``lon_0360`` is the
    0-360 source longitude. Returns (lat_sel_bool, lon_sel_bool) so the caller
    can index the native grid WITHOUT interpolation. The Nile lies wholly in the
    eastern hemisphere (~22..40E), so no dateline wrap is needed, but we fold to
    -180..180 defensively.
    """
    import numpy as np
    lon_min, lat_min, lon_max, lat_max = bbox
    lat = np.asarray(lat_asc, dtype="float64")
    lon180 = np.array([to_180(float(x)) for x in np.asarray(lon_0360)], dtype="float64")
    lat_sel = (lat >= lat_min) & (lat <= lat_max)
    lon_sel = (lon180 >= lon_min) & (lon180 <= lon_max)
    return lat_sel, lon_sel


# ---------------------------------------------------------------------------
# Network: earthaccess granule discovery + ATOMIC verified download (gated).
# ---------------------------------------------------------------------------
def _earthaccess():
    import earthaccess  # lazy import keeps the module offline-importable
    return earthaccess


def login():
    """Authenticate via ~/.netrc (machine urs.earthdata.nasa.gov). No creds logged."""
    ea = _earthaccess()
    auth = ea.login(strategy="netrc")
    if not getattr(auth, "authenticated", False):
        raise RuntimeError("earthaccess netrc login failed (no ~/.netrc creds?)")
    return auth


def discover_granule(product: GraceProduct) -> dict:
    """Locate the single mascon granule for ``product`` (metadata only).

    The RL06.3Mv04 mascon products publish ONE NetCDF granule covering the whole
    record. Returns {filename, url, size_bytes, granule}. NO pixels downloaded.
    """
    ea = _earthaccess()
    results = ea.search_data(short_name=product.collection_id, count=10)
    if not results:
        raise RuntimeError(f"no granules for {product.collection_id}")
    # Prefer the .nc granule with the largest span (the single record file).
    g = results[0]
    links = [u for u in g.data_links() if u.endswith(".nc")]
    if not links:
        raise RuntimeError(f"granule for {product.collection_id} has no .nc link")
    url = links[0]
    fname = url.rsplit("/", 1)[-1]
    return {
        "filename": fname,
        "url": url,
        "size_bytes": _granule_size_bytes(g),
        "source_time": _granule_source_time(g),
        "granule": g,
    }


def _granule_umm(granule) -> dict:
    value = getattr(granule, "umm", None)
    if callable(value):
        value = value()
    if not isinstance(value, dict):
        try:
            value = granule.get("umm")
        except (AttributeError, TypeError):
            value = None
    return value if isinstance(value, dict) else {}


def _granule_size_bytes(granule) -> int | None:
    """Read UMM size first; call the legacy earthaccess method only as fallback."""
    archive = (
        _granule_umm(granule)
        .get("DataGranule", {})
        .get("ArchiveAndDistributionInformation", [])
    )
    factors = {
        "BYTES": 1,
        "KB": 1024,
        "KILOBYTES": 1024,
        "MB": 1024 * 1024,
        "MEGABYTES": 1024 * 1024,
        "GB": 1024 * 1024 * 1024,
        "GIGABYTES": 1024 * 1024 * 1024,
    }
    for item in archive if isinstance(archive, list) else ():
        try:
            size_in_bytes = item.get("SizeInBytes") if isinstance(item, dict) else None
            if size_in_bytes is not None:
                computed = int(size_in_bytes)
            else:
                size = float(item["Size"])
                factor = factors[str(item.get("SizeUnit") or "MB").upper()]
                computed = int(size * factor)
        except (KeyError, TypeError, ValueError):
            continue
        # Provider UMM occasionally misdeclares the unit (observed: a 45.8 MB
        # granule advertised as Size~87 at bytes scale). A mascon NetCDF is
        # never that small -- treat the value as unknown rather than failing
        # download verification against nonsense.
        if computed >= 4096:
            return computed
    value = getattr(granule, "size", None)
    try:
        size_mb = value() if callable(value) else value
        computed = int(float(size_mb) * 1024 * 1024) if size_mb is not None else None
    except (TypeError, ValueError):
        return None
    return computed if computed is None or computed >= 4096 else None


def _granule_source_time(granule) -> str | None:
    """Return a provider metadata timestamp without inventing one."""
    umm = _granule_umm(granule)
    provider_dates = umm.get("ProviderDates") or []
    dated = sorted(
        str(item.get("Date"))
        for item in provider_dates
        if isinstance(item, dict) and item.get("Date")
    )
    if dated:
        return dated[-1]
    temporal = umm.get("TemporalExtent") or {}
    value = (
        (temporal.get("RangeDateTime") or {}).get("EndingDateTime")
        if isinstance(temporal, dict)
        else None
    )
    return str(value) if value else None


def ensure_granule(root: Path, product: GraceProduct, *, retries: int = 3,
                   backoff_s: float = 4.0, force: bool = False) -> dict:
    """Idempotently ensure a verified local snapshot of ``product``'s granule.

    Behaviour:
      * Discover the authoritative granule via earthaccess.
      * If a committed manifest + the local file already match the discovered
        filename AND the local file's checksum matches the manifest, this is a
        NO-OP (idempotent rerun) unless ``force``.
      * Otherwise download ATOMICALLY (to ``*.part``, fsync, then rename), verify
        the byte size (when the provider reports one) and record the sha256.
      * A partial / size-mismatched download is REJECTED (the ``*.part`` is
        removed) and never promoted.
      * A CHANGED checksum for the SAME filename (provider reprocessing) is
        surfaced via ``superseded`` so the caller can version it; the previous
        manifest is preserved under ``superseded_manifest``.

    Returns a dict describing the local snapshot (path, checksum, size, month
    span, baseline attr, product identity). Reads NetCDF metadata to record the
    max month FROM THE FILE (never from today's date). Bounded retry/backoff on
    transient network failures. NO credentials in the returned dict or logs.
    """
    root = Path(root)
    login()
    info = discover_granule(product)
    dest = granule_path(root, product, info["filename"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    spath = snapshot_sidecar_path(root, product)
    prev_manifest = json.loads(spath.read_text()) if spath.exists() else None

    need_download = force or not dest.exists()
    if not need_download and prev_manifest and prev_manifest.get("filename") == info["filename"]:
        # verify the local copy still matches the recorded checksum
        local_cks = sha256_file(dest)
        if local_cks == prev_manifest.get("sha256"):
            meta = read_netcdf_metadata(dest, product)
            snap = _snapshot(root, product, dest, local_cks, info, meta,
                             prev_manifest=prev_manifest, downloaded=False,
                             superseded=False)
            _write_sidecar(spath, snap)
            return snap
        need_download = True  # checksum drift -> re-fetch

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            _atomic_download(info["granule"], dest, info.get("size_bytes"))
            break
        except Exception as e:  # noqa: BLE001  (bounded retry on transient errors)
            last_err = e
            if attempt == retries:
                raise
            time.sleep(backoff_s * attempt)
    else:  # pragma: no cover
        raise RuntimeError(f"download failed after {retries} attempts: {last_err}")

    cks = sha256_file(dest)
    meta = read_netcdf_metadata(dest, product)
    superseded = bool(prev_manifest and prev_manifest.get("filename") == info["filename"]
                      and prev_manifest.get("sha256") not in (None, cks))
    snap = _snapshot(root, product, dest, cks, info, meta,
                     prev_manifest=prev_manifest, downloaded=True,
                     superseded=superseded)
    _write_sidecar(spath, snap)
    return snap


def _write_sidecar(spath: Path, snap: dict) -> None:
    """Persist the small source-snapshot sidecar for idempotency (top-level keys).

    Records only the source-file identity + record span + product identity (no
    credentials, no paths beyond the repo-relative granule). Read back by
    ensure_granule on the next run to short-circuit an unchanged download.
    """
    sidecar = {
        "internal_product_id": snap["internal_product_id"],
        "collection_id": snap["collection_id"],
        "filename": snap["filename"],
        "sha256": snap["sha256"],
        "size_bytes": snap["size_bytes"],
        "first_month": snap["first_month"],
        "last_month": snap["last_month"],
        "n_observed": snap["n_observed"],
        "baseline_attr": snap["baseline_attr"],
        "product_version": snap["product_version"],
        "product_identity": snap["product_identity"],
    }
    spath.parent.mkdir(parents=True, exist_ok=True)
    spath.write_text(json.dumps(sidecar, indent=2))


def _atomic_download(granule, dest: Path, expect_bytes: int | None) -> None:
    """Download to ``dest.part``, verify size, fsync, then atomically rename."""
    ea = _earthaccess()
    tmpdir = dest.parent / "_dl"
    tmpdir.mkdir(parents=True, exist_ok=True)
    got = ea.download([granule], local_path=str(tmpdir))
    src = Path(got[0]) if got else None
    if src is None or not src.exists():
        raise RuntimeError("earthaccess.download returned no file")
    size = src.stat().st_size
    if expect_bytes is not None and abs(size - expect_bytes) > max(4096, int(0.01 * expect_bytes)):
        src.unlink(missing_ok=True)
        raise RuntimeError(
            f"incomplete download: {size} bytes vs expected ~{expect_bytes}")
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    src.replace(part)
    with part.open("rb") as fh:
        os.fsync(fh.fileno())
    part.replace(dest)
    try:
        tmpdir.rmdir()
    except OSError:
        pass


def _snapshot(root, product, dest, cks, info, meta, *, prev_manifest,
              downloaded, superseded) -> dict:
    return {
        "internal_product_id": product.internal_id,
        "collection_id": product.collection_id,
        "coastline_resolution_improvement": product.coastline_resolution_improvement,
        "filename": info["filename"],
        "path": str(Path(dest).relative_to(root)),
        "sha256": cks,
        "size_bytes": Path(dest).stat().st_size,
        "url": info["url"],
        "downloaded": downloaded,
        "superseded": superseded,
        "superseded_manifest": prev_manifest if superseded else None,
        **meta,
        "product_identity": product.identity(),
    }


# ---------------------------------------------------------------------------
# NetCDF metadata + array reads (xarray/netCDF4; verified local snapshot only).
# ---------------------------------------------------------------------------
def read_netcdf_metadata(path: Path, product: GraceProduct) -> dict:
    """Read record-level metadata FROM THE FILE (never today's date).

    Records the observed months, the max/min month, the missing months (from the
    ``months_missing`` attr AND the time gaps), and verifies the baseline
    ``time_mean_removed`` attribute matches the ratified window (loud on drift).
    """
    import numpy as np
    import xarray as xr

    with xr.open_dataset(path, decode_times=True) as ds:
        times = [datetime.utcfromtimestamp(
                    (np.datetime64(t, "s").astype("int64"))) for t in ds.time.values]
        months = sorted({month_key(t) for t in times})
        attrs = dict(ds.attrs)
        baseline_attr = str(attrs.get("time_mean_removed", "")).strip()
        product_version = str(attrs.get("product_version", product.product_version))
        # missing months as published by JPL (authoritative absence list)
        mm = str(attrs.get("months_missing", "")).strip()
        published_missing = [m for m in (x.strip() for x in mm.split(";")) if m]
        variables = list(ds.data_vars)
    if baseline_attr and baseline_attr != BASELINE_ATTR_EXPECTED:
        raise RuntimeError(
            f"{product.internal_id}: NetCDF time_mean_removed={baseline_attr!r} "
            f"!= ratified {BASELINE_ATTR_EXPECTED!r}; do NOT re-baseline -- refusing")
    has_uncertainty = "uncertainty" in variables
    has_mascon = "mascon_ID" in variables
    return {
        "observed_months": months,
        "first_month": months[0],
        "last_month": months[-1],           # MAX MONTH FROM THE FILE
        "n_observed": len(months),
        "baseline_attr": baseline_attr,
        "baseline_period": BASELINE_PERIOD,
        "product_version": product_version,
        "processing_version": product.processing_version,
        "published_missing_months": published_missing,
        "has_uncertainty": has_uncertainty,
        "has_mascon_id": has_mascon,
        "unit": UNIT,
        "variables": variables,
    }


@dataclass
class MonthGrid:
    """One month's Africa-clipped native grid (rows lat DESCENDING, cols lon ASC)."""
    month: str
    twsa_cm: object          # 2-D float32, NaN = nodata
    mascon_id: object        # 2-D float32/int, source mascon identifier
    valid_mask: object       # 2-D bool
    uncertainty_cm: object | None   # 2-D float32 or None (unavailable_from_variant)
    lat_desc: object         # 1-D lat (N->S) for the clip
    lon_asc: object          # 1-D lon (-180..180, ascending) for the clip
    bbox: tuple              # (lon_min, lat_min, lon_max, lat_max) EPSG:4326


def open_month_grids(path: Path, product: GraceProduct,
                     bbox=NILE_CLIP_BBOX) -> dict[str, MonthGrid]:
    """Read every observed month as an Africa-clipped native grid (nearest only).

    Preserves the native 0.5deg cells and source ``mascon_ID`` verbatim (NO
    interpolation). Latitude is flipped to DESCENDING (N->S) so the geotransform
    written by grace_store.write_cog is north-up. Longitude is folded to
    -180..180 and sorted ascending. ``uncertainty`` is read only if the variant
    publishes it (both RL06.3Mv04 variants do); otherwise it is None and the
    caller records ``uncertainty_status = unavailable_from_selected_variant``.
    """
    import numpy as np
    import xarray as xr

    out: dict[str, MonthGrid] = {}
    with xr.open_dataset(path, decode_times=True) as ds:
        lat = ds.lat.values.astype("float64")          # ascending S->N
        lon = ds.lon.values.astype("float64")          # 0..360 ascending
        lat_sel, lon_sel = clip_indices(lat, lon, bbox)
        lat_idx = np.where(lat_sel)[0]
        lon_idx = np.where(lon_sel)[0]
        lat_clip = lat[lat_idx]
        lon180 = np.array([to_180(x) for x in lon[lon_idx]])
        # sort lon ascending in -180..180 frame
        lon_order = np.argsort(lon180)
        lon_idx = lon_idx[lon_order]
        lon_clip = lon180[lon_order]
        # flip lat to descending (N->S) for a north-up raster
        lat_order = np.argsort(lat_clip)[::-1]
        lat_idx = lat_idx[lat_order]
        lat_clip = lat_clip[lat_order]

        mascon = ds["mascon_ID"].values  # (lat, lon) time-invariant
        mascon_clip = mascon[np.ix_(lat_idx, lon_idx)].astype("float32")

        # native cell bounds -> raster bbox (outer edges, 0.5deg cells)
        half = DISPLAY_GRID_DEG / 2.0
        lon_min = float(lon_clip.min()) - half
        lon_max = float(lon_clip.max()) + half
        lat_min = float(lat_clip.min()) - half
        lat_max = float(lat_clip.max()) + half
        clip_bbox = (lon_min, lat_min, lon_max, lat_max)

        # Slice the Africa clip ONCE across ALL times (native cells; nearest only, no
        # interpolation) then load to numpy -- far faster than per-month disk reads.
        lwe_clip = (ds["lwe_thickness"].isel(lat=("lat", lat_idx), lon=("lon", lon_idx))
                    .values.astype("float32"))  # (time, lat_clip, lon_clip)
        unc_clip = None
        if "uncertainty" in ds.data_vars:
            unc_clip = (ds["uncertainty"].isel(lat=("lat", lat_idx), lon=("lon", lon_idx))
                        .values.astype("float32"))
        times = ds.time.values
        for i, t in enumerate(times):
            ts = datetime.utcfromtimestamp(np.datetime64(t, "s").astype("int64"))
            mk = month_key(ts)
            arr = lwe_clip[i]
            out[mk] = MonthGrid(
                month=mk, twsa_cm=arr, mascon_id=mascon_clip,
                valid_mask=np.isfinite(arr),
                uncertainty_cm=(unc_clip[i] if unc_clip is not None else None),
                lat_desc=lat_clip, lon_asc=lon_clip, bbox=clip_bbox)
    return out


def uncertainty_status(product: GraceProduct, grid: "MonthGrid | None" = None) -> str:
    """'available' if the variant publishes uncertainty else the honest marker."""
    if grid is not None:
        return ("available" if grid.uncertainty_cm is not None
                else "unavailable_from_selected_variant")
    # both RL06.3Mv04 variants publish uncertainty; kept as a helper for callers
    return "available"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
