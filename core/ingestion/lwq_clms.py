"""CLMS/CGLOPS Lake Water Quality 300m dekads via the DE Africa mirror.

The first EXTERNALLY VALIDATED water-quality record beside the in-house
Sentinel-2 proxies (roadmap P1, 2026-11): CGLOPS LWQ v2.1 (Sentinel-3 OLCI,
300 m, L3 10-day composites) -- retrieval chl-a, turbidity, TSM and a
floating-cyanobacteria probability. This is the VALIDATION layer for the
deliberately-unvalidated NDCI/red-band proxies, never their replacement, and
is NEVER mixed into the in-house ``water_quality`` table.

Access (verified live 2026-11-08): the CDSE whole-globe netCDFs are ~3.3 GB
per dekad and are NOT used. The Digital Earth Africa public mirror
(``s3://deafrica-input-datasets/cgls_lwq300_2024_nrt``, anonymous HTTPS)
re-tiles each dekad into per-variable ~340 kB EPSG:4326 COGs with a STAC item
per tile -- a year of per-asset windowed reads costs ~1 GB instead of ~120 GB.
Tile ids are stable; the tile->bbox index is discovered from the STAC items
once and committed (``data/water_quality/clms_lwq_tile_index.json``).

Variables (band metadata read FROM THE FILES; units recorded verbatim):
  chla   <- chla_mean [mg.m-3] (+ chla_uncertainty);
  turbidity <- turbidity_mean [file tag '1'; the product manual says NTU --
            discrepancy recorded, the tag is stored];
  tsm    <- tsm_mean (+ tsm_uncertainty);
  floating_cyanobacteria <- probability [0..1].
Quality gate: PER VARIABLE (see the bitmask note at VARIABLES) -- the dekad
composite ORs conditions over the period, so only the variable's own
``*_invalid`` bit plus the floating-cyanobacteria/macrophyte contamination
bits are fatal; lake-mask denominator = pixels where quality_flags is not
nodata. LWQ_LOW_COVERAGE mirrors the LSWT convention incl. the >=500-pixel
large-sample escape. Missing dekads stay ABSENT (no infill).
"""
from __future__ import annotations

import io
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from core.ingestion.wst_clms_lswt import (  # noqa: F401  (shared dekad math)
    dekad_start_for,
    dekad_starts,
)

DATASET_ID = "clms_lwq300_dekadal"
PROVIDER = "Copernicus Global Land (CGLOPS)"
SOURCE_CLASS = "SATELLITE_RETRIEVAL"
SENSOR = "OLCI_AB_L3"

MIRROR_BASE = "https://deafrica-input-datasets.s3.af-south-1.amazonaws.com/"
COLLECTION = "cgls_lwq300_2024_nrt"
_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

# Quality bitmask (read FROM THE FILES, full 12-bit list):
#   1 l1_invalid | 2 atmospheric_correction_failure | 4 cloud | 8 land |
#   16 land_contaminated | 32 snow_ice | 64 bright_pixels |
#   128 turbidity_invalid | 256 chla_invalid | 512 tsm_invalid |
#   1024 floating_cyanobacteria | 2048 floating_macrophytes_or_mixed_pixel
# The dekad composite ORs conditions over the period (a pixel cloudy on SOME
# days keeps the cloud bit while its mean uses the clear days), so flags==0 is
# nearly impossible and NOT the gate. The honest per-variable gate: the value
# is valid AND the variable's own *_invalid bit is clear AND the pixel is not
# contaminated by floating cyanobacteria scum / mixed macrophytes (which break
# the water-column retrievals). For the floating_cyanobacteria PROBABILITY
# variable the 1024 bit is the signal, not a defect.
BIT_TURBIDITY_INVALID = 128
BIT_CHLA_INVALID = 256
BIT_TSM_INVALID = 512
BIT_FLOATING_CYANO = 1024
BIT_MACROPHYTES_MIXED = 2048
_CONTAMINATED = BIT_FLOATING_CYANO | BIT_MACROPHYTES_MIXED

# variable key -> (value asset, uncertainty asset or None, fatal flag bits)
VARIABLES = {
    "chla": ("chla_mean", "chla_uncertainty", BIT_CHLA_INVALID | _CONTAMINATED),
    "turbidity": ("turbidity_mean", None, BIT_TURBIDITY_INVALID | _CONTAMINATED),
    "tsm": ("tsm_mean", "tsm_uncertainty", BIT_TSM_INVALID | _CONTAMINATED),
    "floating_cyanobacteria": ("floating_cyanobacteria", None, 0),
}
QUALITY_ASSET = "quality_flags"
QUALITY_NODATA = 65535.0

MIN_VALID_PIXELS = 3
LOW_COVERAGE_FRACTION = 0.2
LARGE_SAMPLE_PIXELS = 500        # >=500 clean 300m pixels (~45 km^2) is robust
FLAG_COMPOSITE = "DEKADAL_COMPOSITE"
FLAG_OK = "LWQ_OK"
FLAG_LOW = "LWQ_LOW_COVERAGE"

_NAME_RE = re.compile(
    r"c_gls_LWQ300_(\d{8})0000_GLOBE_(?:OLCI|MERIS)_(V[\d.]+)_x(\d+)y(\d+)",
    re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Mirror discovery
# --------------------------------------------------------------------------- #
def s3_list(session, prefix: str, *, delimiter: str = "/",
            retries: int = 4) -> tuple[list[str], list[str]]:
    """Anonymous S3 LIST -> (common prefixes, keys).

    Retries transient S3 drops (``RemoteDisconnected`` etc.) with backoff -- a
    long multi-year backfill makes thousands of LIST calls, so a single dropped
    connection must not abort the run (matches the ``_cached_tif`` retry policy).
    """
    for attempt in range(1, retries + 1):
        try:
            r = session.get(MIRROR_BASE,
                            params={"list-type": "2", "prefix": prefix,
                                    "delimiter": delimiter, "max-keys": "200"},
                            timeout=60)
            r.raise_for_status()
            break
        except requests.exceptions.RequestException:
            if attempt == retries:
                raise
            time.sleep(3 * attempt)
    root = ET.fromstring(r.text)
    dirs = [e.find("s3:Prefix", _S3_NS).text
            for e in root.findall("s3:CommonPrefixes", _S3_NS)]
    keys = [e.find("s3:Key", _S3_NS).text
            for e in root.findall("s3:Contents", _S3_NS)]
    return dirs, keys


def leaf_prefix(tile: str, dekad_iso: str) -> str:
    """S3 prefix of one tile's dekad directory ('x024/y007', '2026-09-11')."""
    y, m, d = dekad_iso.split("-")
    return f"{COLLECTION}/{tile}/{y}/{m}/{d}/"


def build_tile_index(session, ref_dekad_iso: str) -> dict[str, list[float]]:
    """tile -> [w,s,e,n] from each tile's STAC item for a reference dekad."""
    out: dict[str, list[float]] = {}
    xs, _ = s3_list(session, f"{COLLECTION}/")
    for xdir in xs:
        ys, _ = s3_list(session, xdir)
        for ydir in ys:
            tile = ydir[len(COLLECTION) + 1:].rstrip("/")
            _, keys = s3_list(session, leaf_prefix(tile, ref_dekad_iso), delimiter="")
            stac = [k for k in keys if k.endswith(".stac-item.json")]
            if not stac:
                continue
            item = session.get(MIRROR_BASE + stac[0], timeout=60).json()
            if item.get("bbox"):
                out[tile] = [float(v) for v in item["bbox"]]
    return out


def tiles_for_bbox(index: dict[str, list[float]],
                   bbox: tuple[float, float, float, float]) -> list[str]:
    w, s, e, n = bbox
    return sorted(t for t, (tw, ts, te, tn) in index.items()
                  if not (e < tw or w > te or n < ts or s > tn))


def dekad_assets(session, tile: str, dekad_iso: str) -> dict[str, str]:
    """asset name -> S3 key for one tile-dekad (empty if unpublished)."""
    _, keys = s3_list(session, leaf_prefix(tile, dekad_iso), delimiter="")
    out = {}
    for k in keys:
        if k.endswith(".tif"):
            m = _NAME_RE.search(k)
            if m:
                asset = k.rsplit(f"x{m.group(3)}y{m.group(4)}_", 1)[-1][:-4]
                out[asset] = k
    return out


def parse_key(key: str) -> dict | None:
    m = _NAME_RE.search(key)
    if not m:
        return None
    raw, ver = m.group(1), m.group(2)
    return {"dekad_start": f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}",
            "version": ver, "tile": f"x{m.group(3)}/y{m.group(4)}"}


# --------------------------------------------------------------------------- #
# Raster reads + aggregation (rasterio windowed; pure aggregation unit-tested)
# --------------------------------------------------------------------------- #
def read_window_from_bytes(tif_bytes: bytes,
                           bbox: tuple[float, float, float, float]
                           ) -> tuple[np.ndarray, float | None, str]:
    """(array, nodata, unit-tag) of the bbox window of one COG held in memory."""
    import rasterio
    from rasterio.windows import from_bounds
    w, s, e, n = bbox
    with rasterio.MemoryFile(io.BytesIO(tif_bytes)) as mem, mem.open() as ds:
        win = from_bounds(max(w, ds.bounds.left), max(s, ds.bounds.bottom),
                          min(e, ds.bounds.right), min(n, ds.bounds.top),
                          transform=ds.transform)
        arr = ds.read(1, window=win)
        unit = (ds.tags(1).get("units") or ds.tags().get("units") or "").strip()
        return arr, ds.nodata, unit


@dataclass
class VarStats:
    value_mean: float
    value_median: float
    value_std: float
    uncertainty_mean: float | None
    n_valid: int
    n_lake: int
    unit: str

    @property
    def valid_fraction(self) -> float:
        return self.n_valid / self.n_lake if self.n_lake else 0.0

    @property
    def flags(self) -> str:
        low = (self.n_valid < MIN_VALID_PIXELS
               or (self.valid_fraction < LOW_COVERAGE_FRACTION
                   and self.n_valid < LARGE_SAMPLE_PIXELS))
        return ",".join([FLAG_COMPOSITE, FLAG_LOW if low else FLAG_OK])


def aggregate_variable(values: np.ndarray, value_nodata: float | None,
                       flags: np.ndarray, flags_nodata: float,
                       uncertainty: np.ndarray | None,
                       unc_nodata: float | None, unit: str,
                       fatal_bits: int = 0) -> VarStats | None:
    """Per-variable flag-gated aggregate; None when no lake pixels here.

    A pixel is kept when its value is valid AND none of ``fatal_bits`` is set
    (see the bitmask note above -- composite flags are OR-ed over the dekad,
    so only the variable's own invalid/contamination bits are fatal).
    """
    lake = flags != flags_nodata
    n_lake = int(lake.sum())
    if n_lake == 0:
        return None
    ok = lake & ((flags.astype(np.int64) & fatal_bits) == 0) & np.isfinite(values)
    if value_nodata is not None:
        ok &= values != value_nodata
    n_valid = int(ok.sum())
    if n_valid == 0:
        return VarStats(float("nan"), float("nan"), float("nan"),
                        None, 0, n_lake, unit)
    vals = values[ok].astype(float)
    unc = None
    if uncertainty is not None:
        u = uncertainty[ok].astype(float)
        good_u = np.isfinite(u)
        if unc_nodata is not None:
            good_u &= u != unc_nodata
        u = u[good_u]
        if u.size and (u > 0).all():
            unc = float(u.mean())
    return VarStats(float(vals.mean()), float(np.median(vals)),
                    float(vals.std()), unc, n_valid, n_lake, unit)


def save_tile_index(path: Path, index: dict, ref_dekad_iso: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"collection": COLLECTION, "reference_dekad": ref_dekad_iso,
         "built_from": "DE Africa mirror STAC items (bbox per tile)",
         "tiles": index}, indent=1))


def load_tile_index(path: Path) -> dict[str, list[float]] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("tiles") or None


# --------------------------------------------------------------------------- #
# ARCHIVE backfill (older Calimnos processor, DISTINCT product)
# --------------------------------------------------------------------------- #
# The DE Africa archive collections are NOT the same product as the NRT series
# above: the older Calimnos L3 Aggregated processor ships ONLY turbidity_mean
# (+ turbidity_sigma) and trophic_state_index -- NO chla_mean/tsm_mean/
# floating_cyanobacteria and, critically, NO quality_flags bitmask. So the
# archive gets its OWN product_id, its OWN turbidity-only variable set, and a
# derived obs-count quality basis (the water mask is num_obs>0; a pixel is valid
# where turbidity_mean is a finite retrieval; uncertainty is the within-composite
# turbidity_sigma). TWO sensor eras feed the SAME turbidity CDR (one product_id,
# the ``sensor`` column distinguishes them): OLCI 2016-2024 (Sentinel-3) and
# MERIS 2002-2012 (Envisat). There is NO cross-sensor overlap -- the Envisat
# mission ended 2012-04 and Sentinel-3 OLCI started 2016, so 2013-2015 is an
# unavoidable gap and the two eras CANNOT be mutually calibrated here; they are
# bridged by the provider's single Calimnos LWQ300 CDR and recorded with distinct
# sensor tags so the discontinuity is always visible. Same turbidity variable
# set + obs-count QC for both.
ARCHIVE_DATASET_ID = "clms_lwq300_archive"
ARCHIVE_SENSOR = "OLCI_AB_L3_CALIMNOS"              # default/OLCI era
ARCHIVE_SENSOR_MERIS = "MERIS_L3_CALIMNOS"          # Envisat era
ARCHIVE_COLLECTION_OLCI = "cgls_lwq300_2016_2024"   # OLCI, 2016..2024
ARCHIVE_COLLECTION_MERIS = "cgls_lwq300_2002_2012"  # MERIS, 2002..2012
ARCHIVE_YEAR_MIN, ARCHIVE_YEAR_MAX = 2016, 2024
ARCHIVE_MERIS_YEAR_MIN, ARCHIVE_MERIS_YEAR_MAX = 2002, 2012
ARCHIVE_TURBIDITY = "turbidity_mean"
ARCHIVE_SIGMA = "turbidity_sigma"
ARCHIVE_NUMOBS = "num_obs"


def archive_collection_for(dekad_iso: str) -> str | None:
    """Archive collection for a dekad (OLCI or MERIS era), None outside both."""
    year = int(dekad_iso[:4])
    if ARCHIVE_YEAR_MIN <= year <= ARCHIVE_YEAR_MAX:
        return ARCHIVE_COLLECTION_OLCI
    if ARCHIVE_MERIS_YEAR_MIN <= year <= ARCHIVE_MERIS_YEAR_MAX:
        return ARCHIVE_COLLECTION_MERIS
    return None


def archive_sensor_for(dekad_iso: str) -> str:
    """Sensor tag for an archive dekad (MERIS 2002-2012, else OLCI)."""
    year = int(dekad_iso[:4])
    if ARCHIVE_MERIS_YEAR_MIN <= year <= ARCHIVE_MERIS_YEAR_MAX:
        return ARCHIVE_SENSOR_MERIS
    return ARCHIVE_SENSOR


def archive_dekad_assets(session, collection: str, tile: str,
                         dekad_iso: str) -> dict[str, str]:
    """asset name -> S3 key for one archive tile-dekad (empty if unpublished)."""
    y, m, d = dekad_iso.split("-")
    _, keys = s3_list(session, f"{collection}/{tile}/{y}/{m}/{d}/", delimiter="")
    out = {}
    for k in keys:
        if k.endswith(".tif"):
            mm = _NAME_RE.search(k)
            if mm:
                asset = k.rsplit(f"x{mm.group(3)}y{mm.group(4)}_", 1)[-1][:-4]
                out[asset] = k
    return out


def aggregate_archive_turbidity(turb: np.ndarray, turb_nd: float | None,
                                sigma: np.ndarray | None, sigma_nd: float | None,
                                numobs: np.ndarray | None,
                                numobs_nd: float | None) -> VarStats | None:
    """Turbidity aggregate for the archive (no quality_flags bitmask).

    Water/observed mask = num_obs>0 (the lake product only counts observations
    over lake pixels; its nodata is 0). A pixel is VALID where turbidity_mean is
    a finite, non-nodata retrieval within that mask. Uncertainty = the mean
    within-composite turbidity_sigma over valid pixels. Returns None if the
    window holds no observed lake pixels (asset off this tile/dekad).
    """
    finite_turb = np.isfinite(turb)
    if numobs is not None:
        lake = numobs > 0
        if numobs_nd is not None:
            lake &= numobs != numobs_nd
    else:                                    # fall back to the retrieval mask
        lake = finite_turb & (turb != turb_nd if turb_nd is not None else finite_turb)
    n_lake = int(lake.sum())
    if n_lake == 0:
        return None
    ok = lake & finite_turb
    if turb_nd is not None:
        ok &= turb != turb_nd
    n_valid = int(ok.sum())
    if n_valid == 0:
        return VarStats(float("nan"), float("nan"), float("nan"), None, 0, n_lake, "1")
    vals = turb[ok].astype(float)
    unc = None
    if sigma is not None:
        u = sigma[ok].astype(float)
        good = np.isfinite(u)
        if sigma_nd is not None:
            good &= u != sigma_nd
        u = u[good]
        if u.size:
            unc = float(u.mean())
    return VarStats(float(vals.mean()), float(np.median(vals)), float(vals.std()),
                    unc, n_valid, n_lake, "1")
