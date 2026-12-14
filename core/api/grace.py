"""FastAPI router: GRACE regional Total Water Storage Anomaly (TWSA) + raster API.

READ-ONLY serialization of the persisted GRACE products. Two layers:

  Regional series/metrics (INWO-GRACE-003):
    grace_regional         -> monthly area-weighted-mean TWSA (SATELLITE_RETRIEVAL)
    grace_regional_metric  -> trend / seasonal-anomaly / 12-mo-change / percentile
    data_gap               -> genuinely-absent region-months (no infill)
    dataset_lineage        -> provenance (lineage_id / dataset_version / ...)

  PO.DAAC mascon rasters (INWO-GRACE-RASTER-001a/b):
    grace_source_snapshot  -> per-product source identity (is_primary => CRI)
    grace_month_availability -> observed/missing month grid per product
    grace_mascon           -> real mascon geometry + authoritative source ids
    grace_mascon_monthly   -> per-mascon native TWSA series
    raster_asset           -> per-month COG refs (twsa/uncertainty/mascon_id/valid_mask)

PRODUCT SELECTION (INWO-GRACE-RASTER-001b): the API serves the ratified PRIMARY
product DELIBERATELY -- the product whose grace_source_snapshot.is_primary=1
(CRI). It NEVER selects by lexicographic MAX(dataset_version) (which would
silently serve the standard product). ``?product=cri|standard`` switches to the
expert comparison; default is ``cri``. EVERY response self-identifies the product
(internal_product_id, collection_id, coastline_resolution_improvement,
product_version, processing_version, baseline_period, unit, source_class,
display_grid_degrees=0.5 and effective_support_degrees~=3.0 as DISTINCT fields).

Scientific integrity (binding, surfaced to the client):
  - TWSA is TOTAL water storage from a SATELLITE_RETRIEVAL -- NEVER groundwater.
  - CRI is a coastal LEAKAGE correction, NOT downscaling / higher resolution.
    display_grid_degrees (0.5) and effective_support_degrees (~3.0) are DISTINCT.
  - identify returns the clicked 0.5 deg DISPLAY-CELL value (matching the tile;
    under CRI cells within a mascon are NOT uniform) PLUS the mascon spatial mean
    as labelled context (mascon_mean_twsa), mascon_id present. It is still NOT an
    independent per-point observation (effective support is ~3 deg mascons).
  - no-data is EXPLICIT (null + status='no_data' / observed=false), never 0,
    never interpolated, never a previous-month bleed.
  - no internal filesystem paths in any response.

This module ONLY reads rows / renders tiles from persisted COGs; it recomputes no
science and re-samples with NEAREST only (no interpolation).
"""
from __future__ import annotations

import io
import json
import os
import sqlite3
from pathlib import Path
from typing import Optional

import yaml
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/grace", tags=["grace"])
tiles_router = APIRouter(prefix="/api/v1/tiles/grace", tags=["grace-tiles"])

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))
REGIONS_YAML = ROOT / "config" / "grace_regions.yaml"
TILES_YAML = ROOT / "config" / "grace_tiles.yaml"
RASTERS_ROOT = ROOT / "data" / "rasters"

# Dataset ids as persisted by core/analytics/grace_regional_store.py.
from core.analytics.grace_regional_store import MEAN_DATASET_ID, METRIC_DATASET_ID

SERIES_SOURCE_CLASS = "SATELLITE_RETRIEVAL"
METRIC_SOURCE_CLASS = "DERIVED"
UNIT_CM = "cm_ewh"

# Distinct resolution semantics (CRI is a leakage correction, NOT downscaling).
DISPLAY_GRID_DEG = 0.5
EFFECTIVE_SUPPORT_DEG = 3.0

# ``?product=`` alias -> the coastline_resolution_improvement flag it selects.
PRODUCT_ALIASES = {"cri": True, "standard": False}


# --------------------------------------------------------------------------- #
# Pydantic response models
# --------------------------------------------------------------------------- #
class ProductIdentity(BaseModel):
    """The self-identifying product block stamped on EVERY response so a product
    switch is never ambiguous (resolves the silent CRI/standard switch)."""
    internal_product_id: str
    collection_id: Optional[str] = None
    coastline_resolution_improvement: bool
    is_primary: bool
    product_version: Optional[str] = None
    processing_version: Optional[str] = None
    baseline_period: Optional[str] = None
    unit: str = UNIT_CM
    source_class: str = SERIES_SOURCE_CLASS
    source_archive: Optional[str] = None
    display_grid_degrees: float = DISPLAY_GRID_DEG        # 0.5 (plot grid)
    effective_support_degrees: float = EFFECTIVE_SUPPORT_DEG  # ~3.0 (real support)
    cri_note: str = ("CRI is a coastal leakage correction, NOT spatial "
                     "downscaling or higher-resolution GRACE; display_grid_degrees "
                     "and effective_support_degrees are DISTINCT.")


class RegionInfo(BaseModel):
    region_id: str
    name: str
    kind: str
    effective_support: str
    has_data: bool
    n_months: int
    latest_month: Optional[str] = None


class SeriesPoint(BaseModel):
    date: str
    month: str
    twsa_cm: Optional[float] = None
    status: str
    coverage: Optional[float] = None
    uncertainty: Optional[float] = None


class Gap(BaseModel):
    period_start: str
    period_end: str
    reason: str


class Provenance(BaseModel):
    lineage_id: Optional[int] = None
    dataset_version: Optional[str] = None
    processing_version: Optional[str] = None
    provider: Optional[str] = None
    ingestion_run_id: Optional[str] = None
    git_commit: Optional[str] = None
    revision_state: Optional[str] = None
    superseded_by: Optional[int] = None


class RegionSeries(BaseModel):
    region_id: str
    name: str
    kind: str
    unit: str = UNIT_CM
    variable: str = "total_water_storage_anomaly"
    source_class: str = SERIES_SOURCE_CLASS
    spatial_support: str
    effective_support: str
    effective_support_note: Optional[str] = None
    baseline_period: Optional[str] = None
    display_grid_degrees: float = DISPLAY_GRID_DEG
    effective_support_degrees: float = EFFECTIVE_SUPPORT_DEG
    product: ProductIdentity
    n_months: int
    latest_month: Optional[str] = None
    provenance: Provenance
    series: list[SeriesPoint]
    gaps: list[Gap]
    caveat: str


class Metric(BaseModel):
    metric: str
    value: float
    uncertainty: Optional[float] = None
    unit: str
    as_of: Optional[str] = None
    source_class: str = METRIC_SOURCE_CLASS
    derived_from: list[str]
    context: dict


class RegionMetrics(BaseModel):
    region_id: str
    name: str
    kind: str
    source_class: str = METRIC_SOURCE_CLASS
    spatial_support: str
    effective_support: str
    effective_support_note: Optional[str] = None
    display_grid_degrees: float = DISPLAY_GRID_DEG
    effective_support_degrees: float = EFFECTIVE_SUPPORT_DEG
    product: ProductIdentity
    provenance: Provenance
    metrics: list[Metric]
    caveat: str


# --------------------------------------------------------------------------- #
# DB + region config helpers (read-only)
# --------------------------------------------------------------------------- #
_CAVEAT = ("Regional GRACE/GRACE-FO total water storage anomaly (mascon spatial "
           "support). This is TOTAL water storage, NOT groundwater, and is basin-"
           "scale only -- it does not resolve individual reservoirs. No-data months "
           "are explicit (twsa_cm=null, status='no_data'); they are never zero or "
           "interpolated.")


def _conn():
    if not DB_PATH.exists():
        raise HTTPException(
            503, "observatory DB not built; run build_observatory_db.py + "
                 "build_grace_regional.py")
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _table_exists(c, name: str) -> bool:
    return c.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


def _grace_ready(c) -> bool:
    if not _table_exists(c, "grace_regional"):
        return False
    return c.execute("SELECT 1 FROM grace_regional LIMIT 1").fetchone() is not None


def _require_grace(c) -> None:
    if not _grace_ready(c):
        c.close()
        raise HTTPException(
            503, "no GRACE regional data; run build_grace_regional.py "
                 "(e.g. --start 2004-01 --end 2024-12) to populate grace_regional")


def _load_region_config() -> dict[str, dict]:
    cfg = yaml.safe_load(REGIONS_YAML.read_text())
    out: dict[str, dict] = {}
    b = cfg["basin"]
    out[b["id"]] = {"name": b.get("name", b["id"]), "kind": "basin",
                    "effective_support": b.get("effective_support",
                                               cfg.get("effective_support", "mascon"))}
    for s in cfg.get("subbasins", []):
        out[s["id"]] = {"name": s.get("name", s["id"]), "kind": "subbasin",
                        "effective_support": s.get("effective_support",
                                                   cfg.get("effective_support", "mascon"))}
    return out


# --------------------------------------------------------------------------- #
# PRODUCT SELECTION -- deliberate primary, never lexicographic MAX.
# --------------------------------------------------------------------------- #
def _snapshots(c) -> dict[str, sqlite3.Row]:
    """internal_product_id -> grace_source_snapshot row (empty if 001a absent)."""
    if not _table_exists(c, "grace_source_snapshot"):
        return {}
    rows = c.execute(
        "SELECT internal_product_id, collection_id, "
        "coastline_resolution_improvement, is_primary, product_version, "
        "processing_version, baseline_period, unit, source_class, source_archive, "
        "first_month, last_month, n_observed, n_missing, has_uncertainty, lineage_id "
        "FROM grace_source_snapshot").fetchall()
    return {r["internal_product_id"]: r for r in rows}


def resolve_product(c, product: Optional[str]):
    """Resolve the ``?product=`` alias to the internal product id to serve.

    Returns (internal_product_id_or_None, snapshot_row_or_None). Selection is
    DELIBERATE:
      * default (product None) -> the snapshot with is_primary=1 (CRI). NEVER the
        lexicographic MAX(dataset_version), which would silently serve standard.
      * 'cri'/'standard' -> the snapshot with the matching
        coastline_resolution_improvement flag.
    Returns (None, None) when no PO.DAAC snapshots exist (legacy GEE-only DB): the
    caller then falls back to the single stored regional series so the existing
    GEE series stays served (with a self-identifying legacy identity block).
    """
    snaps = _snapshots(c)
    if not snaps:
        return None, None
    if product is None:
        primary = [s for s in snaps.values() if int(s["is_primary"]) == 1]
        if primary:
            s = primary[0]
            return s["internal_product_id"], s
        raise HTTPException(
            500, "no PRIMARY GRACE product marked (grace_source_snapshot.is_primary); "
                 "cannot select a product deliberately -- rebuild the observatory DB")
    key = product.strip().lower()
    if key not in PRODUCT_ALIASES:
        raise HTTPException(
            422, f"unknown product '{product}'; valid: {sorted(PRODUCT_ALIASES)}")
    want_cri = PRODUCT_ALIASES[key]
    match = [s for s in snaps.values()
             if bool(int(s["coastline_resolution_improvement"])) == want_cri]
    if not match:
        raise HTTPException(
            404, f"product '{key}' not ingested (no grace_source_snapshot with "
                 f"coastline_resolution_improvement={want_cri})")
    s = match[0]
    return s["internal_product_id"], s


def _identity_from_snapshot(s: sqlite3.Row) -> ProductIdentity:
    return ProductIdentity(
        internal_product_id=s["internal_product_id"],
        collection_id=s["collection_id"],
        coastline_resolution_improvement=bool(int(s["coastline_resolution_improvement"])),
        is_primary=bool(int(s["is_primary"])),
        product_version=s["product_version"],
        processing_version=s["processing_version"],
        baseline_period=s["baseline_period"],
        unit=s["unit"] or UNIT_CM,
        source_class=s["source_class"] or SERIES_SOURCE_CLASS,
        source_archive=s["source_archive"])


def _legacy_identity(version: Optional[str]) -> ProductIdentity:
    """Identity block for a legacy GEE series that has no snapshot row.

    Still self-identifies (so 'outputs consistently identify the selected
    product' holds) but marks it NOT primary and NOT CRI.
    """
    return ProductIdentity(
        internal_product_id=version or "unknown",
        collection_id=None,
        coastline_resolution_improvement=False,
        is_primary=False,
        product_version=None, processing_version=None,
        baseline_period=None, source_archive="GEE_mirror")


def _series_version(c, region_id: str, internal_product_id: Optional[str]) -> Optional[str]:
    """The dataset_version to read for a region.

    With a resolved product, the version IS the internal product id (that is how
    grace_podaac_regional stamps grace_regional.dataset_version). Otherwise fall
    back to the single stored version for the region (legacy GEE DB). We DELIBER-
    ATELY do NOT use MAX() as the primary selector; the fallback only applies when
    there is no product snapshot at all.
    """
    if internal_product_id is not None:
        row = c.execute(
            "SELECT 1 FROM grace_regional WHERE region_id=? AND dataset_version=? LIMIT 1",
            (region_id, internal_product_id)).fetchone()
        return internal_product_id if row else None
    row = c.execute(
        "SELECT dataset_version FROM grace_regional WHERE region_id=? "
        "ORDER BY dataset_version LIMIT 1", (region_id,)).fetchone()
    return row[0] if row and row[0] is not None else None


def _lineage_provenance(c, lineage_id: Optional[int]) -> Provenance:
    if lineage_id is None:
        return Provenance()
    row = c.execute(
        "SELECT lineage_id, dataset_version, processing_version, provider, "
        "ingestion_run_id, git_commit, revision_state, superseded_by "
        "FROM dataset_lineage WHERE lineage_id=?", (lineage_id,)).fetchone()
    if row is None:
        return Provenance(lineage_id=lineage_id)
    return Provenance(
        lineage_id=row["lineage_id"], dataset_version=row["dataset_version"],
        processing_version=row["processing_version"], provider=row["provider"],
        ingestion_run_id=row["ingestion_run_id"], git_commit=row["git_commit"],
        revision_state=row["revision_state"], superseded_by=row["superseded_by"])


def _region_gaps(c, region_id: str) -> list[Gap]:
    prefix = f"{region_id}:"
    rows = c.execute(
        "SELECT period_start, period_end, reason FROM data_gap "
        "WHERE dataset_id=? AND period_start LIKE ? ORDER BY period_start",
        (MEAN_DATASET_ID, prefix + "%")).fetchall()
    gaps: list[Gap] = []
    for r in rows:
        ps = r["period_start"]
        ps = ps[len(prefix):] if ps.startswith(prefix) else ps
        gaps.append(Gap(period_start=ps, period_end=r["period_end"], reason=r["reason"]))
    return gaps


def _month_iter(lo: str, hi: str):
    y, m = (int(x) for x in lo.split("-"))
    ey, em = (int(x) for x in hi.split("-"))
    while (y, m) <= (ey, em):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m > 12:
            m = 1
            y += 1


def _gap_months(gaps: list[Gap]) -> set[str]:
    out: set[str] = set()
    for g in gaps:
        try:
            out.update(_month_iter(g.period_start, g.period_end))
        except (ValueError, AttributeError):
            continue
    return out


def _valid_month(month: str) -> None:
    """Reject an ill-formed / out-of-range month (never fabricate a value)."""
    try:
        y, m = month.split("-")
        yi, mi = int(y), int(m)
    except (ValueError, AttributeError):
        raise HTTPException(422, f"invalid month '{month}'; expected 'YYYY-MM'")
    if len(y) != 4 or len(m) != 2 or not (1 <= mi <= 12) or yi < 2002 or yi > 2100:
        raise HTTPException(422, f"invalid or out-of-record month '{month}'")


# --------------------------------------------------------------------------- #
# Regional endpoints (product-aware)
# --------------------------------------------------------------------------- #
@router.get("/regions", response_model=list[RegionInfo])
def list_regions(product: Optional[str] = Query(None)):
    """GRACE exposed regions (basin + major subbasins) with data availability for
    the SELECTED product (default: CRI primary)."""
    cfg = _load_region_config()
    c = _conn()
    _require_grace(c)
    internal_id, _snap = resolve_product(c, product)
    out: list[RegionInfo] = []
    for rid, meta in cfg.items():
        version = _series_version(c, rid, internal_id)
        if version is None:
            n, latest = 0, None
        else:
            row = c.execute(
                "SELECT COUNT(*) n, MAX(month) latest FROM grace_regional "
                "WHERE region_id=? AND dataset_version=?", (rid, version)).fetchone()
            n = int(row["n"]) if row else 0
            latest = row["latest"] if row else None
        out.append(RegionInfo(
            region_id=rid, name=meta["name"], kind=meta["kind"],
            effective_support=meta["effective_support"], has_data=n > 0,
            n_months=n, latest_month=latest))
    c.close()
    return out


@router.get("/region/{region_id}/series", response_model=RegionSeries)
def region_series(region_id: str, product: Optional[str] = Query(None)):
    """Monthly TWSA series for a region, from the SELECTED product (default: CRI
    primary), with an EXPLICIT no-data envelope and a full product-identity block.
    """
    cfg = _load_region_config()
    if region_id not in cfg:
        raise HTTPException(404, f"unknown GRACE region '{region_id}'")
    meta = cfg[region_id]
    c = _conn()
    _require_grace(c)

    internal_id, snap = resolve_product(c, product)
    identity = (_identity_from_snapshot(snap) if snap is not None
                else _legacy_identity(None))
    version = _series_version(c, region_id, internal_id)
    if version is None:
        gaps = _region_gaps(c, region_id)
        c.close()
        return RegionSeries(
            region_id=region_id, name=meta["name"], kind=meta["kind"],
            spatial_support="mascon", effective_support=meta["effective_support"],
            effective_support_note=None, baseline_period=identity.baseline_period,
            product=identity, n_months=0, latest_month=None, provenance=Provenance(),
            series=[], gaps=gaps, caveat=_CAVEAT)

    rows = c.execute(
        "SELECT date, month, twsa_cm, uncertainty_cm, coverage, spatial_support, "
        "baseline_period, effective_support_note, lineage_id "
        "FROM grace_regional WHERE region_id=? AND dataset_version=? ORDER BY month",
        (region_id, version)).fetchall()

    gaps = _region_gaps(c, region_id)
    gap_ms = _gap_months(gaps)

    observed: dict[str, sqlite3.Row] = {r["month"]: r for r in rows}
    baseline_period = rows[0]["baseline_period"] if rows else identity.baseline_period
    support_note = rows[0]["effective_support_note"] if rows else None
    spatial_support = rows[0]["spatial_support"] if rows else "mascon"
    lineage_id = rows[0]["lineage_id"] if rows else None

    months = sorted(set(observed) | {m for m in gap_ms
                                     if observed and min(observed) <= m <= max(observed)})
    series: list[SeriesPoint] = []
    for m in months:
        r = observed.get(m)
        if r is not None:
            series.append(SeriesPoint(
                date=r["date"], month=m, twsa_cm=round(float(r["twsa_cm"]), 4),
                status="ok",
                coverage=(round(float(r["coverage"]), 4) if r["coverage"] is not None else None),
                uncertainty=(round(float(r["uncertainty_cm"]), 4)
                             if r["uncertainty_cm"] is not None else None)))
        else:
            series.append(SeriesPoint(date=f"{m}-01", month=m, twsa_cm=None,
                                      status="no_data", coverage=None, uncertainty=None))

    prov = _lineage_provenance(c, lineage_id)
    latest_month = max(observed) if observed else None
    if identity.baseline_period is None and baseline_period is not None:
        identity = identity.model_copy(update={"baseline_period": baseline_period})
    c.close()
    return RegionSeries(
        region_id=region_id, name=meta["name"], kind=meta["kind"],
        source_class=SERIES_SOURCE_CLASS, spatial_support=spatial_support,
        effective_support=meta["effective_support"],
        effective_support_note=support_note, baseline_period=baseline_period,
        product=identity, n_months=len(observed), latest_month=latest_month,
        provenance=prov, series=series, gaps=gaps, caveat=_CAVEAT)


@router.get("/region/{region_id}/metrics", response_model=RegionMetrics)
def region_metrics(region_id: str, product: Optional[str] = Query(None)):
    """DERIVED scalar metrics for a region from the SELECTED product (default: CRI
    primary): trend / seasonal-anomaly / 12-mo-change / percentile."""
    cfg = _load_region_config()
    if region_id not in cfg:
        raise HTTPException(404, f"unknown GRACE region '{region_id}'")
    meta = cfg[region_id]
    c = _conn()
    _require_grace(c)

    internal_id, snap = resolve_product(c, product)
    identity = (_identity_from_snapshot(snap) if snap is not None
                else _legacy_identity(None))
    version = _series_version(c, region_id, internal_id)
    srow = c.execute(
        "SELECT spatial_support, effective_support_note FROM grace_regional "
        "WHERE region_id=? AND dataset_version=? LIMIT 1",
        (region_id, version)).fetchone() if version else None
    spatial_support = srow["spatial_support"] if srow else "mascon"
    support_note = srow["effective_support_note"] if srow else None

    # Metrics are keyed by the DERIVED metric dataset_version. For the PO.DAAC
    # products the metric layer may not be recomputed; fall back to any metrics
    # stored for the region (the DERIVED layer is product-agnostic here).
    rows = c.execute(
        "SELECT metric, value, uncertainty, unit, as_of_month, n_obs, context_json, "
        "derived_from, lineage_id, dataset_version FROM grace_regional_metric "
        "WHERE region_id=? AND dataset_version=? ORDER BY metric",
        (region_id, version)).fetchall() if version else []
    if not rows:
        rows = c.execute(
            "SELECT metric, value, uncertainty, unit, as_of_month, n_obs, "
            "context_json, derived_from, lineage_id, dataset_version "
            "FROM grace_regional_metric WHERE region_id=? ORDER BY dataset_version, metric",
            (region_id,)).fetchall()

    metrics: list[Metric] = []
    lineage_id = None
    for r in rows:
        lineage_id = r["lineage_id"] if lineage_id is None else lineage_id
        ctx = {}
        if r["context_json"]:
            try:
                ctx = json.loads(r["context_json"])
            except (ValueError, TypeError):
                ctx = {}
        if r["n_obs"] is not None:
            ctx.setdefault("n_obs", int(r["n_obs"]))
        try:
            derived = json.loads(r["derived_from"]) if r["derived_from"] else []
        except (ValueError, TypeError):
            derived = []
        metrics.append(Metric(
            metric=r["metric"], value=float(r["value"]),
            uncertainty=(float(r["uncertainty"]) if r["uncertainty"] is not None else None),
            unit=r["unit"], as_of=r["as_of_month"], source_class=METRIC_SOURCE_CLASS,
            derived_from=derived, context=ctx))

    prov = _lineage_provenance(c, lineage_id)
    c.close()
    return RegionMetrics(
        region_id=region_id, name=meta["name"], kind=meta["kind"],
        source_class=METRIC_SOURCE_CLASS, spatial_support=spatial_support,
        effective_support=meta["effective_support"],
        effective_support_note=support_note, product=identity, provenance=prov,
        metrics=metrics, caveat=_CAVEAT)


# --------------------------------------------------------------------------- #
# Raster support helpers
# --------------------------------------------------------------------------- #
def _require_snapshot(c, product: Optional[str]):
    """Resolve product for a RASTER endpoint (require a PO.DAAC snapshot)."""
    internal_id, snap = resolve_product(c, product)
    if snap is None:
        c.close()
        raise HTTPException(
            503, "no PO.DAAC GRACE raster products ingested; run "
                 "build_grace_podaac.py + build_observatory_db.py")
    return internal_id, snap


def _asset_months(c, internal_id: str, band: str) -> set[str]:
    """Set of 'YYYY-MM' months that have a linked COG asset for a band."""
    if not _table_exists(c, "raster_asset"):
        return set()
    like = f"{internal_id}_{band}_%"
    rows = c.execute(
        "SELECT datetime FROM raster_asset WHERE dataset_id=? AND asset_id LIKE ?",
        (internal_id, like)).fetchall()
    return {r["datetime"][:7] for r in rows}


def _asset_href(c, internal_id: str, band: str, month: str) -> Optional[str]:
    row = c.execute(
        "SELECT href FROM raster_asset WHERE asset_id=?",
        (f"{internal_id}_{band}_{month}",)).fetchone()
    return row["href"] if row else None


def _alias_of(snap: sqlite3.Row) -> str:
    return "cri" if int(snap["coastline_resolution_improvement"]) == 1 else "standard"


def _read_cell_value(cog_path: Path, lon: float, lat: float):
    """Read the SINGLE 0.5 deg raster CELL value at (lon, lat) from a COG.

    This is the value the tile renderer paints for that cell -- so identify and
    the map agree. Returns (value_or_None, cell_available_bool):
      * (float, True)  -> the point falls on a finite (observed, in-clip) cell.
      * (None, True)   -> the point is inside the raster but on a nodata (NaN)
                          cell (outside the Africa clip within the raster window).
      * (None, False)  -> the point is outside the raster footprint entirely.
    NEAREST membership only (a point selects the cell it lies in); NO interpolation
    and NO smoothing, matching the tile renderer. Never fabricates a value.
    """
    import numpy as np
    import rasterio

    with rasterio.open(cog_path) as ds:
        b = ds.bounds
        if not (b.left <= lon < b.right and b.bottom <= lat < b.top):
            return None, False
        row, col = ds.index(lon, lat)
        if not (0 <= row < ds.height and 0 <= col < ds.width):
            return None, False
        from rasterio.windows import Window
        val = ds.read(1, window=Window(col, row, 1, 1))
    v = float(np.asarray(val).ravel()[0])
    if not np.isfinite(v):
        return None, True
    return v, True


# --------------------------------------------------------------------------- #
# Raster availability + monthly metadata
# --------------------------------------------------------------------------- #
@router.get("/rasters/availability")
def rasters_availability(product: Optional[str] = Query(None)):
    """Every calendar month 2002-04..latest source month for the SELECTED product,
    with observed status + asset availability. Missing months are PRESENT with
    observed=false / no asset (never fabricated)."""
    c = _conn()
    _require_grace(c)
    internal_id, snap = _require_snapshot(c, product)
    identity = _identity_from_snapshot(snap)
    if not _table_exists(c, "grace_month_availability"):
        c.close()
        raise HTTPException(503, "grace_month_availability table absent; rebuild DB")
    rows = c.execute(
        "SELECT month, status, reason, has_raster FROM grace_month_availability "
        "WHERE internal_product_id=? ORDER BY month", (internal_id,)).fetchall()
    have_twsa = _asset_months(c, internal_id, "twsa")
    have_unc = _asset_months(c, internal_id, "uncertainty")
    out = []
    for r in rows:
        m = r["month"]
        observed = r["status"] == "observed"
        out.append({
            "month": m,
            "observed": observed,
            "source_version": snap["processing_version"],
            "asset_available": bool(observed and m in have_twsa),
            "uncertainty_available": bool(observed and m in have_unc),
            "quality_flags": {
                "gap_filled": False, "interpolated": False,
                "status": r["status"], "reason": r["reason"],
            },
        })
    first = rows[0]["month"] if rows else snap["first_month"]
    last = rows[-1]["month"] if rows else snap["last_month"]
    c.close()
    return {
        "product": identity.model_dump(),
        "display_grid_degrees": DISPLAY_GRID_DEG,
        "effective_support_degrees": EFFECTIVE_SUPPORT_DEG,
        "record_start": first,
        "record_end": last,
        "n_months": len(out),
        "n_observed": sum(1 for a in out if a["observed"]),
        "availability": out,
        "caveat": _CAVEAT,
    }


@router.get("/rasters/{month}")
def raster_month(month: str, product: Optional[str] = Query(None)):
    """Per-month raster metadata for the SELECTED product. A missing month returns
    an EXPLICIT no-observation payload (never a fabricated asset)."""
    _valid_month(month)
    c = _conn()
    _require_grace(c)
    internal_id, snap = _require_snapshot(c, product)
    identity = _identity_from_snapshot(snap)
    avail = c.execute(
        "SELECT status, reason, has_raster FROM grace_month_availability "
        "WHERE internal_product_id=? AND month=?", (internal_id, month)).fetchone()

    base = {
        "month": month,
        "product": identity.model_dump(),
        "unit": UNIT_CM,
        "source_class": SERIES_SOURCE_CLASS,
        "variable": "total_water_storage_anomaly",
        "collection": snap["collection_id"],
        "product_version": snap["product_version"],
        "processing_version": snap["processing_version"],
        "baseline_period": snap["baseline_period"],
        "observation_interval": "monthly",
        "display_grid_degrees": DISPLAY_GRID_DEG,
        "effective_support_degrees": EFFECTIVE_SUPPORT_DEG,
        "citation": "JPL GRACE/GRACE-FO RL06.3Mv04 mascon (PO.DAAC)",
        "caveat": _CAVEAT,
    }

    if avail is None or avail["status"] != "observed":
        c.close()
        base.update({
            "observed": False,
            "reason": (avail["reason"] if avail else "month outside ingested record"),
            "twsa_asset": None, "tile_url_template": None,
            "uncertainty": {"state": "no_observation"},
            "coverage": None, "legend": None,
        })
        return base

    href_twsa = _asset_href(c, internal_id, "twsa", month)
    have_unc = month in _asset_months(c, internal_id, "uncertainty")
    scale = _tile_config()
    alias = _alias_of(snap)
    c.close()
    base.update({
        "observed": True,
        "twsa_asset": {"band": "twsa", "asset_id": f"{internal_id}_twsa_{month}",
                       "media_type": "image/tiff; application=geotiff; profile=cloud-optimized",
                       "available": href_twsa is not None},
        "tile_url_template": f"/api/v1/tiles/grace/twsa/{month}/{{z}}/{{x}}/{{y}}.png?product={alias}",
        "legend": {"unit": UNIT_CM, "symmetric_limit_cm": scale["symmetric_limit_cm"],
                   "min": -scale["symmetric_limit_cm"], "max": scale["symmetric_limit_cm"],
                   "type": "diverging_zero_centred"},
        "uncertainty": {"state": "available" if have_unc else "unavailable_from_selected_variant",
                        "tile_url_template": (
                            f"/api/v1/tiles/grace/twsa/uncertainty/{month}/{{z}}/{{x}}/{{y}}.png"
                            f"?product={alias}" if have_unc else None)},
        "coverage": {"clip": "nile_basin", "outside_clip": "transparent"},
    })
    return base


# --------------------------------------------------------------------------- #
# Mascon time series
# --------------------------------------------------------------------------- #
@router.get("/mascons/{mascon_id}/timeseries")
def mascon_timeseries(mascon_id: int, product: Optional[str] = Query(None)):
    """Native per-mascon monthly TWSA series for the SELECTED product. Absence
    stays absent (no infill). mascon_id is the authoritative source id."""
    c = _conn()
    _require_grace(c)
    internal_id, snap = _require_snapshot(c, product)
    identity = _identity_from_snapshot(snap)
    if not _table_exists(c, "grace_mascon"):
        c.close()
        raise HTTPException(503, "grace_mascon table absent; rebuild DB")
    mrow = c.execute(
        "SELECT lon_min, lat_min, lon_max, lat_max, n_cells, area_km2, "
        "effective_support_degrees, display_grid_degrees FROM grace_mascon "
        "WHERE internal_product_id=? AND mascon_id=?",
        (internal_id, mascon_id)).fetchone()
    if mrow is None:
        c.close()
        raise HTTPException(404, f"mascon {mascon_id} not in product {internal_id}")
    series = []
    if _table_exists(c, "grace_mascon_monthly"):
        for r in c.execute(
                "SELECT month, twsa_cm, uncertainty_cm FROM grace_mascon_monthly "
                "WHERE internal_product_id=? AND mascon_id=? ORDER BY month",
                (internal_id, mascon_id)).fetchall():
            series.append({"month": r["month"], "twsa_cm": r["twsa_cm"],
                           "uncertainty_cm": r["uncertainty_cm"], "status": "ok"})
    c.close()
    return {
        "mascon_id": mascon_id,
        "product": identity.model_dump(),
        "spatial_support": "mascon",
        "source_class": SERIES_SOURCE_CLASS,
        "unit": UNIT_CM,
        "observation_interval": "monthly",
        "display_grid_degrees": mrow["display_grid_degrees"],
        "effective_support_degrees": mrow["effective_support_degrees"],
        "bbox": [mrow["lon_min"], mrow["lat_min"], mrow["lon_max"], mrow["lat_max"]],
        "n_cells": mrow["n_cells"], "area_km2": mrow["area_km2"],
        "n_months": len(series), "series": series,
        "caveat": _CAVEAT + (" Per-mascon monthly series require the ingested "
                             "granule; empty if not yet built (never fabricated)."
                             if not series else ""),
    }


# --------------------------------------------------------------------------- #
# Identify (clicked 0.5 deg CELL value -- matches the tile; mascon-mean as context)
# --------------------------------------------------------------------------- #
@router.get("/identify")
def identify(month: str = Query(...), lon: float = Query(...), lat: float = Query(...),
             product: Optional[str] = Query(None)):
    """Return the value of the 0.5 deg DISPLAY CELL containing the point.

    The primary ``twsa`` is read from the observed-month COG for the selected
    product, so it MATCHES what the tile renders under the cursor. For the CRI
    (primary) product the CRI leakage correction redistributes mass PER-CELL
    within a mascon, so the cell value can differ materially from the mascon
    spatial mean; that mean is ALSO returned, clearly labelled ``mascon_mean_twsa``
    (context only). For the standard product cells within a mascon are uniform, so
    the cell value equals the mascon value.

    This is still NOT an independent point observation: GRACE's effective support
    is ~3 deg mascons and the 0.5 deg cell is a CRI-redistributed display grid.
    ``mascon_id`` is always present when the point is in-basin. When the observed
    month's COG is absent on this node the cell value is honestly reported
    unavailable (mascon_id still returned; never fabricated)."""
    _valid_month(month)
    c = _conn()
    _require_grace(c)
    internal_id, snap = _require_snapshot(c, product)
    identity = _identity_from_snapshot(snap)
    if not _table_exists(c, "grace_mascon"):
        c.close()
        raise HTTPException(503, "grace_mascon table absent; rebuild DB")
    rows = c.execute(
        "SELECT mascon_id, lon_min, lat_min, lon_max, lat_max, geometry_geojson "
        "FROM grace_mascon WHERE internal_product_id=? AND ?>=lon_min AND ?<=lon_max "
        "AND ?>=lat_min AND ?<=lat_max ORDER BY (lon_max-lon_min)*(lat_max-lat_min)",
        (internal_id, lon, lon, lat, lat)).fetchall()
    hit = _first_containing(rows, lon, lat)
    if hit is None:
        c.close()
        return {
            "in_basin": False, "month": month, "lon": lon, "lat": lat,
            "product": identity.model_dump(),
            "twsa": None, "mascon_id": None, "mascon_mean_twsa": None,
            "value_type": "display_cell", "cell_value_status": "outside_clip",
            "reason": "point outside the Nile GRACE clip (no mascon coverage)",
            "unit": UNIT_CM, "source_class": SERIES_SOURCE_CLASS,
            "display_grid_degrees": DISPLAY_GRID_DEG,
            "effective_support_degrees": EFFECTIVE_SUPPORT_DEG,
            "coastline_resolution_improvement": identity.coastline_resolution_improvement,
        }
    mascon_id = hit["mascon_id"]
    avail = c.execute(
        "SELECT status, reason FROM grace_month_availability "
        "WHERE internal_product_id=? AND month=?", (internal_id, month)).fetchone()
    observed = avail is not None and avail["status"] == "observed"

    # Mascon spatial MEAN (context only): the native per-mascon (~3 deg) value.
    # Under CRI this is a genuine average of NON-uniform per-cell values; under
    # standard the cells are uniform so it equals the cell value.
    mascon_mean = mascon_unc = None
    if observed and _table_exists(c, "grace_mascon_monthly"):
        vrow = c.execute(
            "SELECT twsa_cm, uncertainty_cm FROM grace_mascon_monthly "
            "WHERE internal_product_id=? AND mascon_id=? AND month=?",
            (internal_id, mascon_id, month)).fetchone()
        if vrow is not None:
            mascon_mean = vrow["twsa_cm"]
            mascon_unc = vrow["uncertainty_cm"]

    # PRIMARY value: the clicked 0.5 deg CELL read from the observed-month COG, so
    # it MATCHES the tile. Honest 'unavailable' when the observed COG is absent on
    # this node (never fabricate; mascon_id is still returned above).
    twsa = None
    cell_value_status = "no_observation"
    if observed:
        href = _asset_href(c, internal_id, "twsa", month)
        cog = (RASTERS_ROOT / href) if href else None
        if cog is None or not cog.exists():
            cell_value_status = "cog_unavailable_on_node"
        else:
            try:
                cell_val, in_footprint = _read_cell_value(cog, lon, lat)
            except Exception:
                cell_val, in_footprint = None, True
                cell_value_status = "cog_unavailable_on_node"
            else:
                if cell_val is not None:
                    twsa = round(cell_val, 4)
                    cell_value_status = "ok"
                elif in_footprint:
                    cell_value_status = "nodata_cell"
                else:
                    cell_value_status = "outside_raster_footprint"

    basins = _intersecting_regions(lon, lat)
    c.close()
    return {
        "in_basin": True,
        "month": month, "lon": lon, "lat": lat,
        "product": identity.model_dump(),
        "mascon_id": mascon_id,
        "spatial_support": "mascon",
        "twsa": twsa,
        "value_type": "display_cell",
        "cell_value_status": cell_value_status,
        "mascon_mean_twsa": (round(mascon_mean, 4) if mascon_mean is not None else None),
        "uncertainty": (mascon_unc if mascon_unc is not None else "unavailable"),
        "observed": observed,
        "reason": (None if observed else (avail["reason"] if avail
                                          else "month not observed for this product")),
        "unit": UNIT_CM, "source_class": SERIES_SOURCE_CLASS,
        "product_version": snap["product_version"],
        "baseline_period": snap["baseline_period"],
        "observation_interval": "monthly",
        "display_grid_degrees": DISPLAY_GRID_DEG,
        "effective_support_degrees": EFFECTIVE_SUPPORT_DEG,
        "coastline_resolution_improvement": identity.coastline_resolution_improvement,
        "intersecting_regions": basins,
        "quality_flags": {"gap_filled": False, "interpolated": False},
        "caveat": (f"CRI-redistributed 0.5 deg display cell within mascon {mascon_id}; "
                   "effective independent support is ~3 deg mascons; NOT an "
                   "independent point observation. mascon_mean_twsa is the ~3 deg "
                   "mascon spatial mean (context). TWSA is total water storage, "
                   "not groundwater; CRI is a coastal leakage correction, NOT "
                   "downscaling."),
    }


def _first_containing(rows, lon: float, lat: float):
    """First mascon (smallest bbox) whose actual cell-union geometry contains the
    point (falls back to bbox membership if geometry is bbox-only / unparsable)."""
    from core.analytics.grace_podaac_regional import _point_in_geom
    for r in rows:
        gj = r["geometry_geojson"]
        try:
            geom = json.loads(gj)
            if geom.get("type") in ("Polygon", "MultiPolygon"):
                if _point_in_geom(lon, lat, geom):
                    return r
                continue
        except (ValueError, TypeError, KeyError):
            pass
        # bbox-only geometry (relinked): the SQL WHERE already asserted membership
        return r
    return None


def _intersecting_regions(lon: float, lat: float) -> list[str]:
    """GRACE exposed basin/subbasin ids whose geometry contains the point."""
    from core.analytics.grace_podaac_regional import _point_in_geom
    out: list[str] = []
    try:
        cfg = yaml.safe_load(REGIONS_YAML.read_text())
        gis = ROOT / "data" / "gis"
        basin = json.loads((gis / "nile_basin.geojson").read_text())
        subs = json.loads((gis / "nile_subbasins.geojson").read_text())
        if _point_in_geom(lon, lat, basin["features"][0]["geometry"]):
            out.append(cfg["basin"]["id"])
        sub_by_id = {f["properties"]["id"]: f for f in subs["features"]}
        for s in cfg.get("subbasins", []):
            f = sub_by_id.get(s["id"])
            if f and _point_in_geom(lon, lat, f["geometry"]):
                out.append(s["id"])
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        pass
    return out


# --------------------------------------------------------------------------- #
# Tile config + tile rendering (nearest, windowed, fixed scale)
# --------------------------------------------------------------------------- #
_TILE_CFG_CACHE: Optional[dict] = None


def _tile_config() -> dict:
    global _TILE_CFG_CACHE
    if _TILE_CFG_CACHE is None:
        cfg = yaml.safe_load(TILES_YAML.read_text())
        _TILE_CFG_CACHE = cfg["twsa"] | {"tile": cfg.get("tile", {})}
    return _TILE_CFG_CACHE


def _colormap_lut(cfg: dict, n: int = 256):
    """Build an (n,3) uint8 diverging LUT from the config control points."""
    import numpy as np
    pts = cfg["colormap"]
    xs = np.array([p[0] for p in pts], dtype="float64")
    cols = np.array([p[1] for p in pts], dtype="float64")
    grid = np.linspace(-1.0, 1.0, n)
    lut = np.empty((n, 3), dtype="float64")
    for ch in range(3):
        lut[:, ch] = np.interp(grid, xs, cols[:, ch])
    return lut.astype("uint8")


def _tile_to_bounds(z: int, x: int, y: int):
    """XYZ tile -> (lon_min, lat_min, lon_max, lat_max) in EPSG:4326 (WebMercator)."""
    import math
    n = 2 ** z
    lon_min = x / n * 360.0 - 180.0
    lon_max = (x + 1) / n * 360.0 - 180.0

    def _lat(yt):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yt / n))))
    lat_max = _lat(y)
    lat_min = _lat(y + 1)
    return lon_min, lat_min, lon_max, lat_max


def _render_tile_png(cog_path: Path, z: int, x: int, y: int, cfg: dict,
                     tile_px: int = 256) -> bytes:
    """Render one XYZ tile from a COG with NEAREST sampling, fixed symmetric scale,
    transparent nodata. WINDOWED read only (bounded memory -- never the whole cube).
    """
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds as window_from_bounds

    limit = float(cfg["symmetric_limit_cm"])
    lut = _colormap_lut(cfg, 256)
    lon_min, lat_min, lon_max, lat_max = _tile_to_bounds(z, x, y)
    rgba = np.zeros((tile_px, tile_px, 4), dtype="uint8")  # transparent default

    with rasterio.open(cog_path) as ds:
        try:
            b = transform_bounds("EPSG:4326", ds.crs, lon_min, lat_min, lon_max,
                                 lat_max, densify_pts=0)
        except Exception:
            b = (lon_min, lat_min, lon_max, lat_max)
        rb = ds.bounds
        if b[2] <= rb.left or b[0] >= rb.right or b[3] <= rb.bottom or b[1] >= rb.top:
            return _encode_png(rgba)
        win = window_from_bounds(b[0], b[1], b[2], b[3], transform=ds.transform)
        # WINDOWED, NEAREST read at tile resolution -- explicit nearest resampling,
        # NO interpolation/smoothing; boundless fills off-raster with NaN.
        data = ds.read(1, window=win, out_shape=(tile_px, tile_px), boundless=True,
                       fill_value=np.nan, resampling=Resampling.nearest)
    arr = np.asarray(data, dtype="float32")
    valid = np.isfinite(arr)
    if not valid.any():
        return _encode_png(rgba)
    clamped = np.clip(arr, -limit, limit)
    idx = np.zeros_like(clamped, dtype="int32")
    idx[valid] = np.round((clamped[valid] + limit) / (2 * limit) * 255).astype("int32")
    idx = np.clip(idx, 0, 255)
    rgb = lut[idx]
    rgba[..., 0] = np.where(valid, rgb[..., 0], 0)
    rgba[..., 1] = np.where(valid, rgb[..., 1], 0)
    rgba[..., 2] = np.where(valid, rgb[..., 2], 0)
    rgba[..., 3] = np.where(valid, 255, 0).astype("uint8")
    return _encode_png(rgba)


def _encode_png(rgba) -> bytes:
    """Encode an (H,W,4) uint8 array to PNG. Prefer Pillow if installed; else a
    dependency-free zlib PNG writer (so NO new dependency is strictly required)."""
    import numpy as np
    rgba = np.ascontiguousarray(rgba.astype("uint8"))
    try:
        from PIL import Image
        return _pil_png(Image, rgba)
    except Exception:
        return _raw_png(rgba)


def _pil_png(Image, rgba) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _raw_png(rgba) -> bytes:
    """Dependency-free PNG (RGBA, 8-bit) via zlib + manual chunking."""
    import struct
    import zlib
    h, w, _ = rgba.shape
    raw = bytearray()
    row_bytes = rgba.reshape(h, w * 4)
    for row in range(h):
        raw.append(0)  # filter type 0 (None)
        raw.extend(row_bytes[row].tobytes())
    comp = zlib.compress(bytes(raw), 9)

    def chunk(tag: bytes, data: bytes) -> bytes:
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)  # 8-bit, colour type 6 (RGBA)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")


def _transparent_tile(cfg: dict) -> Response:
    import numpy as np
    size = cfg["tile"].get("size_px", 256)
    png = _encode_png(np.zeros((size, size, 4), dtype="uint8"))
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": f"public, max-age={cfg['tile'].get('cache_max_age_s', 86400)}",
                             "X-GRACE-Tile": "empty"})


@tiles_router.get("/twsa/{month}/{z}/{x}/{y}.png")
def tile_twsa(month: str, z: int, x: int, y: int, product: Optional[str] = Query(None)):
    """Render a TWSA tile for a month/product: NEAREST sampling, fixed symmetric
    zero-centred scale, transparent outside the basin and for missing months
    (never a previous-month bleed, never temporal interpolation), windowed reads
    only, cacheable."""
    _valid_month(month)
    c = _conn()
    _require_grace(c)
    internal_id, snap = _require_snapshot(c, product)
    cfg = _tile_config()
    avail = c.execute(
        "SELECT status FROM grace_month_availability "
        "WHERE internal_product_id=? AND month=?", (internal_id, month)).fetchone()
    href = _asset_href(c, internal_id, "twsa", month)
    c.close()
    # Missing month => TRANSPARENT (never hold the previous month, never interpolate)
    if avail is None or avail["status"] != "observed" or href is None:
        return _transparent_tile(cfg)
    cog = RASTERS_ROOT / href
    if not cog.exists():
        raise HTTPException(
            404, f"COG asset for {month} not present on this node "
                 "(rasters are gitignored/durable; run build_grace_podaac.py)")
    png = _render_tile_png(cog, z, x, y, cfg, cfg["tile"].get("size_px", 256))
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": f"public, max-age={cfg['tile'].get('cache_max_age_s', 86400)}"})


@tiles_router.get("/twsa/uncertainty/{month}/{z}/{x}/{y}.png")
def tile_uncertainty(month: str, z: int, x: int, y: int,
                     product: Optional[str] = Query(None)):
    """Uncertainty tile -- only where the selected variant supplies an uncertainty
    COG; else 410 with a clear reason (never fabricated)."""
    _valid_month(month)
    c = _conn()
    _require_grace(c)
    internal_id, snap = _require_snapshot(c, product)
    cfg = _tile_config()
    if not int(snap["has_uncertainty"]):
        c.close()
        raise HTTPException(
            410, f"product {internal_id} does not supply uncertainty tiles")
    avail = c.execute(
        "SELECT status FROM grace_month_availability "
        "WHERE internal_product_id=? AND month=?", (internal_id, month)).fetchone()
    href = _asset_href(c, internal_id, "uncertainty", month)
    c.close()
    if avail is None or avail["status"] != "observed" or href is None:
        return _transparent_tile(cfg)
    cog = RASTERS_ROOT / href
    if not cog.exists():
        raise HTTPException(
            404, f"uncertainty COG for {month} not present on this node")
    png = _render_tile_png(cog, z, x, y, cfg, cfg["tile"].get("size_px", 256))
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": f"public, max-age={cfg['tile'].get('cache_max_age_s', 86400)}"})
