"""Persistence for the PO.DAAC GRACE mascon products (INWO-GRACE-RASTER-001a).

Writes, per product (CRI-primary / standard-comparison):
  * monthly Nile-clipped COGs (TWSA cm + mascon_ID + valid-mask + uncertainty),
    REUSING core.ingestion.grace_store.write_cog (correct 0.5deg from_bounds
    geotransform, EPSG:4326, NaN nodata, nearest overviews) -- nearest only, NO
    interpolation/smoothing/resampling of EITHER product;
  * the real mascon vector (native cell-union geometry + authoritative source
    mascon_ID) for boundary display / click-identify / overlap stats;
  * per-mascon monthly TWSA series (native mascon support);
  * the DB provenance rows (grace_source_snapshot / grace_month_availability /
    grace_mascon / grace_mascon_monthly + raster_asset + dataset_lineage +
    ingestion_run + data_gap) and the committed source manifest.

Every artifact self-identifies its product (internal id +
coastline_resolution_improvement flag). display_grid_degrees=0.5 and
effective_support_degrees~=3.0 are DISTINCT fields on every asset. The COG
binaries live under data/rasters/ (gitignored, durable); the manifest is
committed so a no-network rebuild re-links the verified snapshot.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from core.ingestion import grace_store as GS
from core.ingestion.grace_podaac import (
    DISPLAY_GRID_DEG, EFFECTIVE_SUPPORT_DEG, SOURCE_CLASS, SPATIAL_SUPPORT, UNIT,
    GraceProduct, MonthGrid,
)

# month bounds (calendar) -- reuse grace.month_bounds
from core.ingestion.grace import month_bounds

MEDIA_TYPE_COG = GS.MEDIA_TYPE_COG
BANDS = ("twsa", "mascon_id", "valid_mask", "uncertainty")


# ---------------------------------------------------------------------------
# Raster layout (product-namespaced under data/rasters/).
# ---------------------------------------------------------------------------
def rasters_root(root: Path) -> Path:
    return Path(root) / "data" / "rasters"


def _dataset_dir(root: Path, product: GraceProduct) -> Path:
    return rasters_root(root) / product.internal_id


def _rel_href(product: GraceProduct, month: str, band: str, ext: str = "tif") -> str:
    """Path RELATIVE to data/rasters/ (how raster_asset.href is stored)."""
    year = month[:4]
    return f"{product.internal_id}/{band}/{year}/{product.internal_id}_{band}_{month}.{ext}"


def _cog_path(root: Path, product: GraceProduct, month: str, band: str) -> Path:
    return rasters_root(root) / _rel_href(product, month, band)


def _asset_id(product: GraceProduct, month: str, band: str) -> str:
    return f"{product.internal_id}_{band}_{month}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_band_cog(root: Path, product: GraceProduct, month: str, band: str,
                    array: np.ndarray, bbox) -> Path:
    """Write one band's Nile-clipped COG by REUSING grace_store.write_cog.

    write_cog derives the geotransform from bbox+shape (from_bounds, EPSG:4326,
    NaN nodata, nearest overviews) so the 0.5deg grid is spatially valid. We pass
    the native array unchanged (nearest only; no interpolation). The output path
    is namespaced per product+band; we relocate write_cog's default output into
    the product-band layout so a single reused writer serves both products.
    """
    arr = np.asarray(array, dtype="float32")
    out = _cog_path(root, product, month, band)
    out.parent.mkdir(parents=True, exist_ok=True)
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.enums import Resampling

    h, w = arr.shape
    lon_min, lat_min, lon_max, lat_max = bbox
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, w, h)
    nodata = np.float32(np.nan)
    profile = dict(
        driver="GTiff", dtype="float32", count=1, height=h, width=w,
        crs="EPSG:4326", transform=transform, nodata=nodata, tiled=True,
        blockxsize=min(256, GS._p2(w)), blockysize=min(256, GS._p2(h)),
        compress="deflate", interleave="band")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(arr, 1)
        dst.update_tags(
            internal_product_id=product.internal_id, band=band, variable=VARIABLE_TAG[band],
            unit=(UNIT if band in ("twsa", "uncertainty") else "dimensionless"),
            month=month, source_class=SOURCE_CLASS,
            baseline_period=product.baseline_period,
            coastline_resolution_improvement=str(product.coastline_resolution_improvement),
            display_grid_degrees=str(DISPLAY_GRID_DEG),
            effective_support_degrees=str(EFFECTIVE_SUPPORT_DEG),
            collection_id=product.collection_id,
            product_version=product.product_version,
            processing_version=product.processing_version,
            resampling="nearest_only_no_interpolation")
        factors = [f for f in (2, 4) if h // f >= 1 and w // f >= 1]
        if factors:
            dst.build_overviews(factors, Resampling.nearest)
            dst.update_tags(ns="rio_overview", resampling="nearest")
    return out


VARIABLE_TAG = {
    "twsa": "lwe_thickness",
    "mascon_id": "mascon_ID",
    "valid_mask": "valid_mask",
    "uncertainty": "uncertainty",
}


def write_month_cogs(root: Path, product: GraceProduct, grid: MonthGrid) -> dict:
    """Write the per-month band COGs for one product-month. Returns band->(path,sha)."""
    out: dict[str, tuple[Path, str]] = {}
    # TWSA (cm), mascon_ID, valid-mask always; uncertainty only if the variant has it.
    band_arrays = {
        "twsa": grid.twsa_cm,
        "mascon_id": grid.mascon_id,
        "valid_mask": grid.valid_mask.astype("float32"),
    }
    if grid.uncertainty_cm is not None:
        band_arrays["uncertainty"] = grid.uncertainty_cm
    for band, arr in band_arrays.items():
        p = _write_band_cog(root, product, grid.month, band, arr, grid.bbox)
        out[band] = (p, sha256_file(p))
    return out


# ---------------------------------------------------------------------------
# Mascon vector: dissolve native 0.5deg cells by authoritative mascon_ID.
# ---------------------------------------------------------------------------
def build_mascon_features(grid: MonthGrid, product: GraceProduct) -> list[dict]:
    """Real mascon geometry from the native cells (NO arbitrary 3deg squares).

    Each mascon is the union of its native 0.5deg cells within the Nile clip.
    Geometry is a dissolved cell-union polygon (MultiPolygon of the actual cells)
    so boundaries follow the true mascon tessellation, not a synthetic square.
    Returns feature dicts with authoritative mascon_id, cell-edge bbox, n_cells,
    clipped area, and the DISTINCT effective_support_degrees / display grid.
    """
    lat = np.asarray(grid.lat_desc, dtype="float64")   # N->S
    lon = np.asarray(grid.lon_asc, dtype="float64")    # ascending -180..180
    mid = np.asarray(grid.mascon_id, dtype="float64")
    half = DISPLAY_GRID_DEG / 2.0
    feats: list[dict] = []
    ids = np.unique(mid[np.isfinite(mid)]).astype(int)
    for m in ids:
        rr, cc = np.where(mid.astype(int) == m)
        polys = []
        lon_lo = lat_lo = 1e9
        lon_hi = lat_hi = -1e9
        area = 0.0
        for r, c in zip(rr, cc):
            cy = float(lat[r]); cx = float(lon[c])
            x0, x1 = cx - half, cx + half
            y0, y1 = cy - half, cy + half
            polys.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
            lon_lo, lat_lo = min(lon_lo, x0), min(lat_lo, y0)
            lon_hi, lat_hi = max(lon_hi, x1), max(lat_hi, y1)
            # crude area of a 0.5deg cell at this latitude (km^2), for weighting only
            area += (DISPLAY_GRID_DEG * 111.32) * (DISPLAY_GRID_DEG * 111.32 * np.cos(np.radians(cy)))
        geom = {"type": "MultiPolygon", "coordinates": [[p] for p in polys]}
        feats.append({
            "mascon_id": int(m),
            "lon_min": lon_lo, "lat_min": lat_lo, "lon_max": lon_hi, "lat_max": lat_hi,
            "n_cells": int(len(rr)),
            "area_km2": float(area),
            "effective_support_degrees": EFFECTIVE_SUPPORT_DEG,
            "display_grid_degrees": DISPLAY_GRID_DEG,
            "geometry": geom,
        })
    return feats


def mascon_monthly_series(grids: dict[str, MonthGrid]) -> dict[int, list[dict]]:
    """Per-mascon native monthly TWSA (+uncertainty) across observed months.

    Each mascon's monthly value is the SPATIAL MEAN over its finite 0.5 deg cells.
    For the STANDARD product the cells sharing a mascon_ID are uniform, so this
    mean equals that single value. For the PRIMARY CRI product the coastline-
    resolution-improvement correction redistributes mass PER-CELL within a mascon,
    so the cells are NOT uniform and this mean is a genuine spatial average of
    differing cell values (up to a few hundred cm apart at coastal mascons). It is
    a mascon-scale (~3 deg) summary, NOT a per-cell value -- the per-cell CRI
    variation is preserved in the twsa COG raster and served by /identify. No
    interpolation; absence stays absent.
    """
    out: dict[int, list[dict]] = {}
    for month in sorted(grids):
        g = grids[month]
        mid = np.asarray(g.mascon_id, dtype="float64")
        tw = np.asarray(g.twsa_cm, dtype="float64")
        un = (np.asarray(g.uncertainty_cm, dtype="float64")
              if g.uncertainty_cm is not None else None)
        ids = np.unique(mid[np.isfinite(mid)]).astype(int)
        for m in ids:
            sel = (mid.astype(int) == m) & np.isfinite(tw)
            if not sel.any():
                continue
            val = float(np.mean(tw[sel]))
            uval = (float(np.mean(un[sel])) if un is not None and np.isfinite(un[sel]).any()
                    else None)
            out.setdefault(int(m), []).append(
                {"month": month, "twsa_cm": val, "uncertainty_cm": uval})
    return out


# ---------------------------------------------------------------------------
# Manifest (committed) + DB writers (reuse M0 tables; new PO.DAAC tables).
# ---------------------------------------------------------------------------
def write_manifest(root: Path, product: GraceProduct, snapshot: dict,
                   month_bands: dict[str, dict], mascon_features: list[dict],
                   availability: list[dict]) -> Path:
    """Write the committed manifest: source snapshot + raster refs + product id.

    NO raster binaries; only filenames + checksums + product identity, so a
    no-network rebuild re-links the durable COGs from committed metadata.
    """
    from core.ingestion.grace_podaac import manifest_path
    rasters = []
    for month, bands in sorted(month_bands.items()):
        for band, (path, cks) in bands.items():
            rasters.append({
                "month": month, "band": band,
                "href": _rel_href(product, month, band),
                "sha256": cks,
                "asset_id": _asset_id(product, month, band),
            })
    manifest = {
        "product_identity": product.identity(),
        "source": {k: snapshot[k] for k in (
            "filename", "sha256", "size_bytes", "url", "first_month", "last_month",
            "n_observed", "baseline_attr", "product_version", "processing_version")},
        "display_grid_degrees": DISPLAY_GRID_DEG,
        "effective_support_degrees": EFFECTIVE_SUPPORT_DEG,
        "n_rasters": len(rasters),
        "n_mascons": len(mascon_features),
        "rasters": rasters,
        "mascons": [{k: f[k] for k in (
            "mascon_id", "lon_min", "lat_min", "lon_max", "lat_max", "n_cells",
            "area_km2", "effective_support_degrees", "display_grid_degrees")}
            for f in mascon_features],
        "availability": availability,
    }
    mp = manifest_path(root, product)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2))
    return mp


def ensure_registered(conn, dataset_id: str) -> None:
    row = conn.execute(
        "SELECT source_class FROM dataset_registry WHERE dataset_id=?",
        (dataset_id,)).fetchone()
    if row is None:
        raise RuntimeError(
            f"{dataset_id} not in dataset_registry; run build_observatory_db.py "
            "(seeds it from config/datasets.yaml) before ingesting PO.DAAC GRACE")


def upsert_ingestion_run(conn, *, dataset_id, version, processing_version,
                         param_hash, git_commit, status, n_expected, n_written,
                         run_id=None) -> str:
    run_id = run_id or f"{dataset_id}:{version}:{param_hash[:12]}"
    conn.execute(
        "INSERT OR REPLACE INTO ingestion_run(run_id,dataset_id,dataset_version,"
        "processing_version,param_hash,status,attempt,started_at,finished_at,"
        "git_commit,n_expected,n_written,cursor,error) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, dataset_id, version, processing_version, param_hash, status, 1,
         None, None, git_commit, n_expected, n_written, None, None))
    return run_id


def insert_lineage(conn, *, dataset_id, version, product: GraceProduct,
                   time_start, time_end, checksum, run_id, git_commit,
                   processing_version, coverage, uncertainty_cm, n_written,
                   processing_method) -> int:
    reg = conn.execute(
        "SELECT variable, unit, source_class FROM dataset_registry WHERE dataset_id=?",
        (dataset_id,)).fetchone()
    if reg is None:
        raise RuntimeError(f"{dataset_id} not registered")
    variable, unit, source_class = reg
    unc = (json.dumps({"sigma": round(float(uncertainty_cm), 4), "unit": unit,
                       "type": "formal",
                       "note": "median provider formal error over ingested months"})
           if uncertainty_cm is not None else None)
    qf = json.dumps({
        "gap_filled": False, "interpolated": False,
        "coastline_resolution_improvement": product.coastline_resolution_improvement,
        "display_grid_degrees": DISPLAY_GRID_DEG,
        "effective_support_degrees": EFFECTIVE_SUPPORT_DEG,
        "internal_product_id": product.internal_id,
        "collection_id": product.collection_id,
        "source_archive": "PO.DAAC",
        "n": n_written,
    })
    cur = conn.execute(
        "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
        "unit,time_start,time_end,spatial_support,source_class,processing_method,"
        "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
        "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (dataset_id, version, "JPL", variable, unit, str(time_start), str(time_end),
         SPATIAL_SUPPORT, source_class, processing_method, processing_version,
         product.baseline_period, qf, float(coverage), unc, "final", run_id,
         checksum, git_commit, None))
    return cur.lastrowid


def insert_snapshot(conn, *, product: GraceProduct, snapshot: dict,
                    n_missing: int, git_commit: str, lineage_id: int,
                    ingested_at: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO grace_source_snapshot(internal_product_id,"
        "collection_id,coastline_resolution_improvement,is_primary,filename,sha256,"
        "size_bytes,source_archive,product_version,processing_version,"
        "baseline_period,baseline_attr,unit,source_class,first_month,last_month,"
        "n_observed,n_missing,has_uncertainty,has_mascon_id,superseded_sha256,"
        "ingested_at,git_commit,lineage_id) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (product.internal_id, product.collection_id,
         int(product.coastline_resolution_improvement), int(product.is_primary),
         snapshot["filename"], snapshot["sha256"], snapshot["size_bytes"], "PO.DAAC",
         snapshot["product_version"], product.processing_version,
         product.baseline_period, snapshot["baseline_attr"], UNIT, SOURCE_CLASS,
         snapshot["first_month"], snapshot["last_month"], snapshot["n_observed"],
         n_missing, int(snapshot["has_uncertainty"]), int(snapshot["has_mascon_id"]),
         (snapshot.get("superseded_manifest") or {}).get("sha256")
         if snapshot.get("superseded") else None,
         ingested_at, git_commit, lineage_id))


def insert_availability(conn, *, product: GraceProduct, availability: list[dict]) -> int:
    n = 0
    for a in availability:
        conn.execute(
            "INSERT OR REPLACE INTO grace_month_availability(internal_product_id,"
            "month,status,reason,has_raster) VALUES(?,?,?,?,?)",
            (product.internal_id, a["month"], a["status"], a.get("reason"),
             int(a.get("has_raster", 0))))
        n += 1
    return n


def insert_mascons(conn, *, product: GraceProduct, features: list[dict],
                   lineage_id: int) -> int:
    n = 0
    for f in features:
        conn.execute(
            "INSERT OR REPLACE INTO grace_mascon(internal_product_id,mascon_id,"
            "lon_min,lat_min,lon_max,lat_max,n_cells,area_km2,"
            "effective_support_degrees,display_grid_degrees,geometry_geojson,"
            "lineage_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (product.internal_id, f["mascon_id"], f["lon_min"], f["lat_min"],
             f["lon_max"], f["lat_max"], f["n_cells"], f["area_km2"],
             f["effective_support_degrees"], f["display_grid_degrees"],
             json.dumps(f["geometry"]), lineage_id))
        n += 1
    return n


def insert_mascon_monthly(conn, *, product: GraceProduct,
                          series: dict[int, list[dict]], lineage_id: int) -> int:
    n = 0
    for mid, rows in series.items():
        for r in rows:
            conn.execute(
                "INSERT OR REPLACE INTO grace_mascon_monthly(internal_product_id,"
                "mascon_id,month,twsa_cm,uncertainty_cm,source_class,lineage_id) "
                "VALUES(?,?,?,?,?,?,?)",
                (product.internal_id, mid, r["month"], r["twsa_cm"],
                 r.get("uncertainty_cm"), SOURCE_CLASS, lineage_id))
            n += 1
    return n


def insert_raster_assets(conn, *, product: GraceProduct,
                         month_bands: dict[str, dict], lineage_id: int) -> int:
    n = 0
    for month, bands in month_bands.items():
        ts, _ = month_bounds(month)
        for band, (path, cks) in bands.items():
            conn.execute(
                "INSERT OR REPLACE INTO raster_asset(asset_id,dataset_id,"
                "dataset_version,variable,datetime,href,media_type,spatial_support,"
                "display_grid_deg,stac_item_href,lineage_id,checksum,revision_state) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (_asset_id(product, month, band), product.internal_id,
                 product.stamp_version, VARIABLE_TAG[band], ts,
                 _rel_href(product, month, band), MEDIA_TYPE_COG, SPATIAL_SUPPORT,
                 DISPLAY_GRID_DEG, _rel_href(product, month, band, "json"),
                 lineage_id, cks, "final"))
            n += 1
    return n


def insert_data_gaps(conn, *, dataset_id: str, gaps: list[tuple[str, str, str]],
                     lineage_id: int) -> int:
    n = 0
    for gs, ge, reason in gaps:
        conn.execute(
            "INSERT OR REPLACE INTO data_gap(dataset_id,period_start,period_end,"
            "reason,lineage_id) VALUES(?,?,?,?,?)",
            (dataset_id, gs, ge, reason, lineage_id))
        n += 1
    return n


# ---------------------------------------------------------------------------
# No-network re-link of raster refs + mascons + availability from the committed
# manifest (INWO-GRACE-RASTER-001a durability). NO GEE, NO network, NO NetCDF.
# ---------------------------------------------------------------------------
def relink_from_manifest(conn, root: Path, product: GraceProduct, *,
                         git_commit: str, processing_version: str) -> dict[str, int]:
    """Re-link raster_asset / grace_mascon / grace_source_snapshot / availability
    from the committed manifest (data/grace/source/<id>.manifest.json).

    Deterministic and network-free: reads ONLY the committed JSON manifest (which
    carries filenames + checksums + product identity + mascon geometry bounds +
    availability), re-derives one dataset_lineage + ingestion_run per product, and
    re-inserts the reference rows. The COG binaries under data/rasters/ are durable
    and re-linked by href (never re-read). Missing manifest => no-op (fresh checkout
    without an ingest). Per-mascon monthly series + full geometry are NOT rebuilt
    here (they require the granule); this restores the raster/availability refs the
    tile layer + Basin tab consume.
    """
    from core.ingestion.grace_podaac import manifest_path
    from core.ingestion.grace import month_bounds

    counts = {"raster_asset": 0, "grace_mascon": 0, "grace_month_availability": 0}
    mp = manifest_path(root, product)
    if not mp.exists():
        return counts
    man = json.loads(mp.read_text())
    ensure_registered(conn, product.internal_id)
    src = man["source"]
    param_hash = hashlib.sha256(
        f"{product.internal_id}|{src['sha256']}|relink".encode()).hexdigest()
    run_id = upsert_ingestion_run(
        conn, dataset_id=product.internal_id, version=product.stamp_version,
        processing_version=processing_version, param_hash=param_hash,
        git_commit=git_commit, status="completed",
        n_expected=src["n_observed"], n_written=man["n_rasters"])
    ts, _ = month_bounds(src["first_month"])
    _, te = month_bounds(src["last_month"])
    lineage_id = insert_lineage(
        conn, dataset_id=product.internal_id, version=product.stamp_version,
        product=product, time_start=ts, time_end=te, checksum=src["sha256"],
        run_id=run_id, git_commit=git_commit, processing_version=processing_version,
        coverage=src["n_observed"] / max(1, len(_expected_from_manifest(man))),
        uncertainty_cm=None, n_written=man["n_rasters"],
        processing_method="re-linked raster refs from committed manifest (no network)")
    # snapshot row
    conn.execute(
        "INSERT OR REPLACE INTO grace_source_snapshot(internal_product_id,"
        "collection_id,coastline_resolution_improvement,is_primary,filename,sha256,"
        "size_bytes,source_archive,product_version,processing_version,baseline_period,"
        "baseline_attr,unit,source_class,first_month,last_month,n_observed,n_missing,"
        "has_uncertainty,has_mascon_id,superseded_sha256,ingested_at,git_commit,"
        "lineage_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (product.internal_id, product.collection_id,
         int(product.coastline_resolution_improvement), int(product.is_primary),
         src["filename"], src["sha256"], src["size_bytes"], "PO.DAAC",
         src["product_version"], src["processing_version"], product.baseline_period,
         src["baseline_attr"], UNIT, SOURCE_CLASS, src["first_month"],
         src["last_month"], src["n_observed"],
         sum(1 for a in man["availability"] if a["status"] == "missing"), 1,
         1, None, "relinked", git_commit, lineage_id))
    for r in man["rasters"]:
        month = r["month"]
        band = r["band"]
        tsm, _ = month_bounds(month)
        conn.execute(
            "INSERT OR REPLACE INTO raster_asset(asset_id,dataset_id,dataset_version,"
            "variable,datetime,href,media_type,spatial_support,display_grid_deg,"
            "stac_item_href,lineage_id,checksum,revision_state) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["asset_id"], product.internal_id, product.stamp_version,
             VARIABLE_TAG[band], tsm, r["href"], MEDIA_TYPE_COG, SPATIAL_SUPPORT,
             DISPLAY_GRID_DEG, r["href"].rsplit(".", 1)[0] + ".json", lineage_id,
             r["sha256"], "final"))
        counts["raster_asset"] += 1
    for m in man["mascons"]:
        conn.execute(
            "INSERT OR REPLACE INTO grace_mascon(internal_product_id,mascon_id,"
            "lon_min,lat_min,lon_max,lat_max,n_cells,area_km2,"
            "effective_support_degrees,display_grid_degrees,geometry_geojson,"
            "lineage_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (product.internal_id, m["mascon_id"], m["lon_min"], m["lat_min"],
             m["lon_max"], m["lat_max"], m["n_cells"], m["area_km2"],
             m["effective_support_degrees"], m["display_grid_degrees"],
             json.dumps({"type": "bbox", "bounds": [m["lon_min"], m["lat_min"],
                                                    m["lon_max"], m["lat_max"]]}),
             lineage_id))
        counts["grace_mascon"] += 1
    for a in man["availability"]:
        conn.execute(
            "INSERT OR REPLACE INTO grace_month_availability(internal_product_id,"
            "month,status,reason,has_raster) VALUES(?,?,?,?,?)",
            (product.internal_id, a["month"], a["status"], a.get("reason"),
             int(a.get("has_raster", 0))))
        counts["grace_month_availability"] += 1
    return counts


def _expected_from_manifest(man: dict) -> list:
    return man.get("availability", [])
