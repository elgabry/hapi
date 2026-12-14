"""Persistence for GRACE TWSA: COG writer, STAC-lite items, and DB rows.

Separated from the GEE fetch so it is unit-testable GEE-free (write a COG from a
small in-memory numpy array; assert the STAC item + raster_asset rows reference a
file that exists). The DB writers REUSE the M0 tables seeded by
scripts/build_observatory_db.py (dataset_registry / ingestion_run /
dataset_lineage / data_gap / raster_asset) -- no DDL is duplicated here.

Layout (data/rasters/ is gitignored + durable + OUTSIDE the DB rebuild):

  data/rasters/grace_twsa/<version>/lwe_thickness/<YYYY>/
      grace_twsa_lwe_thickness_<YYYY-MM>.tif        # one COG per month
  data/rasters/grace_twsa/<version>/collection.json # STAC-lite Collection
  data/rasters/grace_twsa/<version>/lwe_thickness/<YYYY>/
      grace_twsa_lwe_thickness_<YYYY-MM>.json       # one STAC-lite Item per month
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from core.ingestion.grace import (
    BASELINE_PERIOD, DISPLAY_GRID_DEG, SOURCE_CLASS, SPATIAL_SUPPORT,
    UNIT, VARIABLE, GraceMonth, month_bounds,
)

DATASET_ID = "grace_twsa"
MEDIA_TYPE_COG = "image/tiff; application=geotiff; profile=cloud-optimized"


def rasters_root(root: Path) -> Path:
    return Path(root) / "data" / "rasters"


def version_dir(root: Path, version: str) -> Path:
    return rasters_root(root) / DATASET_ID / version


def _asset_id(version: str, month: str) -> str:
    return f"{DATASET_ID}_{version}_{VARIABLE}_{month}"


def _rel_href(version: str, month: str, ext: str) -> str:
    """Path RELATIVE to data/rasters/ (how raster_asset.href is stored)."""
    year = month[:4]
    return (f"{DATASET_ID}/{version}/{VARIABLE}/{year}/"
            f"{DATASET_ID}_{VARIABLE}_{month}.{ext}")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_cog(root: Path, version: str, month: str, array: np.ndarray,
              bbox: tuple[float, float, float, float],
              display_grid_deg: float = DISPLAY_GRID_DEG) -> Path:
    """Write one month's re-baselined TWSA grid as a Cloud-Optimized GeoTIFF.

    ``array`` is a 2-D float32 grid (rows=lat descending, cols=lon ascending) of
    cm EWH ANOMALY (already re-referenced). NaN encodes no-data. The geotransform
    is derived from bbox + array shape so the file is spatially valid.
    """
    import rasterio
    from rasterio.transform import from_bounds

    arr = np.asarray(array, dtype="float32")
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D grid, got shape {arr.shape}")
    h, w = arr.shape
    lon_min, lat_min, lon_max, lat_max = bbox
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, w, h)
    out = version_dir(root, version) / VARIABLE / month[:4] / \
        f"{DATASET_ID}_{VARIABLE}_{month}.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    nodata = np.float32(np.nan)
    profile = dict(
        driver="GTiff", dtype="float32", count=1, height=h, width=w,
        crs="EPSG:4326", transform=transform, nodata=nodata,
        tiled=True, blockxsize=min(256, _p2(w)), blockysize=min(256, _p2(h)),
        compress="deflate", interleave="band")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(arr, 1)
        dst.update_tags(
            dataset_id=DATASET_ID, variable=VARIABLE, unit=UNIT, month=month,
            source_class=SOURCE_CLASS, baseline_period=BASELINE_PERIOD,
            spatial_support=SPATIAL_SUPPORT, display_grid_deg=str(display_grid_deg))
        try:
            from rasterio.enums import Resampling
            factors = [2, 4, 8]
            factors = [f for f in factors if h // f >= 1 and w // f >= 1]
            if factors:
                dst.build_overviews(factors, Resampling.nearest)
                dst.update_tags(ns="rio_overview", resampling="nearest")
        except Exception:
            pass
    return out


def _p2(n: int) -> int:
    """Largest power-of-two block dim <= 256 that divides sensibly for tiny grids."""
    b = 16
    while b * 2 <= min(256, max(16, n)):
        b *= 2
    return b


def stac_item(root: Path, version: str, gm: GraceMonth,
              bbox: tuple[float, float, float, float], checksum: str,
              git_commit: str, ingestion_run_id: str,
              uncertainty_cm: float | None,
              display_grid_deg: float = DISPLAY_GRID_DEG,
              baseline_period: str = BASELINE_PERIOD,
              processing_version: str = "inwo-grace-etl-1.0.0",
              revision_state: str = "final") -> dict:
    """Build the STAC-lite Item dict for one month (matches M0 §6.3 shape).

    ``spatial_support`` (effective mascon) is kept SEPARATE from
    ``display_grid_deg`` so display resolution never masquerades as physical
    resolution. uncertainty is the provider formal value (cm EWH) or null.
    """
    ts, te = month_bounds(gm.month)
    href = _rel_href(version, gm.month, "tif")
    unc = ({"sigma": round(float(uncertainty_cm), 4), "unit": UNIT, "type": "formal"}
           if uncertainty_cm is not None else None)
    return {
        "id": _asset_id(version, gm.month),
        "type": "Feature",
        "stac_version": "1.0.0",
        "bbox": list(bbox),
        "geometry": _bbox_polygon(bbox),
        "properties": {
            "datetime": _mid(ts, te),
            "start_datetime": ts,
            "end_datetime": te,
            "dataset_id": DATASET_ID,
            "dataset_version": version,
            "variable": VARIABLE,
            "unit": UNIT,
            "source_class": SOURCE_CLASS,
            "spatial_support": gm.spatial_support,       # EFFECTIVE (mascon)
            "spatial_support_note": "mascon footprint; basin/subbasin scale only, "
                                    "NOT per-reservoir",
            "display_grid_deg": display_grid_deg,        # SEPARATE display grid
            "baseline_period": baseline_period,
            "processing_version": processing_version,
            "revision_state": revision_state,
            "coverage": 1.0,
            "uncertainty": unc,
            "checksum": f"sha256:{checksum}",
            "git_commit": git_commit,
            "ingestion_run_id": ingestion_run_id,
        },
        "assets": {
            "data": {"href": href, "type": MEDIA_TYPE_COG, "roles": ["data"],
                     "title": "GRACE/GRACE-FO TWSA (cm EWH anomaly)"}
        },
    }


def write_stac_item(root: Path, version: str, item: dict) -> Path:
    month = item["properties"]["start_datetime"][:7]
    out = version_dir(root, version) / VARIABLE / month[:4] / \
        f"{DATASET_ID}_{VARIABLE}_{month}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(item, indent=2))
    return out


def write_collection(root: Path, version: str, items: list[dict],
                     gaps: list[tuple[str, str, str]]) -> Path:
    """Write the STAC-lite Collection manifest for this dataset version."""
    if items:
        starts = sorted(i["properties"]["start_datetime"] for i in items)
        ends = sorted(i["properties"]["end_datetime"] for i in items)
        interval = [[starts[0], ends[-1]]]
    else:
        interval = [[None, None]]
    coll = {
        "type": "Collection",
        "stac_version": "1.0.0",
        "id": f"{DATASET_ID}_{version}",
        "title": "GRACE/GRACE-FO TWSA (Nile basin) -- JPL mascon",
        "description": "Monthly Total Water Storage Anomaly, cm equivalent water "
                       "height, re-referenced to baseline " + BASELINE_PERIOD +
                       ". SATELLITE_RETRIEVAL of TOTAL water storage -- NOT "
                       "groundwater. Mascon support; basin/subbasin scale only.",
        "license": "proprietary",
        "extent": {"temporal": {"interval": interval}},
        "properties": {
            "dataset_id": DATASET_ID, "dataset_version": version,
            "variable": VARIABLE, "unit": UNIT, "source_class": SOURCE_CLASS,
            "spatial_support": SPATIAL_SUPPORT, "baseline_period": BASELINE_PERIOD,
            "n_items": len(items),
        },
        "gaps": [{"period_start": s, "period_end": e, "reason": r} for s, e, r in gaps],
        "links": [{"rel": "item", "href": _rel_href(version, i["properties"]["start_datetime"][:7], "json")}
                  for i in items],
    }
    out = version_dir(root, version) / "collection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coll, indent=2))
    return out


def _bbox_polygon(bbox):
    lo_x, lo_y, hi_x, hi_y = bbox
    return {"type": "Polygon", "coordinates": [[
        [lo_x, lo_y], [hi_x, lo_y], [hi_x, hi_y], [lo_x, hi_y], [lo_x, lo_y]]]}


def _mid(ts: str, te: str) -> str:
    from datetime import datetime, timezone
    a = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    b = datetime.strptime(te, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    mid = a + (b - a) / 2
    return mid.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# DB writers -- reuse the M0 tables (no DDL here).
# ---------------------------------------------------------------------------

def ensure_registered(conn, version: str) -> None:
    """Fail loudly if grace_twsa is not in dataset_registry.

    The registry is seeded from config/datasets.yaml by
    scripts/build_observatory_db.py. This adapter does NOT create the row -- it
    depends on the config-as-source-of-truth build having run first.
    """
    row = conn.execute(
        "SELECT source_class, is_anomaly, requires_baseline FROM dataset_registry "
        "WHERE dataset_id=?", (DATASET_ID,)).fetchone()
    if row is None:
        raise RuntimeError(
            f"{DATASET_ID} not in dataset_registry; run build_observatory_db.py "
            "(which seeds it from config/datasets.yaml) before ingesting GRACE")
    if row[0] != SOURCE_CLASS:
        raise RuntimeError(
            f"{DATASET_ID}.source_class={row[0]!r}; expected {SOURCE_CLASS!r}")


def upsert_ingestion_run(conn, *, version: str, processing_version: str,
                         param_hash: str, git_commit: str, status: str,
                         n_expected: int, n_written: int,
                         run_id: str | None = None) -> str:
    run_id = run_id or f"{DATASET_ID}:{version}:{param_hash[:12]}"
    conn.execute(
        "INSERT OR REPLACE INTO ingestion_run(run_id,dataset_id,dataset_version,"
        "processing_version,param_hash,status,attempt,started_at,finished_at,"
        "git_commit,n_expected,n_written,cursor,error) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, DATASET_ID, version, processing_version, param_hash, status,
         1, None, None, git_commit, n_expected, n_written, None, None))
    return run_id


def insert_lineage(conn, *, version: str, provider: str, time_start: str,
                   time_end: str, checksum: str, run_id: str, git_commit: str,
                   processing_version: str, coverage: float,
                   uncertainty_cm: float | None, n_written: int,
                   baseline_period: str = BASELINE_PERIOD,
                   spatial_support: str = SPATIAL_SUPPORT,
                   display_grid_deg: float = DISPLAY_GRID_DEG) -> int:
    """Insert one authoritative dataset_lineage row for this GRACE release.

    source_class/variable/unit are inherited from dataset_registry so the
    classification stays single-sourced. baseline_period is REQUIRED (anomaly).
    uncertainty is a JSON blob (median provider formal error) or NULL if the
    product publishes none -- never fabricated.
    """
    reg = conn.execute(
        "SELECT variable, unit, source_class FROM dataset_registry WHERE dataset_id=?",
        (DATASET_ID,)).fetchone()
    variable, unit, source_class = reg
    unc = (json.dumps({"sigma": round(float(uncertainty_cm), 4), "unit": unit,
                       "type": "formal",
                       "note": "median provider formal error over ingested months"})
           if uncertainty_cm is not None else None)
    qf = json.dumps({
        "gap_filled": False, "interpolated": False,
        "display_grid_deg": display_grid_deg,
        "spatial_support_policy": "basin-scale-only",
        "n_months": n_written,
    })
    cur = conn.execute(
        "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
        "unit,time_start,time_end,spatial_support,source_class,processing_method,"
        "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
        "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (DATASET_ID, version, provider, variable, unit, time_start, time_end,
         spatial_support, source_class,
         "GRACE/GRACE-FO mascon TWSA re-referenced to approved baseline; "
         "basin-scale COG per month (no infill)",
         processing_version, baseline_period, qf, float(coverage), unc,
         "final", run_id, checksum, git_commit, None))
    return cur.lastrowid


def insert_raster_asset(conn, *, version: str, month: str, href: str,
                        stac_item_href: str, checksum: str, lineage_id: int,
                        spatial_support: str = SPATIAL_SUPPORT,
                        display_grid_deg: float = DISPLAY_GRID_DEG) -> str:
    asset_id = _asset_id(version, month)
    ts, _ = month_bounds(month)
    conn.execute(
        "INSERT OR REPLACE INTO raster_asset(asset_id,dataset_id,dataset_version,"
        "variable,datetime,href,media_type,spatial_support,display_grid_deg,"
        "stac_item_href,lineage_id,checksum,revision_state) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (asset_id, DATASET_ID, version, VARIABLE, ts, href, MEDIA_TYPE_COG,
         spatial_support, display_grid_deg, stac_item_href, lineage_id, checksum,
         "final"))
    return asset_id


def insert_data_gaps(conn, *, gaps: list[tuple[str, str, str]], lineage_id: int
                     ) -> int:
    """Record contiguous missing-month runs as data_gap rows (absence, no infill).

    ``gaps`` = list of (period_start 'YYYY-MM', period_end 'YYYY-MM', reason).
    Returns the number of gap rows written.
    """
    n = 0
    for gs, ge, reason in gaps:
        conn.execute(
            "INSERT OR REPLACE INTO data_gap(dataset_id,period_start,period_end,"
            "reason,lineage_id) VALUES(?,?,?,?,?)",
            (DATASET_ID, gs, ge, reason, lineage_id))
        n += 1
    return n
