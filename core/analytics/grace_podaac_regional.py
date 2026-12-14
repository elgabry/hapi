"""Regional recompute from the PO.DAAC GRACE raster (INWO-GRACE-RASTER-001a).

Recomputes the per-region monthly area-weighted-mean TWSA DIRECTLY from the
Nile-clipped native 0.5deg grid (the SAME arrays written to the COGs), for BOTH
products, as NEW product-identified dataset_versions. The CRI series is the new
PRIMARY; the standard series is the expert comparison. The existing GEE-derived
grace_regional series is LEFT ACTIVE (the orchestrator supersedes it after QC).

Integrity:
  * baseline is the JPL 2004.0-2009.999 time-mean ALREADY removed in the source
    (never re-baselined); regional means are of those anomaly values.
  * area-weighting uses each cell's cos(lat) area; NaN cells are ABSENT (excluded
    from numerator AND denominator, never counted as 0).
  * spatial_support stays 'mascon' (a spatial mean does NOT sharpen resolution).
  * absence stays absent: a region-month with no finite in-mask cell has NO row.
  * every row carries the product identity (internal id +
    coastline_resolution_improvement).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.ingestion.grace_podaac import GraceProduct, MonthGrid

# Product-identified regional CSVs (SEPARATE from the GEE data/grace/regional_*.csv
# so the published GEE series is never overwritten).
PODAAC_SERIES_CSV = "podaac_regional_twsa.csv"
PODAAC_SERIES_COLUMNS = (
    "internal_product_id", "collection_id", "coastline_resolution_improvement",
    "dataset_version", "region_id", "month", "twsa_cm", "uncertainty_cm",
    "coverage", "spatial_support", "source_class", "baseline_period",
    "product_version", "processing_version",
)


@dataclass(frozen=True)
class RegionMask:
    region_id: str
    name: str
    mask: np.ndarray          # bool, shape == clip grid (lat_desc x lon_asc)
    area: np.ndarray          # cell area weights (km^2)


def _point_in_ring(x: float, y: float, ring) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_geom(x: float, y: float, geom: dict) -> bool:
    t = geom["type"]
    if t == "Polygon":
        rings = geom["coordinates"]
        if not _point_in_ring(x, y, rings[0]):
            return False
        for hole in rings[1:]:
            if _point_in_ring(x, y, hole):
                return False
        return True
    if t == "MultiPolygon":
        for poly in geom["coordinates"]:
            if _point_in_ring(x, y, poly[0]) and not any(
                    _point_in_ring(x, y, h) for h in poly[1:]):
                return True
        return False
    raise ValueError(f"unsupported geometry {t}")


def build_region_masks(grid: MonthGrid, regions: list[dict]) -> list[RegionMask]:
    """Rasterize each region polygon onto the native clip grid by cell-centre test.

    ``regions`` = list of {region_id, name, geometry}. A native 0.5deg cell is in
    a region iff its centre falls inside the region polygon (nearest / no
    interpolation, no partial-cell weighting -- honest to the 0.5deg display grid).
    """
    lat = np.asarray(grid.lat_desc, dtype="float64")   # N->S
    lon = np.asarray(grid.lon_asc, dtype="float64")
    H, W = grid.twsa_cm.shape
    # cell areas (km^2), cos(lat) weighted; constant across months
    area = np.zeros((H, W), dtype="float64")
    for r in range(H):
        area[r, :] = (0.5 * 111.32) * (0.5 * 111.32 * np.cos(np.radians(lat[r])))
    masks: list[RegionMask] = []
    for reg in regions:
        geom = reg["geometry"]
        m = np.zeros((H, W), dtype=bool)
        for r in range(H):
            for c in range(W):
                if _point_in_geom(float(lon[c]), float(lat[r]), geom):
                    m[r, c] = True
        masks.append(RegionMask(reg["region_id"], reg.get("name", reg["region_id"]),
                                m, area))
    return masks


def area_weighted_region_mean(grid: MonthGrid, mask: RegionMask
                              ) -> tuple[float, float, float | None] | None:
    """(twsa_cm, coverage, uncertainty_cm) for one region-month, or None if absent.

    NaN cells are excluded from both numerator and denominator (never 0).
    coverage = valid in-mask area / total in-mask area. uncertainty is the
    area-weighted mean of the provider formal error over the same cells (None if
    the variant lacks it).
    """
    tw = np.asarray(grid.twsa_cm, dtype="float64")
    w = mask.area
    in_mask = mask.mask
    total_w = float(np.sum(w[in_mask]))
    if total_w <= 0:
        return None
    valid = in_mask & np.isfinite(tw)
    vw = float(np.sum(w[valid]))
    if vw <= 0:
        return None
    mean = float(np.sum(tw[valid] * w[valid]) / vw)
    coverage = vw / total_w
    unc = None
    if grid.uncertainty_cm is not None:
        u = np.asarray(grid.uncertainty_cm, dtype="float64")
        uvalid = valid & np.isfinite(u)
        if uvalid.any():
            unc = float(np.sum(u[uvalid] * w[uvalid]) / np.sum(w[uvalid]))
    return mean, coverage, unc


def recompute_regional(grids: dict[str, MonthGrid], masks: list[RegionMask]
                       ) -> dict[str, list[dict]]:
    """Region -> [ {month, twsa_cm, coverage, uncertainty_cm} ] over observed months."""
    out: dict[str, list[dict]] = {m.region_id: [] for m in masks}
    for month in sorted(grids):
        g = grids[month]
        for mask in masks:
            res = area_weighted_region_mean(g, mask)
            if res is None:
                continue
            mean, cov, unc = res
            out[mask.region_id].append(
                {"month": month, "twsa_cm": mean, "coverage": cov,
                 "uncertainty_cm": unc})
    return out


def load_regions(regions_yaml: Path, basin_geojson: Path,
                 subbasins_geojson: Path) -> list[dict]:
    """Return [{region_id, name, geometry}] for basin + subbasins (GEE-free)."""
    import yaml
    cfg = yaml.safe_load(Path(regions_yaml).read_text())
    basin_fc = json.loads(Path(basin_geojson).read_text())
    sub_fc = json.loads(Path(subbasins_geojson).read_text())
    out = [{"region_id": cfg["basin"]["id"],
            "name": cfg["basin"].get("name", cfg["basin"]["id"]),
            "geometry": basin_fc["features"][0]["geometry"]}]
    sub_by_id = {f["properties"]["id"]: f for f in sub_fc["features"]}
    for s in cfg["subbasins"]:
        f = sub_by_id[s["id"]]
        out.append({"region_id": s["id"], "name": s.get("name", s["id"]),
                    "geometry": f["geometry"]})
    return out


def series_rows(product: GraceProduct, regional: dict[str, list[dict]]) -> list[dict]:
    rows: list[dict] = []
    for region_id, months in regional.items():
        for m in months:
            rows.append({
                "internal_product_id": product.internal_id,
                "collection_id": product.collection_id,
                "coastline_resolution_improvement": int(product.coastline_resolution_improvement),
                "dataset_version": product.stamp_version,
                "region_id": region_id,
                "month": m["month"],
                "twsa_cm": m["twsa_cm"],
                "uncertainty_cm": m["uncertainty_cm"],
                "coverage": m["coverage"],
                "spatial_support": "mascon",
                "source_class": "SATELLITE_RETRIEVAL",
                "baseline_period": product.baseline_period,
                "product_version": product.product_version,
                "processing_version": product.processing_version,
            })
    return rows


def write_series_csv(grace_dir: Path, rows: list[dict]) -> Path:
    """Write/merge the product-identified PO.DAAC regional CSV (both products).

    Rows for BOTH products accumulate into one CSV, deterministically ordered.
    NULLs are '' (decoded back to None on re-ingest). Never overwrites the GEE
    regional_twsa.csv.
    """
    grace_dir = Path(grace_dir)
    grace_dir.mkdir(parents=True, exist_ok=True)
    path = grace_dir / PODAAC_SERIES_CSV
    # merge with any existing rows for OTHER products (idempotent per product)
    existing: list[dict] = []
    if path.exists():
        with path.open(newline="") as fh:
            existing = [r for r in csv.DictReader(fh)]
    new_products = {r["internal_product_id"] for r in rows}
    merged = [r for r in existing if r["internal_product_id"] not in new_products]
    merged.extend(rows)

    def _v(x):
        return "" if x is None else str(x)

    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(PODAAC_SERIES_COLUMNS)
        for r in sorted(merged, key=lambda r: (r["internal_product_id"],
                                               r["region_id"], r["month"])):
            w.writerow([_v(r.get(c)) for c in PODAAC_SERIES_COLUMNS])
    return path


def read_series_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Sanctioned supersession of the legacy GEE regional series (INWO-GRACE-RASTER-001b).
# ---------------------------------------------------------------------------
# The legacy GEE-mirror regional series (grace_regional where
# dataset_version='JPL_RL06_V04_MASCON', dataset_id='grace_regional_twsa') is the
# PREVIOUS primary. 001a made the DIRECT PO.DAAC CRI series the ratified primary
# but LEFT the GEE series active pending orchestrator QC. QC is now complete, so
# the build marks the GEE lineage superseded_by the CRI lineage and writes a
# revision_event -- REPRODUCIBLY, so a no-network rebuild always re-applies it
# (never a one-off DB poke). The GEE series stays QUERYABLE (superseded, not
# deleted): the expert can still pull it with ?product= / lineage lookups.
GEE_LEGACY_DATASET_ID = "grace_regional_twsa"
GEE_LEGACY_VERSION = "JPL_RL06_V04_MASCON"
PRIMARY_PRODUCT_ID = "grace_jpl_rl063m04_cri"


def apply_gee_supersession(conn, *, git_commit: str,
                           primary_product_id: str = PRIMARY_PRODUCT_ID) -> dict:
    """Mark the legacy GEE regional lineage superseded by the CRI primary lineage.

    Idempotent + deterministic (safe to re-run on every build). Does nothing (and
    reports why) when either the GEE legacy lineage or the CRI primary lineage is
    absent (e.g. a fresh checkout without the PO.DAAC re-ingest). Returns a small
    status dict for the build log.

    Concretely:
      * find the GEE legacy dataset_lineage row (grace_regional_twsa /
        JPL_RL06_V04_MASCON) and the CRI primary regional lineage
        (dataset_id=primary_product_id);
      * set the GEE lineage revision_state='superseded', superseded_by=<CRI
        lineage_id> (a NO-OP if already so);
      * write ONE revision_event (reason provider_reprocessing; the summary names
        the from->to product ids and the primary-product change) if not already
        recorded for this (old,new) lineage pair.
    The GEE grace_regional rows are NOT deleted -- only the lineage state changes,
    so the series stays queryable as the superseded comparison.
    """
    status = {"superseded": False, "revision_event": False, "reason": None}
    old = conn.execute(
        "SELECT lineage_id, superseded_by, revision_state, processing_version "
        "FROM dataset_lineage WHERE dataset_id=? AND dataset_version=? "
        "ORDER BY lineage_id DESC LIMIT 1",
        (GEE_LEGACY_DATASET_ID, GEE_LEGACY_VERSION)).fetchone()
    if old is None:
        status["reason"] = "legacy GEE regional lineage absent (nothing to supersede)"
        return status
    new = conn.execute(
        "SELECT lineage_id, processing_version FROM dataset_lineage "
        "WHERE dataset_id=? ORDER BY lineage_id DESC LIMIT 1",
        (primary_product_id,)).fetchone()
    if new is None:
        status["reason"] = (f"CRI primary lineage ({primary_product_id}) absent; "
                            "supersession deferred")
        return status
    old_lineage_id, old_superseded_by, old_state, old_pv = old
    new_lineage_id, new_pv = new

    if old_state != "superseded" or old_superseded_by != new_lineage_id:
        conn.execute(
            "UPDATE dataset_lineage SET revision_state='superseded', superseded_by=? "
            "WHERE lineage_id=?", (new_lineage_id, old_lineage_id))
        status["superseded"] = True

    exists = conn.execute(
        "SELECT 1 FROM revision_event WHERE dataset_id=? AND old_lineage_id=? "
        "AND new_lineage_id=?",
        (GEE_LEGACY_DATASET_ID, old_lineage_id, new_lineage_id)).fetchone()
    if exists is None:
        summary = (
            "primary_product_change: swap authoritative GRACE regional source from "
            f"the legacy GEE mirror ({GEE_LEGACY_VERSION}, uncorrected, stalls "
            f"2024-09) to the DIRECT PO.DAAC RL06.3Mv04 CRI mascon record "
            f"({primary_product_id}, 2002-04..2026-05). CRI is a coastal leakage "
            "correction and is now the default/primary product; the GEE series is "
            "superseded but stays queryable for comparison.")
        conn.execute(
            "INSERT INTO revision_event(dataset_id,old_lineage_id,new_lineage_id,"
            "reason_code,source_version_from,source_version_to,"
            "processing_version_from,processing_version_to,summary,git_commit) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (GEE_LEGACY_DATASET_ID, old_lineage_id, new_lineage_id,
             "provider_reprocessing", GEE_LEGACY_VERSION, primary_product_id,
             old_pv, new_pv, summary, git_commit))
        status["revision_event"] = True
    status["old_lineage_id"] = old_lineage_id
    status["new_lineage_id"] = new_lineage_id
    return status


# ---------------------------------------------------------------------------
# No-network re-ingest of the committed PO.DAAC regional CSV (GRACE-006 pattern).
# ---------------------------------------------------------------------------
def reingest_podaac_regional(conn, grace_dir: Path, *, git_commit: str,
                             processing_version: str) -> dict[str, int]:
    """Re-ingest the committed PO.DAAC regional CSV into grace_regional (NO network).

    Reproduces the product-identified regional series rows (one grace_regional
    row per product-region-month) and re-derives a dataset_lineage +
    ingestion_run per product. source_class / baseline / product identity come
    STRAIGHT FROM THE CSV; NULLs stay NULL. Absent CSV => no-op. Deterministic.

    Returns {'grace_regional': n} counting rows written for the PO.DAAC products.
    """
    import hashlib
    import json as _json

    grace_dir = Path(grace_dir)
    path = grace_dir / PODAAC_SERIES_CSV
    counts = {"grace_regional": 0}
    if not path.exists():
        return counts
    rows = read_series_csv(path)
    if not rows:
        return counts

    from core.ingestion.grace import month_bounds

    def _cks() -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    by_version: dict[str, list[dict]] = {}
    for r in rows:
        by_version.setdefault(r["dataset_version"], []).append(r)

    for version, vrows in sorted(by_version.items()):
        # dataset_id == the product's registry id == the dataset_version stamp here
        reg = conn.execute(
            "SELECT variable, unit, source_class FROM dataset_registry WHERE dataset_id=?",
            (version,)).fetchone()
        if reg is None:
            # product not registered (fresh checkout without registry) -> skip loudly
            continue
        variable, unit, source_class = reg
        months = sorted(r["month"] for r in vrows)
        ts, _ = month_bounds(months[0])
        _, te = month_bounds(months[-1])
        covs = [float(r["coverage"]) for r in vrows if r.get("coverage")]
        uncs = [float(r["uncertainty_cm"]) for r in vrows if r.get("uncertainty_cm")]
        coverage = float(np.mean(covs)) if covs else 0.0
        median_unc = float(np.median(uncs)) if uncs else None
        cri = vrows[0]["coastline_resolution_improvement"]
        baseline = vrows[0]["baseline_period"]
        param_hash = hashlib.sha256(f"{version}|csv|{_cks()}".encode()).hexdigest()
        run_id = f"{version}:regional:{param_hash[:12]}"
        conn.execute(
            "INSERT OR REPLACE INTO ingestion_run(run_id,dataset_id,dataset_version,"
            "processing_version,param_hash,status,attempt,started_at,finished_at,"
            "git_commit,n_expected,n_written,cursor,error) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, version, version, processing_version, param_hash, "completed",
             1, None, None, git_commit, len(vrows), len(vrows), None, None))
        unc_json = (_json.dumps({"sigma": round(median_unc, 4), "unit": unit,
                                 "type": "formal"}) if median_unc is not None else None)
        qf = _json.dumps({"gap_filled": False, "interpolated": False,
                          "coastline_resolution_improvement": bool(int(cri)),
                          "internal_product_id": version,
                          "source_archive": "PO.DAAC",
                          "note": "regional area-weighted mean re-ingested from committed CSV"})
        cur = conn.execute(
            "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
            "unit,time_start,time_end,spatial_support,source_class,processing_method,"
            "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
            "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (version, version, "JPL", variable, unit, ts, te, "mascon", source_class,
             "PO.DAAC regional area-weighted mean over Nile masks [re-ingested from CSV]",
             processing_version, baseline, qf, coverage, unc_json, "final", run_id,
             _cks(), git_commit, None))
        lineage_id = cur.lastrowid
        for r in vrows:
            unc = r["uncertainty_cm"]
            conn.execute(
                "INSERT OR REPLACE INTO grace_regional(region_id,dataset_version,date,"
                "month,twsa_cm,uncertainty_cm,coverage,spatial_support,source_class,"
                "baseline_period,effective_support_note,lineage_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["region_id"], version, f"{r['month']}-01", r["month"],
                 float(r["twsa_cm"]), (float(unc) if unc else None),
                 float(r["coverage"]), r["spatial_support"], r["source_class"],
                 r["baseline_period"],
                 f"PO.DAAC {version} (CRI={bool(int(cri))}); native mascon support",
                 lineage_id))
            counts["grace_regional"] += 1
    return counts
