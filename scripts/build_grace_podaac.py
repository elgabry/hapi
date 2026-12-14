#!/usr/bin/env python
"""Ingest AUTHORITATIVE PO.DAAC GRACE mascon TWSA (INWO-GRACE-RASTER-001a).

DIRECT PO.DAAC source (earthaccess + ~/.netrc) for BOTH JPL RL06.3Mv04 mascon
products -- CRI is PRIMARY (default), standard is the expert comparison. Per
product this:

  1. ensures a verified local snapshot of the source granule (atomic download,
     size+checksum verify, idempotent rerun, max month FROM THE FILE);
  2. writes one Nile-clipped 0.5deg COG per observed month per band (TWSA cm +
     mascon_ID + valid-mask + uncertainty) -- REUSING grace_store.write_cog,
     nearest only, NO interpolation;
  3. builds the real mascon vector (native cell-union geometry + source IDs) and
     the per-mascon monthly series;
  4. recomputes the regional area-weighted-mean series over the Nile masks as a
     NEW product-identified dataset_version (CRI = new PRIMARY);
  5. writes DB provenance (grace_source_snapshot / grace_month_availability /
     grace_mascon / grace_mascon_monthly / raster_asset / dataset_lineage /
     ingestion_run / data_gap), the committed source manifest, and the committed
     product-identified regional CSV.

The GEE-derived grace_regional series is LEFT ACTIVE (the orchestrator supersedes
it after QC); a revision_event DRAFT recording the intended supersession is
written to docs/reports/.

Prereqs: python scripts/build_observatory_db.py   # seeds the registry rows

Usage:
  python scripts/build_grace_podaac.py                  # both products, full record
  python scripts/build_grace_podaac.py --products grace_jpl_rl063m04_cri
  python scripts/build_grace_podaac.py --no-download     # use verified local snapshot only
"""
from __future__ import annotations

import argparse
import hashlib
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import grace_podaac as P
from core.ingestion import grace_podaac_store as PS
from core.analytics import grace_podaac_regional as PR

DB = ROOT / "data" / "inwo_observatory.sqlite"
GRACE_DIR = ROOT / "data" / "grace"
REGIONS_YAML = ROOT / "config" / "grace_regions.yaml"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
PROCESSING_VERSION = "inwo-grace-podaac-1.0.0"


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip()


def _snapshot_from_manifest(product: P.GraceProduct) -> dict:
    """Build a snapshot dict from the local granule WITHOUT the network."""
    mp = P.manifest_path(ROOT, product)
    if not mp.exists():
        sys.exit(f"[podaac] no manifest for {product.internal_id} and --no-download "
                 "set; run once online first.")
    import json
    man = json.loads(mp.read_text())
    fn = man["source"]["filename"]
    path = P.granule_path(ROOT, product, fn)
    if not path.exists():
        sys.exit(f"[podaac] granule {path} missing and --no-download set.")
    cks = P.sha256_file(path)
    if cks != man["source"]["sha256"]:
        sys.exit(f"[podaac] local granule checksum drift for {product.internal_id}.")
    meta = P.read_netcdf_metadata(path, product)
    return {"filename": fn, "path": str(path.relative_to(ROOT)), "sha256": cks,
            "size_bytes": path.stat().st_size, "url": man["source"].get("url", ""),
            "downloaded": False, "superseded": False, "superseded_manifest": None,
            **meta, "product_identity": product.identity()}


def ingest_product(conn, product: P.GraceProduct, *, commit: str,
                   download: bool) -> dict:
    print(f"\n[podaac] === {product.internal_id} "
          f"(CRI={product.coastline_resolution_improvement}, "
          f"primary={product.is_primary}) ===")
    if download:
        snap = P.ensure_granule(ROOT, product)
    else:
        snap = _snapshot_from_manifest(product)
    print(f"  granule    : {snap['filename']}")
    print(f"  sha256     : {snap['sha256']}")
    print(f"  record     : {snap['first_month']}..{snap['last_month']} "
          f"(n_observed={snap['n_observed']}) FROM FILE")
    print(f"  baseline   : {snap['baseline_attr']} (verified)")
    if snap.get("superseded"):
        print(f"  ** provider REPROCESSED: checksum changed vs prior manifest **")

    granule = P.granule_path(ROOT, product, snap["filename"])
    grids = P.open_month_grids(granule, product)
    observed = sorted(grids)
    first, last = observed[0], observed[-1]
    expected = P.enumerate_expected_months(first, last)
    missing = P.find_missing_months(observed, first, last)
    gap_runs = P.contiguous_gaps(missing)
    gaps = [(gs, ge, P.gap_reason(gs, ge)) for gs, ge in gap_runs]
    coverage = len(observed) / len(expected) if expected else 0.0
    print(f"  months     : {len(observed)} observed / {len(expected)} expected "
          f"({len(missing)} missing, {len(gaps)} gap runs); coverage={coverage:.3f}")

    # ---- write COGs (durable; outside the DB rebuild) ---------------------
    month_bands: dict[str, dict] = {}
    per_cog_cks: list[str] = []
    for i, m in enumerate(observed, 1):
        bands = PS.write_month_cogs(ROOT, product, grids[m])
        month_bands[m] = bands
        per_cog_cks.extend(cks for _, cks in bands.values())
        if i == 1 or i % 60 == 0 or i == len(observed):
            print(f"    [{i}/{len(observed)}] {m}: {list(bands)} "
                  f"grid {grids[m].twsa_cm.shape}")
    release_cks = hashlib.sha256("".join(per_cog_cks).encode()).hexdigest()

    # ---- mascon vector + per-mascon monthly series ------------------------
    mascon_features = PS.build_mascon_features(grids[last], product)
    mascon_series = PS.mascon_monthly_series(grids)
    print(f"  mascons    : {len(mascon_features)} (in Nile clip); "
          f"per-mascon monthly rows={sum(len(v) for v in mascon_series.values())}")

    # ---- regional recompute (new product-identified dataset_version) ------
    regions = PR.load_regions(REGIONS_YAML, BASIN_GEOJSON, SUBBASINS_GEOJSON)
    masks = PR.build_region_masks(grids[last], regions)
    regional = PR.recompute_regional(grids, masks)
    reg_rows = PR.series_rows(product, regional)
    for reg in regions:
        n = len(regional[reg["region_id"]])
        print(f"    region {reg['region_id']:12s}: {n} months")

    # ---- availability list ------------------------------------------------
    reason_by_month = {}
    for gs, ge, reason in gaps:
        for mm in P.enumerate_expected_months(gs, ge):
            reason_by_month[mm] = reason
    availability = []
    for m in expected:
        if m in grids:
            availability.append({"month": m, "status": "observed", "has_raster": 1})
        else:
            availability.append({"month": m, "status": "missing",
                                 "reason": reason_by_month.get(m,
                                     "grace_monthly_dropout_no_solution"),
                                 "has_raster": 0})

    # ---- DB rows ----------------------------------------------------------
    PS.ensure_registered(conn, product.internal_id)
    param_hash = hashlib.sha256(
        f"{product.internal_id}|{snap['sha256']}|{PROCESSING_VERSION}".encode()).hexdigest()
    run_id = PS.upsert_ingestion_run(
        conn, dataset_id=product.internal_id, version=product.stamp_version,
        processing_version=PROCESSING_VERSION, param_hash=param_hash,
        git_commit=commit, status="running", n_expected=len(expected), n_written=0)

    from core.ingestion.grace import month_bounds
    ts_first, _ = month_bounds(first)
    _, te_last = month_bounds(last)
    uncs = [np.nanmedian(grids[m].uncertainty_cm) for m in observed
            if grids[m].uncertainty_cm is not None]
    median_unc = float(np.median(uncs)) if uncs else None

    lineage_id = PS.insert_lineage(
        conn, dataset_id=product.internal_id, version=product.stamp_version,
        product=product, time_start=ts_first, time_end=te_last,
        checksum=release_cks, run_id=run_id, git_commit=commit,
        processing_version=PROCESSING_VERSION, coverage=coverage,
        uncertainty_cm=median_unc, n_written=len(observed),
        processing_method=("PO.DAAC JPL RL06.3Mv04 mascon TWSA (baseline "
                           "2004.0-2009.999 pre-removed); Nile-clipped 0.5deg COG "
                           "per month (nearest only, no infill); "
                           f"CRI={product.coastline_resolution_improvement}"))
    from core.ingestion.grace_podaac import utc_now_iso
    PS.insert_snapshot(conn, product=product, snapshot=snap, n_missing=len(missing),
                       git_commit=commit, lineage_id=lineage_id,
                       ingested_at=utc_now_iso())
    n_avail = PS.insert_availability(conn, product=product, availability=availability)
    n_masc = PS.insert_mascons(conn, product=product, features=mascon_features,
                               lineage_id=lineage_id)
    n_mm = PS.insert_mascon_monthly(conn, product=product, series=mascon_series,
                                    lineage_id=lineage_id)
    n_ra = PS.insert_raster_assets(conn, product=product, month_bands=month_bands,
                                   lineage_id=lineage_id)
    n_gap = PS.insert_data_gaps(conn, dataset_id=product.internal_id, gaps=gaps,
                                lineage_id=lineage_id)
    PS.upsert_ingestion_run(
        conn, dataset_id=product.internal_id, version=product.stamp_version,
        processing_version=PROCESSING_VERSION, param_hash=param_hash,
        git_commit=commit, status="completed", n_expected=len(expected),
        n_written=len(observed), run_id=run_id)

    # ---- committed artifacts (manifest + regional CSV) --------------------
    PS.write_manifest(ROOT, product, snap, month_bands, mascon_features, availability)
    PR.write_series_csv(GRACE_DIR, reg_rows)

    print(f"  DB rows    : lineage={lineage_id} raster_asset+={n_ra} "
          f"mascon={n_masc} mascon_monthly={n_mm} availability={n_avail} "
          f"data_gap={n_gap}")
    return {
        "product": product, "snapshot": snap, "grids": grids, "gaps": gaps,
        "regional": regional, "coverage": coverage, "n_rasters": n_ra,
        "mascon_features": mascon_features, "observed": observed,
        "expected": expected, "missing": missing, "lineage_id": lineage_id,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--products", nargs="*", default=list(P.PRODUCTS),
                    help="internal product ids (default: both; CRI + standard)")
    ap.add_argument("--no-download", action="store_true",
                    help="use the verified local snapshot only (no network)")
    args = ap.parse_args()

    if not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 "run `python scripts/build_observatory_db.py` first.")

    commit = _git_commit()
    conn = sqlite3.connect(DB)
    conn.execute("PRAGMA foreign_keys=ON")
    results = {}
    for pid in args.products:
        product = P.product_by_id(pid)
        results[pid] = ingest_product(conn, product, commit=commit,
                                      download=not args.no_download)
    # Bring the LIVE DB's regional series up to the CSV just written: without
    # this, grace_regional only refreshes on a full no-network rebuild and a
    # daily release check leaves it one release behind the mascon record.
    regional_counts = PR.reingest_podaac_regional(
        conn, GRACE_DIR, git_commit=commit, processing_version=PROCESSING_VERSION)
    print(f"[podaac] grace_regional re-ingested from CSV: "
          f"{regional_counts['grace_regional']} rows")
    conn.commit()

    print("\n[podaac] BUILD SUMMARY")
    for pid, r in results.items():
        prod = r["product"]
        print(f"  {pid:30s} primary={prod.is_primary} "
              f"record={r['snapshot']['first_month']}..{r['snapshot']['last_month']} "
              f"rasters={r['n_rasters']} coverage={r['coverage']:.3f}")
    conn.close()
    return results


if __name__ == "__main__":
    main()
