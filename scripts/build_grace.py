#!/usr/bin/env python
"""Ingest GRACE/GRACE-FO TWSA (JPL mascon) over the Nile basin (INWO-GRACE-001).

Fetches monthly Total Water Storage Anomaly (liquid water equivalent thickness,
cm EWH) from the real JPL RL06 mascon GEE collection
(NASA/GRACE/MASS_GRIDS_V04/MASCON), re-references every month to the approved
anomaly baseline 2004-01/2009-12, and persists each month as a Cloud-Optimized
GeoTIFF + STAC-lite Item under data/rasters/grace_twsa/<version>/. It then writes
raster_asset + dataset_lineage + ingestion_run rows into the observatory DB, and
records the honest missing-month set (notably the 2017-2018 GRACE->GRACE-FO gap)
as data_gap rows -- NO synthetic infill, NO interpolation.

Scientific integrity (binding):
  - TWSA is SATELLITE_RETRIEVAL of TOTAL water storage -- NEVER groundwater.
  - Absence is a first-class value: missing months stay ABSENT.
  - Effective mascon spatial_support is stored SEPARATELY from the display grid.
  - Uncertainty is the provider formal error (or NULL if unpublished) -- never
    fabricated.

Prereqs (order matters):
  1. python scripts/build_observatory_db.py   # seeds grace_twsa in dataset_registry
  2. python scripts/build_grace.py [--start YYYY-MM --end YYYY-MM]

data/rasters/ is durable + gitignored and is NOT reset by the DB rebuild. This
script only appends; re-running is idempotent per (version, baseline, window).

Usage:
  python scripts/build_grace.py                         # default window (see below)
  python scripts/build_grace.py --start 2018-06 --end 2020-12
  python scripts/build_grace.py --baseline 2004-01/2009-12 --start 2002-04 --end 2024-09

The GRACE fetch is slow (one getInfo per month). The DEFAULT window is modest
(2018-06 .. latest) to keep an interactive run quick while still exercising the
GRACE-FO era. Widen --start to ingest the full record. The baseline window is
ALWAYS fetched (needed for re-referencing) even if outside [start,end].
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

from core.ingestion import grace as G
from core.ingestion import grace_store as S

DB = ROOT / "data" / "inwo_observatory.sqlite"
PROCESSING_VERSION = "inwo-grace-etl-1.0.0"
DEFAULT_START = "2018-06"          # modest default: GRACE-FO era onward


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip()


def _fetch_month_array(provider: G.GraceProvider, month: str):
    """Fetch one month's basin grid as a numpy float32 array (rows N->S).

    Returns (array, uncertainty_cm) or (None, None) if the month is absent.
    """
    img = provider.month_image(month)
    if img is None:
        return None, None
    ee = provider._ee
    region = ee.Geometry.Rectangle(list(provider.bbox))
    rect = img.sampleRectangle(region=region, defaultValue=-9999)
    arr = np.array(rect.get(G.VARIABLE).getInfo(), dtype="float32")
    arr[arr == -9999] = np.nan
    # provider formal uncertainty band, basin-mean (may be absent)
    unc = None
    try:
        u = (provider.collection().filterDate(f"{month}-01", G._month_exclusive_end(month))
             .first().select("uncertainty").clip(region)
             .reduceRegion(ee.Reducer.mean(), region,
                           provider.collection().first().select(G.VARIABLE)
                           .projection().nominalScale(),
                           maxPixels=int(1e9), bestEffort=True)
             .get("uncertainty").getInfo())
        unc = float(u) if u is not None else None
    except Exception:
        unc = None
    return arr, unc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=DEFAULT_START, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM (default: latest available)")
    ap.add_argument("--baseline", default=G.BASELINE_PERIOD,
                    help="anomaly baseline window YYYY-MM/YYYY-MM")
    ap.add_argument("--collection", default=G.DEFAULT_COLLECTION)
    ap.add_argument("--version", default=G.DEFAULT_DATASET_VERSION,
                    help="dataset_version stamped on lineage/STAC/rasters")
    ap.add_argument("--dry-run", action="store_true",
                    help="fetch + report months/gaps but write nothing")
    args = ap.parse_args()

    G.parse_period(args.baseline)      # validate loudly
    b_lo, b_hi = G.parse_period(args.baseline)

    if not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 f"run `python scripts/build_observatory_db.py` first "
                 f"(it seeds grace_twsa in dataset_registry).")

    provider = G.GraceProvider(collection_id=args.collection,
                               dataset_version=args.version)

    # --- discover the provider's available months --------------------------
    print(f"[grace] provider collection: {args.collection}")
    avail = provider.available_months()             # metadata only (fast-ish)
    avail_months = [r["month"] for r in avail]
    if not avail_months:
        sys.exit("[grace] provider returned no months -- aborting (no infill).")
    prov_first, prov_last = avail_months[0], avail_months[-1]
    end = args.end or prov_last
    start = args.start
    print(f"[grace] provider span {prov_first}..{prov_last} "
          f"({len(avail_months)} months); ingest window {start}..{end}; "
          f"baseline {args.baseline}")

    # Months we intend to ingest = expected grid ∩ provider-available.
    expected = G.enumerate_expected_months(start, end)
    to_ingest = [m for m in expected if m in set(avail_months)]
    # Baseline months must also be fetched to compute the reference mean.
    baseline_months = [m for m in G.enumerate_expected_months(b_lo, b_hi)
                       if m in set(avail_months)]
    fetch_set = sorted(set(to_ingest) | set(baseline_months))
    print(f"[grace] fetching {len(fetch_set)} month grids "
          f"({len(to_ingest)} in window + {len(set(baseline_months) - set(to_ingest))} extra baseline months)")

    # --- fetch each month's grid (absence stays absence) -------------------
    grids: dict[str, np.ndarray] = {}
    raw_by_month: dict[str, G.GraceMonth] = {}
    unc_by_month: dict[str, float | None] = {}
    for i, m in enumerate(fetch_set, 1):
        arr, unc = _fetch_month_array(provider, m)
        if arr is None:
            print(f"  [{i}/{len(fetch_set)}] {m}: ABSENT (no provider solution)")
            continue
        grids[m] = arr
        unc_by_month[m] = unc
        ts, te = G.month_bounds(m)
        # basin-mean raw value drives the baseline math
        raw_mean = float(np.nanmean(arr))
        raw_by_month[m] = G.GraceMonth(month=m, lwe_cm=raw_mean, uncertainty_cm=unc,
                                       time_start=ts, time_end=te,
                                       dataset_version=args.version)
        print(f"  [{i}/{len(fetch_set)}] {m}: grid {arr.shape} "
              f"basin-mean {raw_mean:+.2f} cm_ewh unc={unc}")

    if not raw_by_month:
        sys.exit("[grace] no months fetched -- aborting.")

    # --- re-reference to the baseline window -------------------------------
    baseline_mean = G.baseline_mean(list(raw_by_month.values()), args.baseline)
    print(f"[grace] baseline mean over {args.baseline} = {baseline_mean:+.4f} cm_ewh "
          f"(subtracted from every month)")

    # --- honest missing-month accounting -----------------------------------
    present_in_window = [m for m in to_ingest if m in grids]
    missing = G.find_missing_months(present_in_window, start, end)
    gap_runs = G.contiguous_gaps(missing)
    gaps = [(gs, ge, G.gap_reason(gs, ge)) for gs, ge in gap_runs]
    coverage = (len(present_in_window) / len(expected)) if expected else 0.0
    print(f"[grace] window coverage {coverage:.3f} "
          f"({len(present_in_window)}/{len(expected)} months); "
          f"{len(gaps)} gap run(s):")
    for gs, ge, r in gaps:
        print(f"        GAP {gs}..{ge}  reason={r}")

    if args.dry_run:
        print("[grace] --dry-run: nothing written.")
        return

    # --- persist (rasters OUTSIDE the DB-rebuild loop) ---------------------
    commit = _git_commit()
    param_hash = hashlib.sha256(
        f"{S.DATASET_ID}|{args.version}|{args.baseline}|{start}|{end}|"
        f"{args.collection}|{PROCESSING_VERSION}".encode()).hexdigest()

    conn = sqlite3.connect(DB)
    S.ensure_registered(conn, args.version)

    written_months = sorted(present_in_window)
    unc_values = [unc_by_month[m] for m in written_months if unc_by_month.get(m) is not None]
    median_unc = float(np.median(unc_values)) if unc_values else None

    run_id = S.upsert_ingestion_run(
        conn, version=args.version, processing_version=PROCESSING_VERSION,
        param_hash=param_hash, git_commit=commit, status="running",
        n_expected=len(expected), n_written=0)

    ts_first, _ = G.month_bounds(written_months[0])
    _, te_last = G.month_bounds(written_months[-1])

    # write COGs + STAC items; collect checksums for the release-level digest
    per_month_checksums: list[str] = []
    items: list[dict] = []
    written_assets = []
    for m in written_months:
        arr = grids[m] - baseline_mean          # re-referenced grid (cm EWH anomaly)
        cog = S.write_cog(ROOT, args.version, m, arr, provider.bbox,
                          provider.display_grid_deg)
        cks = S.sha256_file(cog)
        per_month_checksums.append(cks)
        gm = raw_by_month[m]
        item = S.stac_item(ROOT, args.version, gm, provider.bbox, cks, commit,
                           run_id, unc_by_month.get(m),
                           display_grid_deg=provider.display_grid_deg,
                           baseline_period=args.baseline,
                           processing_version=PROCESSING_VERSION)
        S.write_stac_item(ROOT, args.version, item)
        items.append(item)
        written_assets.append((m, cks))

    # release-level checksum = digest over per-month COG checksums (stable, real)
    release_checksum = hashlib.sha256("".join(per_month_checksums).encode()).hexdigest()

    lineage_id = S.insert_lineage(
        conn, version=args.version, provider=G.PROVIDER, time_start=ts_first,
        time_end=te_last, checksum=release_checksum, run_id=run_id,
        git_commit=commit, processing_version=PROCESSING_VERSION,
        coverage=coverage, uncertainty_cm=median_unc, n_written=len(written_months),
        baseline_period=args.baseline, display_grid_deg=provider.display_grid_deg)

    for m, cks in written_assets:
        S.insert_raster_asset(
            conn, version=args.version, month=m,
            href=S._rel_href(args.version, m, "tif"),
            stac_item_href=S._rel_href(args.version, m, "json"),
            checksum=cks, lineage_id=lineage_id,
            display_grid_deg=provider.display_grid_deg)

    n_gaps = S.insert_data_gaps(conn, gaps=gaps, lineage_id=lineage_id)

    S.write_collection(ROOT, args.version, items, gaps)
    S.upsert_ingestion_run(
        conn, version=args.version, processing_version=PROCESSING_VERSION,
        param_hash=param_hash, git_commit=commit, status="completed",
        n_expected=len(expected), n_written=len(written_months), run_id=run_id)

    conn.commit()

    # --- report ------------------------------------------------------------
    def n(sql):
        return conn.execute(sql).fetchone()[0]
    print("\n[grace] BUILD SUMMARY")
    print(f"  dataset_version     : {args.version}")
    print(f"  collection          : {args.collection}")
    print(f"  baseline_period     : {args.baseline}")
    print(f"  months written (COG): {len(written_months)}  "
          f"({written_months[0]}..{written_months[-1]})")
    print(f"  data_gap runs       : {n_gaps}")
    print(f"  coverage (window)   : {coverage:.3f}")
    print(f"  lineage_id          : {lineage_id}  run_id: {run_id}")
    print(f"  release checksum    : {release_checksum[:16]}...")
    print(f"  rasters root        : {S.rasters_root(ROOT).relative_to(ROOT)}/"
          f"{S.DATASET_ID}/{args.version}/")
    print("  DB rows for grace_twsa:")
    did = S.DATASET_ID
    for tbl in ("dataset_lineage", "ingestion_run", "raster_asset", "data_gap"):
        cnt = n(f"SELECT COUNT(*) FROM {tbl} WHERE dataset_id='{did}'")
        print(f"    {tbl:18s}: {cnt}")
    conn.close()


if __name__ == "__main__":
    main()
