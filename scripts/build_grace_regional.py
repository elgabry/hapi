#!/usr/bin/env python
"""Aggregate GRACE/GRACE-FO TWSA over basin/subbasin masks (INWO-GRACE-003).

For each EXPOSED region in config/grace_regions.yaml (basin + major subbasins
ONLY -- never per-reservoir), this:

  1. reduces the SAME GRACE source collection (via core.ingestion.grace's
     GraceProvider) with an area-weighted mean over the region polygon,
     re-referenced to the approved anomaly baseline 2004-01/2009-12, into a
     monthly TWSA series -> grace_regional (SATELLITE_RETRIEVAL);
  2. computes DERIVED metrics over that series (linear trend cm/yr + 1-sigma,
     seasonal anomaly of the latest value, 12-month change, historical
     percentile) -> grace_regional_metric (DERIVED, derived_from=['grace_twsa']);
  3. writes dataset_lineage + ingestion_run rows for both products, and
     data_gap rows for region-months genuinely absent (no infill).

It aggregates STRAIGHT FROM THE SOURCE -- it does NOT require the COG archive
(data/rasters/) to pre-exist, so a fresh checkout works. The COGs remain the
display archive and trace to the same dataset_version.

Durability (INWO-GRACE-006): in ADDITION to writing the DB, this writes the REAL
aggregated regional outputs to committed CSVs under data/grace/ (regional_twsa.csv,
regional_metrics.csv, regional_gaps.csv). scripts/build_observatory_db.py re-ingests
those CSVs on a rebuild WITHOUT touching GEE, reproducing identical grace_regional /
grace_regional_metric / data_gap rows and re-deriving their lineage -- so the Basin
Storage tab survives a `DB.unlink()` rebuild. (The COG *raster* manifest re-link for
grace_twsa.raster_asset is a SEPARATE deferred task tied to the future raster-tile
layer; it is NOT handled here.)

Scientific integrity (binding):
  - Regional TWSA is TOTAL water storage -- NEVER groundwater.
  - A spatial mean does NOT sharpen resolution: spatial_support stays 'mascon';
    a region approaching the mascon footprint is flagged (effective_support_note).
  - No gap-fill: a region-month with no GRACE observation has NO value row.
  - Uncertainty is propagated honestly (NULL if the provider has none, never 0).
  - The 2004-01/2009-12 anomaly baseline (SCI-01) is ALWAYS reduced over its FULL
    window, INDEPENDENTLY of --start/--end (exactly as scripts/build_grace.py does
    for the raster). A window outside the baseline (e.g. --start 2019-01
    --end 2020-12) is still referenced to the full 2004-2009 mean -- never a
    partial baseline scraped from the output window, never a crash.

Prereqs (order matters):
  1. python scripts/build_observatory_db.py   # seeds the registry rows
  2. python scripts/build_grace_regional.py [--start YYYY-MM --end YYYY-MM]

Usage:
  python scripts/build_grace_regional.py
  python scripts/build_grace_regional.py --start 2019-01 --end 2020-12
  python scripts/build_grace_regional.py --regions nile_basin blue_nile --dry-run
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import grace as G
from core.analytics import grace_regional as R
from core.analytics import grace_regional_store as RS

DB = ROOT / "data" / "inwo_observatory.sqlite"
GRACE_CSV_DIR = ROOT / "data" / "grace"        # committed CSVs re-ingested on rebuild
REGIONS_YAML = ROOT / "config" / "grace_regions.yaml"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
PROCESSING_VERSION = "inwo-grace-regional-1.0.0"
DEFAULT_START = "2004-01"          # covers baseline; widen with --start earlier


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip()


def _checksum(series: list[R.RegionMonth]) -> str:
    import hashlib
    h = hashlib.sha256()
    for m in sorted(series, key=lambda x: (x.region_id, x.month)):
        h.update(f"{m.region_id}|{m.month}|{m.twsa_cm:.6f}|{m.coverage:.6f}".encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=DEFAULT_START, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM (default: latest)")
    ap.add_argument("--baseline", default=G.BASELINE_PERIOD,
                    help="anomaly baseline window YYYY-MM/YYYY-MM")
    ap.add_argument("--collection", default=G.DEFAULT_COLLECTION)
    ap.add_argument("--version", default=G.DEFAULT_DATASET_VERSION,
                    help="dataset_version stamped on lineage/rows")
    ap.add_argument("--regions", nargs="*", default=None,
                    help="subset of region ids (default: all in grace_regions.yaml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="aggregate + report but write nothing")
    args = ap.parse_args()

    G.parse_period(args.baseline)      # validate loudly

    if not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 f"run `python scripts/build_observatory_db.py` first.")

    regions = R.load_regions(REGIONS_YAML, BASIN_GEOJSON, SUBBASINS_GEOJSON)
    if args.regions:
        want = set(args.regions)
        regions = [r for r in regions if r.region_id in want]
        missing = want - {r.region_id for r in regions}
        if missing:
            sys.exit(f"unknown region id(s): {sorted(missing)}")
    if not regions:
        sys.exit("no regions selected.")

    provider = G.GraceProvider(collection_id=args.collection,
                               dataset_version=args.version)
    print(f"[grace-regional] collection: {args.collection}")
    avail_months = [r["month"] for r in provider.available_months()]
    if not avail_months:
        sys.exit("[grace-regional] provider returned no months -- aborting (no infill).")
    prov_first, prov_last = avail_months[0], avail_months[-1]
    end = args.end or prov_last
    start = args.start
    expected = G.enumerate_expected_months(start, end)
    print(f"[grace-regional] provider span {prov_first}..{prov_last}; "
          f"window {start}..{end} ({len(expected)} expected months); "
          f"baseline {args.baseline}; {len(regions)} region(s)")

    commit = _git_commit()

    # ---- aggregate each region (straight from the source; no COG needed) ----
    results = []          # (region, rebased_series, metrics, area_km2, note)
    for reg in regions:
        rebased, b, area_km2 = R.regional_mean_series(
            provider, reg, start=start, end=end, baseline=args.baseline)
        metrics = R.compute_region_metrics(rebased)
        note = R.effective_support_note(area_km2)
        present = {m.month for m in rebased}
        missing = G.find_missing_months(
            [m for m in expected if m in present], start, end)
        gap_runs = G.contiguous_gaps(missing)
        gaps = [(gs, ge, G.gap_reason(gs, ge)) for gs, ge in gap_runs]
        coverage = (len(present & set(expected)) / len(expected)) if expected else 0.0
        results.append((reg, rebased, metrics, area_km2, note, gaps, coverage))
        n_metrics = sum(1 for v in metrics.values() if v is not None)
        print(f"  {reg.region_id:12s}: {len(rebased):3d} months "
              f"({rebased[0].month}..{rebased[-1].month}) "
              f"area={area_km2:,.0f} km2 coverage={coverage:.3f} "
              f"{n_metrics}/{len(metrics)} metrics{' [FLAGGED ~mascon]' if note else ''}")

    if args.dry_run:
        print("[grace-regional] --dry-run: nothing written.")
        return

    conn = sqlite3.connect(DB)
    RS.ensure_registered(conn, RS.MEAN_DATASET_ID)
    RS.ensure_registered(conn, RS.METRIC_DATASET_ID)

    total_mean_rows = total_metric_rows = 0
    # committed-CSV rows (INWO-GRACE-006): the SAME real values written to the DB,
    # persisted so a build_observatory_db.py rebuild re-ingests them without GEE.
    csv_series_rows: list[dict] = []
    csv_metric_rows: list[dict] = []
    csv_gap_rows: list[dict] = []
    for reg, rebased, metrics, area_km2, note, gaps, coverage in results:
        # provider-uncertainty median over observed months (NULL if none)
        uncs = [m.uncertainty_cm for m in rebased if m.uncertainty_cm is not None]
        median_unc = float(np.median(uncs)) if uncs else None
        ts_first = rebased[0].time_start
        te_last = rebased[-1].time_end
        cks = _checksum(rebased)

        # ---- SATELLITE_RETRIEVAL: the regional monthly-mean series ----------
        ph_mean = RS._param_hash(RS.MEAN_DATASET_ID, args.version, args.baseline,
                                 f"{reg.region_id}|{start}|{end}|{args.collection}")
        run_mean = RS.upsert_ingestion_run(
            conn, dataset_id=RS.MEAN_DATASET_ID, version=args.version,
            processing_version=PROCESSING_VERSION, param_hash=ph_mean,
            git_commit=commit, status="running", n_expected=len(expected),
            n_written=0)
        lin_mean = RS.insert_lineage(
            conn, dataset_id=RS.MEAN_DATASET_ID, version=args.version,
            provider=G.PROVIDER, time_start=ts_first, time_end=te_last,
            checksum=cks, run_id=run_mean, git_commit=commit,
            processing_version=PROCESSING_VERSION, coverage=coverage,
            uncertainty_cm=median_unc, n_written=len(rebased),
            processing_method=(f"area-weighted mean of grace_twsa over region "
                               f"{reg.region_id} (mascon support); re-baselined; no infill"),
            baseline_period=args.baseline, derived_from=["grace_twsa"])
        n_mean = RS.insert_regional_series(
            conn, series=rebased, version=args.version, lineage_id=lin_mean,
            source_class=R.MEAN_SOURCE_CLASS, baseline_period=args.baseline,
            effective_support_note=note)
        RS.upsert_ingestion_run(
            conn, dataset_id=RS.MEAN_DATASET_ID, version=args.version,
            processing_version=PROCESSING_VERSION, param_hash=ph_mean,
            git_commit=commit, status="completed", n_expected=len(expected),
            n_written=n_mean, run_id=run_mean)
        # honest gaps for this region-series
        for gs, ge, reason in gaps:
            conn.execute(
                "INSERT OR REPLACE INTO data_gap(dataset_id,period_start,period_end,"
                "reason,lineage_id) VALUES(?,?,?,?,?)",
                (RS.MEAN_DATASET_ID, f"{reg.region_id}:{gs}", ge, reason, lin_mean))
            csv_gap_rows.append(RS.gap_row(reg.region_id, gs, ge, reason,
                                           version=args.version))

        # accumulate the SAME observed series rows for the committed CSV
        for m in rebased:
            csv_series_rows.append(RS.series_row(
                m, version=args.version, source_class=R.MEAN_SOURCE_CLASS,
                baseline_period=args.baseline, effective_support_note=note))

        # ---- DERIVED: the scalar metrics ------------------------------------
        ph_met = RS._param_hash(RS.METRIC_DATASET_ID, args.version, args.baseline,
                                f"{reg.region_id}|{start}|{end}|{args.collection}")
        run_met = RS.upsert_ingestion_run(
            conn, dataset_id=RS.METRIC_DATASET_ID, version=args.version,
            processing_version=PROCESSING_VERSION, param_hash=ph_met,
            git_commit=commit, status="running", n_expected=len(R.METRIC_NAMES),
            n_written=0)
        lin_met = RS.insert_lineage(
            conn, dataset_id=RS.METRIC_DATASET_ID, version=args.version,
            provider="INWO", time_start=ts_first, time_end=te_last, checksum=cks,
            run_id=run_met, git_commit=commit, processing_version=PROCESSING_VERSION,
            coverage=coverage, uncertainty_cm=None, n_written=len(rebased),
            processing_method=(f"DERIVED trend/anomaly/12mo/percentile over region "
                               f"{reg.region_id} observed months (no gap-fill)"),
            baseline_period=None, derived_from=list(R.METRIC_DERIVED_FROM))
        n_met = RS.insert_region_metrics(
            conn, region_id=reg.region_id, version=args.version, metrics=metrics,
            lineage_id=lin_met, source_class=R.METRIC_SOURCE_CLASS,
            derived_from=R.METRIC_DERIVED_FROM)
        RS.upsert_ingestion_run(
            conn, dataset_id=RS.METRIC_DATASET_ID, version=args.version,
            processing_version=PROCESSING_VERSION, param_hash=ph_met,
            git_commit=commit, status="completed", n_expected=len(R.METRIC_NAMES),
            n_written=n_met, run_id=run_met)

        # accumulate the SAME metric rows for the committed CSV
        csv_metric_rows.extend(RS.metric_rows(
            reg.region_id, args.version, metrics,
            source_class=R.METRIC_SOURCE_CLASS, derived_from=R.METRIC_DERIVED_FROM))

        total_mean_rows += n_mean
        total_metric_rows += n_met

    conn.commit()

    # ---- persist the REAL aggregated outputs to committed CSVs ------------
    # These are re-ingested by build_observatory_db.py so the Basin Storage tab
    # survives a DB rebuild WITHOUT re-running this (slow, GEE) aggregation.
    csv_paths = RS.write_regional_csvs(
        GRACE_CSV_DIR, series_rows=csv_series_rows,
        metric_rows_=csv_metric_rows, gap_rows=csv_gap_rows)
    print(f"[grace-regional] committed CSVs -> {GRACE_CSV_DIR.relative_to(ROOT)}/ "
          f"(series={len(csv_series_rows)}, metrics={len(csv_metric_rows)}, "
          f"gaps={len(csv_gap_rows)})")

    # ---- report ------------------------------------------------------------
    def n(sql):
        return conn.execute(sql).fetchone()[0]
    print("\n[grace-regional] BUILD SUMMARY")
    print(f"  dataset_version   : {args.version}")
    print(f"  baseline_period   : {args.baseline}")
    print(f"  regions           : {len(results)}")
    print(f"  grace_regional rows        : {total_mean_rows}")
    print(f"  grace_regional_metric rows : {total_metric_rows}")
    for tbl, sc in (("grace_regional", R.MEAN_SOURCE_CLASS),
                    ("grace_regional_metric", R.METRIC_SOURCE_CLASS)):
        cnt = n(f"SELECT COUNT(*) FROM {tbl} WHERE source_class='{sc}'")
        print(f"    {tbl:22s} source_class={sc}: {cnt}")
    conn.close()


if __name__ == "__main__":
    main()
