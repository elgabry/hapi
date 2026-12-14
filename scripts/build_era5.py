#!/usr/bin/env python
"""Ingest ERA5-Land monthly reanalysis over the Nile basin (INWO-M2-ERA5-001).

The FIRST concrete producer for the hydroclimate scaffolding
(core/ingestion/climate.py). For each region (whole Nile basin + 4 subbasins + 5
reservoir AOIs) this:

  1. reduces the GEE ERA5-Land monthly-aggregated collection
     (ECMWF/ERA5_LAND/MONTHLY_AGGR) over the region with the CORRECT per-variable
     reducer (area-weighted mean), converting each variable to its standard unit
     with EXPLICIT, month-length-aware conversions (K->degC, Pa->hPa, m->mm/day,
     J/m2->W/m2, VPD from T/Td, wind from u/v) -> climate_monthly (REANALYSIS);
  2. flags near-real-time (ERA5T) trailing months revision_state='preliminary';
  3. writes dataset_lineage + ingestion_run rows and data_gap rows for
     region-month-variables genuinely absent (no infill);
  4. writes the REAL aggregated values to a committed CSV under data/climate/
     and re-ingests the bounded delta into the existing DB. The builder is an
     offline-rebuild fallback only.

The collection endpoint (first/last month) is read FROM THE COLLECTION, never
assumed to be 'now'.

Scientific integrity (binding):
  - ERA5-Land is REANALYSIS, NEVER an observation (stamped on every row).
  - Not the primary precipitation source; total_precipitation is ingested ONLY as
    the clearly-labelled precip_reanalysis COMPARISON variable.
  - Units explicit + validated; flux months converted with the real month length.
  - Absent months stay ABSENT (no infill); NULL uncertainty stays NULL.

Prereq: an existing observatory DB with the era5_land_monthly registry row.
For routine refreshes use scripts/update_inwo_incremental.py; do not rebuild.

Usage:
  python scripts/build_era5.py --start 2015-01 --end 2024-12
  python scripts/build_era5.py --regions nile_basin GERD --start 2020-01 --end 2020-12
  python scripts/build_era5.py --dry-run --start 2020-01 --end 2020-03
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import climate as C
from core.ingestion import climate_store as CS
from core.ingestion import era5 as E

DB = ROOT / "data" / "inwo_observatory.sqlite"
CLIMATE_CSV_DIR = ROOT / "data" / "climate"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
RESERVOIRS_YAML = ROOT / "reservoirs.yaml"
PROCESSING_VERSION = "inwo-era5-land-1.0.0"
SPATIAL_SUPPORT = "era5_land_0p1deg"
DEFAULT_START = "2015-01"        # recent decade by default; widen with --start


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=DEFAULT_START, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM (default: collection latest)")
    ap.add_argument("--regions", nargs="*", default=None,
                    help="subset of region ids (default: all basin+subbasins+reservoirs)")
    ap.add_argument("--dry-run", action="store_true",
                    help="aggregate + report but write nothing")
    args = ap.parse_args()

    C._validate_month(args.start)
    if args.end:
        C._validate_month(args.end)

    if not args.dry_run and not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 f"run `python scripts/build_observatory_db.py` first.")

    regions = C.load_climate_regions(BASIN_GEOJSON, SUBBASINS_GEOJSON, RESERVOIRS_YAML)
    if args.regions:
        want = set(args.regions)
        regions = [r for r in regions if r.region_id in want]
        missing = want - {r.region_id for r in regions}
        if missing:
            sys.exit(f"unknown region id(s): {sorted(missing)}")
    if not regions:
        sys.exit("no regions selected.")

    provider = E.Era5Provider()
    first_month, last_month, n_images = provider.endpoint_bounds()
    print(f"[era5] collection: {E.COLLECTION_ID}")
    print(f"[era5] VERIFIED endpoint FROM COLLECTION: first={first_month} "
          f"last={last_month} n_images={n_images}")

    # The in-progress month is not in MONTHLY_AGGR; it comes from DAILY_AGGR
    # (ERA5T) as a month-to-date partial. The effective coverage end is the later
    # of the two collections' last months.
    daily_last = provider.daily_last_month()
    effective_last = max(last_month, daily_last)
    print(f"[era5] DAILY_AGGR (ERA5T) last month: {daily_last}; "
          f"effective coverage end: {effective_last}")
    end = args.end or effective_last
    start = args.start
    if start > effective_last:
        sys.exit(f"[era5] --start {start} is after the latest available month "
                 f"{effective_last} -- nothing to ingest (no infill).")
    if end > effective_last:
        print(f"[era5] clamping --end {end} to latest available month {effective_last} "
              f"(honest coverage; no fabricated months)")
        end = effective_last
    expected = C.enumerate_expected_months(start, end)
    print(f"[era5] window {start}..{end} ({len(expected)} expected months); "
          f"{len(regions)} region(s); {len(E.VARIABLES)} variable(s)")

    commit = _git_commit()

    # ---- aggregate each region straight from the source (no infill) --------
    csv_series_rows: list[dict] = []
    csv_gap_rows: list[dict] = []
    per_region_months: dict[str, set[str]] = {}
    for reg in regions:
        months = provider.reduce_region_months(
            reg, start=start, end=end, last_month=last_month)
        present = sorted({m.month for m in months})
        per_region_months[reg.region_id] = set(present)
        n_prelim = len({m.month for m in months
                        if m.revision_state == C.REVISION_PRELIMINARY})
        print(f"  {reg.region_id:14s} [{reg.kind:9s}]: "
              f"{len(present):3d} months x {len(E.VARIABLES)} vars "
              f"= {len(months):4d} values"
              f"{f' ({n_prelim} preliminary)' if n_prelim else ''}"
              f"{' MONTHS-MISSING' if len(present) < len(expected) else ''}")
        for m in months:
            csv_series_rows.append(CS.series_row(m))
        # honest gaps per region (variable-agnostic: a missing month misses all vars)
        missing = C.find_missing_months(present, start, end)
        for gs, ge in C.contiguous_gaps(missing):
            csv_gap_rows.append(CS.gap_row(
                E.DATASET_ID, reg.region_id, "*", gs, ge,
                "era5_land_month_absent_in_collection"))

    if not csv_series_rows:
        sys.exit("[era5] provider returned no values -- aborting (no infill).")

    if args.dry_run:
        print(f"[era5] --dry-run: {len(csv_series_rows)} values, "
              f"{len(csv_gap_rows)} gap runs; nothing written.")
        return

    # ---- persist the REAL aggregated values to a committed CSV -------------
    paths = CS.write_climate_csvs(
        CLIMATE_CSV_DIR, E.DATASET_ID,
        series_rows=csv_series_rows, gap_rows=csv_gap_rows,
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    print(f"[era5] committed CSV -> {paths['series'].relative_to(ROOT)} "
          f"({len(csv_series_rows)} rows); gaps -> {paths['gaps'].relative_to(ROOT)} "
          f"({len(csv_gap_rows)} rows)")

    # ---- re-ingest that CSV into the DB (deterministic; same path a rebuild uses)
    conn = sqlite3.connect(DB)
    CS.ensure_registered(conn, E.DATASET_ID)
    counts = CS.reingest_climate_csv(
        conn, CLIMATE_CSV_DIR, E.DATASET_ID, git_commit=commit,
        processing_version=PROCESSING_VERSION, spatial_support=SPATIAL_SUPPORT,
        processing_method=("ERA5-Land monthly region aggregate (area-weighted mean; "
                           "explicit unit conversions; flux->rate by month length); "
                           "no infill"),
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    conn.commit()

    # ---- report ------------------------------------------------------------
    def n(sql):
        return conn.execute(sql).fetchone()[0]
    print("\n[era5] BUILD SUMMARY")
    print(f"  collection         : {E.COLLECTION_ID}")
    print(f"  endpoint (verified): {first_month}..{last_month} ({n_images} images)")
    print(f"  dataset_version    : {E.DATASET_VERSION}")
    print(f"  source_class       : {E.SOURCE_CLASS}")
    print(f"  window             : {start}..{end}")
    print(f"  climate_monthly rows : {counts['climate_monthly']}")
    print(f"  data_gap rows        : {counts['data_gap']}")
    tot = n("SELECT COUNT(*) FROM climate_monthly WHERE dataset_id='%s'" % E.DATASET_ID)
    rean = n("SELECT COUNT(*) FROM climate_monthly WHERE dataset_id='%s' "
             "AND source_class='REANALYSIS'" % E.DATASET_ID)
    prelim = n("SELECT COUNT(*) FROM climate_monthly WHERE dataset_id='%s' "
               "AND revision_state='preliminary'" % E.DATASET_ID)
    print(f"    total rows in DB          : {tot}")
    print(f"    source_class=REANALYSIS   : {rean}  (MUST equal total)")
    print(f"    revision_state=preliminary: {prelim}")
    print("  variables + units:")
    for v in E.VARIABLES:
        print(f"    {v.name:32s} {v.unit:8s} <- {'+'.join(v.raw_bands)}")
    conn.close()


if __name__ == "__main__":
    main()
