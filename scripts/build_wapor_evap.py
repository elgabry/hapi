#!/usr/bin/env python
"""Ingest FAO WaPOR v3 open-water evaporation (E) + AETI for the ACTIVE basin.

Per ACTIVE registry asset and month: JRC-water-masked WaPOR dekadal E/AETI/T
means from GEE, month-mean mm/day rates, gated by WaPOR's own E/T partition
(a vegetation-classified pool -- GERD, JNR -- yields NO row and an explicit
data_gap, never a biased value). Writes the committed CSV
data/climate/wapor_l1_evap_monthly_monthly.csv and re-ingests the bounded
delta into climate_monthly (the standard climate-store path).

Usage:
  python scripts/build_wapor_evap.py --start 2018-01          # full backfill
  python scripts/build_wapor_evap.py                          # incremental tail
  python scripts/build_wapor_evap.py --assets NASSER_NUBIA --dry-run
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path  # noqa: E402
from core.ingestion import climate as C                       # noqa: E402
from core.ingestion import climate_store as CS                # noqa: E402
from core.ingestion import wapor_evap as W                    # noqa: E402

CLIMATE_CSV_DIR = ROOT / "data" / "climate"
PROCESSING_VERSION = "inwo-wapor-1.0.0"
SPATIAL_SUPPORT = "wapor_300m_jrc_water_masked"
METHOD = ("WaPOR v3 L1 dekadal E/AETI (ETLook, DERIVED) JRC-water-masked over "
          "the asset bbox; dekad daily-mean rates averaged to a month-mean "
          "mm/day; E/T-partition water gate (T/AETI<=0.1); no infill")


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM")
    ap.add_argument("--assets", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"observatory DB not found: {db}")
    registry = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    if args.assets:
        registry = {k: v for k, v in registry.items() if k in args.assets}
    regions = W.regions_from_registry(registry)

    conn = sqlite3.connect(db)
    provider = W.WaporProvider()
    first, last, n = provider.endpoint_bounds()
    print(f"[wapor] collections: {sorted(W.COLLECTIONS.values())}")
    print(f"[wapor] VERIFIED endpoint FROM COLLECTION: first={first} last={last} "
          f"n_dekads={n}")

    end = min(args.end or last, last)
    if args.start:
        start = args.start
    else:
        stored = conn.execute(
            "SELECT MAX(month) FROM climate_monthly WHERE dataset_id=?",
            (W.DATASET_ID,)).fetchone()[0]
        start = stored or first          # first run without --start: full record
    if start > end:
        print(f"[wapor] start {start} after collection last {end}; nothing to do")
        return
    print(f"[wapor] basin={basin_label()} db={db.name} window={start}..{end} "
          f"assets={sorted(registry)}")

    series_rows, gap_rows = [], []
    for reg in regions:
        rows, gaps = provider.reduce_region_months(reg, start, end, last)
        n_prelim = sum(1 for r in rows if r.revision_state == C.REVISION_PRELIMINARY)
        gated = sorted({g[1] for g in gaps})
        print(f"  {reg.region_id:14s}: {len(rows):4d} values"
              f"{f' ({n_prelim} preliminary)' if n_prelim else ''}"
              f"{f' GATED: {gated} ({len(gaps)} months)' if gaps else ''}")
        series_rows.extend(CS.series_row(m) for m in rows)
        for gs, ge in C.contiguous_gaps(
                [g[0] for g in gaps if g[1] == W.GAP_VEGETATION]):
            gap_rows.append(CS.gap_row(W.DATASET_ID, reg.region_id,
                                       "open_water_evaporation", gs, ge,
                                       W.GAP_VEGETATION))
        for gs, ge in C.contiguous_gaps(
                [g[0] for g in gaps if g[1] == W.GAP_NO_WATER]):
            gap_rows.append(CS.gap_row(W.DATASET_ID, reg.region_id,
                                       "open_water_evaporation", gs, ge,
                                       W.GAP_NO_WATER))
    if args.dry_run:
        print(f"[wapor] --dry-run: {len(series_rows)} values, {len(gap_rows)} gap runs")
        return
    if not series_rows:
        print("[wapor] no values -- nothing written (no infill)")
        return

    paths = CS.write_climate_csvs(
        CLIMATE_CSV_DIR, W.DATASET_ID, series_rows=series_rows, gap_rows=gap_rows,
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    print(f"[wapor] committed CSV -> {paths['series'].relative_to(ROOT)} "
          f"({len(series_rows)} rows); gaps -> {paths['gaps'].relative_to(ROOT)} "
          f"({len(gap_rows)} rows)")

    CS.ensure_registered(conn, W.DATASET_ID)
    counts = CS.reingest_climate_csv(
        conn, CLIMATE_CSV_DIR, W.DATASET_ID, git_commit=_git_commit(),
        processing_version=PROCESSING_VERSION, spatial_support=SPATIAL_SUPPORT,
        processing_method=METHOD + " [re-ingested from committed CSV]",
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    conn.commit()
    tot = conn.execute("SELECT COUNT(*) FROM climate_monthly WHERE dataset_id=?",
                       (W.DATASET_ID,)).fetchone()[0]
    print(f"[wapor] DB rows: {counts['climate_monthly']} (total {tot}; "
          f"data_gap={counts['data_gap']})")
    conn.close()


if __name__ == "__main__":
    main()
