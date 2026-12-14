#!/usr/bin/env python
"""Ingest SMAP L4 monthly soil moisture (surface + root zone) over the Nile regions.

ASSIMILATED_MODEL context for TWSA partitioning (never a storage source).
Standard climate-store CSV path; months with no images stay absent; the
in-progress month is a month-to-date partial finalised in place.

Usage:
  python scripts/build_smap.py --start 2015-04      # full backfill
  python scripts/build_smap.py                      # incremental tail
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import climate as C          # noqa: E402
from core.ingestion import climate_store as CS   # noqa: E402
from core.ingestion import smap_sm as SM         # noqa: E402

DB = ROOT / "data" / "inwo_observatory.sqlite"
CLIMATE_CSV_DIR = ROOT / "data" / "climate"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
RESERVOIRS_YAML = ROOT / "reservoirs.yaml"
PROCESSING_VERSION = "inwo-smap-1.0.0"


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    if not DB.exists():
        sys.exit(f"observatory DB not found: {DB}")

    conn = sqlite3.connect(DB)
    provider = SM.SmapProvider()
    first, last, _ = provider.endpoint_bounds()
    print(f"[smap] collection: {SM.COLLECTION_ID}")
    print(f"[smap] VERIFIED endpoint FROM COLLECTION: first={first} last={last}")
    end = min(args.end or last, last)
    if args.start:
        start = args.start
    else:
        stored = conn.execute(
            "SELECT MAX(month) FROM climate_monthly WHERE dataset_id=?",
            (SM.DATASET_ID,)).fetchone()[0]
        start = stored or first          # re-poll last stored month (partial fill)
    if start > end:
        print("[smap] nothing to do")
        return
    regions = C.load_climate_regions(BASIN_GEOJSON, SUBBASINS_GEOJSON, RESERVOIRS_YAML)
    print(f"[smap] window {start}..{end}; {len(regions)} regions", flush=True)

    series_rows = []
    for reg in regions:
        rows = provider.reduce_region_months(reg, start, end, last)
        n_part = sum(1 for r in rows if r.is_partial)
        print(f"  {reg.region_id:14s}: {len(rows):4d} values"
              f"{f' ({n_part} partial)' if n_part else ''}", flush=True)
        series_rows.extend(CS.series_row(m) for m in rows)
    if not series_rows:
        print("[smap] no values -- nothing written")
        return
    paths = CS.write_climate_csvs(
        CLIMATE_CSV_DIR, SM.DATASET_ID, series_rows=series_rows, gap_rows=[],
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    print(f"[smap] committed CSV -> {paths['series'].relative_to(ROOT)} "
          f"({len(series_rows)} rows)")
    CS.ensure_registered(conn, SM.DATASET_ID)
    counts = CS.reingest_climate_csv(
        conn, CLIMATE_CSV_DIR, SM.DATASET_ID, git_commit=_git_commit(),
        processing_version=PROCESSING_VERSION, spatial_support="smap_9km_ease2",
        processing_method=("SMAP L4 3-hourly sm_surface+sm_rootzone monthly "
                           "temporal mean, area-weighted region mean; "
                           "ASSIMILATED_MODEL; no infill "
                           "[re-ingested from committed CSV]"),
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    conn.commit()
    print(f"[smap] DB rows: {counts['climate_monthly']}")
    conn.close()


if __name__ == "__main__":
    main()
