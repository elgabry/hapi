#!/usr/bin/env python
"""Ingest TAMSAT v3.1 monthly rainfall over the Nile climate regions.

Downloads the ~5.7 MB monthly Africa netCDFs (plain HTTPS, cached gitignored
under data/climate/source/tamsat/), aggregates the pure ``rfe`` variable
(never the gap-filled variant) over the 14 standard regions, writes the
committed climate CSVs and re-ingests the bounded delta into climate_monthly.

Usage:
  python scripts/build_tamsat.py --start 1983-01          # full backfill
  python scripts/build_tamsat.py                          # completed-month tail
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import climate as C          # noqa: E402
from core.ingestion import climate_store as CS   # noqa: E402
from core.ingestion import tamsat as T           # noqa: E402

DB = ROOT / "data" / "inwo_observatory.sqlite"
CACHE = ROOT / "data" / "climate" / "source" / "tamsat"
CLIMATE_CSV_DIR = ROOT / "data" / "climate"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
RESERVOIRS_YAML = ROOT / "reservoirs.yaml"
PROCESSING_VERSION = "inwo-tamsat-1.0.0"


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() or "unknown"


def _cached(session: requests.Session, month: str, retries: int = 4) -> Path | None:
    dest = CACHE / T.month_filename(month)
    if dest.exists():
        return dest
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = session.get(T.month_url(month), timeout=120)
            if r.status_code == 404:
                return None              # not published yet: honest absence
            r.raise_for_status()
            CACHE.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return dest
        except requests.exceptions.RequestException as e:   # transient drops
            last = e
            import time
            time.sleep(5 * attempt)
    raise RuntimeError(f"tamsat fetch failed after {retries} tries: {month}") from last


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM")
    args = ap.parse_args()
    if not DB.exists():
        sys.exit(f"observatory DB not found: {DB}")

    conn = sqlite3.connect(DB)
    today = date.today()
    completed = (date(today.year, today.month, 1)
                 .replace(day=1))
    completed = (f"{completed.year - (completed.month == 1):04d}-"
                 f"{12 if completed.month == 1 else completed.month - 1:02d}")
    end = args.end or completed
    if args.start:
        start = args.start
    else:
        stored = conn.execute(
            "SELECT MAX(month) FROM climate_monthly WHERE dataset_id=?",
            (T.DATASET_ID,)).fetchone()[0]
        start = C._next_month(stored) if stored else T.FIRST_MONTH
    if start > end:
        print(f"[tamsat] covered through {start}; no completed month pending")
        return
    months = C.enumerate_expected_months(start, end)
    regions = C.load_climate_regions(BASIN_GEOJSON, SUBBASINS_GEOJSON, RESERVOIRS_YAML)
    print(f"[tamsat] window {start}..{end} ({len(months)} months); "
          f"{len(regions)} regions", flush=True)

    session = requests.Session()
    masks = None
    grid_lat = None
    series_rows, gap_rows, missing = [], [], []
    for mk in months:
        nc = _cached(session, mk)
        if nc is None:
            missing.append(mk)
            continue
        lat, lon, rfe = T.read_month(nc)
        if masks is None:
            print("[tamsat] building region masks (one-time per run)...", flush=True)
            masks = T.region_masks(lat, lon, regions)
            grid_lat = lat
        for reg in regions:
            agg = T.region_month(rfe, grid_lat, masks[reg.region_id])
            if agg is None:
                continue
            series_rows.append(CS.series_row(T.climate_row(reg, mk, *agg)))
        if mk.endswith("-12") or mk == months[-1]:
            print(f"  ...through {mk} ({len(series_rows)} rows)", flush=True)
    # Trailing 404s are provider lag (retried next run, never a gap row);
    # only INTERIOR missing months are recorded as explicit provider gaps.
    published = [m for m in months if m not in missing]
    interior = [m for m in missing if published and m < published[-1]]
    for reg in regions:
        for gs, ge in C.contiguous_gaps(interior):
            gap_rows.append(CS.gap_row(T.DATASET_ID, reg.region_id, T.VARIABLE,
                                       gs, ge, "tamsat_month_absent_on_server"))
    if not series_rows:
        print("[tamsat] no values -- nothing written")
        return
    paths = CS.write_climate_csvs(
        CLIMATE_CSV_DIR, T.DATASET_ID, series_rows=series_rows, gap_rows=gap_rows,
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    print(f"[tamsat] committed CSV -> {paths['series'].relative_to(ROOT)} "
          f"({len(series_rows)} rows)")
    CS.ensure_registered(conn, T.DATASET_ID)
    counts = CS.reingest_climate_csv(
        conn, CLIMATE_CSV_DIR, T.DATASET_ID, git_commit=_git_commit(),
        processing_version=PROCESSING_VERSION, spatial_support="tamsat_0p0375deg",
        processing_method=("TAMSAT v3.1 monthly rfe (pure variable, never "
                           "rfe_filled); cos(lat)-weighted region mean; no infill "
                           "[re-ingested from committed CSV]"),
        replace_start=start, replace_end=end,
        replace_region_ids=[r.region_id for r in regions])
    conn.commit()
    print(f"[tamsat] DB rows: {counts['climate_monthly']} "
          f"(data_gap={counts['data_gap']}; unpublished={missing or 'none'})")
    conn.close()


if __name__ == "__main__":
    main()
