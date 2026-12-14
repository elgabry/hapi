#!/usr/bin/env python
"""Per-observation Phase 4: daily ERA5-Land climate FORCING layer.

The daily sibling of scripts/build_era5.py. For each reservoir AOI it reduces
ECMWF/ERA5_LAND/DAILY_AGGR to standard-unit per-DAY rows (same 12 variables and
conversions as the monthly packet; flux accumulation bands -> mean daily rates)
and writes them to:
  - climate_daily (in-place DB upsert, per reservoir), and
  - a committed GZIPPED CSV data/climate/daily/<region>_era5_daily.csv.gz
    (3M rows across 9 reservoirs x 1950+ is a giant -- gzip keeps the
    no-network rebuild cheap; build_observatory_db.py re-ingests it with no GEE).

SCOPE: the daily FORCING data layer ONLY. Daily evaporation is a DERIVED product
under Advisor governance (MONTHLY_FORCING ratified; EVAP-PROD release HELD,
SCI-M3-08) and is NOT produced here -- the monthly Penman baseline is unchanged.

Values are real reanalysis; a day with no image or a null region mean is ABSENT
(no infill). A completed UTC day is 'final' (not revised like the ERA5T monthly
tail). Bounded runs merge their real rows into the committed history.

Examples:
  python scripts/build_era5_daily.py                       # all reservoirs, full record
  python scripts/build_era5_daily.py GERD --start 2024-01-01 --end 2025-01-01
"""
from __future__ import annotations

import argparse
import gzip
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import core.ingestion.climate as C  # noqa: E402
import core.ingestion.era5 as E  # noqa: E402
from core.basin import db_path  # noqa: E402

DB = db_path()
OUT = ROOT / "data" / "climate" / "daily"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
RESERVOIRS_YAML = ROOT / "reservoirs.yaml"
DEFAULT_START = "1950-01-02"              # DAILY_AGGR first day (VERIFIED)
CSV_COLUMNS = ("region_id", "region_kind", "dataset_id", "dataset_version",
               "date", "variable", "value", "unit", "source_class", "coverage",
               "uncertainty", "revision_state", "provider")


def default_end() -> str:
    """Tomorrow UTC (exclusive); DAILY_AGGR clamps to its own last day."""
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _merged_rows(path: Path, rows: list[dict]) -> list[dict]:
    """Merge a bounded batch into the committed gzipped artifact, keyed day+var."""
    old: list[dict] = []
    if path.exists():
        try:
            old = pd.read_csv(path, compression="gzip").to_dict("records")
        except (pd.errors.EmptyDataError, OSError, EOFError):
            old = []
    key = lambda r: f"{r['date']}|{r['variable']}"
    merged = {key(r): r for r in old}
    merged.update({key(r): r for r in rows})
    return [merged[k] for k in sorted(merged)]


def _upsert_database(conn: sqlite3.Connection, rows: list[dict]) -> None:
    """Idempotent in-place upsert of fresh daily rows into climate_daily."""
    if not rows:
        return
    conn.executemany(
        "INSERT INTO climate_daily(region_id,region_kind,dataset_id,dataset_version,"
        "date,variable,value,unit,source_class,coverage,uncertainty,revision_state,"
        "provider) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(region_id,dataset_id,dataset_version,variable,date) DO UPDATE SET "
        "value=excluded.value,unit=excluded.unit,coverage=excluded.coverage,"
        "revision_state=excluded.revision_state,region_kind=excluded.region_kind",
        [(r["region_id"], r["region_kind"], r["dataset_id"], r["dataset_version"],
          r["date"], r["variable"], float(r["value"]), r["unit"], r["source_class"],
          float(r["coverage"]), r["uncertainty"], r["revision_state"], r["provider"])
         for r in rows])


def main() -> None:
    import ee
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reservoirs", nargs="*", default=None,
                    help="subset of reservoir ids (default: all reservoirs)")
    ap.add_argument("--start", default=DEFAULT_START, help="first day YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="exclusive end YYYY-MM-DD (default: tomorrow)")
    ap.add_argument("--chunk-days", type=int, default=E.DAILY_CHUNK_DAYS)
    args = ap.parse_args()

    ee.Initialize()
    if not DB.exists():
        raise SystemExit(f"observatory DB not found: {DB}")
    conn = sqlite3.connect(DB, timeout=1200)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='climate_daily'").fetchone() is None:
        raise SystemExit("climate_daily table missing (schema v19) -- "
                         "run scripts/migrate_observatory_db.py first")
    OUT.mkdir(parents=True, exist_ok=True)

    # Reservoir regions only (the forcing need); basin/subbasin daily is a
    # deliberate later add (it multiplies the already-large row count).
    regions = [r for r in C.load_climate_regions(
        BASIN_GEOJSON, SUBBASINS_GEOJSON, RESERVOIRS_YAML) if r.kind == "reservoir"]
    if args.reservoirs:
        want = set(args.reservoirs)
        unknown = want - {r.region_id for r in regions}
        if unknown:
            raise SystemExit(f"unknown reservoir id(s): {', '.join(sorted(unknown))} "
                             f"(valid: {', '.join(sorted(r.region_id for r in regions))})")
        regions = [r for r in regions if r.region_id in want]

    provider = E.Era5Provider()
    _, daily_last, _ = provider.daily_endpoint_bounds()
    daily_last_month = daily_last[:7]           # drives the ERA5T preliminary flag
    # reduce_region_days filters DAILY_AGGR by date, so a request past its last
    # day simply yields no images for those days (no clamp needed, no infill).
    end = args.end or default_end()
    print(f"[era5-daily] {args.start}..{end} (excl) x {len(regions)} reservoir(s); "
          f"{len(E.VARIABLES)} vars; chunk {args.chunk_days}d; DAILY last day {daily_last}",
          flush=True)
    provider_errors = []
    for region in regions:
        out = OUT / f"{region.region_id}_era5_daily.csv.gz"
        for attempt in range(4):
            try:
                rows = provider.reduce_region_days(
                    region, args.start, end, chunk_days=args.chunk_days,
                    last_month=daily_last_month)
                break
            except Exception as exc:        # noqa: BLE001
                if attempt == 3:
                    provider_errors.append(f"{region.region_id}:{exc}")
                    print(f"  SKIP {region.region_id}: {str(exc)[:80]}", flush=True)
                    rows = []
                    break
                time.sleep(2.0 * (attempt + 1))
        stored = _merged_rows(out, rows)
        df = pd.DataFrame(stored, columns=CSV_COLUMNS)
        with gzip.open(out, "wt", newline="") as fh:
            df.to_csv(fh, index=False)
        _upsert_database(conn, rows)
        conn.commit()                       # per reservoir: CSV + DB stay in sync
        days = len({r["date"] for r in stored})
        print(f"  wrote {out.name} ({len(df)} rows, {days} days; +{len(rows)} refreshed)",
              flush=True)
    conn.close()
    if provider_errors:
        raise SystemExit(f"era5-daily provider failed for {len(provider_errors)} region(s): "
                         + "; ".join(provider_errors[:3]))


if __name__ == "__main__":
    main()
