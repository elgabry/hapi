#!/usr/bin/env python
"""Ingest CLMS/CGLOPS Lake Surface Water Temperature dekads for the ACTIVE basin.

Per dekad in the window: discover the global 10-day composite in the CDSE
catalogue (public), download it atomically with the OAuth bearer (token from
~/.netrc machine identity.dataspace.copernicus.eu; NEVER logged; raw files
cached gitignored under data/wst/source/clms_lswt/), extract quality-gated
aggregates for every ACTIVE registry asset bbox, commit them to
data/wst/clms_lswt_dekadal.csv (replace-window), ingest into wst_dekadal
(schema v14) and roll the clean dekads up into wst_monthly.

Assets off the fixed CGLOPS lake mask yield no lake pixels and NO rows --
absence stays absent (of the registry assets only VICTORIA, NASSER_NUBIA,
TANA, ROSEIRES, JEBEL_AULIA are on the mask).

Usage:
  python scripts/build_wst_clms_lswt.py                      # trailing-dekads re-poll
  python scripts/build_wst_clms_lswt.py --start 2025-11-01   # bounded backfill
  python scripts/build_wst_clms_lswt.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path     # noqa: E402
from core.ingestion import wst_clms_lswt as LW                   # noqa: E402
from core.ingestion.wst_sentinel3 import CDSEClient              # noqa: E402

CACHE_DIR = ROOT / "data" / "wst" / "source" / "clms_lswt"
CSV_PATH = ROOT / "data" / "wst" / "clms_lswt_dekadal.csv"
TRAILING_DEKADS = 3            # routine re-poll depth (NRT ~3 days after dekad end)
DEFAULT_BACKFILL_DAYS = 365    # bounded first-run window; deeper via --start

CSV_HEADER = ["reservoir_id", "sensor", "product_version", "period_start",
              "period_end", "month", "wst_mean_c", "wst_median_c", "wst_std_c",
              "observation_uncertainty_c", "n_valid_pixels", "n_lake_pixels",
              "valid_fraction", "quality_flags", "scene_id"]
AGG_METHOD = ("CGLOPS 1km lake-mask pixels in the asset bbox; quality_level>="
              f"{LW.MIN_QUALITY} (GHRSST acceptable/best); mean/median/std degC")


def _ensure_nc(client: CDSEClient, prod: dict) -> Path:
    """Cached .nc for one dekad product (download zip -> extract -> keep nc)."""
    nc = CACHE_DIR / f"{prod['name']}.nc"
    if nc.exists():
        return nc
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zpath = CACHE_DIR / f"{prod['name']}.zip"
    client.download(prod["id"], zpath, expect_bytes=prod.get("bytes"))
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith(".nc"))
        tmp = CACHE_DIR / "_extract"
        z.extract(member, tmp)
        (tmp / member).rename(nc)
    zpath.unlink()
    return nc


def _merge_csv(new_rows: list[dict], start: str, end: str,
               asset_ids: list[str]) -> int:
    existing: list[dict] = []
    if CSV_PATH.exists():
        with CSV_PATH.open() as fh:
            existing = [r for r in csv.DictReader(fh)
                        if not (start <= r["period_start"] <= end
                                and r["reservoir_id"] in asset_ids)]
    rows = sorted(existing + new_rows,
                  key=lambda r: (r["reservoir_id"], r["period_start"]))
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _rollup_months(conn: sqlite3.Connection, keys: set[tuple[str, str, str]]) -> int:
    """Re-derive wst_monthly for every touched (reservoir, version, month)."""
    n = 0
    for res, ver, month in sorted(keys):
        row = conn.execute(
            "SELECT COUNT(*), AVG(wst_mean_c), MIN(wst_mean_c), MAX(wst_mean_c), "
            "AVG(valid_fraction), MAX(provider) FROM wst_dekadal "
            "WHERE reservoir_id=? AND product_id=? AND product_version=? AND month=? "
            "AND quality_flags NOT LIKE '%LSWT_LOW_COVERAGE%'",
            (res, LW.DATASET_ID, ver, month)).fetchone()
        count = row[0]
        if count == 0:          # only low-coverage dekads this month -> no roll-up
            conn.execute(
                "DELETE FROM wst_monthly WHERE reservoir_id=? AND product_id=? "
                "AND product_version=? AND month=?", (res, LW.DATASET_ID, ver, month))
            continue
        conn.execute(
            "INSERT OR REPLACE INTO wst_monthly(reservoir_id,product_id,"
            "product_version,month,n_observations,wst_mean_of_means_c,wst_min_c,"
            "wst_max_c,coverage,unit,source_class,provider) "
            "VALUES(?,?,?,?,?,?,?,?,?,'degC',?,?)",
            (res, LW.DATASET_ID, ver, month, count, row[1], row[2], row[3],
             row[4], LW.SOURCE_CLASS, LW.PROVIDER))
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="first day YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="last day YYYY-MM-DD (default today)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"observatory DB not found: {db}")
    registry = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    assets = {a: tuple(v["bbox"]) for a, v in registry.items()}

    conn = sqlite3.connect(db)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='wst_dekadal'"
                    ).fetchone() is None:
        sys.exit("wst_dekadal missing: run scripts/migrate_observatory_db.py (v14) first")

    end = date.fromisoformat(args.end) if args.end else date.today()
    if args.start:
        start = date.fromisoformat(args.start)
    else:
        last = conn.execute(
            "SELECT MAX(period_start) FROM wst_dekadal WHERE product_id=?",
            (LW.DATASET_ID,)).fetchone()[0]
        start = (LW.dekad_start_for(date.fromisoformat(last)
                                    - timedelta(days=10 * (TRAILING_DEKADS - 1)))
                 if last else end - timedelta(days=DEFAULT_BACKFILL_DAYS))

    print(f"[lswt] basin={basin_label()} db={db.name} window={start}..{end} "
          f"assets={sorted(assets)}")
    session = requests.Session()
    products = LW.discover(session, start, end)
    wanted = [d.isoformat() for d in LW.dekad_starts(start, end)]
    missing = [d for d in wanted if d not in products]
    print(f"[lswt] dekads expected={len(wanted)} published={len(products)} "
          + (f"not yet published={missing}" if missing else ""))
    if args.dry_run:
        for d in wanted:
            if d in products:
                p = products[d]
                print(f"  {d}: {p['name']} ({(p['bytes'] or 0)/1e6:.1f} MB)")
        return

    client = CDSEClient()
    new_rows: list[dict] = []
    touched: set[tuple[str, str, str]] = set()
    for d in wanted:
        prod = products.get(d)
        if prod is None:
            continue                       # provider lag: honest absence
        nc = _ensure_nc(client, prod)
        p_start, p_end = LW.period_from_file(nc)
        month = p_start[:7]
        stats = LW.extract_assets(nc, assets)
        for asset_id, s in stats.items():
            if s.n_valid == 0:
                print(f"  {d} {asset_id}: lake on mask but 0 gated pixels (gap)")
                continue
            row = {
                "reservoir_id": asset_id, "sensor": prod["sensor"],
                "product_version": prod["version"], "period_start": p_start,
                "period_end": p_end, "month": month,
                "wst_mean_c": f"{s.wst_mean_c:.3f}",
                "wst_median_c": f"{s.wst_median_c:.3f}",
                "wst_std_c": f"{s.wst_std_c:.3f}",
                "observation_uncertainty_c": (f"{s.uncertainty_c:.3f}"
                                              if s.uncertainty_c is not None else ""),
                "n_valid_pixels": s.n_valid, "n_lake_pixels": s.n_lake,
                "valid_fraction": f"{s.valid_fraction:.4f}",
                "quality_flags": s.flags, "scene_id": prod["name"]}
            new_rows.append(row)
            conn.execute(
                "INSERT OR REPLACE INTO wst_dekadal(reservoir_id,sensor,product_id,"
                "product_version,period_start,period_end,month,wst_mean_c,"
                "wst_median_c,wst_std_c,observation_uncertainty_c,n_valid_pixels,"
                "n_lake_pixels,valid_fraction,quality_flags,"
                "spatial_aggregation_method,unit,source_class,provider,scene_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'degC',?,?,?)",
                (asset_id, prod["sensor"], LW.DATASET_ID, prod["version"],
                 p_start, p_end, month, s.wst_mean_c, s.wst_median_c, s.wst_std_c,
                 s.uncertainty_c, s.n_valid, s.n_lake, s.valid_fraction,
                 s.flags, AGG_METHOD, LW.SOURCE_CLASS, LW.PROVIDER, prod["name"]))
            touched.add((asset_id, prod["version"], month))
        covered = sorted(stats)
        print(f"  {d}: {prod['name'][-20:-3]} -> {len(covered)} assets on mask "
              f"{covered}")

    n_csv = _merge_csv(new_rows, start.isoformat(), end.isoformat(), list(assets))
    n_months = _rollup_months(conn, touched)
    conn.commit()
    n_dek = conn.execute("SELECT COUNT(*) FROM wst_dekadal WHERE product_id=?",
                         (LW.DATASET_ID,)).fetchone()[0]
    print(f"[lswt] DONE: +{len(new_rows)} dekad rows (DB total {n_dek}); "
          f"CSV rows={n_csv}; wst_monthly roll-ups={n_months}")
    conn.close()


if __name__ == "__main__":
    main()
