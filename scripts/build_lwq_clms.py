#!/usr/bin/env python
"""Ingest CLMS/CGLOPS Lake Water Quality 300m dekads for the ACTIVE basin.

Per dekad in the window and per ACTIVE registry asset: read the per-variable
~340 kB COG tiles from the public DE Africa mirror (anonymous; windowed to the
asset bbox; tiles cached gitignored under data/water_quality/source/clms_lwq/),
gate on quality_flags==0, aggregate chl-a / turbidity / TSM /
floating-cyanobacteria, commit to data/water_quality/clms_lwq300_dekadal.csv
and INSERT OR REPLACE into lwq_dekadal (schema v15).

Assets off the fixed CGLOPS lake mask yield no lake pixels and NO rows.

Usage:
  python scripts/build_lwq_clms.py                       # trailing-dekads re-poll
  python scripts/build_lwq_clms.py --start 2025-11-01    # bounded backfill
  python scripts/build_lwq_clms.py --rebuild-tile-index
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path  # noqa: E402
from core.ingestion import lwq_clms as LQ                     # noqa: E402

CACHE_DIR = ROOT / "data" / "water_quality" / "source" / "clms_lwq"
CSV_PATH = ROOT / "data" / "water_quality" / "clms_lwq300_dekadal.csv"
TILE_INDEX = ROOT / "data" / "water_quality" / "clms_lwq_tile_index.json"
TRAILING_DEKADS = 3
DEFAULT_BACKFILL_DAYS = 365

CSV_HEADER = ["reservoir_id", "sensor", "product_version", "period_start",
              "period_end", "month", "variable", "unit", "value_mean",
              "value_median", "value_std", "uncertainty_mean", "n_valid_pixels",
              "n_lake_pixels", "valid_fraction", "quality_flags", "scene_id"]
AGG_METHOD = ("CGLOPS 300m lake-mask pixels in the asset bbox (DE Africa mirror "
              "COG tiles, windowed); quality_flags==0; mean/median/std")


def _cached_tif(session, key: str, retries: int = 4) -> bytes:
    dest = CACHE_DIR / key[len(LQ.COLLECTION) + 1:]
    if dest.exists():
        return dest.read_bytes()
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = session.get(LQ.MIRROR_BASE + key, timeout=120)
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return r.content
        except requests.exceptions.RequestException as e:   # transient S3 drops
            last = e
            import time
            time.sleep(3 * attempt)
    raise RuntimeError(f"tile fetch failed after {retries} tries: {key}") from last


def _dekad_period(dekad_iso: str) -> tuple[str, str]:
    d = date.fromisoformat(dekad_iso)
    if d.day == 21:
        nxt = (d.replace(day=1) + timedelta(days=32)).replace(day=1)
        end = nxt - timedelta(days=1)
    else:
        end = d.replace(day=d.day + 9)
    return d.isoformat(), end.isoformat()


def _merge_csv(new_rows: list[dict], start: str, end: str,
               asset_ids: list[str]) -> int:
    existing: list[dict] = []
    if CSV_PATH.exists():
        with CSV_PATH.open() as fh:
            existing = [r for r in csv.DictReader(fh)
                        if not (start <= r["period_start"] <= end
                                and r["reservoir_id"] in asset_ids)]
    rows = sorted(existing + new_rows,
                  key=lambda r: (r["reservoir_id"], r["period_start"], r["variable"]))
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="first day YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="last day YYYY-MM-DD (default today)")
    ap.add_argument("--rebuild-tile-index", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"observatory DB not found: {db}")
    registry = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    assets = {a: tuple(v["bbox"]) for a, v in registry.items()}

    conn = sqlite3.connect(db)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='lwq_dekadal'"
                    ).fetchone() is None:
        sys.exit("lwq_dekadal missing: run scripts/migrate_observatory_db.py (v15) first")

    end = date.fromisoformat(args.end) if args.end else date.today()
    if args.start:
        start = date.fromisoformat(args.start)
    else:
        last = conn.execute(
            "SELECT MAX(period_start) FROM lwq_dekadal WHERE product_id=?",
            (LQ.DATASET_ID,)).fetchone()[0]
        start = (LQ.dekad_start_for(date.fromisoformat(last)
                                    - timedelta(days=10 * (TRAILING_DEKADS - 1)))
                 if last else end - timedelta(days=DEFAULT_BACKFILL_DAYS))

    session = requests.Session()
    index = None if args.rebuild_tile_index else LQ.load_tile_index(TILE_INDEX)
    if index is None:
        # the mirror lags CDSE by some dekads: walk back until a published one
        ref_day = end - timedelta(days=20)
        for _ in range(12):
            ref = LQ.dekad_start_for(ref_day).isoformat()
            print(f"[lwq] building tile index from STAC items (reference dekad {ref})...")
            index = LQ.build_tile_index(session, ref)
            if index:
                LQ.save_tile_index(TILE_INDEX, index, ref)
                break
            ref_day -= timedelta(days=10)
        if not index:
            sys.exit("[lwq] no published dekad found on the mirror within ~4 months")
    asset_tiles = {a: LQ.tiles_for_bbox(index, b) for a, b in assets.items()}

    dekads = [d.isoformat() for d in LQ.dekad_starts(start, end)]
    print(f"[lwq] basin={basin_label()} db={db.name} window={start}..{end} "
          f"dekads={len(dekads)} assets={sorted(assets)}")
    if args.dry_run:
        for a, ts in sorted(asset_tiles.items()):
            print(f"  {a}: tiles {ts}")
        return

    new_rows: list[dict] = []
    listing_cache: dict[tuple[str, str], dict] = {}

    def _assets_for(tile: str, dk: str) -> dict:
        if (tile, dk) not in listing_cache:
            listing_cache[(tile, dk)] = LQ.dekad_assets(session, tile, dk)
        return listing_cache[(tile, dk)]

    for dk in dekads:
        p_start, p_end = _dekad_period(dk)
        month = dk[:7]
        published = True
        for asset_id, bbox in sorted(assets.items()):
            pooled: dict[str, list] = {}
            version = None
            for tile in asset_tiles[asset_id]:
                found = _assets_for(tile, dk)
                if not found:
                    continue                       # tile dekad not published
                version = version or LQ.parse_key(next(iter(found.values())))["version"]
                fl, fl_nd, _ = LQ.read_window_from_bytes(
                    _cached_tif(session, found[LQ.QUALITY_ASSET]), bbox)
                for var, (vasset, uasset, fatal) in LQ.VARIABLES.items():
                    if vasset not in found:
                        continue
                    va, va_nd, unit = LQ.read_window_from_bytes(
                        _cached_tif(session, found[vasset]), bbox)
                    ua = ua_nd = None
                    if uasset and uasset in found:
                        ua, ua_nd, _ = LQ.read_window_from_bytes(
                            _cached_tif(session, found[uasset]), bbox)
                    pooled.setdefault(var, []).append(
                        (va, va_nd, fl, fl_nd, ua, ua_nd, unit, fatal))
            if version is None:
                published = False
                continue
            for var, parts in pooled.items():
                import numpy as np
                values = np.concatenate([p[0].ravel() for p in parts])
                flags = np.concatenate([p[2].ravel() for p in parts])
                unc = (np.concatenate([p[4].ravel() for p in parts])
                       if all(p[4] is not None for p in parts) else None)
                s = LQ.aggregate_variable(values, parts[0][1], flags, parts[0][3],
                                          unc, parts[0][5], parts[0][6],
                                          fatal_bits=parts[0][7])
                if s is None or s.n_valid == 0:
                    continue
                row = {"reservoir_id": asset_id, "sensor": LQ.SENSOR,
                       "product_version": version, "period_start": p_start,
                       "period_end": p_end, "month": month, "variable": var,
                       "unit": s.unit or "1",
                       "value_mean": f"{s.value_mean:.4f}",
                       "value_median": f"{s.value_median:.4f}",
                       "value_std": f"{s.value_std:.4f}",
                       "uncertainty_mean": (f"{s.uncertainty_mean:.4f}"
                                            if s.uncertainty_mean is not None else ""),
                       "n_valid_pixels": s.n_valid, "n_lake_pixels": s.n_lake,
                       "valid_fraction": f"{s.valid_fraction:.4f}",
                       "quality_flags": s.flags,
                       "scene_id": f"c_gls_LWQ300_{dk.replace('-','')}0000_{version}"}
                new_rows.append(row)
                conn.execute(
                    "INSERT OR REPLACE INTO lwq_dekadal(reservoir_id,sensor,"
                    "product_id,product_version,period_start,period_end,month,"
                    "variable,unit,value_mean,value_median,value_std,"
                    "uncertainty_mean,n_valid_pixels,n_lake_pixels,valid_fraction,"
                    "quality_flags,spatial_aggregation_method,source_class,"
                    "provider,scene_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (asset_id, LQ.SENSOR, LQ.DATASET_ID, version, p_start, p_end,
                     month, var, s.unit or "1", s.value_mean, s.value_median,
                     s.value_std, s.uncertainty_mean, s.n_valid, s.n_lake,
                     s.valid_fraction, s.flags, AGG_METHOD, LQ.SOURCE_CLASS,
                     LQ.PROVIDER, row["scene_id"]))
        conn.commit()          # per-dekad durability: a crash resumes, not restarts
        n_dk = sum(1 for r in new_rows if r["period_start"] == p_start)
        print(f"  {dk}: {'published' if published else 'NOT YET PUBLISHED (honest gap)'}"
              f" -> {n_dk} variable rows", flush=True)

    n_csv = _merge_csv(new_rows, start.isoformat(), end.isoformat(), list(assets))
    conn.commit()
    tot = conn.execute("SELECT COUNT(*) FROM lwq_dekadal WHERE product_id=?",
                       (LQ.DATASET_ID,)).fetchone()[0]
    print(f"[lwq] DONE: +{len(new_rows)} rows (DB total {tot}); CSV rows={n_csv}")
    conn.close()


if __name__ == "__main__":
    main()
