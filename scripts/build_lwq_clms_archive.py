#!/usr/bin/env python
"""Backfill CLMS/CGLOPS Lake Water Quality 300m TURBIDITY from the pre-NRT archive.

A DISTINCT product (product_id=clms_lwq300_archive) from the NRT
clms_lwq300_dekadal -- never conflated. The DE Africa archive collections are the
OLDER Calimnos L3 Aggregated processor that ships ONLY turbidity_mean
(+ turbidity_sigma) and trophic_state_index -- NO chla_mean/tsm_mean/
floating_cyanobacteria and NO quality_flags bitmask. So ONLY turbidity is
ingested, with a DERIVED obs-count quality basis (water/observed mask =
num_obs>0; valid = a finite turbidity retrieval; uncertainty = within-composite
turbidity_sigma).

TWO sensor eras feed the SAME turbidity CDR (the ``sensor`` column distinguishes
them): OLCI 2016-2024 (``cgls_lwq300_2016_2024``, Sentinel-3) and MERIS 2002-2012
(``cgls_lwq300_2002_2012``, Envisat). There is NO cross-sensor overlap -- Envisat
ended 2012-04, Sentinel-3 OLCI started 2016, so 2013-2015 is an unavoidable gap
and the eras are NOT mutually calibrated here (bridged by the provider's single
Calimnos LWQ300 CDR, recorded with distinct sensor tags). The committed NRT tile
index is reused (the archive shares the same tiling grid + bboxes). Missing
dekads stay ABSENT (no infill).

Usage:
  python scripts/build_lwq_clms_archive.py                      # full 2002-2024
  python scripts/build_lwq_clms_archive.py --start 2002-01-01 --end 2012-12-31
  python scripts/build_lwq_clms_archive.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path  # noqa: E402
from core.ingestion import lwq_clms as LQ                     # noqa: E402

CACHE_DIR = ROOT / "data" / "water_quality" / "source" / "clms_lwq_archive"
CSV_PATH = ROOT / "data" / "water_quality" / "clms_lwq300_archive_dekadal.csv"
TILE_INDEX = ROOT / "data" / "water_quality" / "clms_lwq_tile_index.json"
DATASETS_YAML = ROOT / "config" / "datasets.yaml"

CSV_HEADER = ["reservoir_id", "sensor", "product_version", "period_start",
              "period_end", "month", "variable", "unit", "value_mean",
              "value_median", "value_std", "uncertainty_mean", "n_valid_pixels",
              "n_lake_pixels", "valid_fraction", "quality_flags", "scene_id"]
AGG_METHOD = ("CGLOPS 300m Calimnos archive: num_obs>0 observed-lake mask in the "
              "asset bbox (DE Africa mirror COG tiles, windowed); turbidity_mean "
              "finite-retrieval gate; mean/median/std; sigma=within-composite std")


def _cached_tif(session, collection: str, key: str, retries: int = 4) -> bytes:
    dest = CACHE_DIR / key[len(collection) + 1:]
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
                  key=lambda r: (r["reservoir_id"], r["period_start"]))
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _register_dataset(conn: sqlite3.Connection) -> None:
    """Idempotently register the archive dataset_registry row from datasets.yaml.

    Mirrors the migration's registration (INSERT OR IGNORE) so a from-scratch
    rebuild and this builder both satisfy the lwq_dekadal.product_id FK.
    """
    if "dataset_registry" not in {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}:
        return
    did = LQ.ARCHIVE_DATASET_ID
    if conn.execute("SELECT 1 FROM dataset_registry WHERE dataset_id=?",
                    (did,)).fetchone():
        return
    d = yaml.safe_load(DATASETS_YAML.read_text()).get("datasets", {}).get(did)
    if d is None:
        sys.exit(f"[lwq-archive] {did} missing from config/datasets.yaml")
    conn.execute(
        "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,variable,"
        "unit,source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
        "storage_kind,derived_from,license,config_ref,notes) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (did, d["title"], d["provider"], d["variable"], d["unit"], d["source_class"],
         d["native_support"], d["temporal_res"], int(d.get("is_anomaly", 0)),
         int(d.get("requires_baseline", 0)), d.get("storage_kind", "tabular"), None,
         d.get("license"), f"config/datasets.yaml:{did}", d.get("notes")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=f"{LQ.ARCHIVE_MERIS_YEAR_MIN}-01-01")
    ap.add_argument("--end", default=f"{LQ.ARCHIVE_YEAR_MAX}-12-31")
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
    _register_dataset(conn)
    conn.commit()

    index = LQ.load_tile_index(TILE_INDEX)
    if index is None:
        sys.exit("[lwq-archive] committed tile index missing; run build_lwq_clms.py "
                 "--rebuild-tile-index first (archive reuses the NRT grid)")
    asset_tiles = {a: LQ.tiles_for_bbox(index, b) for a, b in assets.items()}

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    dekads = [d.isoformat() for d in LQ.dekad_starts(start, end)]
    print(f"[lwq-archive] basin={basin_label()} db={db.name} window={start}..{end} "
          f"dekads={len(dekads)} assets={sorted(a for a, t in asset_tiles.items() if t)}")
    if args.dry_run:
        for a, ts in sorted(asset_tiles.items()):
            print(f"  {a}: tiles {ts}")
        return

    session = requests.Session()
    new_rows: list[dict] = []
    skipped = 0
    listing_cache: dict[tuple[str, str, str], dict] = {}

    def _assets_for(collection: str, tile: str, dk: str) -> dict:
        ck = (collection, tile, dk)
        if ck not in listing_cache:
            listing_cache[ck] = LQ.archive_dekad_assets(session, collection, tile, dk)
        return listing_cache[ck]

    for dk in dekads:
        collection = LQ.archive_collection_for(dk)
        if collection is None:
            continue
        sensor = LQ.archive_sensor_for(dk)          # MERIS 2002-2012 else OLCI
        p_start, p_end = _dekad_period(dk)
        month = dk[:7]
        n_dk = 0
        for asset_id, bbox in sorted(assets.items()):
            turb_parts, sig_parts, obs_parts = [], [], []
            version = None
            try:
                for tile in asset_tiles[asset_id]:
                    found = _assets_for(collection, tile, dk)
                    if LQ.ARCHIVE_TURBIDITY not in found:
                        continue
                    version = version or LQ.parse_key(found[LQ.ARCHIVE_TURBIDITY])["version"]
                    ta, ta_nd, _ = LQ.read_window_from_bytes(
                        _cached_tif(session, collection, found[LQ.ARCHIVE_TURBIDITY]), bbox)
                    turb_parts.append((ta, ta_nd))
                    if LQ.ARCHIVE_SIGMA in found:
                        sa, sa_nd, _ = LQ.read_window_from_bytes(
                            _cached_tif(session, collection, found[LQ.ARCHIVE_SIGMA]), bbox)
                        sig_parts.append((sa, sa_nd))
                    if LQ.ARCHIVE_NUMOBS in found:
                        oa, oa_nd, _ = LQ.read_window_from_bytes(
                            _cached_tif(session, collection, found[LQ.ARCHIVE_NUMOBS]), bbox)
                        obs_parts.append((oa, oa_nd))
            except (RuntimeError, requests.exceptions.RequestException) as e:
                # A tile the mirror persistently fails to serve (even after
                # retries) must NOT abort a multi-year run. Skip this asset-dekad
                # as an HONEST GAP (no row, no fabrication) -- a re-run fills it
                # once the mirror recovers (idempotent, cached). Counted + logged,
                # never silent.
                skipped += 1
                print(f"  [skip] {dk} {asset_id}: fetch failed ({type(e).__name__}) "
                      f"-> honest gap; re-run fills it", flush=True)
                continue
            if version is None:
                continue                           # asset off this dekad (honest gap)
            turb = np.concatenate([p[0].ravel() for p in turb_parts])
            turb_nd = turb_parts[0][1]
            sig = (np.concatenate([p[0].ravel() for p in sig_parts])
                   if len(sig_parts) == len(turb_parts) else None)
            sig_nd = sig_parts[0][1] if sig_parts else None
            obs = (np.concatenate([p[0].ravel() for p in obs_parts])
                   if len(obs_parts) == len(turb_parts) else None)
            obs_nd = obs_parts[0][1] if obs_parts else None
            s = LQ.aggregate_archive_turbidity(turb, turb_nd, sig, sig_nd, obs, obs_nd)
            if s is None or s.n_valid == 0:
                continue
            row = {"reservoir_id": asset_id, "sensor": sensor,
                   "product_version": version, "period_start": p_start,
                   "period_end": p_end, "month": month, "variable": "turbidity",
                   "unit": s.unit or "1", "value_mean": f"{s.value_mean:.4f}",
                   "value_median": f"{s.value_median:.4f}",
                   "value_std": f"{s.value_std:.4f}",
                   "uncertainty_mean": (f"{s.uncertainty_mean:.4f}"
                                        if s.uncertainty_mean is not None else ""),
                   "n_valid_pixels": s.n_valid, "n_lake_pixels": s.n_lake,
                   "valid_fraction": f"{s.valid_fraction:.4f}",
                   "quality_flags": s.flags,
                   "scene_id": f"c_gls_LWQ300_{dk.replace('-', '')}0000_{version}"}
            new_rows.append(row)
            conn.execute(
                "INSERT OR REPLACE INTO lwq_dekadal(reservoir_id,sensor,product_id,"
                "product_version,period_start,period_end,month,variable,unit,"
                "value_mean,value_median,value_std,uncertainty_mean,n_valid_pixels,"
                "n_lake_pixels,valid_fraction,quality_flags,spatial_aggregation_method,"
                "source_class,provider,scene_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (asset_id, sensor, LQ.ARCHIVE_DATASET_ID, version, p_start,
                 p_end, month, "turbidity", s.unit or "1", s.value_mean, s.value_median,
                 s.value_std, s.uncertainty_mean, s.n_valid, s.n_lake, s.valid_fraction,
                 s.flags, AGG_METHOD, LQ.SOURCE_CLASS, LQ.PROVIDER, row["scene_id"]))
            n_dk += 1
        conn.commit()          # per-dekad durability
        print(f"  {dk}: {n_dk} turbidity rows", flush=True)

    n_csv = _merge_csv(new_rows, start.isoformat(), end.isoformat(), list(assets))
    conn.commit()
    tot = conn.execute("SELECT COUNT(*) FROM lwq_dekadal WHERE product_id=?",
                       (LQ.ARCHIVE_DATASET_ID,)).fetchone()[0]
    print(f"[lwq-archive] DONE: +{len(new_rows)} rows (DB total {tot}); CSV rows={n_csv}"
          + (f"; {skipped} asset-dekads SKIPPED on fetch failure (honest gaps; "
             f"re-run to fill)" if skipped else ""))
    conn.close()


if __name__ == "__main__":
    main()
