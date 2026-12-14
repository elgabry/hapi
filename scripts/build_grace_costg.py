#!/usr/bin/env python
"""Ingest the COST-G GravIS RL02 L3 TWS regional series (second gravity lineage).

Downloads (or reuses) the single consolidated netCDF from ISDC (gitignored
durable snapshot, ~520 MB), computes the five ratified Nile-region
cos(lat)-weighted TWSA series (never per-reservoir), writes the committed CSV
``data/grace/costg_regional_twsa.csv`` + manifest, ingests into
``grace_regional`` under its own dataset_version and registers the product in
``grace_source_snapshot`` with is_primary=0 (the JPL CRI mascons stay primary).

Release check: a re-run re-downloads only when the remote size differs from
the manifest (the file grows with COST-G releases).

Usage:
  python scripts/build_grace_costg.py              # download-if-changed + ingest
  python scripts/build_grace_costg.py --no-download
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import grace_costg as CG            # noqa: E402
from core.analytics.grace_podaac_regional import load_regions  # noqa: E402

DB = ROOT / "data" / "inwo_observatory.sqlite"
SRC_DIR = ROOT / "data" / "grace" / "source" / "costg"
NC_PATH = SRC_DIR / CG.FILENAME
MANIFEST = SRC_DIR / f"{CG.PRODUCT_ID}.manifest.json"
SERIES_CSV = ROOT / "data" / "grace" / "costg_regional_twsa.csv"
REGIONS_YAML = ROOT / "config" / "grace_regions.yaml"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"

CSV_FIELDS = ["region_id", "dataset_version", "date", "month", "twsa_cm",
              "uncertainty_cm", "coverage", "spatial_support", "source_class",
              "baseline_period", "effective_support_note"]


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() or "unknown"


def _download_if_changed(session: requests.Session) -> bool:
    url = CG.BASE_URL + CG.FILENAME
    head = session.head(url, timeout=60)
    head.raise_for_status()
    remote_bytes = int(head.headers.get("Content-Length") or 0)
    if NC_PATH.exists() and MANIFEST.exists():
        local = json.loads(MANIFEST.read_text())["source"]["size_bytes"]
        if local == remote_bytes:
            print(f"[costg] release unchanged ({remote_bytes/1e6:.0f} MB); "
                  "using local snapshot")
            return False
    print(f"[costg] downloading release ({remote_bytes/1e6:.0f} MB)...")
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    tmp = NC_PATH.with_suffix(".part")
    with session.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    if remote_bytes and tmp.stat().st_size != remote_bytes:
        tmp.unlink()
        raise RuntimeError("partial download rejected")
    tmp.rename(NC_PATH)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true",
                    help="use the verified local snapshot only")
    args = ap.parse_args()
    if not DB.exists():
        sys.exit(f"observatory DB not found: {DB}")

    if not args.no_download:
        _download_if_changed(requests.Session())
    if not NC_PATH.exists():
        sys.exit(f"[costg] no local snapshot at {NC_PATH}")

    rec = CG.read_record(NC_PATH)
    print(f"[costg] record FROM FILE: {rec.months[0]}..{rec.months[-1]} "
          f"({len(rec.months)} observed months); baseline {CG.BASELINE_PERIOD}")

    regions = load_regions(REGIONS_YAML, BASIN_GEOJSON, SUBBASINS_GEOJSON)
    masks = {r["region_id"]: CG.region_mask(rec.lat, rec.lon, r["geometry"])
             for r in regions}
    for rid, m in masks.items():
        print(f"  {rid:12s}: {int(m.sum())} one-deg cells")
    rows = CG.regional_series(rec, masks)
    print(f"[costg] regional rows: {len(rows)}")

    SERIES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SERIES_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    CG.write_manifest(MANIFEST, NC_PATH, rec)
    print(f"[costg] committed CSV -> {SERIES_CSV.relative_to(ROOT)}; manifest written")

    conn = sqlite3.connect(DB)
    conn.execute("DELETE FROM grace_regional WHERE dataset_version=?",
                 (CG.DATASET_VERSION,))
    conn.executemany(
        "INSERT INTO grace_regional(region_id,dataset_version,date,month,twsa_cm,"
        "uncertainty_cm,coverage,spatial_support,source_class,baseline_period,"
        "effective_support_note) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        [tuple(r[k] for k in CSV_FIELDS) for r in rows])
    conn.execute(
        "INSERT INTO grace_source_snapshot(internal_product_id,collection_id,"
        "coastline_resolution_improvement,is_primary,filename,sha256,size_bytes,"
        "source_archive,product_version,processing_version,baseline_period,"
        "baseline_attr,unit,source_class,first_month,last_month,n_observed,"
        "n_missing,has_uncertainty,has_mascon_id,ingested_at,git_commit) "
        "VALUES(?,?,0,0,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,0,?,?)",
        (CG.PRODUCT_ID, "GRAVIS-3_COSTG_0200", NC_PATH.name,
         CG.sha256_file(NC_PATH), NC_PATH.stat().st_size, CG.BASE_URL,
         "RL02 v0001", "inwo-costg-1.0.0", CG.BASELINE_PERIOD,
         "mean over 2002-04..2020-03 (file summary)", CG.UNIT, CG.SOURCE_CLASS,
         rec.months[0], rec.months[-1], len(rec.months), 0,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         _git_commit()))
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM grace_regional WHERE dataset_version=?",
                     (CG.DATASET_VERSION,)).fetchone()[0]
    primary = conn.execute("SELECT internal_product_id FROM grace_source_snapshot "
                           "WHERE is_primary=1 LIMIT 1").fetchone()[0]
    print(f"[costg] DB rows: {n}; primary product remains: {primary}")
    conn.close()


if __name__ == "__main__":
    main()
