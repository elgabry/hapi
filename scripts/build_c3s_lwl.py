#!/usr/bin/env python
"""Ingest the C3S Lake Water Level CDR (VICTORIA/NASSER_NUBIA/TANA/ROSEIRES).

Reads the committed per-lake netCDFs under data/altimetry_c3s/source/
(--fetch re-downloads via the CDS API when a new ~annual release appears),
writes per-asset CSVs, seeds validation-role stations and runs the governed
altimetry ingest. Heights are in the product's own geoid datum -- never mixed
with DAHITI-frame levels.

Usage:
  python scripts/build_c3s_lwl.py            # ingest committed snapshot
  python scripts/build_c3s_lwl.py --fetch    # refresh from CDS first (queued)
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path   # noqa: E402
from core.ingestion import c3s_lwl as C3                        # noqa: E402
from core.ingestion.altimetry_incremental import ingest_records  # noqa: E402

SRC_DIR = ROOT / "data" / "altimetry_c3s" / "source"
CSV_DIR = ROOT / "data" / "altimetry_c3s"
CSV_HEADER = ["observation_time", "level_m", "uncertainty_m",
              "provider_record_id", "product_version"]


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() or "unknown"


def _fetch() -> None:
    import cdsapi
    client = cdsapi.Client(quiet=True)
    by_region: dict[str, list[str]] = {}
    for lake, (_asset, region) in C3.LAKE_TO_ASSET.items():
        by_region.setdefault(region, []).append(lake.lower())
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    for region, lakes in by_region.items():
        dest = SRC_DIR / f"c3s_lwl_{region}.zip"
        client.retrieve(C3.CDS_COLLECTION,
                        {"variable": "all", "region": region,
                         "lake": sorted(lakes), "format": "zip"}, str(dest))
        with zipfile.ZipFile(dest) as z:
            z.extractall(SRC_DIR)
        dest.unlink()
        print(f"[c3s] fetched {region}: {sorted(lakes)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true",
                    help="re-download the CDR from CDS before ingesting")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"observatory DB not found: {db}")
    registry = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    if args.fetch:
        _fetch()

    files = sorted(SRC_DIR.glob("C3S_LWL_*.nc"))
    if not files:
        sys.exit(f"[c3s] no source netCDFs under {SRC_DIR} (run --fetch)")

    conn = sqlite3.connect(db)
    try:
        conn.enable_load_extension(True)
        conn.load_extension("mod_spatialite")
        conn.enable_load_extension(False)
    except Exception:
        pass
    run_id = f"c3s-lwl-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    commit = _git_commit()
    conn.execute(
        "INSERT OR IGNORE INTO daily_update_run(daily_run_id,started_at,"
        "completed_at,status,mode,code_commit,configuration_hash,host,scheduler,"
        "datasets_checked,datasets_updated,records_inserted) "
        "VALUES(?,datetime('now'),datetime('now'),'SUCCESS','manual',?,"
        "'c3s_lwl:cds','localhost','manual',1,1,0)", (run_id, commit))
    if conn.execute("SELECT 1 FROM daily_update_run WHERE daily_run_id=?",
                    (run_id,)).fetchone() is None:
        sys.exit("[c3s] ledger row did not land; refusing to seed orphans")

    totals = {"inserted": 0, "revised": 0, "unchanged": 0}
    for f in files:
        meta = C3.parse_filename(f.name)
        if meta is None or meta["lake"] not in C3.LAKE_TO_ASSET:
            print(f"[c3s] skipping unrecognized file {f.name}")
            continue
        asset_id = C3.LAKE_TO_ASSET[meta["lake"]][0]
        if asset_id not in registry:
            print(f"[c3s] {asset_id} not in the ACTIVE registry; skipped")
            continue
        series = C3.read_series(f)
        records = C3.to_records(asset_id, meta, series)
        sid = C3.station_id(asset_id, meta["station"])
        source_json = json.dumps({
            "provider": "C3S/LEGOS", "product": C3.CDS_COLLECTION,
            "access": {"endpoint": "https://cds.climate.copernicus.eu",
                       "license": "C3S/Copernicus licence"},
            "station": meta["station"], "source_file": f.name,
            "integrity": ("water surface height above the product's own geoid "
                          "datum -- never mixed with DAHITI-frame levels")})
        conn.execute(
            "INSERT OR IGNORE INTO insitu_stations(id,reservoir_id,station_class,"
            "station_type,lat,lon,vertical_ref,datum_offset_m,provider,endpoint,"
            "license,status,fusion_role,source_json,geom_wkt) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, asset_id, "satellite", "altimetry_virtual_station",
             meta["lat"], meta["lon"], "geoid (C3S LWL datum)", None,
             "C3S", "https://cds.climate.copernicus.eu",
             "C3S/Copernicus licence", "verified", "validation", source_json,
             f"POINT({meta['lon']} {meta['lat']})"))
        if conn.execute("SELECT 1 FROM insitu_stations WHERE id=?",
                        (sid,)).fetchone() is None:
            sys.exit(f"[c3s] station {sid!r} did not land")

        CSV_DIR.mkdir(parents=True, exist_ok=True)
        with (CSV_DIR / f"{asset_id}_c3s_lwl.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
            w.writeheader()
            for rec, (ts, level, unc) in zip(records, series):
                w.writerow({"observation_time": ts, "level_m": f"{level:.4f}",
                            "uncertainty_m": (f"{unc:.4f}" if unc is not None else ""),
                            "provider_record_id": rec.provider_record_id,
                            "product_version": rec.provider_version})
        result = ingest_records(conn, records, daily_run_id=run_id,
                                git_commit=commit)
        for k in totals:
            totals[k] += int(result.get(k) or 0)
        print(f"  {asset_id:13s} {meta['station']} v{meta['product_version']} "
              f"R{meta['release']}: {len(records)} obs "
              f"{series[0][0][:10]}..{series[-1][0][:10]}; ingest "
              + ", ".join(f"{k}={result.get(k)}" for k in totals))
    conn.commit()
    print(f"[c3s] DONE basin={basin_label()} run={run_id} totals={totals}")
    conn.close()


if __name__ == "__main__":
    main()
