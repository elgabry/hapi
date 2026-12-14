#!/usr/bin/env python
"""Ingest ICESat-2 ATL13 (+ QL) per-pass lake heights for the ACTIVE basin.

Discovers standard + quick-look granules per mask-verified asset bbox via CMR
(earthaccess/.netrc), dedupes globally (one granule crosses several assets),
caches granules gitignored (data/atl13/source/), extracts per-pass QC'd
median heights and runs the governed altimetry ingest
(fusion_role='validation'; EGM2008-frame ht_ortho). The final ATL13 record of
a pass SUPERSEDES its quick-look twin in place (same observation instant).

Usage:
  python scripts/build_atl13.py --start 2026-08-01    # bring-up window
  python scripts/build_atl13.py                       # incremental tail
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path     # noqa: E402
from core.ingestion import atl13 as A                             # noqa: E402
from core.ingestion.altimetry_incremental import ingest_records   # noqa: E402

SRC_DIR = ROOT / "data" / "atl13" / "source"
CSV_DIR = ROOT / "data" / "altimetry_atl13"
TAIL_LOOKBACK_DAYS = 60       # re-poll window: QL->final supersession overlap
CSV_HEADER = ["observation_time", "level_m", "uncertainty_m", "n_points",
              "std_m", "refid", "product", "provider_record_id"]


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="first day YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="last day YYYY-MM-DD")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"observatory DB not found: {db}")
    registry = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    assets = {a: tuple(registry[a]["bbox"]) for a in A.ATL13_ASSETS
              if a in registry}
    if not assets:
        print(f"[atl13] no mask-verified assets in basin {basin_label()}; nothing to do")
        return

    conn = sqlite3.connect(db)
    try:
        conn.enable_load_extension(True)
        conn.load_extension("mod_spatialite")
        conn.enable_load_extension(False)
    except Exception:
        pass
    end = args.end or date.today().isoformat()
    if args.start:
        start = args.start
    else:
        last = conn.execute(
            "SELECT MAX(observation_date) FROM altimetry_observation_version "
            "WHERE provider=? AND is_current=1", (A.PROVIDER,)).fetchone()[0]
        start = ((datetime.fromisoformat(last)
                  - timedelta(days=TAIL_LOOKBACK_DAYS)).date().isoformat()
                 if last else "2026-08-01")
    print(f"[atl13] basin={basin_label()} assets={sorted(assets)} "
          f"window={start}..{end}")

    import earthaccess
    earthaccess.login(strategy="netrc")
    granules: dict[str, object] = {}
    for sn in (A.STANDARD_SHORT_NAME, A.QL_SHORT_NAME):
        for a, bbox in assets.items():
            for g in earthaccess.search_data(short_name=sn, version=A.VERSION,
                                             bounding_box=bbox,
                                             temporal=(start, end)):
                name = g["umm"]["GranuleUR"].split(".h5")[0] + ".h5"
                granules.setdefault(name, g)
    # the FINAL granule of a pass outranks its QL twin: drop QL names whose
    # standard twin is in the batch (same timestamp token)
    finals = {A.parse_granule_name(n)["observation_date"]
              for n in granules if not n.startswith("ATL13QL")}
    batch = {n: g for n, g in granules.items()
             if not (n.startswith("ATL13QL")
                     and A.parse_granule_name(n)["observation_date"] in finals)}
    print(f"[atl13] granules: {len(granules)} found, {len(batch)} after "
          f"QL-twin dedup")
    if args.dry_run:
        return

    run_id = f"atl13-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    commit = _git_commit()
    conn.execute(
        "INSERT OR IGNORE INTO daily_update_run(daily_run_id,started_at,"
        "completed_at,status,mode,code_commit,configuration_hash,host,scheduler,"
        "datasets_checked,datasets_updated,records_inserted) "
        "VALUES(?,datetime('now'),datetime('now'),'SUCCESS','manual',?,"
        "'atl13:earthaccess','localhost','manual',1,1,0)", (run_id, commit))
    if conn.execute("SELECT 1 FROM daily_update_run WHERE daily_run_id=?",
                    (run_id,)).fetchone() is None:
        sys.exit("[atl13] ledger row did not land; refusing orphans")
    for asset_id in assets:
        sid = A.station_id(asset_id)
        lat = (assets[asset_id][1] + assets[asset_id][3]) / 2
        lon = (assets[asset_id][0] + assets[asset_id][2]) / 2
        conn.execute(
            "INSERT OR IGNORE INTO insitu_stations(id,reservoir_id,station_class,"
            "station_type,lat,lon,vertical_ref,datum_offset_m,provider,endpoint,"
            "license,status,fusion_role,source_json,geom_wkt) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, asset_id, "satellite", "altimetry_virtual_station", lat, lon,
             "EGM2008 (ATL13 ht_ortho)", None, "ICESat-2",
             "https://nsidc.org/data/atl13", "NASA open data", "verified",
             "validation",
             json.dumps({"provider": "NASA/NSIDC", "products":
                         ["ATL13 v007", "ATL13QL v007"],
                         "integrity": ("per-pass QC'd median ht_ortho; QL rows "
                                       "superseded in place by the final ATL13")}),
             f"POINT({lon} {lat})"))

    SRC_DIR.mkdir(parents=True, exist_ok=True)
    files = earthaccess.download(list(batch.values()), str(SRC_DIR))
    totals = {"inserted": 0, "revised": 0, "unchanged": 0}
    csv_rows: dict[str, list[dict]] = {a: [] for a in assets}
    records = []
    for f in sorted(str(x) for x in files):
        meta = A.parse_granule_name(Path(f).name)
        if meta is None:
            continue
        aggs = A.extract_passes(Path(f), assets)
        for asset_id, agg in aggs.items():
            rec = A.to_record(asset_id, meta, agg)
            records.append(rec)
            csv_rows[asset_id].append({
                "observation_time": rec.observation_date,
                "level_m": f"{rec.level_m:.4f}",
                "uncertainty_m": f"{rec.uncertainty_m:.4f}",
                "n_points": agg["n"], "std_m": f"{agg['std_m']:.4f}",
                "refid": agg["refid"], "product": meta["product"],
                "provider_record_id": rec.provider_record_id})
    if records:
        result = ingest_records(conn, records, daily_run_id=run_id,
                                git_commit=commit)
        for k in totals:
            totals[k] += int(result.get(k) or 0)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    for asset_id, rows in csv_rows.items():
        if not rows:
            continue
        path = CSV_DIR / f"{asset_id}_atl13.csv"
        existing = []
        if path.exists():
            with path.open() as fh:
                keep_ids = {r["provider_record_id"] for r in rows}
                existing = [r for r in csv.DictReader(fh)
                            if r["provider_record_id"] not in keep_ids
                            and not (start <= r["observation_time"][:10] <= end)]
        merged = sorted(existing + rows, key=lambda r: r["observation_time"])
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
            w.writeheader()
            w.writerows(merged)
        print(f"  {asset_id:13s}: +{len(rows)} passes (CSV total {len(merged)})")
    conn.commit()
    print(f"[atl13] DONE run={run_id} totals={totals}")
    conn.close()


if __name__ == "__main__":
    main()
