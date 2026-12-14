#!/usr/bin/env python
"""Ingest SWOT LakeSP (Version D) lake WSE via Hydrocron for the ACTIVE basin.

Per registry asset with a resolved PLD lake in ``config/swot_lakes.yaml``:
fetch the per-pass lake WSE from the no-auth Hydrocron API, apply the
conservative QC gate (core/ingestion/swot_lakesp.py), merge the kept passes
into the committed CSV ``data/altimetry_swot/<ASSET>_swot_lakesp.csv``
(replace-window semantics), seed the SWOT station row if absent
(``fusion_role='validation'`` — NEVER assimilation before the SAR-area
cross-validation, per the JNR rule), and run the governed altimetry ingest
(version/supersede chain, hypsometric plausibility validation).

Basin-scoped: INWO_DB / INWO_RESERVOIRS select the deployment; only ACTIVE
registry assets are polled (the cross-basin filtering rule).

Usage:
  python scripts/build_swot_lakesp.py                      # incremental tail
  python scripts/build_swot_lakesp.py --start 2023-01-01   # full backfill
  python scripts/build_swot_lakesp.py --assets GERD TANA --dry-run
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

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path  # noqa: E402
from core.ingestion import swot_lakesp as SW                  # noqa: E402
from core.ingestion.altimetry_incremental import ingest_records  # noqa: E402

SWOT_LAKES_YAML = ROOT / "config" / "swot_lakes.yaml"
CSV_DIR = ROOT / "data" / "altimetry_swot"
MISSION_START = "2023-01-01"      # LakeSP record begins (science orbit 2023)
INCREMENTAL_LOOKBACK_DAYS = 45    # re-poll window: ~2 SWOT cycles (late deliveries)

CSV_HEADER = ["observation_time", "wse_m", "wse_u_m", "area_total_km2",
              "quality_f", "dark_frac", "partial_f", "provider_record_id",
              "collection"]


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip() or "unknown"


def _station_id(asset_id: str, lake_id: str) -> str:
    return f"{asset_id.lower()}_alti_swot_{lake_id}"


def _csv_rows(passes, records) -> list[dict]:
    rows = []
    for p, r in zip(passes, records):
        rows.append({
            "observation_time": r.observation_date, "wse_m": f"{p.wse_m:.4f}",
            "wse_u_m": (f"{p.wse_u_m:.4f}" if p.wse_u_m is not None else ""),
            "area_total_km2": (f"{p.area_total_km2:.3f}"
                               if p.area_total_km2 is not None else ""),
            "quality_f": p.quality_f,
            "dark_frac": (f"{p.dark_frac:.4f}" if p.dark_frac is not None else ""),
            "partial_f": p.partial_f, "provider_record_id": r.provider_record_id,
            "collection": p.collection})
    return rows


def _merge_csv(path: Path, new_rows: list[dict], start: str, end: str) -> int:
    """Replace-window merge into the committed per-asset CSV; returns total rows."""
    existing: list[dict] = []
    if path.exists():
        with path.open() as fh:
            existing = [r for r in csv.DictReader(fh)
                        if not (start <= r["observation_time"][:10] <= end)]
    merged = {r["provider_record_id"]: r for r in existing + new_rows}
    rows = sorted(merged.values(), key=lambda r: r["observation_time"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _seed_station(conn: sqlite3.Connection, asset_id: str, lake: dict,
                  station_id: str) -> None:
    """INSERT OR IGNORE the SWOT station; verify the row actually landed."""
    source_json = json.dumps({
        "provider": "SWOT", "product": SW.COLLECTION,
        "access": {"endpoint": SW.HYDROCRON_URL, "license": "NASA open data"},
        "pld": {"lake_id": lake["lake_id"], "name": lake.get("pld_name"),
                "version": lake.get("pld_version", "2.02")},
        "integrity": "WSE (EGM2008) only; storage-change fields unvalidated, not ingested"})
    lon, lat = lake.get("lon"), lake.get("lat")
    # default role 'validation'; config may demote an asset to 'context'
    # (e.g. GERD, whose early-epoch PLD polygon is NOT a pool-level proxy).
    role = lake.get("fusion_role", "validation")
    conn.execute(
        "INSERT OR IGNORE INTO insitu_stations(id,reservoir_id,station_class,"
        "station_type,lat,lon,vertical_ref,datum_offset_m,provider,endpoint,"
        "license,status,fusion_role,source_json,geom_wkt) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (station_id, asset_id, "satellite", "altimetry_virtual_station",
         lat, lon, "EGM2008", None, "SWOT", SW.HYDROCRON_URL,
         "NASA open data", "verified", role, source_json,
         (f"POINT({lon} {lat})" if lon is not None and lat is not None else None)))
    if conn.execute("SELECT 1 FROM insitu_stations WHERE id=?",
                    (station_id,)).fetchone() is None:
        raise SystemExit(f"[swot] station row {station_id!r} did not land "
                         "(constraint silently ignored); refusing to ingest orphans")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None,
                    help="first day YYYY-MM-DD (default: per-station incremental tail)")
    ap.add_argument("--end", default=None, help="last day YYYY-MM-DD (default: today)")
    ap.add_argument("--assets", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"observatory DB not found: {db}")
    registry = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    lakes_cfg = yaml.safe_load(SWOT_LAKES_YAML.read_text())["lakes"]

    active = {a: lakes_cfg[a] for a in registry if a in lakes_cfg
              and lakes_cfg[a].get("lake_id")}
    skipped = [a for a in registry if a not in active]
    if args.assets:
        unknown = set(args.assets) - set(active)
        if unknown:
            sys.exit(f"unknown/unresolved asset(s): {sorted(unknown)}")
        active = {a: active[a] for a in args.assets}
    end = args.end or date.today().isoformat()

    print(f"[swot] basin={basin_label()} db={db.name} assets={sorted(active)}"
          + (f" (no PLD entry: {skipped})" if skipped else ""))

    conn = sqlite3.connect(db)
    try:
        # insitu_stations carries SpatiaLite geometry triggers; station inserts
        # need the extension loaded (same as scripts/seed_reservoir_assets.py).
        conn.enable_load_extension(True)
        conn.load_extension("mod_spatialite")
        conn.enable_load_extension(False)
    except Exception:
        pass
    run_id = ("swot-lakesp-"
              f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    commit = _git_commit()
    if not args.dry_run:
        conn.execute(
            "INSERT OR IGNORE INTO daily_update_run(daily_run_id,started_at,"
            "completed_at,status,mode,code_commit,configuration_hash,host,"
            "scheduler,datasets_checked,datasets_updated,records_inserted) "
            "VALUES(?,datetime('now'),datetime('now'),'SUCCESS','manual',?,?,"
            "'localhost','manual',1,1,0)",
            (run_id, commit, "swot_lakesp:hydrocron"))
        if conn.execute("SELECT 1 FROM daily_update_run WHERE daily_run_id=?",
                        (run_id,)).fetchone() is None:
            sys.exit("[swot] ledger row did not land; refusing to seed orphans")

    session = requests.Session()
    totals = {"inserted": 0, "revised": 0, "unchanged": 0}
    for asset_id, lake in sorted(active.items()):
        station_id = _station_id(asset_id, lake["lake_id"])
        start = args.start
        if start is None:
            last = conn.execute(
                "SELECT MAX(observation_date) FROM altimetry_observation_version "
                "WHERE station_id=? AND is_current=1", (station_id,)).fetchone()[0]
            start = ((datetime.fromisoformat(last)
                      - timedelta(days=INCREMENTAL_LOOKBACK_DAYS)).date().isoformat()
                     if last else MISSION_START)
        csv_text = SW.fetch_lake_csv(lake["lake_id"], start, end, session=session)
        passes, rejects = SW.parse_passes(csv_text)
        records = SW.to_records(asset_id, station_id, passes)
        rej = {k: v for k, v in rejects.items() if v}
        print(f"  {asset_id:14s} lake={lake['lake_id']} window={start}..{end}: "
              f"{len(passes)} QC-passed" + (f", rejected {rej}" if rej else ""))
        if args.dry_run:
            continue
        _seed_station(conn, asset_id, lake, station_id)
        n_csv = _merge_csv(CSV_DIR / f"{asset_id}_swot_lakesp.csv",
                           _csv_rows(passes, records), start, end)
        if records:
            result = ingest_records(conn, records, daily_run_id=run_id,
                                    git_commit=commit)
            for k in totals:
                totals[k] += int(result.get(k) or 0)
            print(f"  {asset_id:14s} CSV rows={n_csv}; ingest: "
                  + ", ".join(f"{k}={result.get(k)}" for k in
                              ("inserted", "revised", "unchanged")))
    if not args.dry_run:
        conn.commit()
        print(f"[swot] DONE run={run_id} totals={totals}")
    conn.close()


if __name__ == "__main__":
    main()
