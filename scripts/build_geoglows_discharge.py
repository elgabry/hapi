#!/usr/bin/env python
"""Ingest GEOGloWS v2 monthly MODEL discharge for the ACTIVE basin's reaches.

Per ACTIVE registry asset with a verified reach in config/geoglows_reaches.yaml:
fetch the full retrospective monthly series (one no-auth REST call per reach,
1940-01 -> last complete month, regenerated monthly by ECMWF), convert to
month-mean m3/s + real-month volume km3, commit to
data/discharge/geoglows_v2_monthly.csv and INSERT OR REPLACE into the
MODEL-quarantined modeled_discharge_monthly table (schema v16).

Binding: MODEL rows live only in that table; naturalization is carried on
every row; nothing here is ever assimilated into observed quantities.

Usage:
  python scripts/build_geoglows_discharge.py            # full refresh (cheap)
  python scripts/build_geoglows_discharge.py --assets GERD --dry-run
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path, reservoirs_path  # noqa: E402
from core.ingestion import geoglows as G                      # noqa: E402

REACHES_YAML = ROOT / "config" / "geoglows_reaches.yaml"
CSV_PATH = ROOT / "data" / "discharge" / "geoglows_v2_monthly.csv"
CSV_HEADER = ["asset_id", "role", "reach_id", "month", "q_mean_m3s",
              "volume_km3", "revision_state", "naturalization"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"observatory DB not found: {db}")
    registry = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    reaches = yaml.safe_load(REACHES_YAML.read_text())["reaches"]
    active = [r for r in reaches
              if r["asset"] in registry and r.get("reach_id")
              and (not args.assets or r["asset"] in args.assets)]
    skipped = sorted({r["asset"] for r in reaches if r["asset"] not in registry})

    conn = sqlite3.connect(db)
    if conn.execute("SELECT 1 FROM sqlite_master "
                    "WHERE name='modeled_discharge_monthly'").fetchone() is None:
        sys.exit("modeled_discharge_monthly missing: run migrate_observatory_db.py (v16)")

    print(f"[geoglows] basin={basin_label()} db={db.name} "
          f"reaches={[(r['asset'], r['role']) for r in active]}"
          + (f" (other basin: {skipped})" if skipped else ""))
    session = requests.Session()
    all_rows: list[dict] = []
    for r in active:
        payload = G.fetch_retrospective_monthly(r["reach_id"], session=session)
        rows = G.to_monthly_rows(payload, r["reach_id"])
        gen = (payload.get("metadata") or {}).get("gen_date", "")[:10]
        print(f"  {r['asset']:14s} {r['role']:13s} reach={r['reach_id']} "
              f"months={len(rows)} span={rows[0].month}..{rows[-1].month} "
              f"gen={gen} [{r['naturalization']}]")
        if args.dry_run:
            continue
        for m in rows:
            all_rows.append({
                "asset_id": r["asset"], "role": r["role"],
                "reach_id": r["reach_id"], "month": m.month,
                "q_mean_m3s": f"{m.q_mean_m3s:.3f}",
                "volume_km3": f"{m.volume_km3:.5f}",
                "revision_state": m.revision_state,
                "naturalization": r["naturalization"]})
            conn.execute(
                "INSERT OR REPLACE INTO modeled_discharge_monthly(asset_id,role,"
                "reach_id,product_id,product_version,month,q_mean_m3s,volume_km3,"
                "unit,revision_state,source_class,naturalization,provider) "
                "VALUES(?,?,?,?,?,?,?,?,'m3/s',?,?,?,?)",
                (r["asset"], r["role"], r["reach_id"], G.DATASET_ID,
                 G.DATASET_VERSION, m.month, m.q_mean_m3s, m.volume_km3,
                 m.revision_state, G.SOURCE_CLASS, r["naturalization"],
                 G.PROVIDER))
        conn.commit()
    if args.dry_run:
        return

    # committed CSV: replace rows for the active basin's assets, keep others
    existing: list[dict] = []
    if CSV_PATH.exists():
        done = {r["asset_id"] for r in all_rows}
        with CSV_PATH.open() as fh:
            existing = [row for row in csv.DictReader(fh)
                        if row["asset_id"] not in done]
    rows = sorted(existing + all_rows,
                  key=lambda r: (r["asset_id"], r["role"], r["month"]))
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        w.writerows(rows)
    tot = conn.execute("SELECT COUNT(*) FROM modeled_discharge_monthly").fetchone()[0]
    print(f"[geoglows] DONE: +{len(all_rows)} rows (DB total {tot}); "
          f"CSV rows={len(rows)}")
    conn.close()


if __name__ == "__main__":
    main()
