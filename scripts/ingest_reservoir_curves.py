#!/usr/bin/env python
"""Ingest per-reservoir hypsometry curves into the ACTIVE basin's live DB.

The incremental-safe counterpart of the curve block in build_observatory_db.py:
for every reservoir in the active registry that declares a ``curve_version`` and
has a ``calibration/<res>/hypsometry_v1.csv`` (from build_reservoir_quantity.py),
INSERT its level/area/volume rows into ``hypsometry_curve`` keyed by that
version. build_kinematics.py then inverts altimetry level -> volume ->
percent_filled against it.

Idempotent (INSERT OR IGNORE); values are the committed calibration curve.

Usage:
  INWO_DB=data/inwo_zambezi.sqlite INWO_RESERVOIRS=config/reservoirs_zambezi.yaml \
      python scripts/ingest_reservoir_curves.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import db_path, reservoirs_path  # noqa: E402


def main() -> int:
    db = db_path()
    if not db.exists():
        raise SystemExit(f"database not found: {db}")
    cfg = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    conn = sqlite3.connect(db)
    ingested = 0
    for rid, rc in cfg.items():
        ver = (rc.get("hypsometry") or {}).get("curve_version")
        if not ver:
            continue
        cp = ROOT / "calibration" / rid.lower() / "hypsometry_v1.csv"
        if not cp.exists():
            print(f"[curve] SKIP {rid}: {cp} missing")
            continue
        df = pd.read_csv(cp)
        cur = conn.executemany(
            "INSERT OR IGNORE INTO hypsometry_curve(reservoir_id,version,level_m,"
            "area_km2,volume_km3,n_obs) VALUES(?,?,?,?,?,?)",
            [(rid, ver, float(lm), float(ar), float(vo), None)
             for lm, ar, vo in zip(df.level_m, df.area_km2, df.volume_km3)])
        print(f"[curve] {rid} <- {ver}: +{cur.rowcount} rows "
              f"({df.level_m.min():.1f}-{df.level_m.max():.1f} m)")
        ingested += 1
    conn.commit()
    conn.close()
    print(f"[curve] done ({ingested} curves)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
