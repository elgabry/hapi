#!/usr/bin/env python
"""Apply the approved altimetry assimilation promotions (idempotent, reproducible).

Reads the APPROVED empirical harmonisations from the `transformations:` block of
config/reservoir_vertical_datums.yaml (ratified from the inter-source datum
audit) and, for each (reservoir, source), sets ``datum_offset_m`` and flips the
station ``fusion_role`` to 'assimilation'. The offset brings the source onto the
existing DAHITI frame so the level fusion (which means all assimilation-role
stations' ``level_m + COALESCE(datum_offset_m,0)``) stays frame-consistent.

This is the reproducible record of the promotion: a from-scratch rebuild
re-seeds stations as 'validation' (the builders INSERT OR IGNORE), so run this
afterwards to re-apply. Idempotent -- re-running is a no-op on an already-
promoted DB. Env-scoped DB/registry via core.basin.

Usage:
  python scripts/apply_altimetry_promotions.py            # apply
  python scripts/apply_altimetry_promotions.py --dry-run
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import db_path                               # noqa: E402

DATUMS = ROOT / "config" / "reservoir_vertical_datums.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    db = db_path()
    if not db.exists():
        sys.exit(f"DB not found: {db}")
    transforms = yaml.safe_load(DATUMS.read_text()).get("transformations") or []
    transforms = [t for t in transforms if isinstance(t, dict) and t.get("offset_m") is not None]
    if not transforms:
        print("[promote] no approved transformations; nothing to apply")
        return

    conn = sqlite3.connect(db)
    applied, skipped = 0, 0
    for t in transforms:
        res, src, off = t["reservoir"], t["source"], float(t["offset_m"])
        ids = [r[0] for r in conn.execute(
            "SELECT DISTINCT s.id FROM insitu_stations s "
            "JOIN altimetry_readings a ON a.station_id=s.id "
            "WHERE a.reservoir_id=? AND s.provider=?", (res, src))]
        if not ids:
            # try without the altimetry_readings join (station may exist pre-ingest)
            ids = [r[0] for r in conn.execute(
                "SELECT id FROM insitu_stations WHERE reservoir_id=? AND provider=?",
                (res, src))]
        for sid in ids:
            cur = conn.execute(
                "SELECT fusion_role, datum_offset_m FROM insitu_stations WHERE id=?",
                (sid,)).fetchone()
            if cur == ("assimilation", off):
                skipped += 1
                continue
            if not args.dry_run:
                conn.execute(
                    "UPDATE insitu_stations SET fusion_role='assimilation', "
                    "datum_offset_m=? WHERE id=?", (off, sid))
            applied += 1
            print(f"  {'[dry] ' if args.dry_run else ''}promote {res:13s} {src:9s} "
                  f"{sid} -> assimilation, offset {off:+.3f} m")
    if not args.dry_run:
        conn.commit()
    print(f"[promote] applied {applied}, already-current {skipped} "
          f"({len(transforms)} approved transforms)")
    conn.close()


if __name__ == "__main__":
    main()
