#!/usr/bin/env python3
"""Safely initialise or migrate an INWO observatory SQLite database in place.

This command never invokes ``build_observatory_db.py`` and never deletes data.
Existing databases are backed up by default before a pending migration is
applied.  An absent database is created from the tracked schema only; transfer
an operational database or run the explicit recovery build to populate data.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.db.migrations import CURRENT_SCHEMA_VERSION, MigrationError, inspect_database, migrate_database


def _database_path(value: str | None) -> Path:
    return Path(value or os.environ.get("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))


def _print_status(status) -> None:
    state = "present" if status.exists else "absent"
    pending = ", ".join(map(str, status.pending_versions)) or "none"
    print(f"database: {status.database}")
    print(f"state: {state}; tables: {status.table_count}")
    print(f"schema version: {status.current_version}/{status.target_version}; pending: {pending}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", help="SQLite database path (default: INWO_DB or data/inwo_observatory.sqlite)")
    parser.add_argument("--check", action="store_true", help="report state only; do not alter the database")
    parser.add_argument("--no-backup", action="store_true", help="do not create a pre-migration backup")
    parser.add_argument("--backup-dir", help="directory for SQLite-consistent backups")
    args = parser.parse_args()

    database = _database_path(args.database)
    before = inspect_database(database)
    if args.check:
        _print_status(before)
        return 0 if before.exists and before.current_version == before.target_version else 1

    try:
        after, backup = migrate_database(
            database, backup=not args.no_backup, backup_dir=args.backup_dir,
        )
    except MigrationError as exc:
        print(f"migration refused: {exc}", file=sys.stderr)
        return 2
    _print_status(after)
    if backup:
        print(f"backup: {backup}")
    elif not before.exists:
        print("initialized schema only; no operational data was created")
    print(f"schema is current at version {CURRENT_SCHEMA_VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
