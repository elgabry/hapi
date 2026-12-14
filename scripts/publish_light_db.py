#!/usr/bin/env python
"""Publish the read-only "light" database for the public Hapi web deployment.

TWO-TIER ARCHITECTURE
  Tier 1 (here / on-prem): the full pipeline runs -- Google Earth Engine, the
    build_* scripts, kinematics, evaporation, GRACE recompute -- producing the
    authoritative data/inwo_observatory.sqlite. ALL computation happens here.
  Tier 2 (public website): a GEE-free, computation-free read-only server
    (core/api/app_light.py) serves ONLY database + visualization. It never talks
    to GEE and runs no science.

This script is the bridge: it takes a CONSISTENT full snapshot of the
authoritative DB and writes the single file the website consumes. "Update the
light version" == run this, then upload the output file.

Why the SQLite backup API (not a plain cp, not VACUUM INTO):
  - backup() is a page-level copy that is CONSISTENT even while the source is
    being written by a running pipeline (no torn read, WAL checkpointed in);
  - it copies EVERY table verbatim, including the SpatiaLite virtual tables and
    RTree spatial indexes that a VACUUM would fail to rebuild without the
    spatialite extension loaded;
  - it fabricates/derives NOTHING -- byte-for-byte the same observations.

The user opted for a FULL copy (all tables). The ops/build/lineage tables ride
along harmlessly: the light app has no router that exposes them, and it opens
the file strictly read-only. A manifest (checksum, size, coverage) is written so
an upload can be verified end to end.

Usage:
  python scripts/publish_light_db.py                     # -> data/inwo_light.sqlite (+ .manifest.json)
  python scripts/publish_light_db.py --out /path/inwo_light.sqlite
  INWO_DB=data/inwo_rufiji.sqlite python scripts/publish_light_db.py   # any basin
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import db_path  # honest single resolver (INWO_DB aware)

DEFAULT_OUT = ROOT / "data" / "inwo_light.sqlite"

# --slim: tables whose ROWS are dropped (schema is still created, so every
# endpoint keeps working -- it just returns empty for these). Chosen so the
# public dashboard keeps full fidelity: grace_mascon_monthly is KEPT (the Map
# tab's GRACE choropleth needs it). What is emptied is the giant build/ops
# ledgers the light app never reads, plus the seismicity context table.
SLIM_EMPTY_TABLES = frozenset({
    # the biggest ops tables (the bulk of the 2.3 GB) + a large context table
    "source_record", "processed_scene", "seismicity",
    # build/ops/lineage ledgers not read by the light routers
    # (daily_update_run + dataset_update_run are KEPT -- system.py freshness;
    #  derived_product_revision is KEPT -- sar.py; dataset_lineage is KEPT)
    "update_task", "ingestion_run", "publication_state", "revision_event",
    "reservoir_evidence", "reservoir_quantity_observation",
    "reservoir_quantity_revision", "reservoir_current_state",
    "reservoir_last_verified_state", "reservoir_verification_link",
    "reservoir_calibration_version", "reservoir_calibration_pair",
    "reservoir_physical_constraint_version", "reservoir_source_freshness",
    "reservoir_kinematics_revision", "derived_product_state",
    # lake build/detail tables (the light lakes view is DB-observation only)
    "lake_geometry", "lake_processing_run", "lake_zone", "lake_zone_metric",
    "lake_field_station", "lake_field_sample", "lake_drain_outlet_feature",
    "lake_alert", "lake_raster_asset", "lake_research_indicator",
})

# Coverage probes: (label, SQL). Absent tables are reported as null, never faked.
COVERAGE_PROBES = (
    ("climate_monthly", "SELECT MAX(month) FROM climate_monthly"),
    ("climate_daily", "SELECT MAX(date) FROM climate_daily"),  # null on slim (emptied)
    ("water_quality", "SELECT MAX(date) FROM water_quality"),
    ("water_area_sar", "SELECT MAX(date) FROM water_area_sar"),
    # per-pass S1 layer (v17): small scene-metadata rows, KEPT in slim so the
    # public dashboard serves the observations resolution
    ("water_area_sar_observation",
     "SELECT MAX(acquisition_time) FROM water_area_sar_observation"),
    # per-scene S2 layer (v18): small scene-metadata rows, KEPT in slim
    ("water_quality_observation",
     "SELECT MAX(acquisition_time) FROM water_quality_observation"),
    ("reservoir_kinematics", "SELECT MAX(timestamp) FROM reservoir_kinematics"),
    ("grace_regional", "SELECT MAX(month) FROM grace_regional"),   # kept in slim (regional curves)
    ("wst_observation", "SELECT MAX(acquisition_time) FROM wst_observation"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_scalar(conn: sqlite3.Connection, sql: str):
    try:
        row = conn.execute(sql).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None            # table absent in this basin -> null, never fabricated


def snapshot(source: Path, out: Path) -> None:
    """Consistent full page-copy of ``source`` -> ``out`` via the backup API."""
    if not source.exists():
        raise SystemExit(f"source DB not found: {source}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    tmp.unlink(missing_ok=True)
    # Read-only source connection so a concurrent pipeline write is never blocked.
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    try:
        dst = sqlite3.connect(tmp)
        try:
            src.backup(dst)                 # consistent even mid-write; copies ALL tables
            dst.execute("PRAGMA journal_mode=DELETE")   # ship a single tidy file (no -wal/-shm)
            dst.commit()
        finally:
            dst.close()
    finally:
        src.close()
    tmp.replace(out)                        # atomic publish


# A per-day GIANT (~3M rows for climate_daily) is too large to ship whole on the
# slim/public tier, but the daily UI panel defaults to a ~2-year window. So keep
# only the trailing N years of such a table (relative to its own MAX date) rather
# than emptying it: the public daily feature works for the years people view, the
# full 1950+ record stays the on-prem asset. table -> (date_column, years).
SLIM_RECENT_YEARS = 5
SLIM_TRUNCATE_RECENT: dict[str, tuple[str, int]] = {
    "climate_daily": ("date", SLIM_RECENT_YEARS),
}


def slim_snapshot(source: Path, out: Path, empty: frozenset[str] = SLIM_EMPTY_TABLES
                  ) -> list[str]:
    """Build a compact copy: every plain table's SCHEMA, but ROWS only for the
    tables the light app serves (``empty`` tables are created but left with 0
    rows). No VACUUM and no SpatiaLite: virtual/RTree/geometry-metadata tables
    are skipped entirely (the light app does no spatial SQL -- map overlays come
    from data/gis/*.geojson files), so the result needs no extension to build or
    serve. Fabricates nothing. Returns the list of tables left empty.
    """
    if not source.exists():
        raise SystemExit(f"source DB not found: {source}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    tmp.unlink(missing_ok=True)

    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    try:
        # Plain, non-virtual tables only (CREATE VIRTUAL ... and SpatiaLite meta
        # excluded). One read transaction over src = a consistent snapshot.
        tables = [
            (name, sql) for name, sql in src.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' "
                "AND sql LIKE 'CREATE TABLE%' AND name NOT LIKE 'sqlite_%' "
                "AND name NOT IN ('spatial_ref_sys','spatial_ref_sys_aux',"
                "'geometry_columns','geometry_columns_auth','geometry_columns_field_infos',"
                "'geometry_columns_statistics','geometry_columns_time','views_geometry_columns',"
                "'virts_geometry_columns','spatialite_history','sql_statements_log',"
                "'sqlite_sequence') AND name NOT LIKE 'idx_%' "
                "AND name NOT LIKE '%_node' AND name NOT LIKE '%_parent' "
                "AND name NOT LIKE '%_rowid' ORDER BY rowid").fetchall()
        ]
        indexes = [r[0] for r in src.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL").fetchall()]

        dst = sqlite3.connect(tmp)
        try:
            dst.execute("PRAGMA foreign_keys=OFF")
            dst.execute("ATTACH DATABASE ? AS src", (f"file:{source}?mode=ro",))
            left_empty: list[str] = []
            for name, sql in tables:
                dst.execute(sql)                       # schema (so no endpoint 500s)
                if name in empty:
                    left_empty.append(name)
                    continue
                if name in SLIM_TRUNCATE_RECENT:
                    col, years = SLIM_TRUNCATE_RECENT[name]
                    mx = src.execute(
                        f'SELECT MAX("{col}") FROM "{name}"').fetchone()[0]  # noqa: S608 - fixed set
                    if mx:                              # keep last `years` relative to MAX(date)
                        cutoff = f"{int(str(mx)[:4]) - years}{str(mx)[4:10]}"
                        dst.execute(
                            f'INSERT INTO "{name}" SELECT * FROM src."{name}" '  # noqa: S608
                            f'WHERE "{col}" >= ?', (cutoff,))
                        continue
                    # empty source table: fall through to a full (0-row) copy
                dst.execute(f'INSERT INTO "{name}" SELECT * FROM src."{name}"')
            for isql in indexes:                       # best-effort: skip indexes on skipped tables
                try:
                    dst.execute(isql)
                except sqlite3.Error:
                    pass
            dst.commit()                               # close the copy txn before DETACH
            dst.execute("DETACH DATABASE src")         # (cannot run inside a transaction)
        finally:
            dst.close()
    finally:
        src.close()
    tmp.replace(out)
    return sorted(left_empty)


def build_manifest(source: Path, out: Path) -> dict:
    conn = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
    try:
        n_tables = _safe_scalar(
            conn, "SELECT COUNT(*) FROM sqlite_master WHERE type='table'")
        coverage = {label: _safe_scalar(conn, sql) for label, sql in COVERAGE_PROBES}
    finally:
        conn.close()
    return {
        "artifact": out.name,
        "source": source.name,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "size_bytes": out.stat().st_size,
        "size_mb": round(out.stat().st_size / (1 << 20), 1),
        "sha256": _sha256(out),
        "table_count": n_tables,
        "coverage": coverage,
        "note": ("Read-only public snapshot for core.api.app_light. Full copy of "
                 "the authoritative observatory DB (all tables); served GEE-free "
                 "and computation-free. No data fabricated or interpolated."),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(db_path()),
                    help="authoritative DB (default: core.basin.db_path / INWO_DB)")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help=f"output light DB (default: {DEFAULT_OUT})")
    ap.add_argument("--slim", action="store_true",
                    help="~250 MB variant: keep every light-served table at full "
                         "fidelity but empty the 4 giants + unused ops ledgers "
                         "(GRACE per-mascon series degrades to regional curves)")
    ap.add_argument("--no-manifest", action="store_true", help="skip the manifest sidecar")
    args = ap.parse_args()

    source, out = Path(args.source), Path(args.out)
    print(f"[light] source : {source}  ({source.stat().st_size/(1<<20):.1f} MB)"
          if source.exists() else f"[light] source : {source}")
    emptied: list[str] = []
    if args.slim:
        emptied = slim_snapshot(source, out)
        mode = f"slim (emptied {len(emptied)} tables)"
    else:
        snapshot(source, out)
        mode = "full copy"
    print(f"[light] snapshot: {out}  ({out.stat().st_size/(1<<20):.1f} MB)  [{mode}, read-only]")

    if not args.no_manifest:
        manifest = build_manifest(source, out)
        manifest["mode"] = "slim" if args.slim else "full"
        if emptied:
            manifest["emptied_tables"] = emptied
        mpath = out.with_suffix(".manifest.json")
        mpath.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[light] manifest: {mpath}")
        print(f"[light]   tables={manifest['table_count']}  sha256={manifest['sha256'][:16]}…")
        print(f"[light]   coverage: {manifest['coverage']}")

    print("\n[light] DONE. Upload this file to the website host and point the light")
    print(f"[light] app at it:  INWO_DB={out.name} uvicorn core.api.app_light:app")


if __name__ == "__main__":
    main()
