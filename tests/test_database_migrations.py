"""Fast, isolated coverage for the non-destructive observatory migrator."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.db.migrations import (
    CURRENT_SCHEMA_VERSION,
    MigrationError,
    inspect_database,
    migrate_database,
    tracked_tables,
)


def test_empty_path_is_initialized_from_tracked_schema(tmp_path):
    database = tmp_path / "inwo.sqlite"

    status, backup = migrate_database(database)

    assert backup is None
    assert status.current_version == CURRENT_SCHEMA_VERSION
    with sqlite3.connect(database) as conn:
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        assert tracked_tables() <= tables
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
        assert conn.execute("SELECT name FROM schema_migrations WHERE version=1").fetchone()[0]
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(dataset_update_run)")
        }
        assert {
            "retry_required_count",
            "backlog_pending_count",
            "source_freshness_status",
            "source_plan_json",
        } <= columns
        for table in ("reservoir_kinematics", "reservoir_kinematics_revision"):
            kinematics_columns = {
                row[1] for row in conn.execute(f"PRAGMA table_info({table})")
            }
            assert {
                "estimate_method",
                "level_uncertainty_m",
                "source_observation_id",
                "source_area_km2",
            } <= kinematics_columns


def test_legacy_current_schema_is_registered_without_losing_rows(tmp_path):
    database = tmp_path / "legacy.sqlite"
    schema = Path(__file__).resolve().parents[1] / "core" / "db" / "schema.sql"
    conn = sqlite3.connect(database)
    try:
        conn.executescript(schema.read_text(encoding="utf-8"))
        conn.execute("INSERT INTO reservoir_assets(id,name) VALUES('GERD','GERD')")
        conn.commit()
    finally:
        conn.close()

    assert inspect_database(database).pending_versions == tuple(range(1, CURRENT_SCHEMA_VERSION + 1))
    status, backup = migrate_database(database, backup_dir=tmp_path / "backups")

    assert status.current_version == CURRENT_SCHEMA_VERSION
    assert backup and backup.exists()
    with sqlite3.connect(backup) as rollback:
        assert rollback.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert rollback.execute("SELECT name FROM reservoir_assets WHERE id='GERD'").fetchone() == ("GERD",)
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT name FROM reservoir_assets WHERE id='GERD'").fetchone() == ("GERD",)


def test_version_10_database_gains_sar_water_area_table(tmp_path):
    database = tmp_path / "v10.sqlite"
    schema = Path(__file__).resolve().parents[1] / "core" / "db" / "schema.sql"
    # Reconstruct the pre-v11 layout: no water_area_sar table and the narrow
    # estimate_method CHECK that the migration must widen via table rebuild.
    v10_ddl = schema.read_text(encoding="utf-8").replace(
        "'CALIBRATED_OPTICAL_AREA','CALIBRATED_SAR_AREA')",
        "'CALIBRATED_OPTICAL_AREA')",
    )
    conn = sqlite3.connect(database)
    try:
        conn.executescript(v10_ddl)
        conn.execute("DROP TABLE water_area_sar")
        conn.executemany(
            "INSERT INTO schema_migrations(version,name,applied_at) VALUES(?,?,'now')",
            [(version, f"migration_{version}") for version in range(1, 11)],
        )
        conn.execute("PRAGMA user_version = 10")
        conn.execute(
            "INSERT INTO water_quality(reservoir_id,date,n_scenes,source) "
            "VALUES('MEROWE','2026-07-01',3,'Sentinel-2 SR')"
        )
        conn.execute(
            """INSERT INTO reservoir_kinematics(
                   asset_id,timestamp,fused_elevation_masl,calculated_volume_km3,
                   percent_filled,elevation_provenance,estimate_method)
               VALUES('MEROWE','2026-07-01T00:00:00',297.79,10.46,83.6,
                      'ALTIMETRY','DIRECT_ALTIMETRY')"""
        )
        conn.commit()
    finally:
        conn.close()

    status, _ = migrate_database(database, backup=False)

    assert status.current_version == CURRENT_SCHEMA_VERSION
    with sqlite3.connect(database) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(water_area_sar)")}
        assert {"reservoir_id", "date", "n_scenes", "water_km2",
                "vv_threshold_db", "vv_threshold_method", "vv_otsu_quality",
                "vh_threshold_db", "vh_threshold_method", "vh_otsu_quality",
                "source"} <= columns
        assert conn.execute("SELECT COUNT(*) FROM water_quality").fetchone()[0] == 1
        # The rebuilt table keeps its rows and now admits the SAR method.
        assert conn.execute(
            "SELECT fused_elevation_masl FROM reservoir_kinematics"
        ).fetchone()[0] == 297.79
        conn.execute(
            """INSERT INTO reservoir_kinematics(
                   asset_id,timestamp,fused_elevation_masl,calculated_volume_km3,
                   percent_filled,elevation_provenance,estimate_method)
               VALUES('MEROWE','2026-08-01T00:00:00',295.5,8.5,68.4,
                      'CALIBRATED_SAR_AREA:Sentinel-1','CALIBRATED_SAR_AREA')"""
        )
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_unknown_or_incomplete_database_is_refused(tmp_path):
    database = tmp_path / "unknown.sqlite"
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE unrelated(value TEXT)")

    with pytest.raises(MigrationError, match="not a complete INWO"):
        migrate_database(database, backup=False)


def test_newer_database_version_is_refused(tmp_path):
    database = tmp_path / "newer.sqlite"
    database.write_bytes(b"")
    migrate_database(database, backup=False)
    with sqlite3.connect(database) as conn:
        conn.execute(
            "INSERT INTO schema_migrations(version,name,applied_at) VALUES(?,'future','now')",
            (CURRENT_SCHEMA_VERSION + 1,),
        )
        conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")

    with pytest.raises(MigrationError, match="newer than this application"):
        migrate_database(database, backup=False)
