"""The hotspot-location schema addition must migrate an existing DB in place."""
import sqlite3

from core.db.migrations import CURRENT_SCHEMA_VERSION, migrate_database


def test_adds_hotspot_location_without_rebuilding(tmp_path):
    database = tmp_path / "observatory.sqlite"
    with sqlite3.connect(database) as conn:
        conn.execute("""CREATE TABLE water_quality(
            reservoir_id TEXT, date TEXT, hotspot_area_km2 REAL,
            source TEXT, PRIMARY KEY(reservoir_id, date))""")
        conn.execute("""INSERT INTO water_quality VALUES(
            'TANA', '2026-06-01', 6.172, 'Sentinel-2 SR')""")
        conn.execute("""CREATE TABLE schema_migrations(
            version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)""")
        conn.execute("""INSERT INTO schema_migrations VALUES(
            1, 'baseline_schema_metadata', '2026-01-01T00:00:00Z')""")

    status, backup = migrate_database(database)
    with sqlite3.connect(database) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(water_quality)")}
        row = conn.execute("SELECT hotspot_area_km2, hotspot_lon, hotspot_lat FROM water_quality").fetchone()

    assert status.current_version == CURRENT_SCHEMA_VERSION
    assert backup is not None and backup.exists()
    assert {"hotspot_lon", "hotspot_lat"}.issubset(columns)
    assert row == (6.172, None, None)
    with sqlite3.connect(database) as conn:
        tables = {item[0] for item in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert "water_quality_hotspot" in tables
