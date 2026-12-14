from __future__ import annotations

import hashlib
import json
import sqlite3
from argparse import Namespace
from pathlib import Path

from scripts.river_recession import audit_production_database_structure as structural


V1_SCHEMA = """
CREATE TABLE parent(id TEXT PRIMARY KEY);
CREATE TABLE child(id TEXT PRIMARY KEY, parent_id TEXT REFERENCES parent(id));
CREATE TABLE schema_migrations(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL);
CREATE TABLE water_quality(id TEXT PRIMARY KEY, source TEXT);
CREATE INDEX ix_child_parent ON child(parent_id);
"""

SCHEMA = V1_SCHEMA.replace(
    "CREATE TABLE water_quality(id TEXT PRIMARY KEY, source TEXT);",
    "CREATE TABLE water_quality(id TEXT PRIMARY KEY, source TEXT, hotspot_lon REAL, hotspot_lat REAL);",
)

MIGRATIONS = """
CURRENT_SCHEMA_VERSION = 2
MIGRATION_NAME = 'baseline_schema_metadata'
HOTSPOT_LOCATION_MIGRATION = 'water_quality_hotspot_location'
"""

BUILD = """
CREATE TABLE parent(id TEXT PRIMARY KEY);
CREATE TABLE child(id TEXT PRIMARY KEY, parent_id TEXT REFERENCES parent(id));
CREATE TABLE schema_migrations(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL);
CREATE TABLE water_quality(id TEXT PRIMARY KEY, source TEXT, hotspot_lon REAL, hotspot_lat REAL);
CREATE INDEX ix_child_parent ON child(parent_id);
"""

DICTIONARY = """
| Table | Key | Description |
|---|---|---|
| `parent` | id | parent |
| `child` | id | child |
| `schema_migrations` | version | ledger |
| `water_quality` | id | water quality |
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(
    tmp_path: Path,
    *,
    violate_fk: bool = False,
    new_fk_violation_after_baseline: bool = False,
) -> dict[str, Path | str]:
    database = tmp_path / "production.sqlite"
    with sqlite3.connect(database) as connection:
        connection.executescript(V1_SCHEMA)
        connection.execute(
            "INSERT INTO schema_migrations VALUES(1,'baseline_schema_metadata','now')"
        )
        connection.execute("PRAGMA user_version=1")
        if violate_fk:
            connection.execute("PRAGMA foreign_keys=OFF")
            connection.execute("INSERT INTO child VALUES('bad','missing')")
    baseline_database = tmp_path / "pre-migration.sqlite"
    baseline_database.write_bytes(database.read_bytes())
    with sqlite3.connect(database) as connection:
        connection.execute("ALTER TABLE water_quality ADD COLUMN hotspot_lon REAL")
        connection.execute("ALTER TABLE water_quality ADD COLUMN hotspot_lat REAL")
        connection.execute(
            "INSERT INTO schema_migrations VALUES(2,'water_quality_hotspot_location','now')"
        )
        connection.execute("PRAGMA user_version=2")
        if new_fk_violation_after_baseline:
            connection.execute("PRAGMA foreign_keys=OFF")
            connection.execute("INSERT INTO child VALUES('new_bad','missing')")
    approved = _sha(database)
    schema = tmp_path / "schema.sql"
    migrations = tmp_path / "migrations.py"
    build = tmp_path / "build.py"
    dictionary = tmp_path / "SCHEMA.md"
    baseline = tmp_path / "run_manifest.json"
    schema.write_text(SCHEMA, encoding="utf-8")
    migrations.write_text(MIGRATIONS, encoding="utf-8")
    build.write_text(BUILD, encoding="utf-8")
    dictionary.write_text(DICTIONARY, encoding="utf-8")
    baseline.write_text(
        json.dumps(
            {
                "source_database": {
                    "path": str(database),
                    "sha256_before": approved,
                    "sha256_after": approved,
                }
            }
        ),
        encoding="utf-8",
    )
    return {
        "database": database,
        "schema": schema,
        "migrations": migrations,
        "build": build,
        "dictionary": dictionary,
        "baseline": baseline,
        "baseline_database": baseline_database,
        "approved": approved,
    }


def _audit(fixture: dict[str, Path | str]):
    return structural.audit(
        fixture["database"],
        fixture["schema"],
        fixture["migrations"],
        fixture["build"],
        fixture["dictionary"],
        fixture["baseline"],
        fixture["baseline_database"],
        approved_sha256=fixture["approved"],
    )


def test_matching_database_passes_and_remains_unchanged(tmp_path: Path):
    fixture = _fixture(tmp_path)
    database = fixture["database"]
    before = database.read_bytes()
    before_mtime = database.stat().st_mtime_ns

    report, rows = _audit(fixture)

    assert report["overall_status"] == "PASS"
    assert report["pilot_integrity_gate"] == "PASS"
    assert report["sqlite_checks"]["foreign_key_violation_count"] == 0
    assert report["database"]["modified_by_audit"] is False
    assert all(row["status"] == "PASS" for row in rows)
    assert database.read_bytes() == before
    assert database.stat().st_mtime_ns == before_mtime


def test_inherited_foreign_key_violation_is_known_warning_with_row_identity(tmp_path: Path):
    fixture = _fixture(tmp_path, violate_fk=True)

    report, rows = _audit(fixture)

    assert report["overall_status"] == "PASS_WITH_KNOWN_FK_WARNINGS"
    assert report["pilot_integrity_gate"] == "PASS_WITH_KNOWN_FK_WARNINGS"
    assert report["sqlite_checks"]["foreign_key_violation_count"] == 1
    violation = report["sqlite_checks"]["foreign_key_violations"][0]
    assert violation["table"] == "child"
    assert violation["identity"]["id"] == "bad"
    assert violation["inherited_from_pre_migration_baseline"] is True
    assert any(
        row["category"] == "relational_integrity"
        and row["status"] == "WARN_PREEXISTING"
        for row in rows
    )


def test_new_foreign_key_violation_after_baseline_fails_closed(tmp_path: Path):
    fixture = _fixture(tmp_path, new_fk_violation_after_baseline=True)

    report, rows = _audit(fixture)

    assert report["overall_status"] == "FAIL"
    assert report["pilot_integrity_gate"] == "BLOCKED"
    assert report["sqlite_checks"]["new_foreign_key_violation_count"] == 1
    assert any(
        row["category"] == "relational_integrity" and row["status"] == "FAIL"
        for row in rows
    )


def test_historical_checksum_drift_is_informational_when_structure_is_sound(tmp_path: Path):
    fixture = _fixture(tmp_path)
    historical = "0" * 64
    fixture["baseline"].write_text(
        json.dumps(
            {
                "source_database": {
                    "path": str(fixture["database"]),
                    "sha256_before": historical,
                    "sha256_after": historical,
                }
            }
        ),
        encoding="utf-8",
    )

    report, _ = structural.audit(
        fixture["database"],
        fixture["schema"],
        fixture["migrations"],
        fixture["build"],
        fixture["dictionary"],
        fixture["baseline"],
        fixture["baseline_database"],
        approved_sha256=historical,
    )

    assert report["components"]["baseline_integrity"] == "PASS"
    assert report["components"]["sqlite_integrity"] == "PASS"
    assert report["pilot_integrity_gate"] == "PASS"


def test_documented_migration_column_order_is_not_a_failure(tmp_path: Path):
    fixture = _fixture(tmp_path)
    fixture["schema"].write_text(
        SCHEMA.replace(
            "source TEXT, hotspot_lon REAL, hotspot_lat REAL",
            "hotspot_lon REAL, hotspot_lat REAL, source TEXT",
        ),
        encoding="utf-8",
    )

    report, rows = _audit(fixture)

    column_row = next(
        row for row in rows if row["check_id"] == "RR-DB-COLUMNS-water_quality"
    )
    assert column_row["status"] == "PASS"
    assert report["components"]["schema_compatibility"] == "PASS"


def test_missing_build_index_blocks_structure(tmp_path: Path):
    fixture = _fixture(tmp_path)
    with sqlite3.connect(fixture["database"]) as connection:
        connection.execute("DROP INDEX ix_child_parent")
    changed = _sha(fixture["database"])
    fixture["approved"] = changed
    fixture["baseline"].write_text(
        json.dumps(
            {
                "source_database": {
                    "path": str(fixture["database"]),
                    "sha256_before": changed,
                    "sha256_after": changed,
                }
            }
        ),
        encoding="utf-8",
    )

    report, rows = _audit(fixture)

    assert report["components"]["index_compatibility"] == "FAIL"
    assert next(row for row in rows if row["check_id"] == "RR-DB-INDEX-ix_child_parent")[
        "status"
    ] == "FAIL"


def test_run_writes_only_requested_qc_outputs(tmp_path: Path, monkeypatch, capsys):
    fixture = _fixture(tmp_path)
    monkeypatch.setattr(structural, "APPROVED_PRODUCTION_SHA256", fixture["approved"])
    json_output = tmp_path / "qc" / "structural.json"
    csv_output = tmp_path / "qc" / "diff.csv"
    args = Namespace(
        database=fixture["database"],
        schema=fixture["schema"],
        migrations=fixture["migrations"],
        build_script=fixture["build"],
        data_dictionary=fixture["dictionary"],
        baseline_manifest=fixture["baseline"],
        baseline_database=fixture["baseline_database"],
        json_output=json_output,
        csv_output=csv_output,
        check=True,
    )

    result = structural.run(args)
    capsys.readouterr()

    assert result == 0
    assert json_output.is_file()
    assert csv_output.is_file()
    assert sorted(path.name for path in (tmp_path / "qc").iterdir()) == ["diff.csv", "structural.json"]
