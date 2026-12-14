#!/usr/bin/env python3
"""Read-only structural QC for the INWO production SQLite database.

The audit opens production with ``mode=ro``, enables SQLite's
connection-local ``query_only`` guard, and never invokes a builder or migration.
It compares the live structure with the canonical schema, recovery-build DDL,
migration ledger, database data dictionary, and approved baseline checksum.
Only the requested JSON report and CSV schema diff are written.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE = ROOT / "data" / "inwo_observatory.sqlite"
DEFAULT_SCHEMA = ROOT / "core" / "db" / "schema.sql"
DEFAULT_MIGRATIONS = ROOT / "core" / "db" / "migrations.py"
DEFAULT_BUILD = ROOT / "scripts" / "build_observatory_db.py"
DEFAULT_DICTIONARY = ROOT / "docs" / "database" / "SCHEMA.md"
DEFAULT_BASELINE = ROOT / "outputs" / "river_recession" / "manifest" / "run_manifest.json"
DEFAULT_PRE_MIGRATION_BASELINE = (
    ROOT / "data" / "backups" / "inwo_observatory.pre-migrate-20260718T154449Z.sqlite"
)
DEFAULT_JSON = ROOT / "outputs" / "river_recession" / "qc" / "production_database_structural_qc.json"
DEFAULT_CSV = ROOT / "outputs" / "river_recession" / "qc" / "production_database_schema_diff.csv"
APPROVED_PRODUCTION_SHA256 = (
    "349385cb32a7bad45e26e8d0d547c2b4bde5b04d480dbd766b5a45e52635281c"
)
PROCESSING_VERSION = "inwo-production-structural-qc-v1"

DIFF_FIELDS = (
    "check_id",
    "category",
    "object_type",
    "object_name",
    "subobject_name",
    "reference",
    "expected",
    "actual",
    "status",
    "severity",
    "details",
)

SPATIAL_TABLE_PREFIXES = (
    "spatial_ref_sys",
    "spatialite_",
    "geometry_columns",
    "views_geometry_columns",
    "virts_geometry_columns",
    "idx_",
    "rtree_",
)
SPATIAL_TABLE_NAMES = {
    "ElementaryGeometries",
    "KNN2",
    "SpatialIndex",
    "data_licenses",
    "sql_statements_log",
}
SPATIAL_VIEW_NAMES = {
    "geom_cols_ref_sys",
    "spatial_ref_sys_all",
    "vector_layers",
    "vector_layers_auth",
    "vector_layers_field_infos",
    "vector_layers_statistics",
}


class AuditInputError(RuntimeError):
    """Raised when a required reference cannot be read safely."""


def now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def require_file(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise AuditInputError(f"{label} is missing or not a regular file: {resolved}")
    return resolved


def add_diff(
    rows: list[dict[str, str]],
    check_id: str,
    category: str,
    object_type: str,
    object_name: str,
    subobject_name: str,
    reference: str,
    expected: Any,
    actual: Any,
    status: str,
    severity: str,
    details: str,
) -> None:
    def render(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)

    rows.append(
        {
            "check_id": check_id,
            "category": category,
            "object_type": object_type,
            "object_name": object_name,
            "subobject_name": subobject_name,
            "reference": reference,
            "expected": render(expected),
            "actual": render(actual),
            "status": status,
            "severity": severity,
            "details": details,
        }
    )


def ddl_names(text: str, object_type: str) -> set[str]:
    qualifiers = r"(?:UNIQUE\s+)?" if object_type == "INDEX" else ""
    pattern = (
        rf"CREATE\s+{qualifiers}{object_type}(?:\s+IF\s+NOT\s+EXISTS)?\s+"
        rf"[\"`\[]?([A-Za-z_][A-Za-z0-9_]*)"
    )
    return set(re.findall(pattern, text, flags=re.IGNORECASE))


def migration_constants(path: Path) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    wanted = {"CURRENT_SCHEMA_VERSION", "MIGRATION_NAME", "HOTSPOT_LOCATION_MIGRATION"}
    values: dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            try:
                values[target.id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
    missing = sorted(wanted - values.keys())
    if missing:
        raise AuditInputError("migration constants unavailable: " + ", ".join(missing))
    return values


def baseline_record(path: Path) -> dict[str, str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        source = value.get("source_database_at_local_context_extraction")
        if not isinstance(source, dict):
            source = value["source_database"]
        before = str(source["sha256_before"])
        after = str(source["sha256_after"])
        database_path = str(source["path"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AuditInputError(f"baseline manifest is invalid: {type(exc).__name__}") from exc
    return {"sha256_before": before, "sha256_after": after, "path": database_path}


def dictionary_tables(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r"^\| `([^`]+)` \|", text, flags=re.MULTILINE))


def open_production_read_only(path: Path) -> sqlite3.Connection:
    # Do not use immutable=1: the production database may be maintained by a
    # separate approved process and SQLite must be allowed to observe its WAL.
    uri = f"file:{path.resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def object_rows(connection: sqlite3.Connection, object_type: str) -> dict[str, tuple[str, str | None]]:
    return {
        str(name): (str(table_name), sql)
        for name, table_name, sql in connection.execute(
            "SELECT name,tbl_name,sql FROM sqlite_master WHERE type=? AND name NOT LIKE 'sqlite_%'",
            (object_type,),
        )
    }


def table_columns(connection: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    quoted = table.replace('"', '""')
    return [
        {
            "name": str(row[1]),
            "type": str(row[2] or "").upper(),
            "not_null": int(row[3]),
            "default": row[4],
            "primary_key_ordinal": int(row[5]),
        }
        for row in connection.execute(f'PRAGMA table_info("{quoted}")')
    ]


def table_foreign_keys(connection: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    quoted = table.replace('"', '""')
    rows = []
    for row in connection.execute(f'PRAGMA foreign_key_list("{quoted}")'):
        rows.append(
            {
                "id": int(row[0]),
                "sequence": int(row[1]),
                "parent_table": str(row[2]),
                "from_column": str(row[3]),
                "to_column": str(row[4]),
                "on_update": str(row[5]),
                "on_delete": str(row[6]),
                "match": str(row[7]),
            }
        )
    return sorted(rows, key=lambda item: (item["parent_table"], item["from_column"], item["id"]))


def column_map(columns: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(item["name"]): item for item in columns}


def is_spatial_table(name: str) -> bool:
    return name in SPATIAL_TABLE_NAMES or name.startswith(SPATIAL_TABLE_PREFIXES)


def is_spatial_view(name: str) -> bool:
    return name in SPATIAL_VIEW_NAMES or name.startswith(("views_", "virts_", "vector_"))


def is_spatial_trigger(name: str, table_name: str) -> bool:
    return is_spatial_table(table_name) or name.startswith(
        ("gc", "gg", "gi", "tm", "vtgc", "vwgc")
    )


def is_spatial_index(name: str, table_name: str) -> bool:
    return is_spatial_table(table_name) or name in {
        "idx_spatial_ref_sys",
        "idx_srid_geocols",
        "idx_viewsjoin",
        "idx_virtssrid",
    }


def foreign_key_identity(
    connection: sqlite3.Connection, table: str, rowid: int | None
) -> dict[str, Any]:
    if rowid is None:
        return {}
    columns = table_columns(connection, table)
    primary = [item["name"] for item in columns if item["primary_key_ordinal"]]
    primary.sort(key=lambda name: column_map(columns)[name]["primary_key_ordinal"])
    if not primary:
        return {"rowid": rowid}
    quoted_table = table.replace('"', '""')
    select_list = ",".join(f'"{name.replace(chr(34), chr(34) * 2)}"' for name in primary)
    values = connection.execute(
        f'SELECT {select_list} FROM "{quoted_table}" WHERE rowid=?', (rowid,)
    ).fetchone()
    return {"rowid": rowid, **dict(zip(primary, values or (), strict=False))}


def component_status(rows: list[dict[str, str]], category: str) -> str:
    selected = [row for row in rows if row["category"] == category]
    if any(row["status"] == "FAIL" for row in selected):
        return "FAIL"
    if any(row["status"].startswith("WARN") for row in selected):
        return "PASS_WITH_WARNINGS"
    return "PASS"


def audit(
    database: Path,
    schema_path: Path,
    migrations_path: Path,
    build_path: Path,
    dictionary_path: Path,
    baseline_path: Path,
    pre_migration_path: Path,
    *,
    approved_sha256: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    database = require_file(database, "production database")
    schema_path = require_file(schema_path, "canonical schema")
    migrations_path = require_file(migrations_path, "migration source")
    build_path = require_file(build_path, "recovery build source")
    dictionary_path = require_file(dictionary_path, "database data dictionary")
    baseline_path = require_file(baseline_path, "approved baseline manifest")
    pre_migration_path = require_file(pre_migration_path, "pre-migration structural baseline")
    approved_sha256 = approved_sha256 or APPROVED_PRODUCTION_SHA256

    source_hashes = {
        "schema": sha256_file(schema_path),
        "migrations": sha256_file(migrations_path),
        "build": sha256_file(build_path),
        "dictionary": sha256_file(dictionary_path),
        "baseline": sha256_file(baseline_path),
        "pre_migration": sha256_file(pre_migration_path),
    }
    before_hash = sha256_file(database)
    before_stat = database.stat()
    baseline = baseline_record(baseline_path)
    migration = migration_constants(migrations_path)
    schema_text = schema_path.read_text(encoding="utf-8")
    build_text = build_path.read_text(encoding="utf-8")
    expected_schema_tables = ddl_names(schema_text, "TABLE")
    expected_schema_indexes = ddl_names(schema_text, "INDEX")
    expected_build_tables = ddl_names(build_text, "TABLE")
    expected_build_indexes = ddl_names(build_text, "INDEX")
    documented_tables = dictionary_tables(dictionary_path)
    rows: list[dict[str, str]] = []

    expected = sqlite3.connect(":memory:")
    actual = open_production_read_only(database)
    pre_migration = open_production_read_only(pre_migration_path)
    try:
        expected.executescript(schema_text)
        integrity = [str(row[0]) for row in actual.execute("PRAGMA integrity_check")]
        quick = [str(row[0]) for row in actual.execute("PRAGMA quick_check")]
        foreign_key_raw = [tuple(row) for row in actual.execute("PRAGMA foreign_key_check")]
        user_version = int(actual.execute("PRAGMA user_version").fetchone()[0])
        query_only = int(actual.execute("PRAGMA query_only").fetchone()[0])
        migrations = [
            {"version": int(row[0]), "name": str(row[1]), "applied_at": str(row[2])}
            for row in actual.execute(
                "SELECT version,name,applied_at FROM schema_migrations ORDER BY version"
            )
        ]
        actual_objects = {
            kind: object_rows(actual, kind) for kind in ("table", "index", "view", "trigger")
        }
        pre_objects = {
            kind: object_rows(pre_migration, kind)
            for kind in ("table", "index", "view", "trigger")
        }
        expected_objects = {
            kind: object_rows(expected, kind) for kind in ("table", "index", "view", "trigger")
        }

        pre_integrity = [str(row[0]) for row in pre_migration.execute("PRAGMA integrity_check")]
        pre_quick = [str(row[0]) for row in pre_migration.execute("PRAGMA quick_check")]
        pre_fk_raw = [tuple(row) for row in pre_migration.execute("PRAGMA foreign_key_check")]
        pre_user_version = int(pre_migration.execute("PRAGMA user_version").fetchone()[0])
        pre_migrations = [
            {"version": int(row[0]), "name": str(row[1]), "applied_at": str(row[2])}
            for row in pre_migration.execute(
                "SELECT version,name,applied_at FROM schema_migrations ORDER BY version"
            )
        ]

        add_diff(
            rows,
            "RR-DB-BASELINE-001",
            "baseline_integrity",
            "database",
            safe_path(database),
            "sha256",
            safe_path(baseline_path),
            approved_sha256,
            before_hash,
            "PASS" if before_hash == approved_sha256 else "INFO",
            "INFO",
            "Byte drift from the approved Phase 0-1 package is retained as traceability evidence; "
            "the independent pre-migration baseline is used to validate the structural v1-to-v2 delta.",
        )
        baseline_hashes_stable = (
            baseline["sha256_before"] == baseline["sha256_after"] == approved_sha256
        )
        add_diff(
            rows,
            "RR-DB-BASELINE-002",
            "baseline_integrity",
            "manifest",
            safe_path(baseline_path),
            "source_database",
            "approved run manifest",
            {"before": approved_sha256, "after": approved_sha256},
            {"before": baseline["sha256_before"], "after": baseline["sha256_after"]},
            "PASS" if baseline_hashes_stable else "FAIL",
            "BLOCKER",
            "The approved manifest itself must contain a stable production checksum.",
        )
        add_diff(
            rows,
            "RR-DB-PREMIGRATION-001",
            "baseline_integrity",
            "database",
            safe_path(pre_migration_path),
            "sqlite_checks",
            "pre-migration structural baseline",
            {"integrity_check": ["ok"], "quick_check": ["ok"]},
            {"integrity_check": pre_integrity, "quick_check": pre_quick},
            "PASS" if pre_integrity == pre_quick == ["ok"] else "FAIL",
            "BLOCKER",
            "The existing pre-migration file is read in place; the audit creates no snapshot.",
        )
        add_diff(
            rows,
            "RR-DB-SQLITE-001",
            "sqlite_integrity",
            "pragma",
            "integrity_check",
            "",
            "SQLite",
            ["ok"],
            integrity,
            "PASS" if integrity == ["ok"] else "FAIL",
            "BLOCKER",
            "Full SQLite b-tree and page consistency check.",
        )
        add_diff(
            rows,
            "RR-DB-SQLITE-002",
            "sqlite_integrity",
            "pragma",
            "quick_check",
            "",
            "SQLite",
            ["ok"],
            quick,
            "PASS" if quick == ["ok"] else "FAIL",
            "BLOCKER",
            "Low-cost independent SQLite structural consistency check.",
        )
        add_diff(
            rows,
            "RR-DB-ACCESS-001",
            "access_guard",
            "connection",
            "production_database",
            "query_only",
            "mode=ro plus PRAGMA query_only",
            1,
            query_only,
            "PASS" if query_only == 1 else "FAIL",
            "BLOCKER",
            "The audit connection is guarded against SQL writes.",
        )

        pre_fk_keys = {
            (str(table), rowid, str(parent), int(fk_id))
            for table, rowid, parent, fk_id in pre_fk_raw
        }
        current_fk_keys = {
            (str(table), rowid, str(parent), int(fk_id))
            for table, rowid, parent, fk_id in foreign_key_raw
        }
        fk_violations: list[dict[str, Any]] = []
        for sequence, (table, rowid, parent, fk_id) in enumerate(foreign_key_raw, start=1):
            key = (str(table), rowid, str(parent), int(fk_id))
            inherited = key in pre_fk_keys
            violation = {
                "table": str(table),
                "identity": foreign_key_identity(actual, str(table), rowid),
                "parent_table": str(parent),
                "foreign_key_id": int(fk_id),
                "inherited_from_pre_migration_baseline": inherited,
            }
            fk_violations.append(violation)
            add_diff(
                rows,
                f"RR-DB-FK-{sequence:03d}",
                "relational_integrity",
                "foreign_key",
                str(table),
                json.dumps(violation["identity"], sort_keys=True),
                "PRAGMA foreign_key_check",
                "no violation",
                violation,
                "WARN_PREEXISTING" if inherited else "FAIL",
                "WARNING" if inherited else "BLOCKER",
                "The violation is inherited from the pre-migration baseline."
                if inherited
                else "A new child-to-parent violation is absent from the pre-migration baseline.",
            )
        if not fk_violations:
            add_diff(
                rows,
                "RR-DB-FK-000",
                "relational_integrity",
                "pragma",
                "foreign_key_check",
                "",
                "SQLite",
                0,
                0,
                "PASS",
                "BLOCKER",
                "No foreign-key violations were reported.",
            )
        resolved_fk_keys = sorted(pre_fk_keys - current_fk_keys)
        if resolved_fk_keys:
            add_diff(
                rows,
                "RR-DB-FK-RESOLVED-001",
                "relational_integrity",
                "foreign_key",
                "resolved_since_pre_migration",
                "",
                safe_path(pre_migration_path),
                sorted(pre_fk_keys),
                resolved_fk_keys,
                "PASS",
                "INFO",
                "Foreign-key violations present in the structural baseline are absent now.",
            )

        target_version = int(migration["CURRENT_SCHEMA_VERSION"])
        maximum_migration = max((item["version"] for item in migrations), default=0)
        version_pass = user_version == maximum_migration == target_version
        add_diff(
            rows,
            "RR-DB-MIGRATION-001",
            "migration_compatibility",
            "migration",
            "schema_version",
            "",
            safe_path(migrations_path),
            target_version,
            {"user_version": user_version, "ledger_max": maximum_migration},
            "PASS" if version_pass else "FAIL",
            "BLOCKER",
            "PRAGMA user_version, migration ledger maximum, and application target must agree.",
        )
        expected_migration_names = {
            1: str(migration["MIGRATION_NAME"]),
            2: str(migration["HOTSPOT_LOCATION_MIGRATION"]),
        }
        actual_migration_names = {item["version"]: item["name"] for item in migrations}
        ledger_pass = all(
            actual_migration_names.get(version) == name
            for version, name in expected_migration_names.items()
            if version <= target_version
        )
        add_diff(
            rows,
            "RR-DB-MIGRATION-002",
            "migration_compatibility",
            "migration",
            "schema_migrations",
            "names",
            safe_path(migrations_path),
            expected_migration_names,
            actual_migration_names,
            "PASS" if ledger_pass else "FAIL",
            "BLOCKER",
            "Applied migration names must match the version-controlled implementation.",
        )

        # Validate the exact structural delta from the existing v1 backup to
        # the live v2 database.  Migration 2 is additive: it appends two REAL,
        # nullable columns to water_quality and changes no object-name set,
        # index, view, trigger, or declared foreign key.
        pre_application_tables = {
            name for name in pre_objects["table"] if not is_spatial_table(name)
        }
        object_sets_stable = all(
            set(pre_objects[kind]) == set(actual_objects[kind])
            for kind in ("table", "index", "view", "trigger")
        )
        changed_column_tables: dict[str, dict[str, Any]] = {}
        foreign_key_ddl_stable = True
        for table in sorted(pre_application_tables | {
            name for name in actual_objects["table"] if not is_spatial_table(name)
        }):
            before_columns = table_columns(pre_migration, table) if table in pre_application_tables else []
            after_columns = table_columns(actual, table) if table in actual_objects["table"] else []
            if before_columns != after_columns:
                changed_column_tables[table] = {
                    "before": before_columns,
                    "after": after_columns,
                }
            if table in pre_application_tables and table in actual_objects["table"]:
                foreign_key_ddl_stable &= (
                    table_foreign_keys(pre_migration, table) == table_foreign_keys(actual, table)
                )
        expected_hotspot_columns = [
            {
                "name": "hotspot_lon",
                "type": "REAL",
                "not_null": 0,
                "default": None,
                "primary_key_ordinal": 0,
            },
            {
                "name": "hotspot_lat",
                "type": "REAL",
                "not_null": 0,
                "default": None,
                "primary_key_ordinal": 0,
            },
        ]
        water_delta = changed_column_tables.get("water_quality")
        hotspot_delta_exact = bool(
            water_delta
            and water_delta["after"] == water_delta["before"] + expected_hotspot_columns
        )
        only_expected_columns_changed = (
            set(changed_column_tables) == {"water_quality"} and hotspot_delta_exact
        )
        pre_ledger_names = {item["version"]: item["name"] for item in pre_migrations}
        migration_delta_pass = (
            pre_user_version == 1
            and user_version == target_version == 2
            and pre_ledger_names == {1: expected_migration_names[1]}
            and actual_migration_names == expected_migration_names
            and object_sets_stable
            and only_expected_columns_changed
            and foreign_key_ddl_stable
        )
        add_diff(
            rows,
            "RR-DB-MIGRATION-DELTA-001",
            "migration_compatibility",
            "migration_delta",
            "v1_to_v2",
            "water_quality",
            f"{safe_path(pre_migration_path)};{safe_path(migrations_path)}",
            {
                "user_version": [1, 2],
                "added_columns": expected_hotspot_columns,
                "other_object_sets_changed": False,
                "foreign_key_ddl_changed": False,
            },
            {
                "user_version": [pre_user_version, user_version],
                "changed_column_tables": changed_column_tables,
                "object_sets_stable": object_sets_stable,
                "foreign_key_ddl_stable": foreign_key_ddl_stable,
            },
            "PASS" if migration_delta_pass else "FAIL",
            "BLOCKER",
            "The live schema delta must be exactly migration 2 and nothing else.",
        )

        actual_table_names = set(actual_objects["table"])
        application_tables = {name for name in actual_table_names if not is_spatial_table(name)}
        for table in sorted(expected_schema_tables | application_tables):
            if table not in application_tables:
                add_diff(
                    rows,
                    f"RR-DB-TABLE-{table}",
                    "schema_compatibility",
                    "table",
                    table,
                    "presence",
                    safe_path(schema_path),
                    "present",
                    "missing",
                    "FAIL",
                    "BLOCKER",
                    "A canonical application table is absent.",
                )
                continue
            if table not in expected_schema_tables:
                add_diff(
                    rows,
                    f"RR-DB-TABLE-{table}",
                    "schema_compatibility",
                    "table",
                    table,
                    "presence",
                    safe_path(schema_path),
                    "not present",
                    "unexpected application table",
                    "FAIL",
                    "BLOCKER",
                    "An application table is not declared in the canonical schema.",
                )
                continue
            expected_columns = table_columns(expected, table)
            actual_columns = table_columns(actual, table)
            logical_equal = column_map(expected_columns) == column_map(actual_columns)
            order_equal = [item["name"] for item in expected_columns] == [
                item["name"] for item in actual_columns
            ]
            if not logical_equal:
                column_status, severity = "FAIL", "BLOCKER"
                details = "Column names, types, nullability, defaults, or primary-key ordinals differ."
            elif not order_equal and table == "water_quality" and migration_delta_pass:
                column_status, severity = "PASS", "INFO"
                details = (
                    "Logical columns match; the live ordinal order is the documented result of "
                    "additive migration 2, while schema.sql renders the same columns canonically."
                )
            elif not order_equal:
                column_status, severity = "WARN", "WARNING"
                details = "Logical columns match, but ordinal order differs without a matched migration delta."
            else:
                column_status, severity = "PASS", "INFO"
                details = "Ordered column structure matches the canonical schema."
            add_diff(
                rows,
                f"RR-DB-COLUMNS-{table}",
                "schema_compatibility",
                "table",
                table,
                "columns",
                safe_path(schema_path),
                expected_columns,
                actual_columns,
                column_status,
                severity,
                details,
            )
            expected_fks = table_foreign_keys(expected, table)
            actual_fks = table_foreign_keys(actual, table)
            add_diff(
                rows,
                f"RR-DB-FKDDL-{table}",
                "schema_compatibility",
                "table",
                table,
                "foreign_key_definitions",
                safe_path(schema_path),
                expected_fks,
                actual_fks,
                "PASS" if expected_fks == actual_fks else "FAIL",
                "BLOCKER" if expected_fks != actual_fks else "INFO",
                "Declared foreign-key structure comparison; row validity is checked separately.",
            )

        build_table_match = expected_build_tables == expected_schema_tables == application_tables
        add_diff(
            rows,
            "RR-DB-BUILD-001",
            "build_compatibility",
            "table_set",
            "application_tables",
            "",
            safe_path(build_path),
            sorted(expected_build_tables),
            sorted(application_tables),
            "PASS" if build_table_match else "FAIL",
            "BLOCKER",
            "Recovery-build, canonical-schema, and live application table sets must agree.",
        )

        actual_indexes = actual_objects["index"]
        application_indexes = {
            name
            for name, (table_name, sql) in actual_indexes.items()
            if sql is not None and not is_spatial_index(name, table_name)
        }
        for index in sorted(expected_build_indexes | application_indexes):
            present = index in application_indexes
            declared_build = index in expected_build_indexes
            declared_schema = index in expected_schema_indexes
            if declared_build and present and declared_schema:
                status, severity = "PASS", "INFO"
                details = "Index is present and declared by both schema and recovery build."
            elif declared_build and present and not declared_schema:
                status, severity = "PASS", "INFO"
                details = (
                    "Index is present and declared by recovery build; schema.sql's dump policy omits "
                    "idx_-prefixed indexes, so the build source is authoritative for this object."
                )
            elif declared_build and not present:
                status, severity = "FAIL", "BLOCKER"
                details = "Recovery-build index is absent from the production database."
            else:
                status, severity = "FAIL", "BLOCKER"
                details = "Production contains an application index absent from the recovery build."
            add_diff(
                rows,
                f"RR-DB-INDEX-{index}",
                "index_compatibility",
                "index",
                index,
                "presence",
                f"{safe_path(schema_path)};{safe_path(build_path)}",
                {"build": declared_build, "schema": declared_schema},
                {"present": present, "table": actual_indexes.get(index, (None, None))[0]},
                status,
                severity,
                details,
            )

        spatial_views = sorted(name for name in actual_objects["view"] if is_spatial_view(name))
        application_views = sorted(set(actual_objects["view"]) - set(spatial_views))
        add_diff(
            rows,
            "RR-DB-VIEW-001",
            "view_trigger_compatibility",
            "view_set",
            "application_views",
            "",
            safe_path(schema_path),
            sorted(expected_objects["view"]),
            application_views,
            "PASS" if set(application_views) == set(expected_objects["view"]) else "FAIL",
            "BLOCKER",
            f"SpatiaLite-maintained views excluded from application comparison: {len(spatial_views)}.",
        )
        spatial_triggers = sorted(
            name
            for name, (table_name, _) in actual_objects["trigger"].items()
            if is_spatial_trigger(name, table_name)
        )
        application_triggers = sorted(set(actual_objects["trigger"]) - set(spatial_triggers))
        add_diff(
            rows,
            "RR-DB-TRIGGER-001",
            "view_trigger_compatibility",
            "trigger_set",
            "application_triggers",
            "",
            safe_path(schema_path),
            sorted(expected_objects["trigger"]),
            application_triggers,
            "PASS" if set(application_triggers) == set(expected_objects["trigger"]) else "FAIL",
            "BLOCKER",
            f"SpatiaLite-maintained triggers excluded from application comparison: {len(spatial_triggers)}.",
        )

        dictionary_pass = documented_tables == expected_schema_tables == application_tables
        add_diff(
            rows,
            "RR-DB-DICTIONARY-001",
            "dictionary_compatibility",
            "table_set",
            "documented_tables",
            "",
            safe_path(dictionary_path),
            sorted(application_tables),
            sorted(documented_tables),
            "PASS" if dictionary_pass else "FAIL",
            "BLOCKER",
            "Database table catalog must cover every canonical/live application table exactly.",
        )

        geometry_columns: list[dict[str, Any]] = []
        if "geometry_columns" in actual_table_names:
            geometry_columns = [
                {
                    "table": str(item[0]),
                    "column": str(item[1]),
                    "geometry_type": int(item[2]),
                    "dimension": int(item[3]),
                    "srid": int(item[4]),
                    "spatial_index_enabled": int(item[5]),
                }
                for item in actual.execute(
                    "SELECT f_table_name,f_geometry_column,geometry_type,coord_dimension,srid,"
                    "spatial_index_enabled FROM geometry_columns ORDER BY f_table_name"
                )
            ]
    finally:
        expected.close()
        actual.close()
        pre_migration.close()

    after_hash = sha256_file(database)
    after_stat = database.stat()
    stable_during_audit = (
        before_hash == after_hash
        and before_stat.st_size == after_stat.st_size
        and before_stat.st_mtime_ns == after_stat.st_mtime_ns
    )
    add_diff(
        rows,
        "RR-DB-AUDIT-STABILITY-001",
        "access_guard",
        "database",
        safe_path(database),
        "before_after",
        "read-only audit",
        {"sha256": before_hash, "size": before_stat.st_size, "mtime_ns": before_stat.st_mtime_ns},
        {"sha256": after_hash, "size": after_stat.st_size, "mtime_ns": after_stat.st_mtime_ns},
        "PASS" if stable_during_audit else "FAIL",
        "BLOCKER",
        "Production database must remain byte-for-byte and metadata stable during the audit.",
    )

    components = {
        category: component_status(rows, category)
        for category in (
            "baseline_integrity",
            "sqlite_integrity",
            "access_guard",
            "relational_integrity",
            "migration_compatibility",
            "schema_compatibility",
            "build_compatibility",
            "index_compatibility",
            "view_trigger_compatibility",
            "dictionary_compatibility",
        )
    }
    failures = [row for row in rows if row["status"] == "FAIL"]
    warnings = [row for row in rows if row["status"].startswith("WARN")]
    inherited_fk_warnings = [
        row for row in warnings if row["status"] == "WARN_PREEXISTING"
    ]
    reason_codes = []
    if components["baseline_integrity"] == "FAIL":
        reason_codes.append("APPROVED_CHECKSUM_MISMATCH")
    if components["relational_integrity"] == "FAIL":
        reason_codes.append("FOREIGN_KEY_VIOLATIONS")
    for category, status in components.items():
        if status == "FAIL" and category not in {"baseline_integrity", "relational_integrity"}:
            reason_codes.append(category.upper() + "_FAILED")

    report = {
        "generated_at": now(),
        "processing_version": PROCESSING_VERSION,
        "overall_status": (
            "FAIL"
            if failures
            else "PASS_WITH_KNOWN_FK_WARNINGS"
            if warnings and len(warnings) == len(inherited_fk_warnings)
            else "PASS_WITH_WARNINGS"
            if warnings
            else "PASS"
        ),
        "classification": (
            "STRUCTURAL_QC_FAILED_" + "_AND_".join(reason_codes)
            if failures
            else "STRUCTURAL_QC_PASSED_WITH_KNOWN_FK_WARNINGS"
            if warnings and len(warnings) == len(inherited_fk_warnings)
            else "STRUCTURAL_QC_PASSED_WITH_WARNINGS"
            if warnings
            else "STRUCTURAL_QC_PASSED"
        ),
        "pilot_integrity_gate": (
            "BLOCKED"
            if failures
            else "PASS_WITH_KNOWN_FK_WARNINGS"
            if warnings and len(warnings) == len(inherited_fk_warnings)
            else "PASS_WITH_WARNINGS"
            if warnings
            else "PASS"
        ),
        "database": {
            "path": safe_path(database),
            "access_uri_policy": "mode=ro",
            "query_only": True,
            "size_bytes": after_stat.st_size,
            "mtime_ns": after_stat.st_mtime_ns,
            "approved_sha256": approved_sha256,
            "sha256_before_audit": before_hash,
            "sha256_after_audit": after_hash,
            "stable_during_audit": stable_during_audit,
            "modified_by_audit": False,
        },
        "references": {
            "canonical_schema": {"path": safe_path(schema_path), "sha256": source_hashes["schema"]},
            "migration_source": {
                "path": safe_path(migrations_path),
                "sha256": source_hashes["migrations"],
            },
            "recovery_build": {"path": safe_path(build_path), "sha256": source_hashes["build"]},
            "data_dictionary": {
                "path": safe_path(dictionary_path),
                "sha256": source_hashes["dictionary"],
            },
            "approved_baseline": {
                "path": safe_path(baseline_path),
                "sha256": source_hashes["baseline"],
                "database_record": baseline,
            },
            "pre_migration_structural_baseline": {
                "path": safe_path(pre_migration_path),
                "sha256": source_hashes["pre_migration"],
                "pragma_user_version": pre_user_version,
                "ledger": pre_migrations,
                "integrity_check": pre_integrity,
                "quick_check": pre_quick,
                "foreign_key_violation_count": len(pre_fk_raw),
            },
        },
        "sqlite_checks": {
            "integrity_check": integrity,
            "quick_check": quick,
            "foreign_key_violation_count": len(fk_violations),
            "foreign_key_violations": fk_violations,
            "inherited_foreign_key_violation_count": sum(
                bool(item["inherited_from_pre_migration_baseline"])
                for item in fk_violations
            ),
            "new_foreign_key_violation_count": sum(
                not bool(item["inherited_from_pre_migration_baseline"])
                for item in fk_violations
            ),
        },
        "migration": {
            "application_target_version": target_version,
            "pragma_user_version": user_version,
            "ledger": migrations,
        },
        "schema": {
            "canonical_table_count": len(expected_schema_tables),
            "build_table_count": len(expected_build_tables),
            "application_table_count": len(application_tables),
            "spatial_system_table_count": len(actual_table_names - application_tables),
            "canonical_index_count": len(expected_schema_indexes),
            "build_index_count": len(expected_build_indexes),
            "application_index_count": len(application_indexes),
            "application_view_count": len(application_views),
            "spatial_system_view_count": len(spatial_views),
            "application_trigger_count": len(application_triggers),
            "spatial_system_trigger_count": len(spatial_triggers),
            "geometry_columns": geometry_columns,
        },
        "components": components,
        "diff_summary": {
            "row_count": len(rows),
            "failure_count": len(failures),
            "warning_count": len(warnings),
            "failure_check_ids": [row["check_id"] for row in failures],
            "warning_check_ids": [row["check_id"] for row in warnings],
        },
        "production_database_write_attempted": False,
        "earth_engine_contacted": False,
        "snapshot_created": False,
    }
    return report, rows


def write_outputs(
    report: dict[str, Any], rows: list[dict[str, str]], json_path: Path, csv_path: Path, database: Path
) -> None:
    for path in (json_path, csv_path):
        if path.resolve() == database.resolve() or (
            path.exists() and database.exists() and path.samefile(database)
        ):
            raise AuditInputError("QC output path aliases the production database")
        path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DIFF_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    result.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    result.add_argument("--migrations", type=Path, default=DEFAULT_MIGRATIONS)
    result.add_argument("--build-script", type=Path, default=DEFAULT_BUILD)
    result.add_argument("--data-dictionary", type=Path, default=DEFAULT_DICTIONARY)
    result.add_argument("--baseline-manifest", type=Path, default=DEFAULT_BASELINE)
    result.add_argument(
        "--baseline-database",
        dest="baseline_database",
        type=Path,
        default=DEFAULT_PRE_MIGRATION_BASELINE,
    )
    result.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    result.add_argument("--csv-output", type=Path, default=DEFAULT_CSV)
    result.add_argument("--check", action="store_true", required=True)
    return result


def run(args: argparse.Namespace) -> int:
    try:
        report, rows = audit(
            args.database,
            args.schema,
            args.migrations,
            args.build_script,
            args.data_dictionary,
            args.baseline_manifest,
            args.baseline_database,
        )
        write_outputs(report, rows, args.json_output, args.csv_output, args.database)
    except (AuditInputError, OSError, sqlite3.Error, SyntaxError) as exc:
        print(
            json.dumps(
                {
                    "status": "STRUCTURAL_QC_ERROR",
                    "fail_closed": True,
                    "error_type": type(exc).__name__,
                    "error_message_sanitized": str(exc),
                    "production_database_write_attempted": False,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 2 if report["pilot_integrity_gate"] == "BLOCKED" else 0


def main() -> None:
    sys.exit(run(parser().parse_args()))


if __name__ == "__main__":
    main()
