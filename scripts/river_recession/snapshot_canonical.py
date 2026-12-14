"""Canonical logical evidence for pinned INWO SQLite snapshots.

The hashes in this module describe required table schemas and logical rows,
not SQLite page layout.  Row order is neutralized by sorting per-row SHA-256
digests.  Volatile provenance columns are excluded only by the documented
rules below; observation dates and scientific values remain included.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import sqlite3
import struct
import unicodedata
from typing import Any, Mapping, Sequence


CANONICALIZATION_VERSION = "rr_sqlite_logical_v1"
HASH_ALGORITHM = "SHA-256"
DEFAULT_REQUIRED_TABLES: tuple[str, ...] = (
    "reservoir_assets",
    "altimetry_readings",
    "ground_truth_altimetry",
    "jrc_area",
    "reservoir_kinematics",
    "climate_monthly",
    "grace_regional",
    "grace_mascon_monthly",
    "dataset_registry",
    "dataset_lineage",
    "data_gap",
    "water_quality",
    "reservoir_evaporation",
    "ingestion_run",
    "schema_migrations",
)
EXCLUDED_COLUMN_NAMES: tuple[str, ...] = (
    "created_at",
    "created_at_utc",
    "generated_at",
    "generated_at_utc",
    "build_timestamp",
    "build_timestamp_utc",
    "build_time",
    "build_date",
    "applied_at",
    "inserted_at",
    "updated_at",
    "ingested_at",
    "fetched_or_built",
    "started_at",
    "finished_at",
)
EXCLUDED_COLUMN_SUFFIXES: tuple[str, ...] = (
    "_path",
    "_path_uri",
    "_file_path",
    "_local_path",
)
EXCLUDED_EXACT_PATH_NAMES: tuple[str, ...] = (
    "path",
    "file_path",
    "local_path",
    "source_path",
    "output_path",
)
DATE_COLUMN_EXACT: tuple[str, ...] = (
    "date", "datetime", "timestamp", "month", "year_month",
    "observation_date", "acquisition_date", "measurement_date",
)
DATE_COLUMN_SUFFIXES: tuple[str, ...] = (
    "_date", "_datetime", "_timestamp", "_month", "_at",
)


class CanonicalEvidenceError(RuntimeError):
    """Raised when required logical evidence cannot be computed safely."""


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def excluded_column(column_name: str) -> bool:
    name = column_name.casefold()
    return (
        name in EXCLUDED_COLUMN_NAMES
        or name in EXCLUDED_EXACT_PATH_NAMES
        or any(name.endswith(suffix) for suffix in EXCLUDED_COLUMN_SUFFIXES)
    )


def canonicalization_record() -> dict[str, Any]:
    return {
        "version": CANONICALIZATION_VERSION,
        "hash_algorithm": HASH_ALGORITHM,
        "row_order": "SORTED_SHA256_OF_CANONICAL_ROWS",
        "column_order": "SQLITE_TABLE_XINFO_CID_ORDER",
        "text_normalization": "UNICODE_NFC_UTF8",
        "integer_encoding": "BASE10_ASCII",
        "float_encoding": "IEEE754_BINARY64_BIG_ENDIAN",
        "blob_encoding": "RAW_BYTES_LENGTH_PREFIXED",
        "null_encoding": "TYPE_TAG_N_WITH_ZERO_LENGTH",
        "excluded_column_names": list(EXCLUDED_COLUMN_NAMES),
        "excluded_exact_path_names": list(EXCLUDED_EXACT_PATH_NAMES),
        "excluded_column_suffixes": list(EXCLUDED_COLUMN_SUFFIXES),
        "excluded_manifest_fields": [
            "created_at_utc", "source_mtime", "snapshot.path",
            "source_database.path", "manifest_path", "build_timestamps",
        ],
        "note": (
            "Exclusions apply only to volatile creation/build timestamp and path "
            "columns. Observation/acquisition dates remain hashed."
        ),
    }


def _canonical_scalar_bytes(value: Any) -> bytes:
    if value is None:
        tag, content = b"N", b""
    elif isinstance(value, bool):
        tag, content = b"I", b"1" if value else b"0"
    elif isinstance(value, int):
        tag, content = b"I", str(value).encode("ascii")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalEvidenceError("non-finite SQLite REAL is unsupported")
        tag, content = b"F", struct.pack(">d", value)
    elif isinstance(value, str):
        tag = b"T"
        content = unicodedata.normalize("NFC", value).encode("utf-8")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        tag, content = b"B", bytes(value)
    else:
        raise CanonicalEvidenceError(f"unsupported SQLite value type: {type(value).__name__}")
    return tag + len(content).to_bytes(8, "big") + content


def _manifest_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalEvidenceError("non-finite maximum date value")
        return {"sqlite_type": "REAL", "ieee754_hex": struct.pack(">d", value).hex()}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {
            "sqlite_type": "BLOB",
            "base64": base64.b64encode(bytes(value)).decode("ascii"),
        }
    return str(value)


def table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }


def _table_xinfo(connection: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    rows = connection.execute(f"PRAGMA table_xinfo({quote_identifier(table)})").fetchall()
    return [
        {
            "cid": int(row[0]), "name": str(row[1]), "type": str(row[2] or ""),
            "notnull": int(row[3]), "default": row[4], "pk_order": int(row[5]),
            "hidden": int(row[6]) if len(row) > 6 else 0,
        }
        for row in rows
    ]


def _required_tables(connection: sqlite3.Connection, required: Sequence[str]) -> list[str]:
    normalized = [str(value).strip() for value in required]
    if not normalized or any(not value for value in normalized):
        raise CanonicalEvidenceError("required_tables must contain non-empty table names")
    if len(set(normalized)) != len(normalized):
        raise CanonicalEvidenceError("required_tables contains duplicates")
    available = table_names(connection)
    missing = sorted(set(normalized) - available)
    if missing:
        raise CanonicalEvidenceError("missing required tables: " + ", ".join(missing))
    return sorted(normalized)


def schema_hash(connection: sqlite3.Connection, required: Sequence[str]) -> str:
    tables = _required_tables(connection, required)
    schema: list[dict[str, Any]] = []
    for table in tables:
        foreign_keys = [list(row) for row in connection.execute(
            f"PRAGMA foreign_key_list({quote_identifier(table)})"
        )]
        objects = [
            {"type": str(row[0]), "name": str(row[1]), "sql": row[2]}
            for row in connection.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE tbl_name=? AND type IN ('table','index','trigger') "
                "ORDER BY type, name",
                (table,),
            )
        ]
        schema.append({
            "table": table,
            "table_xinfo": _table_xinfo(connection, table),
            "foreign_keys": foreign_keys,
            "sqlite_master_objects": objects,
        })
    return _sha256(_canonical_json({
        "canonicalization_version": CANONICALIZATION_VERSION,
        "required_tables": tables,
        "schema": schema,
    }))


def _logical_table_evidence(
    connection: sqlite3.Connection, table: str
) -> tuple[str, int, list[str]]:
    columns = _table_xinfo(connection, table)
    included = [item["name"] for item in columns if not excluded_column(item["name"])]
    excluded = [item["name"] for item in columns if excluded_column(item["name"])]
    if not included:
        raise CanonicalEvidenceError(f"all columns are excluded for required table {table}")
    query = "SELECT " + ", ".join(quote_identifier(name) for name in included)
    query += " FROM " + quote_identifier(table)
    row_digests: list[bytes] = []
    row_count = 0
    for row in connection.execute(query):
        encoded = bytearray(b"RRLOGICALROW1\x00")
        for value in row:
            encoded.extend(_canonical_scalar_bytes(value))
        row_digests.append(hashlib.sha256(encoded).digest())
        row_count += 1
    row_digests.sort()
    header = _canonical_json({
        "version": CANONICALIZATION_VERSION,
        "table": table,
        "included_columns": included,
        "excluded_columns": excluded,
        "row_count": row_count,
    })
    digest = hashlib.sha256(b"RRTABLE1\x00" + header + b"".join(row_digests)).hexdigest()
    return digest, row_count, excluded


def _date_columns(columns: Sequence[Mapping[str, Any]]) -> list[str]:
    result: list[str] = []
    for item in columns:
        name = str(item["name"])
        lowered = name.casefold()
        if excluded_column(name):
            continue
        if lowered in DATE_COLUMN_EXACT or any(lowered.endswith(suffix) for suffix in DATE_COLUMN_SUFFIXES):
            result.append(name)
    return result


def _maximum_dates(connection: sqlite3.Connection, table: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column in _date_columns(_table_xinfo(connection, table)):
        value = connection.execute(
            f"SELECT MAX({quote_identifier(column)}) FROM {quote_identifier(table)}"
        ).fetchone()[0]
        result[column] = _manifest_scalar(value)
    return result


def _build_version(connection: sqlite3.Connection) -> Any:
    if "schema_migrations" not in table_names(connection):
        return None
    columns = {item["name"] for item in _table_xinfo(connection, "schema_migrations")}
    if "version" not in columns:
        return None
    return _manifest_scalar(
        connection.execute('SELECT MAX("version") FROM "schema_migrations"').fetchone()[0]
    )


def compute_logical_evidence(
    connection: sqlite3.Connection,
    required_tables: Sequence[str],
) -> dict[str, Any]:
    """Compute DB-derived evidence without paths or creation/build timestamps."""
    tables = _required_tables(connection, required_tables)
    hashes: dict[str, str] = {}
    counts: dict[str, int] = {}
    excluded: dict[str, list[str]] = {}
    maximum_dates: dict[str, dict[str, Any]] = {}
    for table in tables:
        table_hash, count, table_excluded = _logical_table_evidence(connection, table)
        hashes[table] = table_hash
        counts[table] = count
        excluded[table] = table_excluded
        maximum_dates[table] = _maximum_dates(connection, table)
    user_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    build_version = _build_version(connection)
    schema_digest = schema_hash(connection, tables)
    evidence: dict[str, Any] = {
        "canonicalization": canonicalization_record(),
        "required_tables": tables,
        "schema_hash": schema_digest,
        "logical_content_hashes": hashes,
        "row_counts": counts,
        "maximum_dates": maximum_dates,
        "excluded_columns_by_table": excluded,
        "build_version": build_version,
        "user_version": user_version,
    }
    # This digest deliberately excludes paths, created_at/source_mtime, source
    # HEAD, and any build timestamps.  Every included field is DB-derived.
    evidence["canonical_evidence_hash"] = _sha256(_canonical_json(evidence))
    return evidence
