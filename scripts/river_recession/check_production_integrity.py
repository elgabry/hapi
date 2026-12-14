#!/usr/bin/env python3
"""Fail-closed integrity gate for a checksum-pinned INWO SQLite snapshot.

After a snapshot has been created, the immutable analysis input is the
manifest-pinned snapshot—not the changing live INWO database.  Snapshot
manifest presence, checksum, size, independence, SQLite integrity, and
stability are mandatory execution gates.  The live database is read only for
informational lineage and its later checksum drift does not fail the gate.

Neither the snapshot nor the live database is ever opened for write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

import yaml

try:
    from scripts.river_recession.snapshot_canonical import (
        CANONICALIZATION_VERSION,
        CanonicalEvidenceError,
        compute_logical_evidence,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    from snapshot_canonical import (  # type: ignore
        CANONICALIZATION_VERSION,
        CanonicalEvidenceError,
        compute_logical_evidence,
    )


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE = ROOT / "data" / "inwo_observatory.sqlite"
DEFAULT_SNAPSHOT_MANIFEST = (
    ROOT / "outputs" / "river_recession" / "manifest" /
    "inwo_snapshot_manifest.yaml"
)
APPROVED_PRODUCTION_SHA256 = (
    "349385cb32a7bad45e26e8d0d547c2b4bde5b04d480dbd766b5a45e52635281c"
)
MANIFEST_TYPE = "INWO_PRODUCTION_SQLITE_SNAPSHOT"
BACKUP_METHOD = "sqlite3.Connection.backup"
SOURCE_ACCESS_MODE = "SQLITE_URI_MODE_RO_QUERY_ONLY"
CHUNK_BYTES = 1024 * 1024


class IntegrityInputError(RuntimeError):
    """Raised when pinned-snapshot evidence is missing or malformed."""


@dataclass(frozen=True)
class FileFingerprint:
    path: Path
    sha256: str
    size_bytes: int
    mtime_ns: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(path: Path) -> FileFingerprint:
    resolved = path.resolve()
    if not resolved.is_file():
        raise IntegrityInputError(f"required file is missing or not regular: {resolved}")
    info = resolved.stat()
    return FileFingerprint(
        path=resolved,
        sha256=sha256_file(resolved),
        size_bytes=info.st_size,
        mtime_ns=info.st_mtime_ns,
    )


def _safe_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise IntegrityInputError(f"snapshot manifest is missing: {path}")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise IntegrityInputError(
            f"snapshot manifest could not be parsed: {type(exc).__name__}"
        ) from exc
    if not isinstance(value, dict):
        raise IntegrityInputError("snapshot manifest root must be a mapping")
    return value


def _normalise_sha256(value: Any, label: str) -> str:
    checksum = str(value or "").strip().lower()
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        raise IntegrityInputError(f"{label} is not a valid SHA-256 value")
    return checksum


def _manifest_path(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise IntegrityInputError(f"{label} is missing")
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _same_file(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    return left.exists() and right.exists() and left.samefile(right)


def _readonly_uri(path: Path) -> str:
    return f"file:{quote(str(path.resolve()), safe='/')}?mode=ro"


def _sqlite_checks(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        with sqlite3.connect(_readonly_uri(path), uri=True, timeout=5) as connection:
            connection.execute("PRAGMA query_only=ON")
            query_only = int(connection.execute("PRAGMA query_only").fetchone()[0])
            quick_rows = [str(row[0]) for row in connection.execute("PRAGMA quick_check")]
            integrity_rows = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
            foreign_key_examples: list[dict[str, Any]] = []
            foreign_key_count = 0
            foreign_key_error = None
            try:
                for row in connection.execute("PRAGMA foreign_key_check"):
                    foreign_key_count += 1
                    if len(foreign_key_examples) < 100:
                        foreign_key_examples.append({
                            "table": row[0], "rowid": row[1],
                            "parent": row[2], "foreign_key_id": row[3],
                        })
            except sqlite3.Error as exc:
                foreign_key_error = type(exc).__name__
            page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
            page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
            schema_version = int(connection.execute("PRAGMA schema_version").fetchone()[0])
            user_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    except sqlite3.Error as exc:
        validation = {
            "status": "FAIL",
            "error_type": type(exc).__name__,
            "query_only": None,
        }
        return validation, {
            "status": "ERROR_REPORTED_SEPARATELY",
            "error_type": type(exc).__name__,
            "classified_as_sqlite_corruption": False,
            "affects_snapshot_corruption_status": False,
        }
    passed = query_only == 1 and quick_rows == ["ok"] and integrity_rows == ["ok"]
    validation = {
        "status": "PASS" if passed else "FAIL",
        "query_only": query_only,
        "quick_check": quick_rows,
        "integrity_check": integrity_rows,
        "page_count": page_count,
        "page_size": page_size,
        "schema_version": schema_version,
        "user_version": user_version,
    }
    foreign_keys = {
        "status": (
            "ERROR_REPORTED_SEPARATELY" if foreign_key_error
            else "PASS" if foreign_key_count == 0
            else "VIOLATIONS_REPORTED_SEPARATELY"
        ),
        "violation_count": foreign_key_count,
        "examples": foreign_key_examples,
        "error_type": foreign_key_error,
        "classified_as_sqlite_corruption": False,
        "affects_snapshot_corruption_status": False,
    }
    return validation, foreign_keys


def _check(check_id: str, passed: bool, expected: Any, actual: Any) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "status": "PASS" if passed else "FAIL",
        "expected": expected,
        "actual": actual,
    }


def _live_information(live_database: Path, source_record: Mapping[str, Any]) -> dict[str, Any]:
    """Fingerprint live state without allowing it to affect snapshot approval."""
    recorded = str(source_record.get("sha256_after_backup", "")).lower()
    try:
        first = fingerprint(live_database)
        second = fingerprint(live_database)
    except (IntegrityInputError, OSError) as exc:
        return {
            "role": "INFORMATIONAL_ONLY",
            "status": "LIVE_DATABASE_UNAVAILABLE_INFORMATIONAL",
            "path": _safe_path(live_database),
            "error_type": type(exc).__name__,
            "affects_pilot_gate": False,
            "write_attempted": False,
        }
    stable_during_check = (
        first.sha256 == second.sha256
        and first.size_bytes == second.size_bytes
        and first.mtime_ns == second.mtime_ns
    )
    matches_capture = len(recorded) == 64 and second.sha256 == recorded
    if not stable_during_check:
        status = "LIVE_DATABASE_CHANGED_DURING_CHECK_INFORMATIONAL"
    elif matches_capture:
        status = "LIVE_DATABASE_MATCHES_SNAPSHOT_CAPTURE_INFORMATIONAL"
    else:
        status = "LIVE_DATABASE_DRIFTED_AFTER_SNAPSHOT_INFORMATIONAL"
    return {
        "role": "INFORMATIONAL_ONLY",
        "status": status,
        "path": _safe_path(second.path),
        "sha256_first_pass": first.sha256,
        "sha256_second_pass": second.sha256,
        "size_bytes": second.size_bytes,
        "stable_during_check": stable_during_check,
        "matches_manifest_source_after_backup": matches_capture,
        "matches_historical_package_baseline": second.sha256 == APPROVED_PRODUCTION_SHA256,
        "affects_pilot_gate": False,
        "write_attempted": False,
    }


def evaluate(
    database: Path,
    *,
    snapshot_manifest: Path | None = None,
    manifest: Path | None = None,
    **legacy_options: Any,
) -> dict[str, Any]:
    """Validate the mandatory snapshot and report live state informationally.

    ``manifest`` remains a narrow alias for callers migrating from the old
    option name.  Legacy snapshot-pair/hash options are rejected rather than
    silently weakening the pinned-snapshot policy.
    """
    if legacy_options:
        names = ", ".join(sorted(legacy_options))
        raise IntegrityInputError(f"unsupported legacy integrity options: {names}")
    if snapshot_manifest is not None and manifest is not None:
        raise IntegrityInputError("provide only --snapshot-manifest")
    snapshot_manifest = snapshot_manifest or manifest
    if snapshot_manifest is None:
        raise IntegrityInputError("SNAPSHOT_MANIFEST_REQUIRED")

    manifest_value = _load_manifest(snapshot_manifest)
    snapshot_record = manifest_value.get("snapshot")
    source_record = manifest_value.get("source_database")
    method_record = manifest_value.get("method")
    policy = manifest_value.get("integrity_policy")
    if not all(isinstance(value, dict) for value in (
        snapshot_record, source_record, method_record, policy
    )):
        raise IntegrityInputError("snapshot manifest is missing required mapping records")
    if manifest_value.get("manifest_type") != MANIFEST_TYPE:
        raise IntegrityInputError("snapshot manifest_type is not supported")
    required_tables = manifest_value.get("required_tables")
    if (
        not isinstance(required_tables, list)
        or not required_tables
        or any(not isinstance(value, str) or not value.strip() for value in required_tables)
    ):
        raise IntegrityInputError("required_tables must be a non-empty string list")
    required_manifest_fields = (
        "schema_hash", "logical_content_hashes", "row_counts", "maximum_dates",
        "source_head", "source_mtime", "build_version", "user_version",
        "canonicalization", "canonical_evidence_hash",
    )
    missing_manifest_fields = [
        field for field in required_manifest_fields if field not in manifest_value
    ]
    if missing_manifest_fields:
        raise IntegrityInputError(
            "snapshot manifest is missing logical evidence fields: "
            + ", ".join(missing_manifest_fields)
        )

    snapshot_path = _manifest_path(snapshot_record.get("path"), "snapshot.path")
    source_path = _manifest_path(source_record.get("path"), "source_database.path")
    expected_sha = _normalise_sha256(snapshot_record.get("sha256"), "snapshot.sha256")
    try:
        expected_size = int(snapshot_record.get("size_bytes"))
    except (TypeError, ValueError) as exc:
        raise IntegrityInputError("snapshot.size_bytes is invalid") from exc
    if expected_size <= 0:
        raise IntegrityInputError("snapshot.size_bytes must be positive")

    first = fingerprint(snapshot_path)
    sqlite_validation, foreign_key_report = _sqlite_checks(snapshot_path)
    logical_error = None
    actual_evidence: dict[str, Any] = {}
    try:
        with sqlite3.connect(_readonly_uri(snapshot_path), uri=True, timeout=5) as connection:
            connection.execute("PRAGMA query_only=ON")
            actual_evidence = compute_logical_evidence(connection, required_tables)
    except (CanonicalEvidenceError, sqlite3.Error) as exc:
        logical_error = f"{type(exc).__name__}: {str(exc)[:300]}"
    second = fingerprint(snapshot_path)
    independent = not _same_file(snapshot_path, database)
    checks = [
        _check(
            "RR-SNAPSHOT-MANIFEST-STATUS-001",
            manifest_value.get("status") == "PINNED_SNAPSHOT_READY",
            "PINNED_SNAPSHOT_READY",
            manifest_value.get("status"),
        ),
        _check(
            "RR-SNAPSHOT-METHOD-001",
            method_record.get("name") == BACKUP_METHOD
            and method_record.get("source_access") == SOURCE_ACCESS_MODE
            and method_record.get("source_write_attempted") is False,
            {
                "name": BACKUP_METHOD,
                "source_access": SOURCE_ACCESS_MODE,
                "source_write_attempted": False,
            },
            {
                "name": method_record.get("name"),
                "source_access": method_record.get("source_access"),
                "source_write_attempted": method_record.get("source_write_attempted"),
            },
        ),
        _check(
            "RR-SNAPSHOT-POLICY-001",
            policy.get("analysis_input") == "SNAPSHOT_ONLY"
            and policy.get("snapshot_checksum_is_execution_gate") is True
            and policy.get("live_database_checksum_is_execution_gate") is False
            and policy.get("manifest_required") is True,
            "SNAPSHOT_REQUIRED_LIVE_INFORMATIONAL",
            dict(policy),
        ),
        _check(
            "RR-SNAPSHOT-SOURCE-PATH-001",
            source_path == database.resolve(),
            _safe_path(database),
            _safe_path(source_path),
        ),
        _check(
            "RR-SNAPSHOT-SOURCE-STABILITY-001",
            source_record.get("changed_during_backup") is False
            and source_record.get("sha256_before_backup")
            == source_record.get("sha256_after_backup")
            and source_record.get("size_bytes_before_backup")
            == source_record.get("size_bytes_after_backup"),
            "one unchanged source checksum/size during backup",
            {
                "changed_during_backup": source_record.get("changed_during_backup"),
                "sha256_before_backup": source_record.get("sha256_before_backup"),
                "sha256_after_backup": source_record.get("sha256_after_backup"),
                "size_bytes_before_backup": source_record.get("size_bytes_before_backup"),
                "size_bytes_after_backup": source_record.get("size_bytes_after_backup"),
            },
        ),
        _check(
            "RR-SNAPSHOT-INDEPENDENT-FILE-001",
            independent,
            "snapshot inode/path independent from live database",
            "independent" if independent else "aliases live database",
        ),
        _check("RR-SNAPSHOT-SHA256-001", first.sha256 == expected_sha, expected_sha, first.sha256),
        _check("RR-SNAPSHOT-SIZE-001", first.size_bytes == expected_size, expected_size, first.size_bytes),
        _check(
            "RR-SNAPSHOT-SQLITE-001",
            sqlite_validation.get("status") == "PASS",
            "PASS",
            sqlite_validation,
        ),
        _check(
            "RR-SNAPSHOT-REQUIRED-TABLES-001",
            logical_error is None
            and actual_evidence.get("required_tables") == sorted(required_tables),
            sorted(required_tables),
            logical_error or actual_evidence.get("required_tables"),
        ),
        _check(
            "RR-SNAPSHOT-SCHEMA-HASH-001",
            logical_error is None
            and actual_evidence.get("schema_hash") == manifest_value.get("schema_hash"),
            manifest_value.get("schema_hash"),
            logical_error or actual_evidence.get("schema_hash"),
        ),
        _check(
            "RR-SNAPSHOT-LOGICAL-CONTENT-001",
            logical_error is None
            and actual_evidence.get("logical_content_hashes")
            == manifest_value.get("logical_content_hashes"),
            manifest_value.get("logical_content_hashes"),
            logical_error or actual_evidence.get("logical_content_hashes"),
        ),
        _check(
            "RR-SNAPSHOT-ROW-COUNTS-001",
            logical_error is None
            and actual_evidence.get("row_counts") == manifest_value.get("row_counts"),
            manifest_value.get("row_counts"),
            logical_error or actual_evidence.get("row_counts"),
        ),
        _check(
            "RR-SNAPSHOT-MAXIMUM-DATES-001",
            logical_error is None
            and actual_evidence.get("maximum_dates") == manifest_value.get("maximum_dates"),
            manifest_value.get("maximum_dates"),
            logical_error or actual_evidence.get("maximum_dates"),
        ),
        _check(
            "RR-SNAPSHOT-VERSIONS-001",
            logical_error is None
            and actual_evidence.get("build_version") == manifest_value.get("build_version")
            and actual_evidence.get("user_version") == manifest_value.get("user_version"),
            {
                "build_version": manifest_value.get("build_version"),
                "user_version": manifest_value.get("user_version"),
            },
            logical_error or {
                "build_version": actual_evidence.get("build_version"),
                "user_version": actual_evidence.get("user_version"),
            },
        ),
        _check(
            "RR-SNAPSHOT-CANONICAL-EVIDENCE-001",
            logical_error is None
            and actual_evidence.get("canonicalization") == manifest_value.get("canonicalization")
            and actual_evidence.get("canonical_evidence_hash")
            == manifest_value.get("canonical_evidence_hash"),
            {
                "version": CANONICALIZATION_VERSION,
                "hash": manifest_value.get("canonical_evidence_hash"),
            },
            logical_error or {
                "version": actual_evidence.get("canonicalization", {}).get("version"),
                "hash": actual_evidence.get("canonical_evidence_hash"),
            },
        ),
        _check(
            "RR-SNAPSHOT-SOURCE-PROVENANCE-001",
            isinstance(manifest_value.get("source_head"), str)
            and len(manifest_value["source_head"]) == 40
            and all(character in "0123456789abcdef" for character in manifest_value["source_head"].lower())
            and isinstance(manifest_value.get("source_mtime"), dict),
            "40-character source HEAD and source_mtime mapping",
            {
                "source_head": manifest_value.get("source_head"),
                "source_mtime": manifest_value.get("source_mtime"),
            },
        ),
        _check(
            "RR-SNAPSHOT-STABLE-001",
            first.sha256 == second.sha256
            and first.size_bytes == second.size_bytes
            and first.mtime_ns == second.mtime_ns,
            {
                "sha256": first.sha256,
                "size_bytes": first.size_bytes,
                "mtime_ns": first.mtime_ns,
            },
            {
                "sha256": second.sha256,
                "size_bytes": second.size_bytes,
                "mtime_ns": second.mtime_ns,
            },
        ),
    ]
    passed = all(item["status"] == "PASS" for item in checks)
    live = _live_information(database, source_record)
    return {
        "status": "PASS" if passed else "PINNED_SNAPSHOT_INTEGRITY_FAILED",
        "fail_closed": True,
        "reference_mode": "PINNED_SNAPSHOT",
        "snapshot_manifest": _safe_path(snapshot_manifest),
        "snapshot": {
            "path": _safe_path(second.path),
            "access_mode": "SQLITE_URI_MODE_RO_QUERY_ONLY",
            "sha256_first_pass": first.sha256,
            "sha256_second_pass": second.sha256,
            "size_bytes": second.size_bytes,
            "sqlite_validation": sqlite_validation,
            "foreign_key_report": foreign_key_report,
            "logical_evidence_recomputed": actual_evidence,
            "logical_evidence_error": logical_error,
            "analysis_input": True,
        },
        "live_database": live,
        "checks": checks,
        "production_database_write_attempted": False,
        "snapshot_database_write_attempted": False,
        "pilot_may_proceed": passed,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    result.add_argument(
        "--snapshot-manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST,
        help="YAML manifest created by create_production_snapshot.py",
    )
    result.add_argument(
        "--output", type=Path,
        help="Optional JSON evidence; cannot alias live, snapshot, or manifest",
    )
    result.add_argument("--check", action="store_true", required=True)
    return result


def _atomic_output(path: Path, protected: Sequence[Path], payload: Mapping[str, Any]) -> None:
    for item in protected:
        if _same_file(path, item):
            raise IntegrityInputError("output path must not alias a protected database or manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            json.dump(dict(payload), target, indent=2, ensure_ascii=False, sort_keys=True)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def run(args: argparse.Namespace) -> int:
    protected = [args.database, args.snapshot_manifest]
    try:
        manifest_value = _load_manifest(args.snapshot_manifest)
        snapshot_record = manifest_value.get("snapshot", {})
        if isinstance(snapshot_record, dict) and snapshot_record.get("path"):
            protected.append(_manifest_path(snapshot_record["path"], "snapshot.path"))
        payload = evaluate(args.database, snapshot_manifest=args.snapshot_manifest)
        if args.output is not None:
            _atomic_output(args.output, protected, payload)
    except (IntegrityInputError, OSError) as exc:
        payload = {
            "status": "PINNED_SNAPSHOT_INTEGRITY_CHECK_ERROR",
            "fail_closed": True,
            "error_type": type(exc).__name__,
            "error_message_sanitized": str(exc)[:500],
            "production_database_write_attempted": False,
            "snapshot_database_write_attempted": False,
            "pilot_may_proceed": False,
        }
        if args.output is not None:
            try:
                _atomic_output(args.output, protected, payload)
            except (IntegrityInputError, OSError):
                pass
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 2
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if payload["pilot_may_proceed"] else 2


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
