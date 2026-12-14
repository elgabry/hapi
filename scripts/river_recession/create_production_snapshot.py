#!/usr/bin/env python3
"""Create a checksum-pinned, read-only SQLite snapshot for river recession.

The source INWO database is opened through SQLite URI ``mode=ro`` and
``PRAGMA query_only=ON``.  A consistent copy is made with SQLite's online
backup API into an exclusive temporary file, validated with ``quick_check``,
then atomically installed.  The source is never opened for write.

This command is intentionally explicit: ``--create`` and both destination
paths are required for a real snapshot.  ``--dry-run`` performs no SQLite
connection and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import quote

import yaml

try:
    from scripts.river_recession.snapshot_canonical import (
        DEFAULT_REQUIRED_TABLES,
        CanonicalEvidenceError,
        compute_logical_evidence,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    from snapshot_canonical import (  # type: ignore
        DEFAULT_REQUIRED_TABLES,
        CanonicalEvidenceError,
        compute_logical_evidence,
    )


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data" / "inwo_observatory.sqlite"
DEFAULT_SNAPSHOT_ROOT = (
    ROOT / "outputs" / "river_recession" / "database" / "snapshots"
)
DEFAULT_MANIFEST = (
    ROOT / "outputs" / "river_recession" / "manifest" /
    "inwo_snapshot_manifest.yaml"
)
MANIFEST_TYPE = "INWO_PRODUCTION_SQLITE_SNAPSHOT"
SCHEMA_VERSION = "1.0"
BACKUP_METHOD = "sqlite3.Connection.backup"
SOURCE_ACCESS_MODE = "SQLITE_URI_MODE_RO_QUERY_ONLY"
CHUNK_BYTES = 1024 * 1024
DEFAULT_PAGES_PER_STEP = 256
DEFAULT_BUSY_SLEEP_SECONDS = 0.25
DEFAULT_TIMEOUT_SECONDS = 600


class SnapshotError(RuntimeError):
    """Raised when a snapshot cannot be created without weakening safeguards."""


@dataclass(frozen=True)
class Fingerprint:
    path: Path
    sha256: str
    size_bytes: int
    mtime_ns: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def mtime_utc(mtime_ns: int) -> str:
    return datetime.fromtimestamp(
        mtime_ns / 1_000_000_000, tz=timezone.utc
    ).isoformat(timespec="microseconds").replace("+00:00", "Z")


def repository_head(root: Path = ROOT) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SnapshotError("source Git HEAD could not be resolved") from exc
    head = result.stdout.strip().lower()
    if len(head) != 40 or any(character not in "0123456789abcdef" for character in head):
        raise SnapshotError("source Git HEAD is not a full commit hash")
    return head


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(path: Path) -> Fingerprint:
    resolved = path.resolve()
    if not resolved.is_file():
        raise SnapshotError(f"required regular file is unavailable: {resolved}")
    info = resolved.stat()
    return Fingerprint(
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


def _readonly_sqlite_uri(path: Path) -> str:
    # Quoting prevents '?' and '#' in filenames from becoming URI controls.
    return f"file:{quote(str(path.resolve()), safe='/')}?mode=ro"


def _same_file(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    return left.exists() and right.exists() and left.samefile(right)


def validate_paths(source: Path, snapshot: Path, manifest: Path) -> None:
    source = source.resolve()
    snapshot = snapshot.resolve()
    manifest = manifest.resolve()
    if not source.is_file() or source.is_symlink():
        raise SnapshotError("source must be an existing non-symlink regular file")
    if snapshot.suffix.lower() not in {".sqlite", ".db"}:
        raise SnapshotError("snapshot must use a .sqlite or .db suffix")
    if manifest.suffix.lower() not in {".yaml", ".yml"}:
        raise SnapshotError("snapshot manifest must use YAML")
    if _same_file(source, snapshot) or _same_file(source, manifest):
        raise SnapshotError("snapshot outputs must never alias the source database")
    if snapshot == manifest:
        raise SnapshotError("snapshot and manifest paths must differ")
    if snapshot.exists() or snapshot.is_symlink():
        raise SnapshotError("snapshot destination already exists; overwrite is prohibited")
    if manifest.exists() or manifest.is_symlink():
        raise SnapshotError("manifest destination already exists; overwrite is prohibited")


def _sqlite_metadata(connection: sqlite3.Connection) -> dict[str, int]:
    def scalar(pragma: str) -> int:
        row = connection.execute(f"PRAGMA {pragma}").fetchone()
        if row is None:
            raise SnapshotError(f"SQLite PRAGMA returned no value: {pragma}")
        return int(row[0])

    return {
        "page_count": scalar("page_count"),
        "page_size": scalar("page_size"),
        "schema_version": scalar("schema_version"),
        "user_version": scalar("user_version"),
        "application_id": scalar("application_id"),
    }


def _validate_snapshot(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    uri = _readonly_sqlite_uri(path)
    try:
        with sqlite3.connect(uri, uri=True, timeout=5) as connection:
            connection.execute("PRAGMA query_only=ON")
            query_only = int(connection.execute("PRAGMA query_only").fetchone()[0])
            quick_rows = [str(row[0]) for row in connection.execute("PRAGMA quick_check")]
            integrity_rows = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
            foreign_key_rows = []
            foreign_key_count = 0
            foreign_key_error = None
            try:
                for index, row in enumerate(connection.execute("PRAGMA foreign_key_check")):
                    foreign_key_count += 1
                    if index < 100:
                        foreign_key_rows.append({
                            "table": row[0], "rowid": row[1],
                            "parent": row[2], "foreign_key_id": row[3],
                        })
            except sqlite3.Error as exc:
                foreign_key_error = type(exc).__name__
            metadata = _sqlite_metadata(connection)
    except sqlite3.Error as exc:
        raise SnapshotError(f"snapshot validation failed: {type(exc).__name__}") from exc
    if query_only != 1:
        raise SnapshotError("snapshot validation connection is not query-only")
    if quick_rows != ["ok"]:
        raise SnapshotError("snapshot PRAGMA quick_check did not return ok")
    if integrity_rows != ["ok"]:
        raise SnapshotError("snapshot PRAGMA integrity_check did not return ok")
    validation = {
        "status": "PASS",
        "access": SOURCE_ACCESS_MODE,
        "quick_check": "ok",
        "integrity_check": "ok",
        **metadata,
    }
    foreign_keys = {
        "status": (
            "ERROR_REPORTED_SEPARATELY" if foreign_key_error
            else "PASS" if not foreign_key_rows
            else "VIOLATIONS_REPORTED_SEPARATELY"
        ),
        "violation_count": foreign_key_count,
        "examples": foreign_key_rows,
        "error_type": foreign_key_error,
        "classified_as_sqlite_corruption": False,
        "affects_snapshot_corruption_status": False,
    }
    return validation, foreign_keys


def _atomic_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            yaml.safe_dump(
                dict(payload), target, sort_keys=False, allow_unicode=True,
                default_flow_style=False,
            )
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _remove_created_snapshot(path: Path) -> None:
    """Remove only this tool's newly-created snapshot, never its source."""
    if not path.exists():
        return
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    path.unlink(missing_ok=True)


def create_snapshot(
    source: Path,
    snapshot: Path,
    manifest: Path,
    *,
    snapshot_id: str,
    pages_per_step: int = DEFAULT_PAGES_PER_STEP,
    busy_sleep_seconds: float = DEFAULT_BUSY_SLEEP_SECONDS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    required_tables: Sequence[str] = DEFAULT_REQUIRED_TABLES,
    head_resolver: Callable[[], str] = repository_head,
) -> dict[str, Any]:
    """Create and pin one snapshot; never opens ``source`` for write."""
    if not snapshot_id.strip() or any(character.isspace() for character in snapshot_id):
        raise SnapshotError("snapshot_id must be a non-empty token without whitespace")
    if pages_per_step <= 0 or busy_sleep_seconds < 0 or timeout_seconds <= 0:
        raise SnapshotError("backup resource limits must be positive")
    validate_paths(source, snapshot, manifest)
    source = source.resolve()
    snapshot = snapshot.resolve()
    manifest = manifest.resolve()
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    source_before = fingerprint(source)
    source_head = head_resolver().strip().lower()
    if len(source_head) != 40 or any(character not in "0123456789abcdef" for character in source_head):
        raise SnapshotError("source Git HEAD is not a full commit hash")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{snapshot.name}.", suffix=".backup.tmp", dir=snapshot.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    started = clock()
    progress_state = {"callbacks": 0, "remaining_pages": None, "total_pages": None}

    def progress(_status: int, remaining: int, total: int) -> None:
        progress_state.update({
            "callbacks": int(progress_state["callbacks"]) + 1,
            "remaining_pages": int(remaining),
            "total_pages": int(total),
        })
        if clock() - started > timeout_seconds:
            raise SnapshotError("SQLite backup exceeded the bounded timeout")

    try:
        source_uri = _readonly_sqlite_uri(source)
        with sqlite3.connect(source_uri, uri=True, timeout=5) as source_connection:
            source_connection.execute("PRAGMA query_only=ON")
            if int(source_connection.execute("PRAGMA query_only").fetchone()[0]) != 1:
                raise SnapshotError("source SQLite connection is not query-only")
            source_metadata = _sqlite_metadata(source_connection)
            with sqlite3.connect(temporary) as destination_connection:
                source_connection.backup(
                    destination_connection,
                    pages=pages_per_step,
                    progress=progress,
                    sleep=busy_sleep_seconds,
                )
                destination_connection.commit()
        with temporary.open("rb") as completed:
            os.fsync(completed.fileno())
        snapshot_validation, foreign_key_report = _validate_snapshot(temporary)
        with sqlite3.connect(_readonly_sqlite_uri(temporary), uri=True, timeout=5) as evidence_connection:
            evidence_connection.execute("PRAGMA query_only=ON")
            logical_evidence = compute_logical_evidence(
                evidence_connection, required_tables
            )
        temporary_fingerprint = fingerprint(temporary)
        os.chmod(temporary, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.replace(temporary, snapshot)
        _fsync_directory(snapshot.parent)
    except Exception:
        if temporary.exists():
            try:
                os.chmod(temporary, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
            temporary.unlink(missing_ok=True)
        raise

    try:
        source_after = fingerprint(source)
        snapshot_fingerprint = fingerprint(snapshot)
        if (
            snapshot_fingerprint.sha256 != temporary_fingerprint.sha256
            or snapshot_fingerprint.size_bytes != temporary_fingerprint.size_bytes
        ):
            raise SnapshotError("installed snapshot differs from validated temporary file")

        source_changed = (
            source_before.sha256 != source_after.sha256
            or source_before.size_bytes != source_after.size_bytes
            or source_before.mtime_ns != source_after.mtime_ns
        )
        if source_changed:
            raise SnapshotError(
                "SOURCE_CHANGED_DURING_BACKUP: one stable source checksum is required"
            )
    except Exception:
        _remove_created_snapshot(snapshot)
        raise
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "manifest_type": MANIFEST_TYPE,
        "snapshot_id": snapshot_id,
        "created_at_utc": utc_now(),
        "status": "PINNED_SNAPSHOT_READY",
        "source_head": source_head,
        "source_mtime": {
            "before_backup_utc": mtime_utc(source_before.mtime_ns),
            "after_backup_utc": mtime_utc(source_after.mtime_ns),
            "before_backup_ns": source_before.mtime_ns,
            "after_backup_ns": source_after.mtime_ns,
        },
        "required_tables": logical_evidence["required_tables"],
        "schema_hash": logical_evidence["schema_hash"],
        "logical_content_hashes": logical_evidence["logical_content_hashes"],
        "row_counts": logical_evidence["row_counts"],
        "maximum_dates": logical_evidence["maximum_dates"],
        "build_version": logical_evidence["build_version"],
        "user_version": logical_evidence["user_version"],
        "canonicalization": logical_evidence["canonicalization"],
        "excluded_columns_by_table": logical_evidence["excluded_columns_by_table"],
        "canonical_evidence_hash": logical_evidence["canonical_evidence_hash"],
        "method": {
            "name": BACKUP_METHOD,
            "source_access": SOURCE_ACCESS_MODE,
            "source_write_attempted": False,
            "destination_install": "EXCLUSIVE_TEMPORARY_THEN_ATOMIC_RENAME",
            "pages_per_step": pages_per_step,
            "busy_sleep_seconds": busy_sleep_seconds,
            "timeout_seconds": timeout_seconds,
            "progress_callbacks": progress_state["callbacks"],
        },
        "source_database": {
            "path": _safe_path(source),
            "role_after_snapshot": "LIVE_INFORMATIONAL_ONLY",
            "sha256_before_backup": source_before.sha256,
            "sha256_after_backup": source_after.sha256,
            "size_bytes_before_backup": source_before.size_bytes,
            "size_bytes_after_backup": source_after.size_bytes,
            "mtime_ns_before_backup": source_before.mtime_ns,
            "mtime_ns_after_backup": source_after.mtime_ns,
            "changed_during_backup": False,
            "change_effect_on_snapshot_gate": "FAIL_CLOSED_BEFORE_MANIFEST",
            "sqlite_metadata_at_backup_start": source_metadata,
        },
        "snapshot": {
            "path": _safe_path(snapshot),
            "path_base": "REPOSITORY_ROOT_OR_ABSOLUTE",
            "sha256": snapshot_fingerprint.sha256,
            "size_bytes": snapshot_fingerprint.size_bytes,
            "file_mode_octal": oct(snapshot.stat().st_mode & 0o777),
            "validation": snapshot_validation,
            "foreign_key_report": foreign_key_report,
        },
        "integrity_policy": {
            "analysis_input": "SNAPSHOT_ONLY",
            "snapshot_checksum_is_execution_gate": True,
            "live_database_checksum_is_execution_gate": False,
            "manifest_required": True,
        },
    }
    try:
        _atomic_yaml(manifest, payload)
        _fsync_directory(manifest.parent)
    except Exception:
        # A snapshot without its pin manifest must not be mistaken for approved
        # input.  Remove only the just-created destination, never the source.
        _remove_created_snapshot(snapshot)
        raise
    return payload


def build_dry_run(
    source: Path,
    snapshot: Path,
    manifest: Path,
    snapshot_id: str,
    required_tables: Sequence[str] = DEFAULT_REQUIRED_TABLES,
) -> dict[str, Any]:
    """Return path/method intent without opening SQLite or writing files."""
    return {
        "status": "DRY_RUN_COMPLETE",
        "snapshot_id": snapshot_id,
        "source_database": _safe_path(source),
        "source_access": SOURCE_ACCESS_MODE,
        "snapshot": _safe_path(snapshot),
        "manifest": _safe_path(manifest),
        "method": BACKUP_METHOD,
        "required_tables": sorted(required_tables),
        "logical_evidence": [
            "schema_hash", "logical_content_hashes", "row_counts",
            "maximum_dates", "canonical_evidence_hash",
        ],
        "sqlite_connection_opened": False,
        "source_write_attempted": False,
        "files_created": 0,
        "overwrite_allowed": False,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--create", action="store_true")
    result.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    result.add_argument("--snapshot", type=Path, required=True)
    result.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    result.add_argument("--snapshot-id", required=True)
    result.add_argument("--pages-per-step", type=int, default=DEFAULT_PAGES_PER_STEP)
    result.add_argument("--busy-sleep-seconds", type=float, default=DEFAULT_BUSY_SLEEP_SECONDS)
    result.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    result.add_argument(
        "--required-table", action="append", dest="required_tables",
        help="Required logical table; repeat. Defaults to the river-recession INWO set.",
    )
    return result


def run(args: argparse.Namespace) -> int:
    if args.dry_run:
        payload = build_dry_run(
            args.source, args.snapshot, args.manifest, args.snapshot_id,
            args.required_tables or DEFAULT_REQUIRED_TABLES,
        )
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    try:
        payload = create_snapshot(
            args.source, args.snapshot, args.manifest,
            snapshot_id=args.snapshot_id,
            pages_per_step=args.pages_per_step,
            busy_sleep_seconds=args.busy_sleep_seconds,
            timeout_seconds=args.timeout_seconds,
            required_tables=args.required_tables or DEFAULT_REQUIRED_TABLES,
        )
    except (SnapshotError, CanonicalEvidenceError, OSError, sqlite3.Error) as exc:
        print(json.dumps({
            "status": "SNAPSHOT_CREATION_FAILED",
            "error_type": type(exc).__name__,
            "error_message_sanitized": str(exc)[:500],
            "source_write_attempted": False,
        }, ensure_ascii=False, sort_keys=True))
        return 2
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
