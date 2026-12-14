"""Concurrency lock and schema-evolution guardrail tests."""

import json
import os
import sqlite3

import pytest

from src.utils.pipeline_lock import (
    PipelineLockError, acquire_lock, release_lock,
)
from src.utils.database import GerdDatabaseManager, RECORD_COLUMNS


def test_lock_blocks_second_instance(tmp_path):
    lock = str(tmp_path / ".pipeline.lock")
    acquire_lock(lock)
    try:
        with pytest.raises(PipelineLockError):
            acquire_lock(lock)  # same live pid holds it
    finally:
        release_lock(lock)
    assert not os.path.exists(lock)


def test_stale_lock_is_reclaimed(tmp_path):
    lock = str(tmp_path / ".pipeline.lock")
    # A lock held by a dead process (pid from a fork that has exited)
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    with open(lock, "w") as f:
        json.dump({"pid": pid, "started": "2026-01-01T00:00:00"}, f)

    acquire_lock(lock)  # must reclaim, not raise
    try:
        holder = json.load(open(lock))
        assert holder["pid"] == os.getpid()
    finally:
        release_lock(lock)


def test_release_only_by_owner(tmp_path):
    lock = str(tmp_path / ".pipeline.lock")
    with open(lock, "w") as f:
        json.dump({"pid": 999999999, "started": "x"}, f)
    release_lock(lock)  # not ours: must NOT delete
    assert os.path.exists(lock)


def test_schema_migration_adds_missing_columns(tmp_path):
    """An old-version .db (reduced schema) gains new columns on open."""
    db_path = str(tmp_path / "old.db")
    old_columns = [c for c in RECORD_COLUMNS
                   if c not in ("level_uncertainty_m",
                                "storage_uncertainty_km3", "sensor_ratio")]
    conn = sqlite3.connect(db_path)
    conn.execute(
        f"CREATE TABLE monthly_records ({', '.join(old_columns)}, "
        "PRIMARY KEY (year, month, fusion_method, storage_curve, "
        "curve_version))")
    conn.commit()
    conn.close()

    db = GerdDatabaseManager(db_path)  # triggers migration
    conn = sqlite3.connect(db_path)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(monthly_records)")}
    conn.close()
    assert set(RECORD_COLUMNS) <= cols, "migration must add missing columns"
    # And the migrated store must be fully usable
    assert db.fetch_all_records("minimum", "calibrated", "v6").empty
