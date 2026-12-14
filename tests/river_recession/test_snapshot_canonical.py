from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts.river_recession import snapshot_canonical as canonical


def _connection(path: Path, rows: list[tuple]) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE observations (id INTEGER PRIMARY KEY, value REAL, "
        "observation_date TEXT, created_at TEXT, source_path TEXT)"
    )
    connection.executemany(
        "INSERT INTO observations(id, value, observation_date, created_at, source_path) "
        "VALUES (?, ?, ?, ?, ?)", rows,
    )
    connection.commit()
    return connection


def test_logical_hash_excludes_volatile_time_and_path_columns(tmp_path: Path):
    first = _connection(tmp_path / "first.sqlite", [
        (1, 10.5, "2026-06-01", "build-a", "/machine/a"),
        (2, 11.5, "2026-06-30", "build-a", "/machine/a"),
    ])
    second = _connection(tmp_path / "second.sqlite", [
        (1, 10.5, "2026-06-01", "build-b", "/different/root"),
        (2, 11.5, "2026-06-30", "build-b", "/different/root"),
    ])
    try:
        left = canonical.compute_logical_evidence(first, ["observations"])
        right = canonical.compute_logical_evidence(second, ["observations"])
    finally:
        first.close()
        second.close()

    assert left["logical_content_hashes"] == right["logical_content_hashes"]
    assert left["canonical_evidence_hash"] == right["canonical_evidence_hash"]
    assert left["maximum_dates"] == {
        "observations": {"observation_date": "2026-06-30"}
    }
    assert left["excluded_columns_by_table"] == {
        "observations": ["created_at", "source_path"]
    }


def test_logical_hash_is_row_order_independent(tmp_path: Path):
    rows = [
        (1, 10.5, "2026-06-01", "same", "/same"),
        (2, 11.5, "2026-06-30", "same", "/same"),
    ]
    first = _connection(tmp_path / "first.sqlite", rows)
    second = _connection(tmp_path / "second.sqlite", list(reversed(rows)))
    try:
        left = canonical.compute_logical_evidence(first, ["observations"])
        right = canonical.compute_logical_evidence(second, ["observations"])
    finally:
        first.close()
        second.close()
    assert left["logical_content_hashes"] == right["logical_content_hashes"]


def test_observation_value_and_date_remain_hashed(tmp_path: Path):
    first = _connection(tmp_path / "first.sqlite", [
        (1, 10.5, "2026-06-01", "same", "/same")
    ])
    second = _connection(tmp_path / "second.sqlite", [
        (1, 99.0, "2026-07-01", "same", "/same")
    ])
    try:
        left = canonical.compute_logical_evidence(first, ["observations"])
        right = canonical.compute_logical_evidence(second, ["observations"])
    finally:
        first.close()
        second.close()
    assert left["logical_content_hashes"] != right["logical_content_hashes"]
    assert left["maximum_dates"] != right["maximum_dates"]


def test_missing_required_table_fails_canonical_evidence(tmp_path: Path):
    connection = sqlite3.connect(tmp_path / "empty.sqlite")
    try:
        with pytest.raises(canonical.CanonicalEvidenceError, match="missing required tables"):
            canonical.compute_logical_evidence(connection, ["required_missing"])
    finally:
        connection.close()


def test_operational_timestamps_are_explicitly_excluded():
    for name in (
        "applied_at", "inserted_at", "updated_at", "ingested_at",
        "fetched_or_built", "started_at", "finished_at",
    ):
        assert canonical.excluded_column(name) is True
    assert canonical.excluded_column("observation_date") is False
