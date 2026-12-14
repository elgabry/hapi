from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path

import pytest
import yaml

from scripts.river_recession import create_production_snapshot as snapshot


def _database(path: Path) -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE sample (id INTEGER PRIMARY KEY, value TEXT NOT NULL, "
            "observation_date TEXT, created_at TEXT, source_path TEXT)"
        )
        connection.execute(
            "INSERT INTO sample(value, observation_date, created_at, source_path) "
            "VALUES ('original', '2026-06-30', 'volatile-time', '/volatile/path')"
        )
        connection.commit()
    return path


def _create(source: Path, target: Path, manifest: Path, snapshot_id: str):
    return snapshot.create_snapshot(
        source, target, manifest, snapshot_id=snapshot_id,
        required_tables=["sample"], head_resolver=lambda: "a" * 40,
    )


def test_create_snapshot_uses_backup_api_and_pins_checksum(tmp_path: Path):
    source = _database(tmp_path / "production.sqlite")
    target = tmp_path / "pinned.sqlite"
    manifest = tmp_path / "pinned.yaml"
    source_before = snapshot.fingerprint(source)

    payload = _create(source, target, manifest, "RR-SNAPSHOT-TEST-001")

    source_after = snapshot.fingerprint(source)
    assert source_before == source_after
    assert payload["status"] == "PINNED_SNAPSHOT_READY"
    assert payload["method"]["name"] == "sqlite3.Connection.backup"
    assert payload["method"]["source_access"] == "SQLITE_URI_MODE_RO_QUERY_ONLY"
    assert payload["method"]["source_write_attempted"] is False
    assert payload["snapshot"]["validation"]["quick_check"] == "ok"
    assert payload["snapshot"]["validation"]["integrity_check"] == "ok"
    assert payload["source_head"] == "a" * 40
    assert payload["required_tables"] == ["sample"]
    assert payload["row_counts"] == {"sample": 1}
    assert payload["maximum_dates"] == {
        "sample": {"observation_date": "2026-06-30"}
    }
    assert set(payload["logical_content_hashes"]) == {"sample"}
    assert len(payload["schema_hash"]) == 64
    assert len(payload["canonical_evidence_hash"]) == 64
    assert payload["excluded_columns_by_table"]["sample"] == [
        "created_at", "source_path"
    ]
    assert payload["snapshot"]["sha256"] == snapshot.sha256_file(target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    assert yaml.safe_load(manifest.read_text(encoding="utf-8")) == payload

    with sqlite3.connect(f"file:{target}?mode=ro", uri=True) as connection:
        assert connection.execute("SELECT value FROM sample").fetchall() == [("original",)]


def test_snapshot_is_independent_from_subsequent_live_changes(tmp_path: Path):
    source = _database(tmp_path / "production.sqlite")
    target = tmp_path / "pinned.sqlite"
    manifest = tmp_path / "pinned.yaml"
    _create(source, target, manifest, "RR-SNAPSHOT-TEST-002")

    with sqlite3.connect(source) as connection:
        connection.execute("INSERT INTO sample(value) VALUES ('later')")
        connection.commit()

    with sqlite3.connect(f"file:{target}?mode=ro", uri=True) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sample").fetchone()[0] == 1
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sample").fetchone()[0] == 2


def test_dry_run_opens_no_sqlite_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    source = tmp_path / "missing-production.sqlite"
    target = tmp_path / "not-created.sqlite"
    manifest = tmp_path / "not-created.yaml"
    args = snapshot.parser().parse_args([
        "--dry-run", "--source", str(source), "--snapshot", str(target),
        "--manifest", str(manifest), "--snapshot-id", "RR-DRY-RUN-001",
    ])

    def forbidden_connect(*_args, **_kwargs):
        raise AssertionError("dry-run must not open SQLite")

    monkeypatch.setattr(snapshot.sqlite3, "connect", forbidden_connect)
    assert snapshot.run(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "DRY_RUN_COMPLETE"
    assert payload["sqlite_connection_opened"] is False
    assert payload["source_write_attempted"] is False
    assert not target.exists()
    assert not manifest.exists()


def test_source_alias_and_existing_destinations_are_rejected(tmp_path: Path):
    source = _database(tmp_path / "production.sqlite")
    manifest = tmp_path / "pinned.yaml"
    with pytest.raises(snapshot.SnapshotError, match="alias"):
        _create(source, source, manifest, "RR-SNAPSHOT-ALIAS")

    target = tmp_path / "pinned.sqlite"
    target.write_bytes(b"must not overwrite")
    with pytest.raises(snapshot.SnapshotError, match="already exists"):
        _create(source, target, manifest, "RR-SNAPSHOT-EXISTS")
    assert target.read_bytes() == b"must not overwrite"


def test_manifest_failure_removes_only_new_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _database(tmp_path / "production.sqlite")
    target = tmp_path / "pinned.sqlite"
    manifest = tmp_path / "pinned.yaml"
    source_before = source.read_bytes()

    def fail_manifest(*_args, **_kwargs):
        raise OSError("manifest destination unavailable")

    monkeypatch.setattr(snapshot, "_atomic_yaml", fail_manifest)
    with pytest.raises(OSError, match="manifest destination"):
        _create(source, target, manifest, "RR-SNAPSHOT-MANIFEST-FAIL")

    assert not target.exists()
    assert not manifest.exists()
    assert source.read_bytes() == source_before


def test_snapshot_id_and_resource_limits_fail_before_file_creation(tmp_path: Path):
    source = _database(tmp_path / "production.sqlite")
    target = tmp_path / "pinned.sqlite"
    manifest = tmp_path / "pinned.yaml"
    with pytest.raises(snapshot.SnapshotError, match="snapshot_id"):
        snapshot.create_snapshot(
            source, target, manifest, snapshot_id="bad id",
            required_tables=["sample"], head_resolver=lambda: "a" * 40,
        )
    with pytest.raises(snapshot.SnapshotError, match="resource limits"):
        snapshot.create_snapshot(
            source, target, manifest, snapshot_id="GOOD-ID", pages_per_step=0,
            required_tables=["sample"], head_resolver=lambda: "a" * 40,
        )
    assert not target.exists()
    assert not manifest.exists()


def test_source_checksum_change_during_backup_fails_closed_and_removes_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _database(tmp_path / "production.sqlite")
    target = tmp_path / "pinned.sqlite"
    manifest = tmp_path / "pinned.yaml"
    real_fingerprint = snapshot.fingerprint
    source_calls = 0

    def drifting_fingerprint(path: Path):
        nonlocal source_calls
        result = real_fingerprint(path)
        if Path(path).resolve() == source.resolve():
            source_calls += 1
            if source_calls == 2:
                return snapshot.Fingerprint(
                    path=result.path, sha256="f" * 64,
                    size_bytes=result.size_bytes, mtime_ns=result.mtime_ns + 1,
                )
        return result

    monkeypatch.setattr(snapshot, "fingerprint", drifting_fingerprint)
    with pytest.raises(snapshot.SnapshotError, match="SOURCE_CHANGED_DURING_BACKUP"):
        _create(source, target, manifest, "RR-SNAPSHOT-SOURCE-DRIFT")

    assert source_calls == 2
    assert source.exists()
    assert not target.exists()
    assert not manifest.exists()


def test_default_required_tables_include_lineage_and_water_context():
    assert {
        "water_quality", "reservoir_evaporation", "ingestion_run",
        "schema_migrations",
    }.issubset(set(snapshot.DEFAULT_REQUIRED_TABLES))
    assert snapshot.DEFAULT_MANIFEST == (
        snapshot.ROOT / "outputs" / "river_recession" / "manifest" /
        "inwo_snapshot_manifest.yaml"
    )
