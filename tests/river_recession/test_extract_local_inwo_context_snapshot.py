from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
import yaml

from scripts.river_recession import extract_local_inwo_context as extract


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_database(path: Path, *, omit: str | None = None) -> Path:
    with sqlite3.connect(path) as connection:
        for table in sorted(extract.EXTRACTION_REQUIRED_TABLES):
            if table != omit:
                connection.execute(f'CREATE TABLE "{table}" (id INTEGER PRIMARY KEY)')
    return path


def _manifest(path: Path, snapshot: Path, canonical_hash: str = "c" * 64) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "snapshot_id": "RR-TEST-PIN",
                "canonical_evidence_hash": canonical_hash,
                "snapshot": {"path": str(snapshot), "sha256": _sha(snapshot)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _checker_payload(snapshot: Path, canonical_hash: str = "c" * 64) -> dict:
    return {
        "status": "PASS",
        "pilot_may_proceed": True,
        "checks": [{"check_id": "RR-SNAPSHOT-SHA256-001", "status": "PASS"}],
        "snapshot": {
            "path": str(snapshot),
            "sha256_second_pass": _sha(snapshot),
            "analysis_input": True,
            "logical_evidence_recomputed": {
                "required_tables": sorted(extract.EXTRACTION_REQUIRED_TABLES),
                "canonical_evidence_hash": canonical_hash,
            },
        },
        "live_database": {
            "status": "LIVE_DATABASE_DRIFTED_AFTER_SNAPSHOT_INFORMATIONAL"
        },
    }


def test_validate_pinned_source_delegates_checksum_and_canonical_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    snapshot = _snapshot_database(tmp_path / "snapshot.sqlite")
    manifest = _manifest(tmp_path / "snapshot.yaml", snapshot)
    calls = []

    def evaluate(live_database, *, snapshot_manifest):
        calls.append((Path(live_database), Path(snapshot_manifest)))
        return _checker_payload(snapshot)

    monkeypatch.setattr(extract.snapshot_integrity, "evaluate", evaluate)
    source = extract.validate_pinned_source(manifest, tmp_path / "live.sqlite")

    assert calls == [(tmp_path / "live.sqlite", manifest)]
    assert source.snapshot_path == snapshot
    assert source.snapshot_sha256 == _sha(snapshot)
    assert source.canonical_evidence_hash == "c" * 64
    assert set(source.required_tables) == set(extract.EXTRACTION_REQUIRED_TABLES)


def test_checker_failure_and_missing_extraction_table_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    snapshot = _snapshot_database(tmp_path / "snapshot.sqlite")
    manifest = _manifest(tmp_path / "snapshot.yaml", snapshot)
    failed = _checker_payload(snapshot)
    failed.update({"status": "PINNED_SNAPSHOT_INTEGRITY_FAILED", "pilot_may_proceed": False})
    failed["checks"] = [{"check_id": "RR-SNAPSHOT-SCHEMA-HASH-001", "status": "FAIL"}]
    monkeypatch.setattr(extract.snapshot_integrity, "evaluate", lambda *_args, **_kwargs: failed)
    with pytest.raises(extract.PinnedSourceError, match="SCHEMA-HASH"):
        extract.validate_pinned_source(manifest, tmp_path / "live.sqlite")

    incomplete = _checker_payload(snapshot)
    incomplete["snapshot"]["logical_evidence_recomputed"]["required_tables"].remove(
        "water_quality"
    )
    monkeypatch.setattr(
        extract.snapshot_integrity, "evaluate", lambda *_args, **_kwargs: incomplete
    )
    with pytest.raises(extract.PinnedSourceError, match="water_quality"):
        extract.validate_pinned_source(manifest, tmp_path / "live.sqlite")


def test_source_connection_is_query_only_and_rechecks_tables(tmp_path: Path):
    snapshot = _snapshot_database(tmp_path / "snapshot.sqlite")
    source = extract.PinnedSource(
        snapshot_path=snapshot,
        snapshot_sha256=_sha(snapshot),
        snapshot_manifest=tmp_path / "manifest.yaml",
        snapshot_manifest_sha256="a" * 64,
        snapshot_id="RR-TEST",
        canonical_evidence_hash="c" * 64,
        required_tables=tuple(sorted(extract.EXTRACTION_REQUIRED_TABLES)),
        integrity_evidence={"pilot_may_proceed": True},
    )
    with extract.source_connection(source) as connection:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden(value TEXT)")

    incomplete = _snapshot_database(tmp_path / "incomplete.sqlite", omit="water_quality")
    incomplete_source = extract.PinnedSource(
        snapshot_path=incomplete,
        snapshot_sha256=_sha(incomplete),
        snapshot_manifest=tmp_path / "manifest.yaml",
        snapshot_manifest_sha256="a" * 64,
        snapshot_id="RR-TEST",
        canonical_evidence_hash="c" * 64,
        required_tables=tuple(sorted(extract.EXTRACTION_REQUIRED_TABLES)),
        integrity_evidence={"pilot_may_proceed": True},
    )
    with pytest.raises(extract.PinnedSourceError, match="water_quality"):
        extract.source_connection(incomplete_source)


def _analysis_database(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        for table in (
            "data_source",
            "rainfall_basin_monthly",
            "grace_context_observation",
            "reservoir_context_observation",
            "hydrology_station",
            "hydrology_observation",
            "rainfall_basin_daily",
        ):
            connection.execute(f'CREATE TABLE "{table}" (value TEXT)')
    return path


def _empty_csv(path: Path, fields: list[str], row: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        if row:
            writer.writerow(row)


def test_existing_extract_check_preserves_old_lineage_and_ignores_live_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out = tmp_path / "outputs" / "river_recession"
    analysis = _analysis_database(out / "database" / "river_recession_analysis.sqlite")
    run_manifest = out / "manifest" / "run_manifest.json"
    run_manifest.parent.mkdir(parents=True, exist_ok=True)
    run_manifest.write_text(
        json.dumps(
            {
                "run_id": "OLD-EXTRACTION",
                "source_database_at_local_context_extraction": {
                    "path": "data/inwo_observatory.sqlite",
                    "sha256_before": "1" * 64,
                    "sha256_after": "1" * 64,
                    "access": "read_only",
                },
                "row_counts": {
                    "data_sources": 0,
                    "rainfall_monthly": 0,
                    "grace_context": 0,
                    "reservoir_context": 0,
                    "hydrology_stations": 0,
                    "hydrology_observations": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    for relative in (
        "manifest/data_source_manifest.csv",
        "tables/rainfall_basin_monthly.csv",
        "tables/grace_context_observation.csv",
        "tables/reservoir_context_observation.csv",
        "tables/hydrology_station.csv",
        "tables/hydrology_observation.csv",
    ):
        _empty_csv(out / relative, ["value"])
    _empty_csv(
        out / "qc" / "local_context_qc.csv",
        ["check_id", "status"],
        {"check_id": "OLD-QC", "status": "PASS"},
    )
    snapshot = tmp_path / "pinned.sqlite"
    snapshot.write_bytes(b"pinned")
    snapshot_manifest = tmp_path / "snapshot.yaml"
    snapshot_manifest.write_text("snapshot_id: RR-TEST\n", encoding="utf-8")
    pinned = extract.PinnedSource(
        snapshot_path=snapshot,
        snapshot_sha256=_sha(snapshot),
        snapshot_manifest=snapshot_manifest,
        snapshot_manifest_sha256=_sha(snapshot_manifest),
        snapshot_id="RR-TEST",
        canonical_evidence_hash="c" * 64,
        required_tables=tuple(sorted(extract.EXTRACTION_REQUIRED_TABLES)),
        integrity_evidence={
            "pilot_may_proceed": True,
            "live_database": {"status": "LIVE_DATABASE_UNAVAILABLE_INFORMATIONAL"},
        },
    )
    monkeypatch.setattr(extract, "OUT", out)
    monkeypatch.setattr(extract, "ANALYSIS_DB", analysis)
    monkeypatch.setattr(extract, "SOURCE_DB", tmp_path / "missing-live.sqlite")
    monkeypatch.setattr(extract, "validate_pinned_source", lambda *_args: pinned)
    before_manifest = run_manifest.read_bytes()

    result = extract.check_existing_extract(snapshot_manifest)

    assert result["status"] == "ok"
    assert result["existing_extraction_lineage"]["source_sha256"] == "1" * 64
    assert result["existing_extraction_lineage"]["preserved_without_rewrite"] is True
    assert result["pinned_source_for_future_extraction"]["status"] == (
        "VALIDATED_NOT_REEXTRACTED"
    )
    assert result["live_database_checksum_used_as_extraction_gate"] is False
    assert run_manifest.read_bytes() == before_manifest
