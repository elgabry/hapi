from __future__ import annotations

import json
import os
import sqlite3
import stat
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

from scripts.river_recession import check_production_integrity as integrity
from scripts.river_recession import create_production_snapshot as snapshot


def _database(path: Path) -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY, value TEXT)")
        connection.execute("INSERT INTO sample(value) VALUES ('capture')")
        connection.commit()
    return path


def _pinned(tmp_path: Path) -> tuple[Path, Path, Path]:
    live = _database(tmp_path / "production.sqlite")
    pinned = tmp_path / "production.snapshot.sqlite"
    manifest = tmp_path / "production.snapshot.yaml"
    snapshot.create_snapshot(
        live, pinned, manifest, snapshot_id="RR-PINNED-TEST",
        required_tables=["sample"], head_resolver=lambda: "b" * 40,
    )
    return live, pinned, manifest


def _args(database: Path, manifest: Path, **overrides) -> Namespace:
    values = {
        "database": database,
        "snapshot_manifest": manifest,
        "output": None,
        "check": True,
    }
    values.update(overrides)
    return Namespace(**values)


def test_snapshot_manifest_is_mandatory(tmp_path: Path):
    live = _database(tmp_path / "production.sqlite")
    with pytest.raises(integrity.IntegrityInputError, match="SNAPSHOT_MANIFEST_REQUIRED"):
        integrity.evaluate(live)


def test_valid_pinned_snapshot_passes_and_is_the_analysis_input(tmp_path: Path):
    live, pinned, manifest = _pinned(tmp_path)
    live_before = live.read_bytes()
    live_mtime = live.stat().st_mtime_ns

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["status"] == "PASS"
    assert payload["reference_mode"] == "PINNED_SNAPSHOT"
    assert payload["snapshot"]["analysis_input"] is True
    assert payload["snapshot"]["sha256_first_pass"] == integrity.sha256_file(pinned)
    assert payload["pilot_may_proceed"] is True
    assert payload["production_database_write_attempted"] is False
    assert payload["snapshot_database_write_attempted"] is False
    assert all(check["status"] == "PASS" for check in payload["checks"])
    assert live.read_bytes() == live_before
    assert live.stat().st_mtime_ns == live_mtime


def test_live_database_drift_after_pin_is_informational(tmp_path: Path):
    live, _pinned_file, manifest = _pinned(tmp_path)
    with sqlite3.connect(live) as connection:
        connection.execute("INSERT INTO sample(value) VALUES ('live-later')")
        connection.commit()

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["status"] == "PASS"
    assert payload["pilot_may_proceed"] is True
    assert payload["live_database"]["status"] == (
        "LIVE_DATABASE_DRIFTED_AFTER_SNAPSHOT_INFORMATIONAL"
    )
    assert payload["live_database"]["affects_pilot_gate"] is False


def test_live_database_unavailable_after_pin_is_informational(tmp_path: Path):
    live, _pinned_file, manifest = _pinned(tmp_path)
    live.unlink()

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["status"] == "PASS"
    assert payload["pilot_may_proceed"] is True
    assert payload["live_database"]["status"] == (
        "LIVE_DATABASE_UNAVAILABLE_INFORMATIONAL"
    )


def test_snapshot_checksum_tampering_fails_closed(tmp_path: Path):
    live, pinned, manifest = _pinned(tmp_path)
    os.chmod(pinned, stat.S_IRUSR | stat.S_IWUSR)
    with pinned.open("ab") as target:
        target.write(b"tamper")

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["status"] == "PINNED_SNAPSHOT_INTEGRITY_FAILED"
    assert payload["pilot_may_proceed"] is False
    assert next(
        check for check in payload["checks"]
        if check["check_id"] == "RR-SNAPSHOT-SHA256-001"
    )["status"] == "FAIL"


def test_manifest_method_and_policy_are_gating(tmp_path: Path):
    live, _pinned_file, manifest = _pinned(tmp_path)
    value = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    value["method"]["source_access"] = "READ_WRITE"
    value["integrity_policy"]["live_database_checksum_is_execution_gate"] = True
    manifest.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["pilot_may_proceed"] is False
    failed = {check["check_id"] for check in payload["checks"] if check["status"] == "FAIL"}
    assert "RR-SNAPSHOT-METHOD-001" in failed
    assert "RR-SNAPSHOT-POLICY-001" in failed


def test_snapshot_must_not_alias_live_database(tmp_path: Path):
    live, _pinned_file, original_manifest = _pinned(tmp_path)
    checksum = integrity.sha256_file(live)
    manifest = tmp_path / "forged.yaml"
    value = yaml.safe_load(original_manifest.read_text(encoding="utf-8"))
    value["snapshot"].update({
        "path": str(live), "sha256": checksum,
        "size_bytes": live.stat().st_size,
    })
    manifest.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")

    payload = integrity.evaluate(live, snapshot_manifest=manifest)
    assert payload["pilot_may_proceed"] is False
    assert next(
        check for check in payload["checks"]
        if check["check_id"] == "RR-SNAPSHOT-INDEPENDENT-FILE-001"
    )["status"] == "FAIL"


def _rewrite_snapshot_pin(manifest: Path, pinned: Path) -> None:
    value = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    value["snapshot"]["sha256"] = integrity.sha256_file(pinned)
    value["snapshot"]["size_bytes"] = pinned.stat().st_size
    manifest.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def test_schema_tampering_is_detected_even_if_file_pin_is_rewritten(tmp_path: Path):
    live, pinned, manifest = _pinned(tmp_path)
    os.chmod(pinned, stat.S_IRUSR | stat.S_IWUSR)
    with sqlite3.connect(pinned) as connection:
        connection.execute("ALTER TABLE sample ADD COLUMN extra TEXT")
        connection.commit()
    _rewrite_snapshot_pin(manifest, pinned)

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["pilot_may_proceed"] is False
    assert next(
        check for check in payload["checks"]
        if check["check_id"] == "RR-SNAPSHOT-SCHEMA-HASH-001"
    )["status"] == "FAIL"


def test_content_tampering_is_detected_even_if_file_pin_is_rewritten(tmp_path: Path):
    live, pinned, manifest = _pinned(tmp_path)
    os.chmod(pinned, stat.S_IRUSR | stat.S_IWUSR)
    with sqlite3.connect(pinned) as connection:
        connection.execute("UPDATE sample SET value='tampered' WHERE id=1")
        connection.commit()
    _rewrite_snapshot_pin(manifest, pinned)

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["pilot_may_proceed"] is False
    assert next(
        check for check in payload["checks"]
        if check["check_id"] == "RR-SNAPSHOT-LOGICAL-CONTENT-001"
    )["status"] == "FAIL"
    assert next(
        check for check in payload["checks"]
        if check["check_id"] == "RR-SNAPSHOT-SCHEMA-HASH-001"
    )["status"] == "PASS"


def test_missing_required_table_is_reported_as_a_gate_failure(tmp_path: Path):
    live, _pinned_file, manifest = _pinned(tmp_path)
    value = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    value["required_tables"].append("missing_required_table")
    manifest.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")

    payload = integrity.evaluate(live, snapshot_manifest=manifest)

    assert payload["pilot_may_proceed"] is False
    required = next(
        check for check in payload["checks"]
        if check["check_id"] == "RR-SNAPSHOT-REQUIRED-TABLES-001"
    )
    assert required["status"] == "FAIL"
    assert "missing required tables" in str(required["actual"])


def test_default_manifest_path_is_package_manifest_directory():
    assert integrity.DEFAULT_SNAPSHOT_MANIFEST == (
        integrity.ROOT / "outputs" / "river_recession" / "manifest" /
        "inwo_snapshot_manifest.yaml"
    )


def test_run_fails_closed_for_missing_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    live = _database(tmp_path / "production.sqlite")
    missing = tmp_path / "missing.yaml"

    result = integrity.run(_args(live, missing))
    payload = json.loads(capsys.readouterr().out)

    assert result == 2
    assert payload["status"] == "PINNED_SNAPSHOT_INTEGRITY_CHECK_ERROR"
    assert payload["pilot_may_proceed"] is False


@pytest.mark.parametrize("protected_kind", ["live", "snapshot", "manifest"])
def test_evidence_output_cannot_alias_protected_inputs(
    tmp_path: Path, protected_kind: str, capsys: pytest.CaptureFixture[str]
):
    live, pinned, manifest = _pinned(tmp_path)
    protected = {"live": live, "snapshot": pinned, "manifest": manifest}[protected_kind]
    original = protected.read_bytes()

    result = integrity.run(_args(live, manifest, output=protected))
    payload = json.loads(capsys.readouterr().out)

    assert result == 2
    assert payload["pilot_may_proceed"] is False
    assert protected.read_bytes() == original


def test_source_changed_during_capture_flag_fails_closed(tmp_path: Path):
    live, _pinned_file, manifest = _pinned(tmp_path)
    value = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    value["source_database"]["changed_during_backup"] = True
    value["source_database"]["change_effect_on_snapshot_gate"] = "INFORMATIONAL_ONLY"
    manifest.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")

    payload = integrity.evaluate(live, snapshot_manifest=manifest)
    assert payload["status"] == "PINNED_SNAPSHOT_INTEGRITY_FAILED"
    assert payload["pilot_may_proceed"] is False
    assert next(
        check for check in payload["checks"]
        if check["check_id"] == "RR-SNAPSHOT-SOURCE-STABILITY-001"
    )["status"] == "FAIL"
