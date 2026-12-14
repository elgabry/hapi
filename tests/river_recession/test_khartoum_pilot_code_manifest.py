from __future__ import annotations

import json
import builtins
from pathlib import Path

import pytest
import yaml

from scripts.river_recession import manage_khartoum_pilot_code_manifest as codegate
from scripts.river_recession import execute_khartoum_area_pilot as khpilot


FIXED_VERSIONS = {
    "python": {
        "status": "AVAILABLE",
        "version": "3.12.3",
        "implementation": "CPython",
        "source": "runtime",
    },
    "ee": {
        "status": "AVAILABLE",
        "version": "1.7.35",
        "source": "importlib.metadata:earthengine-api",
    },
    "GDAL": {"status": "AVAILABLE", "version": "3.8.4", "source": "test"},
    "rasterio": {"status": "AVAILABLE", "version": "1.5.0", "source": "test"},
    "geopandas": {"status": "AVAILABLE", "version": "1.1.4", "source": "test"},
}


def _write(path: Path, value: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


def _fixture(tmp_path: Path) -> codegate.ManifestPaths:
    root = tmp_path.resolve()
    execution = _write(
        root / "scripts" / "execute.py",
        "\n".join([
            "AOI_ID = 'khartoum_confluence'",
            "PERIODS = (('2026_06', '2026-06-01', '2026-07-01'),)",
            "S1_COLLECTION = 'COPERNICUS/S1_GRD'",
            "S2_COLLECTION = 'COPERNICUS/S2_SR_HARMONIZED'",
            "JRC_COLLECTION = 'JRC/GSW1_4/MonthlyHistory'",
            "GEOMETRY_CRS = 'EPSG:4326'",
            "OUTPUT_CRS = 'EPSG:32636'",
            "KHARTOUM_ANALYSIS_CRS = 'EPSG:32636'",
            "AREA_METHOD = 'EE_PIXEL_AREA_SUM'",
            "AREA_CRS_SCOPE = 'KHARTOUM_PILOT_ONLY'",
            "BINARY_MASK_DTYPE = 'uint8'",
            "BINARY_MASK_NODATA = 255",
            "BINARY_MASK_VALID_CLASSES = (0, 1, 255)",
            (
                "WATER_MASK_ENCODING_METHOD = "
                "'EE_EXPLICIT_VALID_DOMAIN_UINT8_0_1_NODATA_255'"
            ),
            "PROCESSING_VERSION = 'test_v1'",
        ]) + "\n",
    )
    tool = _write(root / "scripts" / "manifest.py", "# local gate\n")
    module = _write(root / "scripts" / "local_module.py", "VALUE = 1\n")
    requirements = _write(root / "requirements.txt", "earthengine-api==1.7.35\n")
    pyproject = _write(root / "pyproject.toml", "[tool.test]\n")
    project_config = _write(
        root / "config.yaml",
        yaml.safe_dump({"gee": {"project_id": "gerd-498707"}}),
    )
    study = _write(root / "config" / "river_recession_study.yaml", "reaches: []\n")
    ee_config = _write(
        root / "config" / "river_recession_earth_engine.yaml",
        yaml.safe_dump({
            "processing_version": "rr_ee_pilot_v2",
            "authorization": {
                "processing_mode": "EARTH_ENGINE_SERVER_SIDE",
                "raw_full_archive_download": "NOT_APPROVED",
            },
            "analysis_input": {"source_git_head": "b" * 40},
            "collections": {"Sentinel-1_GRD": {"collection_ids": ["COPERNICUS/S1_GRD"]}},
        }),
    )
    processing = _write(
        root / "config" / "river_recession_processing.yaml",
        yaml.safe_dump({
            "mode_selection": {"active_mode": "EARTH_ENGINE_SERVER_SIDE"},
            "analysis_input": {"source_git_head": "b" * 40},
        }),
    )
    snapshot = root / "snapshots" / "inwo.sqlite"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"read-only-test-snapshot")
    snapshot_sha = codegate.sha256_file(snapshot)
    snapshot_manifest = _write(
        root / "manifest" / "snapshot.yaml",
        yaml.safe_dump({
            "snapshot_id": "RR_TEST",
            "source_head": "b" * 40,
            "schema_hash": "c" * 64,
            "canonical_evidence_hash": "d" * 64,
            "snapshot": {
                "path": snapshot.relative_to(root).as_posix(),
                "sha256": snapshot_sha,
            },
        }),
    )
    return codegate.ManifestPaths(
        root=root,
        output=root / "outputs" / "khartoum_pilot_code_manifest.yaml",
        code=(execution, tool),
        config=(project_config, study, ee_config, processing),
        snapshot_manifest=snapshot_manifest,
        modules=(module,),
        dependencies=(requirements, pyproject),
        project_config=project_config,
        execution_script=execution,
    )


def _head(_root: Path) -> str:
    return "a" * 40


def _generate(paths: codegate.ManifestPaths) -> None:
    manifest = codegate.build_manifest(
        paths,
        generated_at="2026-07-18T00:00:00Z",
        versions=FIXED_VERSIONS,
        head_resolver=_head,
    )
    codegate.write_manifest_atomic(paths.output, manifest)


def test_generate_and_verify_pins_all_required_local_evidence(tmp_path: Path):
    paths = _fixture(tmp_path)
    _generate(paths)

    report = codegate.verify_manifest(
        paths, versions=FIXED_VERSIONS, head_resolver=_head
    )
    document = yaml.safe_load(paths.output.read_text(encoding="utf-8"))

    assert report["status"] == "PASS"
    assert report["verified_file_count"] == 11
    assert report["earth_engine_project_id"] == "gerd-498707"
    assert report["earth_engine_imported"] is False
    assert report["earth_engine_initialized"] is False
    assert set(document["files"]) == {
        "code", "config", "snapshot_manifest", "modules",
        "dependencies", "snapshot_asset",
    }
    assert document["runtime_versions"] == FIXED_VERSIONS
    assert document["PROCESSING_CODE_PINNED_BY_CHECKSUM"] == "YES"
    assert document["methods"]["execution_constants"]["AOI_ID"] == (
        "khartoum_confluence"
    )
    assert document["methods"]["execution_constants"]["KHARTOUM_ANALYSIS_CRS"] == (
        "EPSG:32636"
    )
    assert document["methods"]["execution_constants"]["AREA_METHOD"] == (
        "EE_PIXEL_AREA_SUM"
    )
    assert document["heads"]["repository_head"] == "a" * 40
    assert document["heads"]["snapshot_source_head"] == "b" * 40


def test_check_fails_closed_if_a_pinned_file_changes(tmp_path: Path):
    paths = _fixture(tmp_path)
    _generate(paths)
    paths.modules[0].write_text("VALUE = 2\n", encoding="utf-8")

    with pytest.raises(codegate.CodeManifestError, match="PINNED_INPUT_CHECKSUM_MISMATCH"):
        codegate.verify_manifest(
            paths, versions=FIXED_VERSIONS, head_resolver=_head
        )


def test_check_fails_on_head_or_runtime_drift(tmp_path: Path):
    paths = _fixture(tmp_path)
    _generate(paths)

    with pytest.raises(codegate.CodeManifestError, match="HEAD_DRIFT"):
        codegate.verify_manifest(
            paths,
            versions=FIXED_VERSIONS,
            head_resolver=lambda _root: "e" * 40,
        )

    changed_versions = json.loads(json.dumps(FIXED_VERSIONS))
    changed_versions["ee"]["version"] = "1.7.36"
    with pytest.raises(codegate.CodeManifestError, match="RUNTIME_VERSION_DRIFT"):
        codegate.verify_manifest(
            paths, versions=changed_versions, head_resolver=_head
        )


def test_cli_check_returns_blocked_without_ee_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    paths = _fixture(tmp_path)
    _generate(paths)
    paths.dependencies[0].write_text("earthengine-api==9.9.9\n", encoding="utf-8")
    monkeypatch.setattr(codegate, "default_paths", lambda **_kwargs: paths)

    args = codegate.parser().parse_args(["--check"])
    assert codegate.run(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "FAIL"
    assert report["execution_gate"] == "CODE_MANIFEST_BLOCKED"
    assert report["earth_engine_imported"] is False
    assert report["earth_engine_initialized"] is False


def test_executor_code_drift_gate_blocks_before_execute_or_ee_import(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    args = khpilot.parser().parse_args([
        "--aoi", khpilot.AOI_ID,
        "--period", khpilot.HOST_CANARY_PERIOD,
        "--canary-only", "--no-next-period", "--execute",
    ])
    monkeypatch.setattr(khpilot, "_read_yaml", lambda _path: {})
    monkeypatch.setattr(
        khpilot,
        "build_offline_plan",
        lambda *_args: {"tasks": [], "execution_blockers": []},
    )
    monkeypatch.setattr(khpilot, "phase_tasks", lambda *_args: [])
    monkeypatch.setattr(khpilot, "host_canary_cli_blockers", lambda *_args: [])
    monkeypatch.setattr(khpilot, "configured_project_id", lambda: "gerd-498707")
    monkeypatch.setattr(khpilot, "_approval_gates", lambda *_args: [])
    monkeypatch.setattr(khpilot, "phase_gate", lambda *_args, **_kwargs: ([], {}))
    monkeypatch.setattr(
        khpilot,
        "storage_preflight",
        lambda *_args: {"passed": True, "status": "PASS"},
    )
    monkeypatch.setattr(
        khpilot,
        "evaluate_production_integrity",
        lambda *_args, **_kwargs: {
            "status": "PASS",
            "pilot_may_proceed": True,
            "snapshot": {"sha256_second_pass": "a" * 64},
        },
    )
    monkeypatch.setattr(
        khpilot,
        "verify_code_manifest",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            codegate.CodeManifestError("PINNED_INPUT_CHECKSUM_MISMATCH")
        ),
    )
    monkeypatch.setattr(
        khpilot,
        "_execute",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("_execute must not run after code drift")
        ),
    )
    real_import = builtins.__import__

    def guarded_import(name: str, *values, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("code drift must block before Earth Engine import")
        return real_import(name, *values, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert khpilot.run(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PILOT_EXECUTION_BLOCKED"
    assert report["code_manifest_preflight"]["status"] == "FAIL"
    assert report["earth_engine_imported"] is False
    assert "CODE_MANIFEST_VERIFICATION_FAILED" in {
        row["status"] for row in report["execution_blockers"]
    }
