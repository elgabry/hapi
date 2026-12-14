#!/usr/bin/env python3
"""Create or verify the immutable local code gate for the Khartoum Pilot.

This module is deliberately offline.  It obtains the Earth Engine API version
from installed-package metadata and never imports or initializes ``ee``.  The
generated manifest pins every local code/configuration input used by the
bounded Pilot, the independent INWO snapshot manifest and snapshot, dependency
declarations, repository/snapshot heads, runtime versions, methods, and the
configured non-secret Earth Engine project ID.

``--check`` is fail-closed: a missing file, checksum drift, HEAD drift, runtime
version drift, method/project drift, or a file changing during the two-pass
check returns a non-zero exit status.  Intentional changes require an explicit
``--write`` followed by a successful ``--check``; execution code must never
regenerate this manifest automatically.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "river_recession" / "pilot" / "metadata"
    / "khartoum_pilot_code_manifest.yaml"
)
DEFAULT_SNAPSHOT_MANIFEST = (
    ROOT / "outputs" / "river_recession" / "manifest"
    / "inwo_snapshot_manifest.yaml"
)
HASH_ALGORITHM = "SHA-256"
SCHEMA_VERSION = "1.0"
MANIFEST_TYPE = "KHARTOUM_PILOT_CODE_FREEZE"
CHUNK_SIZE = 1024 * 1024

LITERAL_NAMES = (
    "AOI_ID",
    "PERIODS",
    "S1_COLLECTION",
    "S2_COLLECTION",
    "JRC_COLLECTION",
    "GEOMETRY_CRS",
    "OUTPUT_CRS",
    "KHARTOUM_ANALYSIS_CRS",
    "AREA_METHOD",
    "AREA_CRS_SCOPE",
    "BINARY_MASK_DTYPE",
    "BINARY_MASK_NODATA",
    "BINARY_MASK_VALID_CLASSES",
    "WATER_MASK_ENCODING_METHOD",
    "PROCESSING_VERSION",
)


class CodeManifestError(RuntimeError):
    """A fail-closed code-manifest generation or verification error."""


@dataclass(frozen=True)
class ManifestPaths:
    """Explicit local input set; useful for production and isolated tests."""

    root: Path
    output: Path
    code: tuple[Path, ...]
    config: tuple[Path, ...]
    snapshot_manifest: Path
    modules: tuple[Path, ...]
    dependencies: tuple[Path, ...]
    project_config: Path
    execution_script: Path


def default_paths(
    root: Path = ROOT,
    output: Path | None = None,
    snapshot_manifest: Path | None = None,
) -> ManifestPaths:
    root = root.resolve()
    script_root = root / "scripts" / "river_recession"
    discovered_qc_modules = tuple(sorted(
        path for path in script_root.glob("*.py")
        if "pilot" in path.name.lower()
        and any(token in path.name.lower() for token in ("qc", "quality", "validate"))
    ))
    return ManifestPaths(
        root=root,
        output=(output or DEFAULT_OUTPUT).resolve(),
        code=(
            root / "scripts" / "river_recession" / "execute_khartoum_area_pilot.py",
            root / "scripts" / "river_recession" / "manage_khartoum_pilot_code_manifest.py",
            root / "scripts" / "river_recession" / "run_khartoum_2026_canary_host.sh",
        ),
        config=(
            root / "config.yaml",
            root / "config" / "river_recession_study.yaml",
            root / "config" / "river_recession_earth_engine.yaml",
            root / "config" / "river_recession_processing.yaml",
        ),
        snapshot_manifest=(snapshot_manifest or DEFAULT_SNAPSHOT_MANIFEST).resolve(),
        modules=(
            root / "scripts" / "river_recession" / "check_earth_engine_access.py",
            root / "scripts" / "river_recession" / "check_production_integrity.py",
            root / "scripts" / "river_recession" / "earth_engine_crs.py",
            root / "scripts" / "river_recession" / "check_khartoum_projection_contract.py",
            root / "scripts" / "river_recession" / "check_earth_engine_projections.py",
            root / "scripts" / "river_recession" / "snapshot_canonical.py",
        ) + discovered_qc_modules,
        dependencies=(root / "requirements.txt", root / "pyproject.toml"),
        project_config=root / "config.yaml",
        execution_script=(
            root / "scripts" / "river_recession" / "execute_khartoum_area_pilot.py"
        ),
    )


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CodeManifestError(f"INPUT_YAML_UNREADABLE:{path.name}:{type(exc).__name__}") from exc
    if not isinstance(value, dict):
        raise CodeManifestError(f"INPUT_YAML_NOT_MAPPING:{path.name}")
    return value


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise CodeManifestError(f"INPUT_OUTSIDE_REPOSITORY:{path}") from exc


def _require_regular_file(path: Path) -> None:
    if not path.is_file():
        raise CodeManifestError(f"REQUIRED_INPUT_MISSING:{path}")
    if path.is_symlink():
        raise CodeManifestError(f"SYMLINK_INPUT_PROHIBITED:{path}")


def _file_record(path: Path, root: Path, digest: str | None = None) -> dict[str, Any]:
    _require_regular_file(path)
    stat = path.stat()
    return {
        "path": _relative(path, root),
        "sha256": digest or sha256_file(path),
        "size_bytes": stat.st_size,
    }


def _snapshot_details(paths: ManifestPaths) -> tuple[dict[str, Any], Path]:
    manifest = _read_yaml(paths.snapshot_manifest)
    snapshot = manifest.get("snapshot")
    if not isinstance(snapshot, Mapping):
        raise CodeManifestError("SNAPSHOT_MANIFEST_MISSING_SNAPSHOT_MAPPING")
    raw_path = snapshot.get("path")
    declared_sha = snapshot.get("sha256")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise CodeManifestError("SNAPSHOT_MANIFEST_MISSING_PATH")
    if not isinstance(declared_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", declared_sha):
        raise CodeManifestError("SNAPSHOT_MANIFEST_INVALID_SHA256")
    snapshot_path = Path(raw_path)
    if not snapshot_path.is_absolute():
        snapshot_path = paths.root / snapshot_path
    snapshot_path = snapshot_path.resolve()
    _require_regular_file(snapshot_path)
    actual_sha = sha256_file(snapshot_path)
    if actual_sha != declared_sha:
        raise CodeManifestError("SNAPSHOT_CHECKSUM_MISMATCH")
    details = {
        "snapshot_id": manifest.get("snapshot_id"),
        "source_head": manifest.get("source_head"),
        "schema_hash": manifest.get("schema_hash"),
        "canonical_evidence_hash": manifest.get("canonical_evidence_hash"),
        "declared_snapshot_sha256": declared_sha,
    }
    return details, snapshot_path


def _literal_constants(path: Path) -> dict[str, Any]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    except (OSError, UnicodeError, SyntaxError) as exc:
        raise CodeManifestError(f"EXECUTION_MODULE_UNPARSABLE:{type(exc).__name__}") from exc
    values: dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value_node = node.value
        for target in targets:
            if isinstance(target, ast.Name) and target.id in LITERAL_NAMES:
                try:
                    values[target.id] = ast.literal_eval(value_node)
                except (ValueError, TypeError) as exc:
                    raise CodeManifestError(
                        f"EXECUTION_CONSTANT_NOT_LITERAL:{target.id}"
                    ) from exc
    missing = sorted(set(LITERAL_NAMES) - set(values))
    if missing:
        raise CodeManifestError("EXECUTION_CONSTANTS_MISSING:" + ",".join(missing))
    # Round-trip through JSON to remove tuples and YAML-specific Python tags.
    return json.loads(json.dumps(values))


def _package_version(distribution: str) -> dict[str, Any]:
    try:
        return {
            "status": "AVAILABLE",
            "version": importlib.metadata.version(distribution),
            "source": f"importlib.metadata:{distribution}",
        }
    except importlib.metadata.PackageNotFoundError:
        return {
            "status": "UNAVAILABLE",
            "version": None,
            "source": f"importlib.metadata:{distribution}",
        }


def _gdal_version() -> dict[str, Any]:
    metadata_value = _package_version("GDAL")
    if metadata_value["status"] == "AVAILABLE":
        return metadata_value
    for command in (("gdal-config", "--version"), ("gdalinfo", "--version")):
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            continue
        match = re.search(r"\d+(?:\.\d+){1,3}", completed.stdout)
        if match:
            return {
                "status": "AVAILABLE",
                "version": match.group(0),
                "source": "local_command:" + command[0],
            }
    return {"status": "UNAVAILABLE", "version": None, "source": "local_environment"}


def runtime_versions() -> dict[str, Any]:
    """Return local versions without importing or initializing Earth Engine."""
    return {
        "python": {
            "status": "AVAILABLE",
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "source": "runtime",
        },
        "ee": _package_version("earthengine-api"),
        "GDAL": _gdal_version(),
        "rasterio": _package_version("rasterio"),
        "geopandas": _package_version("geopandas"),
        "numpy": _package_version("numpy"),
        "Pillow": _package_version("Pillow"),
        "pyproj": _package_version("pyproj"),
    }


def _git_head(root: Path) -> str:
    try:
        completed = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        raise CodeManifestError(f"GIT_HEAD_UNAVAILABLE:{type(exc).__name__}") from exc
    value = completed.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}", value):
        raise CodeManifestError("GIT_HEAD_INVALID")
    return value


def _project_and_methods(paths: ManifestPaths) -> tuple[dict[str, Any], dict[str, Any]]:
    project_config = _read_yaml(paths.project_config)
    gee = project_config.get("gee")
    project_id = gee.get("project_id") if isinstance(gee, Mapping) else None
    if not isinstance(project_id, str) or not project_id.strip():
        raise CodeManifestError("EARTH_ENGINE_PROJECT_ID_MISSING")
    ee_config_path = paths.root / "config" / "river_recession_earth_engine.yaml"
    ee_config = _read_yaml(ee_config_path)
    processing_config = _read_yaml(
        paths.root / "config" / "river_recession_processing.yaml"
    )
    constants = _literal_constants(paths.execution_script)
    authorization = ee_config.get("authorization")
    mode_selection = processing_config.get("mode_selection")
    project = {
        "earth_engine_project_id": project_id.strip(),
        "configuration_source": _relative(paths.project_config, paths.root),
        "processing_mode": (
            authorization.get("processing_mode")
            if isinstance(authorization, Mapping)
            else None
        ),
        "active_processing_mode": (
            mode_selection.get("active_mode")
            if isinstance(mode_selection, Mapping)
            else None
        ),
    }
    methods = {
        "execution_constants": constants,
        "configured_processing_version": ee_config.get("processing_version"),
        "configured_collections": ee_config.get("collections"),
        "raw_full_archive_download": (
            authorization.get("raw_full_archive_download")
            if isinstance(authorization, Mapping)
            else None
        ),
    }
    return project, methods


def _heads(
    paths: ManifestPaths,
    snapshot_details: Mapping[str, Any],
    head_resolver: Callable[[Path], str],
) -> dict[str, Any]:
    processing = _read_yaml(paths.root / "config" / "river_recession_processing.yaml")
    ee_config = _read_yaml(paths.root / "config" / "river_recession_earth_engine.yaml")
    processing_input = processing.get("analysis_input")
    ee_input = ee_config.get("analysis_input")
    return {
        "repository_head": head_resolver(paths.root),
        "snapshot_source_head": snapshot_details.get("source_head"),
        "processing_config_snapshot_source_head": (
            processing_input.get("source_git_head")
            if isinstance(processing_input, Mapping)
            else None
        ),
        "earth_engine_config_snapshot_source_head": (
            ee_input.get("source_git_head") if isinstance(ee_input, Mapping) else None
        ),
    }


def _input_paths(paths: ManifestPaths, snapshot_path: Path) -> dict[str, tuple[Path, ...]]:
    return {
        "code": paths.code,
        "config": paths.config,
        "snapshot_manifest": (paths.snapshot_manifest,),
        "modules": paths.modules,
        "dependencies": paths.dependencies,
        "snapshot_asset": (snapshot_path,),
    }


def _capture(
    paths: ManifestPaths, groups: Mapping[str, Sequence[Path]]
) -> dict[str, list[dict[str, Any]]]:
    captured: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for group, members in groups.items():
        rows: list[dict[str, Any]] = []
        for path in members:
            record = _file_record(path.resolve(), paths.root)
            if record["path"] in seen:
                raise CodeManifestError(f"DUPLICATE_INPUT_PATH:{record['path']}")
            seen.add(record["path"])
            rows.append(record)
        captured[group] = rows
    return captured


def _hash_map(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, str]:
    return {
        str(row["path"]): str(row["sha256"])
        for rows in groups.values()
        for row in rows
    }


def _component_roles(
    paths: ManifestPaths, groups: Mapping[str, Sequence[Mapping[str, Any]]]
) -> list[dict[str, str]]:
    hashes = _hash_map(groups)
    execution = _relative(paths.execution_script, paths.root)
    study = "config/river_recession_study.yaml"
    ee_config = "config/river_recession_earth_engine.yaml"
    snapshot_manifest = _relative(paths.snapshot_manifest, paths.root)
    roles = [
        ("execution_script", execution),
        ("water_detection_module", execution),
        ("otsu_module", execution),
        ("cloud_shadow_mask_module", execution),
        ("bounded_export_module", execution),
        ("khartoum_area_reduction_module", execution),
        ("study_configuration", study),
        ("earth_engine_configuration", ee_config),
        ("threshold_and_morphology_settings", ee_config),
        ("snapshot_manifest", snapshot_manifest),
        ("dependency_declaration_requirements", "requirements.txt"),
        ("dependency_declaration_pyproject", "pyproject.toml"),
    ]
    host_wrapper = "scripts/river_recession/run_khartoum_2026_canary_host.sh"
    if host_wrapper in hashes:
        roles.append(("host_manual_execution_wrapper", host_wrapper))
    projection_contract = "scripts/river_recession/earth_engine_crs.py"
    if projection_contract in hashes:
        roles.append(("earth_engine_projection_contract", projection_contract))
    projection_preflight = "scripts/river_recession/check_khartoum_projection_contract.py"
    if projection_preflight in hashes:
        roles.append(("projection_only_preflight", projection_preflight))
    projection_smoke = "scripts/river_recession/check_earth_engine_projections.py"
    if projection_smoke in hashes:
        roles.append(("earth_engine_projection_server_smoke_test", projection_smoke))
    return [
        {"component_id": component, "path": path, "sha256": hashes[path]}
        for component, path in roles
    ]


def build_manifest(
    paths: ManifestPaths,
    *,
    generated_at: str | None = None,
    versions: Mapping[str, Any] | None = None,
    head_resolver: Callable[[Path], str] = _git_head,
) -> dict[str, Any]:
    """Build a two-pass, checksum-pinned manifest entirely from local inputs."""
    snapshot_details, snapshot_path = _snapshot_details(paths)
    groups = _input_paths(paths, snapshot_path)
    first = _capture(paths, groups)
    project, methods = _project_and_methods(paths)
    heads = _heads(paths, snapshot_details, head_resolver)
    current_versions = dict(versions) if versions is not None else runtime_versions()
    second = _capture(paths, groups)
    if first != second:
        raise CodeManifestError("INPUT_CHANGED_DURING_MANIFEST_GENERATION")
    if (
        second["snapshot_asset"][0]["sha256"]
        != snapshot_details["declared_snapshot_sha256"]
    ):
        raise CodeManifestError("SNAPSHOT_CHANGED_DURING_MANIFEST_GENERATION")
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "manifest_type": MANIFEST_TYPE,
        "status": "PINNED_LOCAL_CODE_INPUTS",
        "PROCESSING_CODE_PINNED_BY_CHECKSUM": "YES",
        "generated_at_utc": generated_at or utc_now(),
        "hash_algorithm": HASH_ALGORITHM,
        "earth_engine_imported": False,
        "earth_engine_initialized": False,
        "files": second,
        "processing_components": _component_roles(paths, second),
        "heads": heads,
        "runtime_versions": current_versions,
        "project": project,
        "methods": methods,
        "snapshot": snapshot_details,
        "verification_policy": {
            "mode": "FAIL_CLOSED_TWO_PASS",
            "all_listed_files_required": True,
            "checksum_drift_allowed": False,
            "head_drift_allowed": False,
            "runtime_version_drift_allowed": False,
            "project_or_method_drift_allowed": False,
            "automatic_regeneration_before_execution": False,
            "earth_engine_initialization_allowed_during_check": False,
            "check_command": (
                "python3 scripts/river_recession/"
                "manage_khartoum_pilot_code_manifest.py --check"
            ),
        },
    }
    manifest["manifest_payload_sha256"] = _canonical_hash(manifest)
    return manifest


def _expected_group_paths(
    paths: ManifestPaths, snapshot_path: Path
) -> dict[str, list[str]]:
    return {
        group: [_relative(path.resolve(), paths.root) for path in members]
        for group, members in _input_paths(paths, snapshot_path).items()
    }


def verify_manifest(
    paths: ManifestPaths,
    *,
    versions: Mapping[str, Any] | None = None,
    head_resolver: Callable[[Path], str] = _git_head,
) -> dict[str, Any]:
    """Verify the manifest and every input twice; never write or initialize EE."""
    _require_regular_file(paths.output)
    manifest_sha_before = sha256_file(paths.output)
    manifest = _read_yaml(paths.output)
    recorded_payload_sha = manifest.get("manifest_payload_sha256")
    payload = dict(manifest)
    payload.pop("manifest_payload_sha256", None)
    if recorded_payload_sha != _canonical_hash(payload):
        raise CodeManifestError("MANIFEST_PAYLOAD_CHECKSUM_MISMATCH")
    if manifest.get("manifest_type") != MANIFEST_TYPE:
        raise CodeManifestError("MANIFEST_TYPE_MISMATCH")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise CodeManifestError("MANIFEST_SCHEMA_VERSION_MISMATCH")

    snapshot_details, snapshot_path = _snapshot_details(paths)
    expected_paths = _expected_group_paths(paths, snapshot_path)
    recorded_files = manifest.get("files")
    if not isinstance(recorded_files, Mapping):
        raise CodeManifestError("MANIFEST_FILES_MISSING")
    if set(recorded_files) != set(expected_paths):
        raise CodeManifestError("MANIFEST_FILE_GROUP_SET_MISMATCH")
    for group, expected in expected_paths.items():
        rows = recorded_files.get(group)
        if not isinstance(rows, list):
            raise CodeManifestError(f"MANIFEST_FILE_GROUP_MISSING:{group}")
        recorded_paths = [row.get("path") for row in rows if isinstance(row, Mapping)]
        if recorded_paths != expected:
            raise CodeManifestError(f"MANIFEST_FILE_SET_MISMATCH:{group}")

    first = _capture(paths, _input_paths(paths, snapshot_path))
    if first != recorded_files:
        raise CodeManifestError("PINNED_INPUT_CHECKSUM_MISMATCH")
    project, methods = _project_and_methods(paths)
    heads = _heads(paths, snapshot_details, head_resolver)
    current_versions = dict(versions) if versions is not None else runtime_versions()
    second = _capture(paths, _input_paths(paths, snapshot_path))
    manifest_sha_after = sha256_file(paths.output)
    if first != second or manifest_sha_before != manifest_sha_after:
        raise CodeManifestError("INPUT_CHANGED_DURING_MANIFEST_VERIFICATION")
    if manifest.get("heads") != heads:
        raise CodeManifestError("HEAD_DRIFT")
    if manifest.get("runtime_versions") != current_versions:
        raise CodeManifestError("RUNTIME_VERSION_DRIFT")
    if manifest.get("project") != project:
        raise CodeManifestError("PROJECT_CONFIGURATION_DRIFT")
    if manifest.get("methods") != methods:
        raise CodeManifestError("PROCESSING_METHOD_DRIFT")
    if manifest.get("processing_components") != _component_roles(paths, second):
        raise CodeManifestError("PROCESSING_COMPONENT_DRIFT")
    if manifest.get("snapshot") != snapshot_details:
        raise CodeManifestError("SNAPSHOT_METADATA_DRIFT")
    return {
        "status": "PASS",
        "execution_gate": "CODE_MANIFEST_VERIFIED",
        "manifest_path": _relative(paths.output, paths.root),
        "manifest_sha256": manifest_sha_after,
        "manifest_payload_sha256": recorded_payload_sha,
        "verified_file_count": sum(len(rows) for rows in second.values()),
        "repository_head": heads["repository_head"],
        "earth_engine_project_id": project["earth_engine_project_id"],
        "earth_engine_imported": False,
        "earth_engine_initialized": False,
    }


def write_manifest_atomic(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            yaml.safe_dump(
                dict(manifest),
                allow_unicode=True,
                sort_keys=False,
                width=1000,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument(
        "--snapshot-manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST
    )
    return result


def run(args: argparse.Namespace) -> int:
    paths = default_paths(output=args.output, snapshot_manifest=args.snapshot_manifest)
    try:
        if args.write:
            manifest = build_manifest(paths)
            write_manifest_atomic(paths.output, manifest)
        report = verify_manifest(paths)
    except CodeManifestError as exc:
        print(json.dumps({
            "status": "FAIL",
            "execution_gate": "CODE_MANIFEST_BLOCKED",
            "error": str(exc),
            "earth_engine_imported": False,
            "earth_engine_initialized": False,
        }, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
