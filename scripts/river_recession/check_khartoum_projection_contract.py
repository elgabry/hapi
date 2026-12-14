#!/usr/bin/env python3
"""Offline, fail-closed CRS boundary contract for the Khartoum Canary.

The checker parses the Pilot executor as source code.  It does not import the
executor, Earth Engine, or any networking module.  Its only executable
dependency is the pure-Python ``canonicalize_earth_engine_crs`` helper whose
source and behavior are included in the resulting evidence.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from scripts.river_recession.earth_engine_crs import (
        canonicalize_earth_engine_crs,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    from earth_engine_crs import canonicalize_earth_engine_crs  # type: ignore


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXECUTOR = (
    ROOT / "scripts" / "river_recession" / "execute_khartoum_area_pilot.py"
)
DEFAULT_HELPER = ROOT / "scripts" / "river_recession" / "earth_engine_crs.py"
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "river_recession" / "pilot" / "qc"
    / "khartoum_projection_contract_preflight.json"
)

EXPECTED_CRS = {
    "GEOMETRY_CRS": "EPSG:4326",
    "OUTPUT_CRS": "EPSG:32636",
    "KHARTOUM_ANALYSIS_CRS": "EPSG:32636",
}
EXPECTED_BOUNDARY_COUNTS = {
    "Geometry.BBox": 1,
    "Geometry.Rectangle": 0,
    "reduceRegion": 2,
    "getDownloadURL": 1,
}
PROJECTION_BOUNDARY_NAMES = {
    "Geometry.BBox",
    "Geometry.Rectangle",
    "Projection",
    "getDownloadURL",
    "reduceRegion",
    "reduceRegions",
    "reproject",
    "setDefaultProjection",
}
INFORMATIONAL_CALL_NAMES = {"getThumbURL", "pixelArea"}


class ProjectionContractError(RuntimeError):
    """Raised when static projection evidence is absent or ambiguous."""


@dataclass(frozen=True)
class ExpressionTrace:
    """Static provenance of one CRS expression."""

    raw_value: str | None
    canonicalized: bool
    constant_names: tuple[str, ...]
    reason: str


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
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
    finally:
        temporary.unlink(missing_ok=True)


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _call_kind(node: ast.Call) -> str | None:
    dotted = _dotted_name(node.func)
    if not dotted:
        return None
    if dotted.endswith(".Geometry.Rectangle") or dotted == "Geometry.Rectangle":
        return "Geometry.Rectangle"
    if dotted.endswith(".Geometry.BBox") or dotted == "Geometry.BBox":
        return "Geometry.BBox"
    tail = dotted.rsplit(".", 1)[-1]
    if tail in PROJECTION_BOUNDARY_NAMES | INFORMATIONAL_CALL_NAMES:
        return tail
    return None


def _is_helper_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and (_dotted_name(node.func) or "").rsplit(".", 1)[-1]
        == "canonicalize_earth_engine_crs"
    )


def _assignment_target_values(node: ast.AST) -> list[tuple[str, ast.expr]]:
    result: list[tuple[str, ast.expr]] = []
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                result.append((target.id, node.value))
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        if node.value is not None:
            result.append((node.target.id, node.value))
    return result


def _function_node_for(
    node: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    current = parents.get(node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current
        current = parents.get(current)
    return None


def _scoped_assignments(
    tree: ast.Module,
    parents: Mapping[ast.AST, ast.AST],
) -> tuple[
    dict[str, list[ast.expr]],
    dict[ast.FunctionDef | ast.AsyncFunctionDef, dict[str, list[ast.expr]]],
]:
    module_result: dict[str, list[ast.expr]] = {}
    function_result: dict[
        ast.FunctionDef | ast.AsyncFunctionDef, dict[str, list[ast.expr]]
    ] = {}
    for node in ast.walk(tree):
        for name, value in _assignment_target_values(node):
            function = _function_node_for(node, parents)
            target = (
                module_result
                if function is None
                else function_result.setdefault(function, {})
            )
            target.setdefault(name, []).append(value)
    return module_result, function_result


def _merge_names(*groups: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({name for group in groups for name in group}))


def _trace_expression(
    node: ast.AST,
    assignments: Mapping[str, Sequence[ast.expr]],
    *,
    visiting: frozenset[str] = frozenset(),
) -> ExpressionTrace:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return ExpressionTrace(node.value, False, (), "RAW_STRING_LITERAL")

    if _is_helper_call(node):
        call = node
        assert isinstance(call, ast.Call)
        if len(call.args) != 1 or call.keywords:
            return ExpressionTrace(None, False, (), "INVALID_CANONICALIZER_SIGNATURE")
        inner = _trace_expression(call.args[0], assignments, visiting=visiting)
        names = inner.constant_names
        if isinstance(call.args[0], ast.Name) and call.args[0].id in EXPECTED_CRS:
            names = _merge_names(names, (call.args[0].id,))
        return ExpressionTrace(
            inner.raw_value,
            inner.raw_value is not None,
            names,
            "CANONICALIZER_CALL" if inner.raw_value is not None else inner.reason,
        )

    if isinstance(node, ast.Name):
        name = node.id
        values = assignments.get(name, ())
        if len(values) != 1:
            return ExpressionTrace(
                None,
                False,
                (name,) if name in EXPECTED_CRS else (),
                "MISSING_OR_AMBIGUOUS_ASSIGNMENT",
            )
        if name in visiting:
            return ExpressionTrace(None, False, (), "CYCLIC_ASSIGNMENT")
        traced = _trace_expression(
            values[0], assignments, visiting=visiting | frozenset((name,))
        )
        names = traced.constant_names
        if name in EXPECTED_CRS:
            names = _merge_names(names, (name,))
        return ExpressionTrace(
            traced.raw_value,
            traced.canonicalized,
            names,
            f"NAME:{name}->{traced.reason}",
        )

    return ExpressionTrace(None, False, (), f"UNSUPPORTED_AST:{type(node).__name__}")


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    for item in call.keywords:
        if item.arg == name:
            return item.value
    return None


def _static_mapping_value(
    node: ast.AST,
    key: str,
    assignments: Mapping[str, Sequence[ast.expr]],
) -> ast.expr | None:
    if isinstance(node, ast.Dict):
        for raw_key, value in zip(node.keys, node.values):
            if isinstance(raw_key, ast.Constant) and raw_key.value == key:
                return value
        return None
    if isinstance(node, ast.Name):
        values = assignments.get(node.id, ())
        if len(values) == 1:
            return _static_mapping_value(values[0], key, assignments)
    return None


def _boundary_crs_expression(
    kind: str,
    call: ast.Call,
    assignments: Mapping[str, Sequence[ast.expr]],
) -> ast.expr | None:
    if kind == "Geometry.Rectangle":
        return _keyword(call, "proj") or _keyword(call, "crs") or (
            call.args[1] if len(call.args) > 1 else None
        )
    if kind in {"reduceRegion", "reduceRegions"}:
        return _keyword(call, "crs") or (call.args[3] if len(call.args) > 3 else None)
    if kind in {"reproject", "setDefaultProjection", "Projection"}:
        return _keyword(call, "crs") or (call.args[0] if call.args else None)
    if kind in {"getDownloadURL", "getThumbURL"}:
        direct = _keyword(call, "crs")
        if direct is not None:
            return direct
        params = call.args[0] if call.args else _keyword(call, "params")
        return (
            _static_mapping_value(params, "crs", assignments)
            if params is not None else None
        )
    return None


def _function_for(node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> str:
    current = parents.get(node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current.name
        current = parents.get(current)
    return "<module>"


def _expected_sources(kind: str, function_name: str) -> tuple[str, ...]:
    if kind in {"Geometry.BBox", "Geometry.Rectangle"}:
        return ("GEOMETRY_CRS",)
    if kind == "getDownloadURL":
        return ("OUTPUT_CRS",)
    if kind in {"reduceRegion", "reduceRegions"}:
        if function_name == "_reduce_area_image_km2":
            return ("KHARTOUM_ANALYSIS_CRS",)
        if function_name == "_s1_product":
            return ("OUTPUT_CRS",)
        return ("KHARTOUM_ANALYSIS_CRS", "OUTPUT_CRS")
    return tuple(EXPECTED_CRS)


def _constant_inventory(
    tree: ast.Module,
    assignments: Mapping[str, Sequence[ast.expr]],
) -> tuple[list[dict[str, Any]], list[str]]:
    inventory: list[dict[str, Any]] = []
    errors: list[str] = []
    for name, expected in EXPECTED_CRS.items():
        values = assignments.get(name, ())
        if len(values) != 1:
            inventory.append({
                "name": name,
                "expected": expected,
                "status": "FAIL",
                "reason": "MISSING_OR_AMBIGUOUS_STATIC_DEFINITION",
            })
            errors.append(f"CRS_CONSTANT_INVALID:{name}")
            continue
        trace = _trace_expression(values[0], assignments, visiting=frozenset((name,)))
        try:
            canonical = canonicalize_earth_engine_crs(trace.raw_value)
        except (TypeError, ValueError) as exc:
            canonical = None
            helper_error = f"{type(exc).__name__}:{exc}"
        else:
            helper_error = None
        passed = canonical == expected and type(canonical) is str
        inventory.append({
            "name": name,
            "expected": expected,
            "static_raw_value": trace.raw_value,
            "canonical_value": canonical,
            "canonicalized_at_definition": trace.canonicalized,
            "definition_expression": ast.unparse(values[0]),
            "helper_error": helper_error,
            "status": "PASS" if passed else "FAIL",
        })
        if not passed:
            errors.append(f"CRS_CONSTANT_INVALID:{name}")
    return inventory, errors


def evaluate(executor: Path, helper: Path) -> dict[str, Any]:
    if "ee" in sys.modules:
        raise ProjectionContractError("EARTH_ENGINE_PREIMPORTED_IN_OFFLINE_CHECKER")
    for required in (executor, helper):
        if not required.is_file():
            raise ProjectionContractError(f"REQUIRED_SOURCE_MISSING:{_relative(required)}")

    executor_source = executor.read_text(encoding="utf-8")
    helper_source = helper.read_text(encoding="utf-8")
    try:
        tree = ast.parse(executor_source, filename=str(executor))
        helper_tree = ast.parse(helper_source, filename=str(helper))
    except SyntaxError as exc:
        raise ProjectionContractError(f"SOURCE_SYNTAX_INVALID:{exc.filename}:{exc.lineno}") from exc

    helper_functions = [
        node for node in helper_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "canonicalize_earth_engine_crs"
    ]
    helper_imports = sorted({
        alias.name.split(".", 1)[0]
        for node in ast.walk(helper_tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in (
            node.names if isinstance(node, ast.Import)
            else [ast.alias(name=node.module or "")]
        )
        if alias.name
    })
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    module_assignments, function_assignments = _scoped_assignments(tree, parents)
    constants, errors = _constant_inventory(tree, module_assignments)
    boundaries: list[dict[str, Any]] = []
    observed_counts: dict[str, int] = {}
    unsupported_boundaries: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kind = _call_kind(node)
        if kind is None:
            continue
        function_node = _function_node_for(node, parents)
        function_name = function_node.name if function_node is not None else "<module>"
        assignments = dict(module_assignments)
        if function_node is not None:
            assignments.update(function_assignments.get(function_node, {}))
        crs_expression = _boundary_crs_expression(kind, node, assignments)
        record: dict[str, Any] = {
            "boundary": kind,
            "function": function_name,
            "line": node.lineno,
            "call": ast.unparse(node.func),
            "crs_expression": (
                ast.unparse(crs_expression) if crs_expression is not None else None
            ),
            "gating_projection_boundary": kind in PROJECTION_BOUNDARY_NAMES,
        }
        if kind == "Geometry.BBox":
            valid_bbox_shape = (
                len(node.args) == 4
                or (
                    len(node.args) == 1
                    and isinstance(node.args[0], ast.Starred)
                    and not node.keywords
                )
            )
            record.update({
                "canonicalized": True,
                "constant_sources": ["GEOMETRY_CRS"],
                "expected_constant_sources": ["GEOMETRY_CRS"],
                "trace_reason": (
                    "IMPLICIT_PLANAR_WGS84_BBOX_WITH_OFFLINE_GEOMETRY_CRS_CONTRACT"
                ),
                "status": "PASS" if valid_bbox_shape else "FAIL",
            })
            observed_counts[kind] = observed_counts.get(kind, 0) + 1
            boundaries.append(record)
            if not valid_bbox_shape:
                errors.append(f"INVALID_GEOMETRY_BBOX_ARGUMENTS:{node.lineno}")
            continue
        if kind == "Geometry.Rectangle":
            observed_counts[kind] = observed_counts.get(kind, 0) + 1
            record.update({
                "status": "FAIL",
                "canonicalized": False,
                "trace_reason": "GEOMETRY_RECTANGLE_PROJECTION_SERIALIZATION_PROHIBITED",
            })
            boundaries.append(record)
            errors.append(
                f"PROHIBITED_GEOMETRY_RECTANGLE_PROJECTION_SERIALIZATION:{node.lineno}"
            )
            continue
        if kind in INFORMATIONAL_CALL_NAMES and crs_expression is None:
            record.update({"status": "INFORMATIONAL_NO_EXPLICIT_CRS"})
            boundaries.append(record)
            continue

        observed_counts[kind] = observed_counts.get(kind, 0) + 1
        expected_sources = _expected_sources(kind, function_name)
        trace = (
            _trace_expression(crs_expression, assignments)
            if crs_expression is not None
            else ExpressionTrace(None, False, (), "CRS_EXPRESSION_MISSING")
        )
        source_ok = bool(set(trace.constant_names) & set(expected_sources))
        passed = trace.canonicalized and source_ok
        record.update({
            "canonicalized": trace.canonicalized,
            "static_raw_value": trace.raw_value,
            "constant_sources": list(trace.constant_names),
            "expected_constant_sources": list(expected_sources),
            "trace_reason": trace.reason,
            "status": "PASS" if passed else "FAIL",
        })
        boundaries.append(record)
        if not passed:
            errors.append(f"UNCANONICALIZED_PROJECTION_BOUNDARY:{kind}:{node.lineno}")
        if kind not in EXPECTED_BOUNDARY_COUNTS:
            unsupported_boundaries.append(f"{kind}:{node.lineno}")

    count_checks: list[dict[str, Any]] = []
    for kind, expected_count in EXPECTED_BOUNDARY_COUNTS.items():
        actual_count = observed_counts.get(kind, 0)
        passed = actual_count == expected_count
        count_checks.append({
            "boundary": kind,
            "expected_count": expected_count,
            "actual_count": actual_count,
            "status": "PASS" if passed else "FAIL",
        })
        if not passed:
            errors.append(f"PROJECTION_BOUNDARY_COUNT_MISMATCH:{kind}")
    if unsupported_boundaries:
        errors.append("UNREVIEWED_PROJECTION_BOUNDARY_PRESENT")

    execute_functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_execute"
    ]
    geometry_validation_lines: list[int] = []
    ee_import_lines: list[int] = []
    bbox_lines = [
        int(item["line"])
        for item in boundaries
        if item["boundary"] == "Geometry.BBox"
    ]
    if len(execute_functions) == 1:
        execute_function = execute_functions[0]
        execute_assignments = dict(module_assignments)
        execute_assignments.update(function_assignments.get(execute_function, {}))
        for node in ast.walk(execute_function):
            if _is_helper_call(node):
                trace = _trace_expression(node, execute_assignments)
                if "GEOMETRY_CRS" in trace.constant_names:
                    geometry_validation_lines.append(node.lineno)
            if isinstance(node, ast.Import) and any(
                alias.name == "ee" for alias in node.names
            ):
                ee_import_lines.append(node.lineno)
    geometry_order_passed = (
        len(execute_functions) == 1
        and bool(geometry_validation_lines)
        and len(ee_import_lines) == 1
        and len(bbox_lines) == 1
        and max(geometry_validation_lines) < ee_import_lines[0] < bbox_lines[0]
    )
    geometry_constructor_contract = {
        "required_constructor": "Geometry.BBox",
        "prohibited_constructor": "Geometry.Rectangle",
        "geometry_crs_constant": "GEOMETRY_CRS",
        "geometry_crs_validation_lines": sorted(geometry_validation_lines),
        "earth_engine_import_lines": sorted(ee_import_lines),
        "bbox_lines": sorted(bbox_lines),
        "required_order": "canonicalize_GEOMETRY_CRS_THEN_IMPORT_EE_THEN_BBOX",
        "status": "PASS" if geometry_order_passed else "FAIL",
    }
    if not geometry_order_passed:
        errors.append("GEOMETRY_CRS_OFFLINE_VALIDATION_MISSING_OR_LATE")

    helper_passed = (
        len(helper_functions) == 1
        and "ee" not in helper_imports
        and not any(name in helper_imports for name in ("requests", "socket", "urllib"))
    )
    if not helper_passed:
        errors.append("CANONICALIZER_SOURCE_CONTRACT_INVALID")

    passed = not errors
    return {
        "schema_version": "1.0",
        "status": (
            "PASS_OFFLINE_CONTRACT_ONLY"
            if passed else "FAIL_OFFLINE_PROJECTION_CONTRACT"
        ),
        "checked_at_utc": _utc_now(),
        "check_mode": "STATIC_AST_AND_PURE_PYTHON_HELPER_ONLY",
        "fail_closed": True,
        "executor": {
            "path": _relative(executor),
            "sha256": _sha256(executor),
        },
        "canonicalizer": {
            "path": _relative(helper),
            "sha256": _sha256(helper),
            "function_count": len(helper_functions),
            "import_roots": helper_imports,
            "status": "PASS" if helper_passed else "FAIL",
        },
        "crs_constant_inventory": constants,
        "projection_boundary_inventory": sorted(
            boundaries, key=lambda item: (int(item["line"]), str(item["boundary"]))
        ),
        "boundary_count_checks": count_checks,
        "geometry_constructor_contract": geometry_constructor_contract,
        "unreviewed_projection_boundaries": unsupported_boundaries,
        "errors": sorted(set(errors)),
        "earth_engine_imported": False,
        "earth_engine_initialized": False,
        "earth_engine_tasks_submitted": 0,
        "network_requests_attempted": 0,
        "canary_rerun_performed": False,
        "contract_scope": "OFFLINE_PREFLIGHT_ONLY_NOT_EARTH_ENGINE_RUNTIME_PROOF",
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--executor", type=Path, default=DEFAULT_EXECUTOR)
    result.add_argument("--helper", type=Path, default=DEFAULT_HELPER)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--check", action="store_true", required=True)
    return result


def run(args: argparse.Namespace) -> int:
    base = {
        "schema_version": "1.0",
        "status": "FAIL_OFFLINE_PROJECTION_CONTRACT",
        "checked_at_utc": _utc_now(),
        "check_mode": "STATIC_AST_AND_PURE_PYTHON_HELPER_ONLY",
        "fail_closed": True,
        "earth_engine_imported": False,
        "earth_engine_initialized": False,
        "earth_engine_tasks_submitted": 0,
        "network_requests_attempted": 0,
        "canary_rerun_performed": False,
    }
    try:
        protected = {args.executor.resolve(), args.helper.resolve()}
        if args.output.resolve() in protected:
            raise ProjectionContractError("OUTPUT_MUST_NOT_ALIAS_SOURCE")
        payload = evaluate(args.executor, args.helper)
    except (OSError, ProjectionContractError) as exc:
        payload = {
            **base,
            "errors": [f"{type(exc).__name__}:{exc}"],
            "executor": {"path": _relative(args.executor)},
            "canonicalizer": {"path": _relative(args.helper)},
        }
    _atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if payload["status"] == "PASS_OFFLINE_CONTRACT_ONLY" else 2


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
