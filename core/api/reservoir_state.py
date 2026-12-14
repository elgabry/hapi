"""Indexed, database-only Basin Kinematics V2 answer endpoints."""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from fastapi import APIRouter, HTTPException, Query

from core.analytics.reservoir_state_v2 import fast_answer, list_evidence, list_revisions

router = APIRouter(prefix="/api/v1/reservoir", tags=["reservoir-state-v2"])
DB_PATH = Path(
    os.getenv(
        "INWO_DB",
        Path(__file__).resolve().parents[2] / "data" / "inwo_observatory.sqlite",
    )
)
ROOT = Path(__file__).resolve().parents[2]
GERD_GOVERNANCE = ROOT / "outputs/basin_kinematics_v2/gerd"
GERD_BOUNDARY_CONFIG = ROOT / "config/gerd_boundary_inputs.yaml"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return value if isinstance(value, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def _artifact_updated_at(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except OSError:
        return None


def _discovery_product_summary(iteration: int | None) -> dict[str, Any]:
    if iteration is None:
        return {
            "total": 0,
            "validated": 0,
            "all_validated": False,
            "status_counts": {},
            "products": [],
        }
    manifest_dir = (
        GERD_GOVERNANCE
        / "boundary_discovery"
        / f"iteration_{iteration:02d}"
        / "boundary_inputs"
        / "transfer_manifests"
    )
    products = []
    for path in sorted(manifest_dir.glob("*.json")):
        status = _read_json(path).get("status") or "UNKNOWN"
        products.append({"product_id": path.stem, "status": str(status)})
    status_counts = Counter(item["status"] for item in products)
    validated = status_counts.get("VALIDATED", 0)
    return {
        "total": len(products),
        "validated": validated,
        "all_validated": bool(products) and validated == len(products),
        "status_counts": dict(sorted(status_counts.items())),
        "products": products,
    }


def _discovery_summary(discovery: dict[str, Any], manifest_path: Path) -> dict[str, Any]:
    raw_iterations = discovery.get("iterations")
    iterations = [item for item in raw_iterations or [] if isinstance(item, dict)]
    final = iterations[-1] if iterations else {}
    final_convergence = final.get("convergence") if isinstance(final.get("convergence"), dict) else {}
    manifest_convergence = (
        discovery.get("convergence") if isinstance(discovery.get("convergence"), dict) else {}
    )
    convergence = final_convergence or manifest_convergence
    edge_contacts = final.get("edge_contact_pixels") if isinstance(final.get("edge_contact_pixels"), dict) else {}
    edge_contacts = {
        direction: int(edge_contacts.get(direction) or 0)
        for direction in ("north", "east", "south", "west")
    }
    final_iteration = final.get("iteration")
    final_iteration = int(final_iteration) if isinstance(final_iteration, int | float) else None
    failure = discovery.get("failure") if isinstance(discovery.get("failure"), dict) else {}
    error = failure.get("error")
    if convergence.get("converged"):
        phase_state = "COMPLETED_CONVERGED_PENDING_HUMAN_REVIEW"
    elif error == "DISCOVERY_AOI_CONVERGENCE_NOT_REACHED":
        phase_state = "COMPLETED_SCIENTIFIC_STOP"
    elif failure:
        phase_state = "COMPLETED_WITH_FAILURE"
    elif discovery.get("status") == "DISCOVERY_AOI_EXPANSION_REQUIRED":
        phase_state = "EXPANSION_REQUIRED"
    elif not discovery:
        phase_state = "NOT_GENERATED"
    else:
        phase_state = "PENDING_HUMAN_REVIEW"

    config = _read_yaml(GERD_BOUNDARY_CONFIG).get("discovery_aoi") or {}
    maximum_expansions = config.get("maximum_iterations") if isinstance(config, dict) else None
    history = []
    for item in iterations:
        item_convergence = item.get("convergence") if isinstance(item.get("convergence"), dict) else {}
        item_edges = item.get("edge_contact_pixels") if isinstance(item.get("edge_contact_pixels"), dict) else {}
        history.append(
            {
                "iteration": item.get("iteration"),
                "aoi_bounds_wgs84": item.get("aoi_bounds_wgs84"),
                "connected_water_area_km2": item.get("connected_water_area_km2"),
                "area_change_relative": item.get("area_change_relative"),
                "edge_contact_pixels": {
                    direction: int(item_edges.get(direction) or 0)
                    for direction in ("north", "east", "south", "west")
                },
                "convergence_reason": item_convergence.get("reason"),
            }
        )

    return {
        "status": discovery.get("status") or "NOT_GENERATED",
        "phase_state": phase_state,
        "approval_state": discovery.get("approval_state"),
        "last_updated_at": _artifact_updated_at(manifest_path),
        "evaluations_completed": len(iterations),
        "expansions_completed": final_iteration,
        "maximum_expansions": maximum_expansions,
        "final_aoi_bounds_wgs84": discovery.get("final_evaluated_bounds_wgs84"),
        "connected_water_area_km2": final.get("connected_water_area_km2"),
        "area_change_relative": final.get("area_change_relative"),
        "area_stability_relative_tolerance": convergence.get("relative_tolerance"),
        "successive_stable_expansions": convergence.get("successive_stable_expansions"),
        "successive_stable_expansions_required": convergence.get("required_successive_stable_expansions"),
        "no_edge_contact": convergence.get("no_edge_contact"),
        "converged": bool(convergence.get("converged")),
        "convergence_reason": convergence.get("reason"),
        "edge_contact_pixels": edge_contacts,
        "edge_contact_total": sum(edge_contacts.values()),
        "failure": {"error": error, "error_type": failure.get("error_type")} if failure else None,
        "requested_next_bounds_wgs84": discovery.get("requested_next_bounds_wgs84"),
        "input_products": _discovery_product_summary(final_iteration),
        "iteration_history": history,
        "production_registry_modified": bool(discovery.get("production_registry_modified")),
    }


def _gerd_scientific_input_overlay(asset_id: str) -> dict:
    if asset_id.upper() != "GERD":
        return {}

    boundary = _read_json(GERD_GOVERNANCE / "boundary_qc/boundary_qc_manifest.json")
    discovery_path = GERD_GOVERNANCE / "boundary_discovery/discovery_aoi_manifest.json"
    discovery = _read_json(discovery_path)
    datum = _read_json(GERD_GOVERNANCE / "vertical_datum_audit.json")
    approval_path = GERD_GOVERNANCE / "gerd_v2_scientific_approval_package.yaml"
    approval = _read_yaml(approval_path)
    pending = []
    for section, value in approval.items():
        if isinstance(value, dict) and value.get("decision") == "PENDING":
            pending.append(section)
    variants = [
        {
            "boundary_version": item.get("boundary_version"),
            "geometry_checksum": item.get("geometry_checksum"),
            "area_km2": item.get("area_km2"),
            "perimeter_km": item.get("perimeter_km"),
            "approval_state": item.get("approval_state"),
        }
        for item in boundary.get("candidate_variants") or []
    ]
    return {
        "boundary_candidate_status": boundary.get("status") or discovery.get("status") or "NOT_GENERATED",
        "datum_decision_status": datum.get("status") or "SCIENTIFIC_DECISION_REQUIRED",
        "remaining_scientific_decisions": pending,
        "candidate_boundary_variants": variants,
        "scientific_input_package_status": approval.get("package_status") or "NOT_GENERATED",
        "boundary_discovery": _discovery_summary(discovery, discovery_path),
    }


def _connection() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory database is unavailable")
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _state(asset_id: str) -> dict:
    conn = _connection()
    try:
        try:
            state = fast_answer(conn, asset_id.upper())
            state.update(_gerd_scientific_input_overlay(asset_id))
            return state
        except KeyError as exc:
            raise HTTPException(404, f"unknown reservoir {asset_id}") from exc
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                raise HTTPException(503, "Basin Kinematics V2 migration is pending") from exc
            raise
    finally:
        conn.close()


def render_safe_answer(state: dict) -> dict:
    """Render bounded prose and fields from materialized state only."""
    current = state["current_best_estimate"]
    verified = state["last_verified_value"]
    if current is None:
        text = "No recent candidate passed the required scientific and physical quality controls."
        if verified:
            text += (
                f" The last independently verified level is {verified.get('level_m')} m at "
                f"{verified.get('observation_time')} ({verified.get('scientific_status')})."
            )
        reference = state.get("latest_reference_observation")
        direct = state.get("latest_direct_altimetry")
        if reference:
            text += (
                f" The latest reference observation is {reference.get('level_m')} m at "
                f"{reference.get('acquisition_time')}, but it is pending datum validation and is not verified."
            )
        if direct:
            text += (
                f" The latest direct-altimetry inventory value is {direct.get('level_m')} m at "
                f"{direct.get('acquisition_time')}, pending datum validation."
            )
    else:
        sources = ", ".join(current.get("source_ids") or current.get("source_families") or ["unknown source"])
        age = current.get("age_hours")
        age_text = "unknown age" if age is None else f"age {float(age):.1f} hours"
        text = (
            f"The current best estimate has level {current.get('level_m')} m, storage "
            f"{current.get('storage_km3')} km³, and area {current.get('area_km2')} km² at "
            f"{current.get('observation_time')}. It is {current.get('scientific_status')} from "
            f"{sources}, {age_text}; uncertainty is {current.get('uncertainty') or 'not quantified'} "
            f"and physical QC is {current.get('physical_qc')}."
        )
        if verified:
            text += (
                f" The separate last independently verified level is {verified.get('level_m')} m at "
                f"{verified.get('observation_time')} ({verified.get('scientific_status')})."
            )
        else:
            text += " No independently verified state is currently eligible."
    return {
        "reservoir_id": state["reservoir_id"],
        "data_status": state["data_status"],
        "verification_status": state.get("verification_status", "NO_VERIFIED_STATE_AVAILABLE"),
        "answer": text,
        "current_best_estimate": current,
        "last_verified_value": verified,
        "latest_reference_observation": state.get("latest_reference_observation"),
        "latest_direct_altimetry": state.get("latest_direct_altimetry"),
        "source_freshness": state.get("source_freshness", []),
        "source_disagreement": state.get("source_disagreement"),
        "warnings": state.get("warnings", []),
        "boundary_candidate_status": state.get("boundary_candidate_status"),
        "datum_decision_status": state.get("datum_decision_status"),
        "remaining_scientific_decisions": state.get("remaining_scientific_decisions", []),
        "candidate_boundary_variants": state.get("candidate_boundary_variants", []),
        "boundary_discovery": state.get("boundary_discovery"),
    }


@router.get("/{asset_id}/scientific-inputs")
def get_reservoir_scientific_inputs(asset_id: str) -> dict:
    """Return governed local scientific-input status without calling external providers."""
    if asset_id.upper() != "GERD":
        raise HTTPException(404, f"scientific-input governance is not configured for {asset_id}")
    return {"reservoir_id": "GERD", **_gerd_scientific_input_overlay(asset_id)}


@router.get("/{asset_id}/state")
def get_reservoir_state(asset_id: str) -> dict:
    """Return current, verified, QC, revision, and freshness state."""
    return _state(asset_id)


@router.get("/{asset_id}/state/current")
def get_current_reservoir_state(asset_id: str) -> dict:
    state = _state(asset_id)
    return {
        "reservoir_id": state["reservoir_id"],
        "answer_generated_at": state["answer_generated_at"],
        "data_status": state["data_status"],
        "current_best_estimate": state["current_best_estimate"],
        "last_verified_value": state["last_verified_value"] if state["current_best_estimate"] is None else None,
    }


@router.get("/{asset_id}/state/verified")
def get_verified_reservoir_state(asset_id: str) -> dict:
    state = _state(asset_id)
    return {
        "reservoir_id": state["reservoir_id"],
        "answer_generated_at": state["answer_generated_at"],
        "last_verified_value": state["last_verified_value"],
    }


@router.get("/{asset_id}/state/evidence")
def get_reservoir_evidence(asset_id: str, limit: int = Query(100, ge=1, le=1000)) -> dict:
    conn = _connection()
    try:
        if not conn.execute("SELECT 1 FROM reservoir_assets WHERE id=?", (asset_id.upper(),)).fetchone():
            raise HTTPException(404, f"unknown reservoir {asset_id}")
        return {"reservoir_id": asset_id.upper(), "evidence": list_evidence(conn, asset_id.upper(), limit=limit)}
    finally:
        conn.close()


@router.get("/{asset_id}/state/revisions")
def get_reservoir_revisions(asset_id: str, limit: int = Query(100, ge=1, le=1000)) -> dict:
    conn = _connection()
    try:
        if not conn.execute("SELECT 1 FROM reservoir_assets WHERE id=?", (asset_id.upper(),)).fetchone():
            raise HTTPException(404, f"unknown reservoir {asset_id}")
        return {"reservoir_id": asset_id.upper(), "revisions": list_revisions(conn, asset_id.upper(), limit=limit)}
    finally:
        conn.close()


@router.get("/{asset_id}/state/sources")
def get_reservoir_sources(asset_id: str) -> dict:
    state = _state(asset_id)
    return {
        "reservoir_id": state["reservoir_id"],
        "source_freshness": state["source_freshness"],
        "source_disagreement": state["source_disagreement"],
    }


@router.get("/{asset_id}/state/answer")
def get_safe_reservoir_answer(asset_id: str) -> dict:
    """Render bounded prose exclusively from the structured state response."""
    return render_safe_answer(_state(asset_id))
