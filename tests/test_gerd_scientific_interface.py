"""API and dashboard contracts for the governed GERD V2 discovery status."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException

from core.api import reservoir_state


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_scientific_inputs_api_summarizes_completed_convergence_stop(tmp_path, monkeypatch):
    governance = tmp_path / "gerd"
    config_path = tmp_path / "gerd_boundary_inputs.yaml"
    config_path.write_text(yaml.safe_dump({"discovery_aoi": {"maximum_iterations": 6}}), encoding="utf-8")
    discovery = {
        "status": "DISCOVERY_AOI_EXPANSION_REQUIRED",
        "approval_state": "CANDIDATE_PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "final_evaluated_bounds_wgs84": [34.2, 9.7, 36.15, 11.85],
        "requested_next_bounds_wgs84": None,
        "production_registry_modified": False,
        "failure": {
            "error": "DISCOVERY_AOI_CONVERGENCE_NOT_REACHED",
            "error_type": "DiscoveryAOIConvergenceError",
        },
        "iterations": [
            {
                "iteration": 5,
                "aoi_bounds_wgs84": [34.35, 9.7, 36.0, 11.7],
                "connected_water_area_km2": 1983.7728,
                "area_change_relative": 0.107561261,
                "edge_contact_pixels": {"north": 893, "east": 12, "south": 0, "west": 1103},
                "convergence": {
                    "converged": False,
                    "no_edge_contact": False,
                    "reason": "QUALIFIED_WATER_TOUCHES_DISCOVERY_AOI",
                    "relative_tolerance": 0.005,
                    "required_successive_stable_expansions": 2,
                    "successive_stable_expansions": 0,
                },
            },
            {
                "iteration": 6,
                "aoi_bounds_wgs84": [34.2, 9.7, 36.15, 11.85],
                "connected_water_area_km2": 2168.3934,
                "area_change_relative": 0.093065395,
                "edge_contact_pixels": {"north": 30, "east": 8, "south": 0, "west": 0},
                "convergence": {
                    "converged": False,
                    "no_edge_contact": False,
                    "reason": "QUALIFIED_WATER_TOUCHES_DISCOVERY_AOI",
                    "relative_tolerance": 0.005,
                    "required_successive_stable_expansions": 2,
                    "successive_stable_expansions": 0,
                },
            },
        ],
    }
    _write_json(governance / "boundary_discovery/discovery_aoi_manifest.json", discovery)
    manifest_dir = governance / "boundary_discovery/iteration_06/boundary_inputs/transfer_manifests"
    for product_id in ("dem", "sentinel1_frequency", "sentinel2_frequency"):
        _write_json(manifest_dir / f"{product_id}.json", {"status": "VALIDATED"})
    _write_json(governance / "boundary_qc/boundary_qc_manifest.json", {"status": "INPUTS_NOT_READY"})
    _write_json(governance / "vertical_datum_audit.json", {"status": "REFERENCE_PENDING_DATUM_VALIDATION"})
    (governance / "gerd_v2_scientific_approval_package.yaml").write_text(
        yaml.safe_dump({"package_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW"}), encoding="utf-8"
    )
    monkeypatch.setattr(reservoir_state, "GERD_GOVERNANCE", governance)
    monkeypatch.setattr(reservoir_state, "GERD_BOUNDARY_CONFIG", config_path)

    payload = reservoir_state.get_reservoir_scientific_inputs("gerd")
    summary = payload["boundary_discovery"]

    assert payload["reservoir_id"] == "GERD"
    assert summary["phase_state"] == "COMPLETED_SCIENTIFIC_STOP"
    assert summary["evaluations_completed"] == 2
    assert summary["expansions_completed"] == 6
    assert summary["maximum_expansions"] == 6
    assert summary["connected_water_area_km2"] == pytest.approx(2168.3934)
    assert summary["area_change_relative"] == pytest.approx(0.093065395)
    assert summary["area_stability_relative_tolerance"] == pytest.approx(0.005)
    assert summary["edge_contact_pixels"] == {"north": 30, "east": 8, "south": 0, "west": 0}
    assert summary["edge_contact_total"] == 38
    assert summary["input_products"]["validated"] == 3
    assert summary["input_products"]["all_validated"] is True
    assert summary["production_registry_modified"] is False
    assert summary["last_updated_at"].endswith("Z")


def test_scientific_inputs_endpoint_is_gerd_only():
    with pytest.raises(HTTPException) as exc_info:
        reservoir_state.get_reservoir_scientific_inputs("ROSEIRES")
    assert exc_info.value.status_code == 404


def test_dashboard_omits_governed_discovery_panel():
    page = (Path(__file__).resolve().parents[1] / "core/api/static/index.html").read_text(encoding="utf-8")

    assert "gerd-discovery-panel" not in page
    assert "Selected-reservoir scientific readiness" not in page
    assert "/scientific-inputs" not in page
    assert "BOUNDARY INPUTS BLOCKED" not in page
    assert "V1 compatibility view" in page
