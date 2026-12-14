#!/usr/bin/env python3
"""Build the consolidated, non-approving GERD V2 scientific decision package."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(value, encoding="utf-8")
    partial.replace(path)


def _atomic_yaml(path: Path, value: Any) -> None:
    _atomic_text(path, yaml.safe_dump(value, sort_keys=False, allow_unicode=True))


def build_package(output_directory: Path = OUTPUT) -> dict[str, Any]:
    audit = _read_json(output_directory / "vertical_datum_audit.json")
    boundary_inputs = _read_json(output_directory / "boundary_inputs/boundary_inputs_manifest.json")
    boundary = _read_json(output_directory / "boundary_qc/boundary_qc_manifest.json")
    discovery = _read_json(output_directory / "boundary_discovery/discovery_aoi_manifest.json")
    threshold = _read_json(output_directory / "threshold_evidence_report.json")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    transformations = [
        {
            "source": "official_design_full_supply_level",
            "source_datum": "UNKNOWN_DOCUMENTARY_REFERENCE_PENDING",
            "target_datum_option": "EGM2008_ORTHOMETRIC_EPSG3855",
            "method_or_grid": None,
            "uncertainty_m": None,
            "evidence_status": "SOURCE_DATUM_REQUIRED",
            "eligible": False,
        },
        {
            "source": "DAHITI_27208",
            "source_datum": "DAHITI_PROVIDER_SPECIFIC_REFERENCE_27208",
            "target_datum_option": "EGM2008_ORTHOMETRIC_EPSG3855",
            "method_or_grid": None,
            "uncertainty_m": None,
            "evidence_status": "DAHITI_PROVIDER_DATUM_CONFIRMATION_REQUIRED",
            "eligible": False,
        },
        {
            "source": "ATL13_V007_ht_ortho",
            "source_datum": "EGM2008_MEAN_TIDE",
            "target_datum_option": "EGM2008_ORTHOMETRIC_EPSG3855",
            "method_or_grid": "EXACT_REALIZATION_AND_TIDE_SYSTEM_REVIEW_REQUIRED",
            "uncertainty_m": None,
            "evidence_status": "PENDING_SCIENTIFIC_APPROVAL",
            "eligible": False,
        },
        {
            "source": "ATL13_V007_ht_water_surf",
            "source_datum": "WGS84_ELLIPSOID",
            "target_datum_option": "EGM2008_ORTHOMETRIC_EPSG3855",
            "method_or_grid": "EGM2008_GEOID_MODEL_VERSION_REQUIRED",
            "uncertainty_m": None,
            "evidence_status": "TRANSFORMATION_SPECIFICATION_REQUIRED",
            "eligible": False,
        },
        {
            "source": "SWOT_LAKESP_D_wse",
            "source_datum": "WGS84_ELLIPSOID_PROVIDER_CORRECTED",
            "target_datum_option": "EGM2008_ORTHOMETRIC_EPSG3855",
            "method_or_grid": "MISSION_CORRECTION_AND_GEOID_AUDIT_REQUIRED",
            "uncertainty_m": None,
            "evidence_status": "TRANSFORMATION_SPECIFICATION_REQUIRED",
            "eligible": False,
        },
    ]
    transform_path = output_directory / "datum_transformation_candidates.csv"
    transform_path.parent.mkdir(parents=True, exist_ok=True)
    partial = transform_path.with_suffix(".csv.partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(transformations[0]))
        writer.writeheader()
        writer.writerows(transformations)
    partial.replace(transform_path)

    target_template = {
        "decision_version": "gerd-target-datum-decision-v1",
        "reservoir_id": "GERD",
        "approval_state": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "selected_target_datum_id": None,
        "datum_type": None,
        "reference_ellipsoid": None,
        "geoid_model": None,
        "vertical_crs": None,
        "tide_system": None,
        "transformation_method": None,
        "grid_or_model_version": None,
        "valid_area": None,
        "uncertainty_m": None,
        "approved_transformations": [],
        "approved_by": None,
        "approved_at": None,
        "comments": None,
    }
    target_path = output_directory / "target_datum_decision.template.yaml"
    _atomic_yaml(target_path, target_template)
    target_md = f"""# GERD V2 target vertical datum decision

Generated: {generated}

No production datum is selected by this package. Until the template is reviewed and approved,
DAHITI, ATL13, SWOT, the 640 m design level, and Copernicus DEM elevations cannot be fused.

## Evidence status

- Official 640 m design level: documentary vertical reference not attached.
- Copernicus DEM GLO-30 2024_1: EGM2008 orthometric heights, EPSG:3855.
- DAHITI target 27208: exact provider reference and harmonization uncertainty unconfirmed.
- ATL13 V7 `ht_ortho`: EGM2008 orthometric; realization/tide compatibility requires review.
- ATL13 V7 `ht_water_surf`: WGS84 ellipsoidal.
- SWOT LakeSP D WSE: provider-corrected WGS84 ellipsoidal reference; mission corrections require audit.

## Candidate option for review

EGM2008 orthometric height is a practical candidate because it matches the Copernicus DEM native
vertical CRS and ATL13 provides an EGM2008 orthometric field. This is not an approval: the official
design-level reference, exact EGM2008 realization/tide conventions, grids, and uncertainties must be
documented first.

See `datum_transformation_candidates.csv` and `target_datum_decision.template.yaml`.
"""
    target_md_path = output_directory / "target_datum_decision.md"
    _atomic_text(target_md_path, target_md)

    working_datum_candidates = {
        "package_version": "gerd-v2-shadow-working-datum-candidates-v1",
        "approval_scope": "SHADOW_ANALYSIS_ONLY",
        "production_approval_implied": False,
        "design_level_terrain_approval_implied": False,
        "candidates": [
            {
                "candidate_id": "EGM2008_ORTHOMETRIC_MEAN_TIDE_SHADOW",
                "datum_type": "ORTHOMETRIC",
                "reference_ellipsoid": "WGS84",
                "geoid_model": "EGM2008",
                "tide_system": "MEAN_TIDE",
                "compatible_sources": ["Copernicus DEM GLO-30", "ATL13 V007 ht_ortho candidate"],
                "incompatible_or_pending_sources": [
                    "DAHITI 27208 exact datum unknown",
                    "SWOT LakeSP D WGS84 provider-corrected ellipsoidal WSE",
                    "official GERD 640 m design datum undocumented",
                ],
                "required_transformations": [
                    "exact EGM2008 realization/tide audit for ATL13",
                    "mission-corrected WGS84 ellipsoid to approved EGM2008 realization for SWOT",
                ],
                "uncertainty_m": None,
                "dahiti_eligibility": False,
                "atl13_eligibility": False,
                "future_swot_eligibility": False,
                "design_level_use": False,
                "decision": "PENDING",
            },
            {
                "candidate_id": "WGS84_ELLIPSOIDAL_SHADOW",
                "datum_type": "ELLIPSOIDAL",
                "reference_ellipsoid": "WGS84",
                "geoid_model": None,
                "tide_system": "PROVIDER_SPECIFIC_REVIEW_REQUIRED",
                "compatible_sources": ["ATL13 V007 ht_water_surf", "SWOT LakeSP D candidate"],
                "incompatible_or_pending_sources": [
                    "Copernicus DEM GLO-30 EGM2008 orthometric elevation",
                    "DAHITI 27208 exact datum unknown",
                    "official GERD 640 m design datum undocumented",
                ],
                "required_transformations": ["EGM2008 grid/realization for DEM comparisons"],
                "uncertainty_m": None,
                "dahiti_eligibility": False,
                "atl13_eligibility": False,
                "future_swot_eligibility": False,
                "design_level_use": False,
                "decision": "PENDING",
            },
            {
                "candidate_id": "PROVIDER_SPECIFIC_PENDING_TRANSFORMATION",
                "datum_type": "PROVIDER_SPECIFIC",
                "reference_ellipsoid": None,
                "geoid_model": None,
                "tide_system": "UNKNOWN",
                "compatible_sources": [],
                "incompatible_or_pending_sources": ["DAHITI", "ATL13", "SWOT", "DEM", "design level"],
                "required_transformations": ["provider datum confirmation and governed transformation"],
                "uncertainty_m": None,
                "dahiti_eligibility": False,
                "atl13_eligibility": False,
                "future_swot_eligibility": False,
                "design_level_use": False,
                "decision": "PENDING",
            },
        ],
        "selected_candidate": None,
        "decision": "PENDING",
        "approved_by": None,
        "approved_at": None,
    }
    working_datum_path = output_directory / "shadow_working_datum_candidates.yaml"
    _atomic_yaml(working_datum_path, working_datum_candidates)

    consolidated = {
        "package_version": "gerd-v2-consolidated-scientific-decisions-v1",
        "generated_at": generated,
        "reservoir_id": "GERD",
        "package_status": "HUMAN_SCIENTIFIC_DECISIONS_REQUIRED",
        "activation_authorized": False,
        "controlled_shadow_rerun_authorized": False,
        "production_reads_authorized": False,
        "reservoir_evidence_daily_authorized": False,
        "decisions": {
            "analytical_boundary": {
                "candidate_variants": boundary.get("candidate_variants") or [],
                "candidate_path": boundary.get("boundary_path"),
                "geometry_checksum": boundary.get("geometry_checksum"),
                "decision": None,
                "approved_for_imagery_area": False,
                "reviewer": None,
                "approved_at": None,
            },
            "dam_cut_line": {
                "candidate": boundary_inputs.get("dam_cut_line"),
                "decision": None,
                "reviewer": None,
            },
            "upstream_seed": {
                "candidate": boundary_inputs.get("upstream_seed"),
                "selected_candidate_rank": None,
                "decision": None,
                "reviewer": None,
            },
            "discovery_aoi": {
                "version": discovery.get("discovery_version"),
                "bounds": discovery.get("final_evaluated_bounds_wgs84"),
                "convergence_result": discovery.get("convergence"),
                "decision": "PENDING",
                "reviewer": None,
            },
            "reservoir_phase_dates": {
                "construction_pre_impoundment": {"valid_from": None, "valid_to": None},
                "initial_filling": {"valid_from": None, "valid_to": None},
                "staged_filling": {"valid_from": None, "valid_to": None},
                "operational": {"valid_from": None, "valid_to": None},
                "approval_state": "PENDING",
            },
            "constraint_sources_and_approval": {
                "design_metadata_document": None,
                "reviewer": None,
                "approval_state": "PENDING_DOCUMENT_ATTACHMENT_AND_REVIEW",
            },
            "target_vertical_datum": target_template,
            "shadow_working_datum": working_datum_candidates,
            "dahiti_transformation_id": None,
            "atl13_transformations": [],
            "swot_gerd_identifier": None,
            "thresholds": {
                "minimum_valid_coverage": None,
                "sensor_collapse_threshold": None,
                "source_disagreement_tolerance": None,
                "material_area_revision": None,
                "material_level_revision": None,
                "material_storage_revision": None,
                "altimetry_confirmation_tolerance": None,
                "reference_validation_tolerance": None,
                "maximum_temporal_separation": None,
                "rate_of_change_warning": None,
                "rate_of_change_rejection": None,
            },
            "calibration_promotion": {
                "minimum_pair_count": None,
                "maximum_rmse_m": None,
                "maximum_absolute_bias_m": None,
                "holdout_policy": None,
                "approval_state": "PENDING",
            },
        },
        "evidence": {
            "vertical_datum_audit_status": audit.get("status"),
            "boundary_input_status": boundary_inputs.get("status"),
            "boundary_candidate_status": boundary.get("status"),
            "threshold_status": threshold.get("status"),
        },
    }
    consolidated_path = output_directory / "gerd_scientific_approval_package.template.yaml"
    _atomic_yaml(consolidated_path, consolidated)
    governed_approval = {
        "package_version": "gerd-v2-scientific-approval-package-v1",
        "reservoir_id": "GERD",
        "package_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "production_activation_authorized": False,
        "controlled_shadow_rerun_authorized": False,
        "boundary": {
            "selected_candidate": None,
            "geometry_checksum": None,
            "approval_scope": None,
            "valid_from": None,
            "uncertainty_acceptance": None,
            "decision": "PENDING",
        },
        "dam_cut_line": {
            "selected_geometry": (boundary_inputs.get("dam_cut_line") or {}).get("path"),
            "checksum": (boundary_inputs.get("dam_cut_line") or {}).get("sha256"),
            "decision": "PENDING",
        },
        "upstream_seed": {
            "selected_candidate": None,
            "coordinates": None,
            "decision": "PENDING",
        },
        "discovery_aoi": {
            "bounds": discovery.get("final_evaluated_bounds_wgs84"),
            "convergence_result": discovery.get("convergence"),
            "decision": "PENDING",
        },
        "working_datum": {
            "target_datum": None,
            "scope": "SHADOW_ANALYSIS_ONLY",
            "transformation_versions": [],
            "uncertainty": None,
            "decision": "PENDING",
        },
        "dahiti": {
            "datum_mapping": None,
            "lineage_policy": None,
            "eligibility": False,
            "decision": "PENDING",
        },
        "icesat2": {
            "selected_height_field": None,
            "datum_mapping": None,
            "qc_policy": None,
            "eligibility": False,
            "decision": "PENDING",
        },
        "swot": {
            "prior_lake_id": None,
            "association_policy": None,
            "datum_mapping": None,
            "eligibility": False,
            "decision": "PENDING",
        },
        "phases": {
            name: {"valid_from": None, "valid_to": None, "decision": "PENDING"}
            for name in (
                "construction_pre_impoundment",
                "initial_filling",
                "staged_filling",
                "operational",
            )
        },
        "constraints": {
            name: {"selected_version": None, "decision": "PENDING"}
            for name in ("design", "operational", "calibrated_domain", "empirical_qc")
        },
        "thresholds": {
            name: {"value": None, "unit": None, "decision": "PENDING"}
            for name in (
                "minimum_valid_coverage",
                "sensor_collapse",
                "area_revision",
                "level_revision",
                "storage_revision",
                "source_disagreement",
                "altimetry_confirmation",
                "reference_validation",
                "temporal_separation",
                "calibration_promotion",
            )
        },
    }
    governed_approval_path = output_directory / "gerd_v2_scientific_approval_package.yaml"
    _atomic_yaml(governed_approval_path, governed_approval)
    report = {
        "status": "HUMAN_SCIENTIFIC_DECISIONS_REQUIRED",
        "target_datum_markdown": str(target_md_path.resolve()),
        "target_datum_template": str(target_path.resolve()),
        "transformation_candidates": str(transform_path.resolve()),
        "consolidated_decision_package": str(consolidated_path.resolve()),
        "governed_approval_package": str(governed_approval_path.resolve()),
        "working_datum_candidates": str(working_datum_path.resolve()),
        "activation_authorized": False,
        "controlled_shadow_rerun_authorized": False,
    }
    report_path = output_directory / "scientific_decision_package_manifest.json"
    _atomic_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    return {**report, "manifest_path": str(report_path.resolve())}


def main() -> int:
    print(json.dumps(build_package(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
