"""GERD controlled-shadow gates and datum-correction regression tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.analytics.reservoir_evidence_daily import AltimetryLedgerAdapter
from core.analytics.reservoir_state_v2 import (
    EvidenceCandidate,
    analytical_boundary_gate,
    append_revision,
    constraints_from_config,
    evaluate_candidate,
    insert_evidence,
    reconcile_reference_pending_datum,
)
from core.api.reservoir_state import render_safe_answer
from core.db.migrations import migrate_database


@pytest.fixture
def shadow_config() -> dict:
    return {
        "reservoirs": {
            "GERD": {
                "boundary_version": "query-aoi-v1",
                "boundary_checksum": "query-checksum",
                "boundary_authorization": "CONTROLLED_PILOT_QUERY_AOI",
                "analytical_boundary": {
                    "geometry_class": "QUERY_AOI",
                    "authorized_use": "SOURCE_CATALOG_QUERY_ONLY",
                    "visual_qc_record": None,
                },
                "constraint_version": "constraint-v1",
                "calibration_version": "calibration-v1",
                "hypsometry_version": "curve-v1",
                "vertical_datum": "GERD-TARGET",
                "datum_mapping": {
                    "source_datum": "PROVIDER_GEOID_UNSPECIFIED",
                    "target_datum": "GERD-TARGET",
                    "transformation_m": 0.0,
                    "transformation_version": None,
                    "transformation_uncertainty_m": None,
                    "approval_status": "REFERENCE_PENDING_DATUM_VALIDATION",
                },
                "physical_constraints": {
                    "approval_status": "PHYSICAL_CONSTRAINTS_PROVISIONAL",
                    "minimum_area_km2": 100,
                    "maximum_area_km2": 300,
                    "minimum_level_m": 100,
                    "maximum_level_m": 120,
                    "maximum_storage_km3": 3,
                    "minimum_valid_coverage": 0.5,
                },
                "change_rate_rules": {},
                "sensor_rules": {},
                "pilot_threshold_policy": {"status": "PROVISIONAL_THRESHOLD_POLICY"},
                "revision_policy": {},
            }
        }
    }


@pytest.fixture
def conn(tmp_path: Path):
    database = tmp_path / "observatory.sqlite"
    migrate_database(database, backup=False)
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute(
        """INSERT INTO reservoir_assets(id,name,fsl_m,dead_m,hypsometry_json,geom_wkt)
           VALUES('GERD','GERD',120,100,'{}','POLYGON EMPTY')"""
    )
    connection.execute(
        """INSERT INTO reservoir_source_freshness(
             reservoir_id,source_name,source_family,expected_cadence,expected_latency_days,
             freshness_status,pending_records,failed_records,details_json,updated_at)
           VALUES('GERD','dahiti','REFERENCE_ALTIMETRY','IRREGULAR',14,
                  'NO_NEW_OBSERVATION',0,0,'{}','2026-08-01T00:00:00Z')"""
    )
    yield connection
    connection.close()


def test_query_aoi_fails_analytical_boundary_gate(shadow_config):
    result = analytical_boundary_gate(shadow_config, "GERD")
    assert result["status"] == "SCIENTIFIC_DECISION_REQUIRED_ANALYTICAL_BOUNDARY"
    assert not result["eligible_for_imagery_publication"]


def test_query_aoi_imagery_is_ineligible_even_when_numbers_are_plausible(shadow_config):
    constraints = constraints_from_config(shadow_config, "GERD")
    candidate = EvidenceCandidate(
        "GERD",
        "SURFACE_AREA_REMOTE_SENSING",
        "sentinel1",
        "water_area_estimation",
        "S1",
        "v1",
        "2026-08-10T00:00:00Z",
        "2026-08-10T01:00:00Z",
        "v2",
        "constraint-v1",
        "hash",
        area_km2=200,
        valid_coverage=0.9,
        boundary_version="query-aoi-v1",
        boundary_checksum="query-checksum",
        metadata={"binary_mask_contract": {"dtype": "uint8", "valid_classes": [0, 1], "nodata": 255}},
    )
    qc = evaluate_candidate(candidate, constraints)
    assert "SCIENTIFIC_DECISION_REQUIRED_ANALYTICAL_BOUNDARY" in qc.reasons
    assert "PHYSICAL_CONSTRAINTS_PROVISIONAL" in qc.warnings
    assert "PROVISIONAL_THRESHOLD_POLICY" in qc.warnings
    assert not qc.eligible_for_current_state


def test_reference_adapter_preserves_provider_datum_instead_of_target(conn):
    conn.execute(
        """INSERT INTO insitu_stations(id,reservoir_id,vertical_ref,datum_offset_m,provider)
           VALUES('station','GERD','geoid',0,'DAHITI')"""
    )
    conn.execute(
        """INSERT INTO altimetry_observation_version(
             station_id,reservoir_id,observation_date,level_m,provider,provider_record_id,
             source_version,record_hash,revision_state,is_current)
           VALUES('station','GERD','2026-06-02',110,'DAHITI','record','v1','hash','final',1)"""
    )
    candidate = AltimetryLedgerAdapter("DAHITI", "dahiti").discover(conn, "GERD")[0]
    assert candidate.vertical_datum == "geoid"
    assert candidate.metadata["datum_validation_status"] == "REFERENCE_PENDING_DATUM_VALIDATION"


def test_dahiti_datum_correction_is_append_only_and_idempotent(conn, shadow_config):
    constraints = constraints_from_config(shadow_config, "GERD")
    original = EvidenceCandidate(
        "GERD",
        "REFERENCE_ALTIMETRY",
        "dahiti",
        "delayed_validation",
        "station:2026-06-02",
        "provider-v1",
        "2026-06-02T00:00:00Z",
        "2026-08-01T00:00:00Z",
        "old-v2",
        "constraint-v1",
        "source-hash",
        level_m=110,
        vertical_datum="GERD-TARGET",
        metadata={"provider_vertical_reference": "geoid"},
    )
    qc = evaluate_candidate(original, constraints)
    # The old materialization emulates the state being corrected.
    qc = type(qc)("PASS", (), (), False, True, None, None)
    evidence_id, _ = insert_evidence(conn, original, qc)
    old_revision, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="reference:2026-06-02T00:00:00Z",
        observation_time="2026-06-02T00:00:00Z",
        area_km2=None,
        level_m=110,
        storage_km3=None,
        scientific_status="VALIDATED_REFERENCE",
        revision_reason="old unvalidated interpretation",
        evidence_ids=[evidence_id],
        processing_version="old-v2",
        constraint_version="constraint-v1",
        hypsometry_version="curve-v1",
        calibration_version="calibration-v1",
    )
    assert conn.execute("SELECT revision_id FROM reservoir_last_verified_state").fetchone()[0] == old_revision
    first = reconcile_reference_pending_datum(
        conn,
        config=shadow_config,
        reservoir_id="GERD",
        source_name="dahiti",
        source_record_id="station:2026-06-02",
        processing_version="datum-audit-v1",
        pilot_run_id="pilot-1",
    )
    second = reconcile_reference_pending_datum(
        conn,
        config=shadow_config,
        reservoir_id="GERD",
        source_name="dahiti",
        source_record_id="station:2026-06-02",
        processing_version="datum-audit-v1",
        pilot_run_id="pilot-2",
    )
    assert first["evidence_inserted"] and first["revision_inserted"]
    assert not second["evidence_inserted"] and not second["revision_inserted"]
    assert not second["freshness_updated"]
    assert conn.execute("SELECT COUNT(*) FROM reservoir_last_verified_state").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM reservoir_evidence").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM reservoir_quantity_revision").fetchone()[0] == 2
    current = conn.execute(
        """SELECT scientific_status,revision_reason FROM reservoir_quantity_revision
           WHERE is_current_revision=1"""
    ).fetchone()
    assert current["scientific_status"] == "NO_VALID_CURRENT_ESTIMATE"
    assert "datum transformation" in current["revision_reason"]


def test_safe_answer_never_calls_pending_reference_verified():
    result = render_safe_answer(
        {
            "reservoir_id": "GERD",
            "data_status": "NO_VALID_CURRENT_ESTIMATE",
            "verification_status": "NO_VERIFIED_STATE_AVAILABLE",
            "current_best_estimate": None,
            "last_verified_value": None,
            "source_freshness": [{"source": "dahiti", "freshness_status": "DATUM_UNKNOWN"}],
            "source_disagreement": None,
            "warnings": [],
        }
    )
    assert result["verification_status"] == "NO_VERIFIED_STATE_AVAILABLE"
    assert "623.844" not in result["answer"]
    assert "No recent candidate passed" in result["answer"]


@pytest.mark.parametrize(
    ("current", "verified", "disagreement", "expected"),
    [
        (
            {
                "level_m": 631.9,
                "storage_km3": 60.0,
                "area_km2": 1200.0,
                "observation_time": "2026-08-10T00:00:00Z",
                "scientific_status": "PRELIMINARY_SINGLE_SENSOR",
                "source_ids": ["S1-A"],
                "age_hours": 24.0,
                "uncertainty": {"level_m": 1.0},
                "physical_qc": "PASS",
            },
            {"level_m": 631.3, "observation_time": "2026-08-06T00:00:00Z", "scientific_status": "ALTIMETRY_CONFIRMED"},
            None,
            "separate last independently verified",
        ),
        (
            None,
            {
                "level_m": 631.3,
                "observation_time": "2026-08-06T00:00:00Z",
                "scientific_status": "ALTIMETRY_CONFIRMED",
            },
            None,
            "last independently verified",
        ),
        (None, None, None, "No recent candidate passed"),
        (None, None, {"reason": "LEVEL_TOLERANCE_EXCEEDED"}, "No recent candidate passed"),
        (None, None, None, "quality controls"),
    ],
)
def test_natural_language_answer_scenarios(current, verified, disagreement, expected):
    result = render_safe_answer(
        {
            "reservoir_id": "GERD",
            "data_status": "AVAILABLE" if current else "NO_VALID_CURRENT_ESTIMATE",
            "verification_status": "AVAILABLE" if verified else "NO_VERIFIED_STATE_AVAILABLE",
            "current_best_estimate": current,
            "last_verified_value": verified,
            "source_freshness": [],
            "source_disagreement": disagreement,
            "warnings": ["REJECTED_PHYSICAL_CONSTRAINT"] if current is None else [],
        }
    )
    assert expected in result["answer"]
    assert "513.81" not in result["answer"]


def test_shadow_dashboard_omits_reservoir_answer_panel():
    page = (Path(__file__).parents[1] / "core" / "api" / "static" / "index.html").read_text(encoding="utf-8")
    assert "V2 SHADOW · V1 READS UNCHANGED" in page
    assert "V1 compatibility view · Hydraulic Ladder / Flow Cascade + Propagation Lag" in page
    assert "reservoir-answer-panel" not in page
    assert "revision-history" not in page
    assert "source-disagreement" not in page


def test_shadow_runner_does_not_enable_or_switch_production_reads():
    root = Path(__file__).parents[1]
    config = (root / "config" / "basin_kinematics_v2.yaml").read_text(encoding="utf-8")
    registry = (root / "config" / "update_registry.yaml").read_text(encoding="utf-8")
    script = (root / "scripts" / "run_gerd_basin_v2_shadow_pilot.py").read_text(encoding="utf-8")
    assert "switch_production_reads: false" in config
    assert "reservoir_evidence_daily:\n    enabled: false" in registry
    assert "CONTROLLED_PILOT_SHADOW" in script
    assert "UPDATE reservoir_kinematics" not in script
