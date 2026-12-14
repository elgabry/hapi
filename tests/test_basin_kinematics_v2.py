"""Physics, revision, fast-answer, and controlled-rollout regression coverage."""

from __future__ import annotations

import socket
import sqlite3
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.analytics.reservoir_evidence_daily import AltimetryLedgerAdapter, harvest_evidence
from core.analytics.reservoir_state_v2 import (
    EvidenceCandidate,
    HypsometryPoint,
    PhysicalConstraints,
    ReservoirStateError,
    append_revision,
    assess_calibration_candidate,
    create_calibration_pair,
    derive_level_storage,
    determine_scientific_status,
    evaluate_candidate,
    fast_answer,
    insert_evidence,
    link_verification,
    revision_lookback_start,
    validate_hypsometry,
)
from core.db.migrations import CURRENT_SCHEMA_VERSION, migrate_database


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "observatory.sqlite"
    migrate_database(path, backup=False)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """INSERT INTO reservoir_assets(id,name,fsl_m,dead_m,hypsometry_json,geom_wkt)
               VALUES('GERD','GERD',120,100,'{}','POLYGON EMPTY')"""
        )
        conn.executemany(
            "INSERT INTO hypsometry_curve VALUES('GERD','curve-v1',?,?,?,NULL)",
            [(100.0, 100.0, 1.0), (110.0, 200.0, 2.0), (120.0, 300.0, 3.0)],
        )
    return path


@pytest.fixture
def conn(database: Path):
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    yield connection
    connection.close()


@pytest.fixture
def constraints() -> PhysicalConstraints:
    return PhysicalConstraints(
        reservoir_id="GERD",
        constraint_version="constraints-v1",
        boundary_version="boundary-v1",
        boundary_checksum="abc123",
        minimum_area_km2=100,
        maximum_area_km2=300,
        minimum_level_m=100,
        maximum_level_m=120,
        maximum_storage_km3=3,
        minimum_valid_coverage=0.5,
        vertical_datum="DATUM-A",
        dead_storage_level_m=100,
        maximum_operating_level_m=120,
        maximum_level_rise_m_per_day=1.3,
        maximum_level_fall_m_per_day=0.15,
        collapse_previous_area_ratio=0.6,
    )


@pytest.fixture
def curve() -> list[HypsometryPoint]:
    return [
        HypsometryPoint(100, 100, 1),
        HypsometryPoint(110, 200, 2),
        HypsometryPoint(120, 300, 3),
    ]


def imagery(**overrides) -> EvidenceCandidate:
    values = dict(
        reservoir_id="GERD",
        source_family="SURFACE_AREA_REMOTE_SENSING",
        source_name="sentinel1",
        source_role="water_area_estimation",
        source_record_id="S1-A",
        provider_version="provider-v1",
        acquisition_time="2026-08-10T00:00:00Z",
        processing_time="2026-08-10T01:00:00Z",
        processing_version="engine-v2",
        constraint_version="constraints-v1",
        source_hash="hash-s1-a",
        area_km2=200.0,
        valid_coverage=0.9,
        boundary_version="boundary-v1",
        boundary_checksum="abc123",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
        metadata={"binary_mask_contract": {"dtype": "uint8", "valid_classes": [0, 1], "nodata": 255}},
    )
    values.update(overrides)
    return EvidenceCandidate(**values)


def altimetry(source_name="swot", family="DIRECT_SATELLITE_ALTIMETRY", **overrides) -> EvidenceCandidate:
    values = dict(
        reservoir_id="GERD",
        source_family=family,
        source_name=source_name,
        source_role="independent_level_observation",
        source_record_id=f"{source_name}-A",
        provider_version="provider-v1",
        acquisition_time="2026-08-09T00:00:00Z",
        processing_time="2026-08-10T01:00:00Z",
        processing_version="engine-v2",
        constraint_version="constraints-v1",
        source_hash=f"hash-{source_name}-a",
        level_m=110.0,
        level_uncertainty_m=0.1,
        vertical_datum="DATUM-A",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
        metadata={},
    )
    values.update(overrides)
    return EvidenceCandidate(**values)


def insert_valid(conn, candidate, constraints, curve=None):
    qc = evaluate_candidate(candidate, constraints, curve=curve)
    assert qc.qc_state in {"PASS", "SOFT_PLAUSIBILITY_WARNING"}
    evidence_id, inserted = insert_evidence(conn, candidate, qc)
    assert inserted
    return evidence_id, qc


def test_current_schema_is_additive(database):
    with sqlite3.connect(database) as check:
        assert check.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION == 19
        assert check.execute("SELECT COUNT(*) FROM reservoir_kinematics").fetchone()[0] == 0
        assert check.execute("SELECT COUNT(*) FROM reservoir_evidence").fetchone()[0] == 0


def test_area_to_level_storage_never_extrapolates(curve):
    assert derive_level_storage(150, curve) == (105.0, 1.5)
    with pytest.raises(ReservoirStateError, match="OUTSIDE_CALIBRATED"):
        derive_level_storage(99, curve)


def test_hypsometry_monotonicity_failure():
    bad = [HypsometryPoint(100, 100, 1), HypsometryPoint(110, 90, 2)]
    with pytest.raises(ReservoirStateError, match="monotonicity"):
        validate_hypsometry(bad)


def test_preliminary_single_sensor_publication():
    status, disagreement = determine_scientific_status(
        [{"source_family": "SURFACE_AREA_REMOTE_SENSING", "source_name": "sentinel1", "qc_state": "PASS"}],
        level_tolerance_m=1,
    )
    assert (status, disagreement) == ("PRELIMINARY_SINGLE_SENSOR", None)


def test_same_sensor_scenes_are_not_independent_fusion():
    evidence = [
        {"source_family": "SURFACE_AREA_REMOTE_SENSING", "source_name": "sentinel1", "qc_state": "PASS"},
        {"source_family": "SURFACE_AREA_REMOTE_SENSING", "source_name": "sentinel1", "qc_state": "PASS"},
    ]
    assert determine_scientific_status(evidence, level_tolerance_m=1)[0] == "PRELIMINARY_SINGLE_SENSOR"


def test_preliminary_satellite_fusion_publication():
    evidence = [
        {"source_family": "SURFACE_AREA_REMOTE_SENSING", "source_name": "sentinel1", "qc_state": "PASS"},
        {"source_family": "SURFACE_AREA_REMOTE_SENSING", "source_name": "sentinel2", "qc_state": "PASS"},
    ]
    assert determine_scientific_status(evidence, level_tolerance_m=1)[0] == "PRELIMINARY_SATELLITE_FUSION"


def test_altimetry_confirmed_status_upgrade():
    evidence = [
        {"source_family": "SURFACE_AREA_REMOTE_SENSING", "source_name": "sentinel1", "qc_state": "PASS"},
        {"source_family": "DIRECT_SATELLITE_ALTIMETRY", "source_name": "swot", "qc_state": "PASS"},
    ]
    assert determine_scientific_status(evidence, level_tolerance_m=1)[0] == "ALTIMETRY_CONFIRMED"


def test_validated_reference_status_upgrade():
    evidence = [
        {"source_family": "SURFACE_AREA_REMOTE_SENSING", "source_name": "sentinel1", "qc_state": "PASS"},
        {"source_family": "REFERENCE_ALTIMETRY", "source_name": "dahiti", "qc_state": "PASS"},
    ]
    assert determine_scientific_status(evidence, level_tolerance_m=1)[0] == "VALIDATED_REFERENCE"


def test_source_disagreement_does_not_force_average():
    evidence = [
        {
            "source_family": "SURFACE_AREA_REMOTE_SENSING",
            "source_name": "sentinel1",
            "qc_state": "PASS",
            "level_m": 110,
        },
        {"source_family": "DIRECT_SATELLITE_ALTIMETRY", "source_name": "swot", "qc_state": "PASS", "level_m": 115},
    ]
    status, disagreement = determine_scientific_status(evidence, level_tolerance_m=1)
    assert status == "SOURCE_DISAGREEMENT"
    assert disagreement["measurements"] == [
        {"source": "sentinel1", "level_m": 110},
        {"source": "swot", "level_m": 115},
    ]


def test_hard_level_bound_rejection(constraints):
    qc = evaluate_candidate(altimetry(level_m=121), constraints)
    assert "LEVEL_OUT_OF_RANGE" in qc.reasons
    assert not qc.eligible_for_verification


def test_hard_storage_bound_rejection(constraints, curve):
    qc = evaluate_candidate(imagery(storage_km3=4), constraints, curve=curve)
    assert "PHYSICAL_CAPACITY_EXCEEDED" in qc.reasons


def test_negative_storage_rejection(constraints):
    qc = evaluate_candidate(altimetry(storage_km3=-1), constraints)
    assert "NEGATIVE_STORAGE" in qc.reasons


def test_hypsometry_domain_rejection(constraints, curve):
    qc = evaluate_candidate(imagery(area_km2=50), constraints, curve=curve)
    assert "OUTSIDE_CALIBRATED_HYPSOMETRY_DOMAIN" in qc.reasons


def test_datum_mismatch_rejection(constraints):
    qc = evaluate_candidate(altimetry(vertical_datum="DATUM-B"), constraints)
    assert qc.qc_state == "REJECTED_PHYSICAL_CONSTRAINT"
    assert "DATUM_INCOMPATIBLE" in qc.reasons


def test_unknown_datum_cannot_verify(constraints):
    qc = evaluate_candidate(altimetry(vertical_datum=None), constraints)
    assert "DATUM_UNKNOWN" in qc.reasons
    assert not qc.eligible_for_verification


def test_sensor_collapse_rejection(constraints, curve):
    prior = imagery(area_km2=200, acquisition_time="2026-07-10T00:00:00Z")
    qc = evaluate_candidate(imagery(area_km2=110), constraints, curve=curve, previous=prior)
    assert qc.qc_state == "REJECTED_SENSOR_COLLAPSE"
    assert "SENSOR_COLLAPSE" in qc.reasons


def test_gerd_pathological_33_54_case_is_rejected():
    config_constraints = PhysicalConstraints(
        "GERD",
        "v1",
        "b",
        "checksum",
        538.33,
        1396.41,
        590,
        640,
        74,
        0.5,
        "DAHITI",
        maximum_operating_level_m=640,
        collapse_previous_area_ratio=0.6,
    )
    curve = [HypsometryPoint(590, 538.33, 20.4099), HypsometryPoint(640, 1396.41, 74)]
    prior = imagery(
        area_km2=1168.0083,
        level_m=625.0712,
        storage_km3=53.3336,
        boundary_version="b",
        boundary_checksum="checksum",
        acquisition_time="2026-06-15T00:00:00Z",
    )
    bad = imagery(
        area_km2=33.5398,
        level_m=513.8097,
        storage_km3=0.3282,
        valid_coverage=0.0,
        boundary_version="b",
        boundary_checksum="checksum",
        acquisition_time="2026-07-15T00:00:00Z",
    )
    qc = evaluate_candidate(bad, config_constraints, curve=curve, previous=prior)
    assert {"SENSOR_COLLAPSE", "AREA_OUTLIER", "PHYSICAL_RANGE_FAILURE", "INSUFFICIENT_VALID_COVERAGE"} <= set(
        qc.reasons
    )
    assert not qc.eligible_for_current_state


def test_valid_zero_nodata_binary_contract(constraints, curve):
    qc = evaluate_candidate(imagery(), constraints, curve=curve)
    assert "AMBIGUOUS_NODATA_OR_BINARY_CONTRACT" not in qc.reasons
    assert qc.qc_state == "PASS"


def test_ambiguous_binary_nodata_is_rejected(constraints, curve):
    candidate = imagery(metadata={"binary_mask_contract": {"dtype": "uint8", "valid_classes": [0, 1], "nodata": 0}})
    qc = evaluate_candidate(candidate, constraints, curve=curve)
    assert "AMBIGUOUS_NODATA_OR_BINARY_CONTRACT" in qc.reasons


def test_missing_coverage_is_hard_failure(constraints, curve):
    qc = evaluate_candidate(imagery(valid_coverage=None), constraints, curve=curve)
    assert "MISSING_VALID_COVERAGE" in qc.reasons


def test_scene_edge_and_sensor_artifact_flags_fail_closed(constraints, curve):
    candidate = imagery(
        metadata={
            "binary_mask_contract": {"dtype": "uint8", "valid_classes": [0, 1], "nodata": 255},
            "scene_edge_clipping": True,
            "sar_edge_artifact": True,
        }
    )
    qc = evaluate_candidate(candidate, constraints, curve=curve)
    assert {"SCENE_EDGE_CLIPPING", "SAR_EDGE_ARTIFACT"} <= set(qc.reasons)
    assert not qc.eligible_for_current_state


def test_revision_is_append_only_and_original_preserved(conn, constraints, curve):
    first_id, qc = insert_valid(conn, imagery(), constraints, curve)
    revision1, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="2026-08-10",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=qc.derived_level_m,
        storage_km3=qc.derived_storage_km3,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="initial S1",
        evidence_ids=[first_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    second = imagery(source_name="sentinel2", source_record_id="S2-A", source_hash="hash-s2-a", area_km2=210)
    second_id, second_qc = insert_valid(conn, second, constraints, curve)
    revision2, created = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="2026-08-10",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=210,
        level_m=second_qc.derived_level_m,
        storage_km3=second_qc.derived_storage_km3,
        scientific_status="PRELIMINARY_SATELLITE_FUSION",
        revision_reason="new independent optical evidence",
        evidence_ids=[first_id, second_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
        revision_policy={"area_material_change_percent": 1},
    )
    assert created and revision2 != revision1
    rows = conn.execute(
        "SELECT revision_number,is_current_revision,area_km2 FROM reservoir_quantity_revision ORDER BY revision_number"
    ).fetchall()
    assert [tuple(row) for row in rows] == [(1, 0, 200.0), (2, 1, 210.0)]


def test_status_upgrade_without_value_revision(conn, constraints, curve):
    image_id, qc = insert_valid(conn, imagery(), constraints, curve)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=qc.derived_level_m,
        storage_km3=qc.derived_storage_km3,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="initial",
        evidence_ids=[image_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    direct_id, _ = insert_valid(conn, altimetry(), constraints)
    revision, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=qc.derived_level_m,
        storage_km3=qc.derived_storage_km3,
        scientific_status="ALTIMETRY_CONFIRMED",
        revision_reason="delayed SWOT confirmation",
        evidence_ids=[image_id, direct_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    row = conn.execute(
        "SELECT revision_action,material_change FROM reservoir_quantity_revision WHERE revision_id=?", (revision,)
    ).fetchone()
    assert tuple(row) == ("STATUS_UPGRADE_ONLY", 0)


def test_delayed_dahiti_evidence_revises_earlier_state(conn, constraints, curve):
    image_id, qc = insert_valid(conn, imagery(), constraints, curve)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=105,
        storage_km3=1.5,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="initial",
        evidence_ids=[image_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    reference_id, _ = insert_valid(conn, altimetry("dahiti", "REFERENCE_ALTIMETRY", level_m=106), constraints)
    revision, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=210,
        level_m=106,
        storage_km3=1.6,
        scientific_status="VALIDATED_REFERENCE",
        revision_reason="delayed DAHITI evidence",
        evidence_ids=[image_id, reference_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
        revision_policy={"level_material_change_m": 0.5},
    )
    assert (
        conn.execute(
            "SELECT revision_action FROM reservoir_quantity_revision WHERE revision_id=?", (revision,)
        ).fetchone()[0]
        == "VALUE_REVISED"
    )


def test_calibration_model_update_action(conn, constraints, curve):
    evidence_id, _ = insert_valid(conn, imagery(), constraints, curve)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=110,
        storage_km3=2,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="initial",
        evidence_ids=[evidence_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    revised, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=110.2,
        storage_km3=2.1,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="promoted calibration",
        evidence_ids=[evidence_id],
        processing_version="v2-cal2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v2",
        revision_action="CALIBRATION_MODEL_UPDATE",
    )
    assert (
        conn.execute(
            "SELECT revision_action FROM reservoir_quantity_revision WHERE revision_id=?", (revised,)
        ).fetchone()[0]
        == "CALIBRATION_MODEL_UPDATE"
    )


def test_material_change_threshold(conn, constraints, curve):
    evidence_id, _ = insert_valid(conn, imagery(), constraints, curve)
    first, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=110,
        storage_km3=2,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="initial",
        evidence_ids=[evidence_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    revised_candidate = imagery(provider_version="provider-v2", source_hash="hash-v2")
    revised_id, _ = insert_valid(conn, revised_candidate, constraints, curve)
    second, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200.5,
        level_m=110.1,
        storage_km3=2.001,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="minor provider revision",
        evidence_ids=[revised_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
        revision_policy={
            "level_material_change_m": 0.5,
            "storage_material_change_percent": 1,
            "area_material_change_percent": 1,
        },
    )
    assert first != second
    assert (
        conn.execute(
            "SELECT material_change FROM reservoir_quantity_revision WHERE revision_id=?", (second,)
        ).fetchone()[0]
        == 0
    )


def test_idempotent_evidence_and_revision(conn, constraints, curve):
    candidate = imagery()
    qc = evaluate_candidate(candidate, constraints, curve=curve)
    evidence_id, inserted = insert_evidence(conn, candidate, qc)
    same_id, inserted_again = insert_evidence(conn, candidate, qc)
    assert (same_id, inserted_again) == (evidence_id, False)
    kwargs = dict(
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=110,
        storage_km3=2,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="initial",
        evidence_ids=[evidence_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    revision, created = append_revision(conn, **kwargs)
    same_revision, created_again = append_revision(conn, **kwargs)
    assert (same_revision, created_again) == (revision, False)


def test_same_provider_identity_changed_content_is_rejected(conn, constraints, curve):
    candidate = imagery()
    insert_valid(conn, candidate, constraints, curve)
    changed = imagery(source_hash="different")
    with pytest.raises(ReservoirStateError, match="provider_version"):
        insert_evidence(conn, changed, evaluate_candidate(changed, constraints, curve=curve))


def test_no_valid_current_estimate_retains_last_verified(conn, constraints):
    reference_id, _ = insert_valid(conn, altimetry("dahiti", "REFERENCE_ALTIMETRY"), constraints)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="verified",
        observation_time="2026-08-09T00:00:00Z",
        area_km2=None,
        level_m=110,
        storage_km3=None,
        scientific_status="VALIDATED_REFERENCE",
        revision_reason="reference",
        evidence_ids=[reference_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    answer = fast_answer(conn, "GERD", now=datetime(2026, 8, 11, tzinfo=timezone.utc))
    assert answer["data_status"] == "NO_VALID_CURRENT_ESTIMATE"
    assert answer["current_best_estimate"] is None
    assert answer["last_verified_value"]["level_m"] == 110


def test_current_estimate_newer_than_last_verified(conn, constraints, curve):
    ref_id, _ = insert_valid(conn, altimetry("dahiti", "REFERENCE_ALTIMETRY"), constraints)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="verified",
        observation_time="2026-08-09T00:00:00Z",
        area_km2=None,
        level_m=110,
        storage_km3=None,
        scientific_status="VALIDATED_REFERENCE",
        revision_reason="reference",
        evidence_ids=[ref_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    image_id, qc = insert_valid(conn, imagery(), constraints, curve)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="current",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=qc.derived_level_m,
        storage_km3=qc.derived_storage_km3,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="current S1",
        evidence_ids=[image_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    answer = fast_answer(conn, "GERD", now=datetime(2026, 8, 11, tzinfo=timezone.utc))
    assert answer["current_best_estimate"]["observation_time"] > answer["last_verified_value"]["observation_time"]
    assert answer["current_vs_verified"]["time_difference_hours"] == 24


def test_last_verified_pointer_advances_when_delayed_evidence_is_newer(conn, constraints):
    older_id, _ = insert_valid(conn, altimetry("dahiti", "REFERENCE_ALTIMETRY"), constraints)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="verified-old",
        observation_time="2026-08-09T00:00:00Z",
        area_km2=None,
        level_m=110,
        storage_km3=None,
        scientific_status="VALIDATED_REFERENCE",
        revision_reason="older reference",
        evidence_ids=[older_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    newer = altimetry(
        "swot",
        acquisition_time="2026-08-11T00:00:00Z",
        source_record_id="swot-new",
        source_hash="swot-new-hash",
    )
    newer_id, _ = insert_valid(conn, newer, constraints)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="verified-new",
        observation_time="2026-08-11T00:00:00Z",
        area_km2=None,
        level_m=110,
        storage_km3=None,
        scientific_status="ALTIMETRY_CONFIRMED",
        revision_reason="new direct mission evidence",
        evidence_ids=[newer_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    answer = fast_answer(conn, "GERD", now=datetime(2026, 8, 11, tzinfo=timezone.utc))
    assert answer["last_verified_value"]["observation_time"] == "2026-08-11T00:00:00Z"


def test_rejected_candidate_never_replaces_current(conn, constraints, curve):
    image_id, qc = insert_valid(conn, imagery(), constraints, curve)
    revision, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="current",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=110,
        storage_km3=2,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="valid",
        evidence_ids=[image_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    bad = imagery(source_record_id="bad", source_hash="bad", area_km2=1, acquisition_time="2026-08-11T00:00:00Z")
    bad_qc = evaluate_candidate(bad, constraints, curve=curve)
    bad_id, _ = insert_evidence(conn, bad, bad_qc)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="bad",
        observation_time="2026-08-11T00:00:00Z",
        area_km2=1,
        level_m=None,
        storage_km3=None,
        scientific_status="REJECTED_PHYSICAL_CONSTRAINT",
        revision_reason="out of domain",
        evidence_ids=[bad_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    assert (
        conn.execute("SELECT revision_id FROM reservoir_current_state WHERE reservoir_id='GERD'").fetchone()[0]
        == revision
    )


def test_source_freshness_is_materialized_in_answer(conn):
    conn.execute(
        """INSERT INTO reservoir_source_freshness VALUES(
             'GERD','sentinel1','SURFACE_AREA_REMOTE_SENSING','2026-08-10','2026-08-10',
             'SCENE',3,'CURRENT','run-1',0,0,'{}','2026-08-11')"""
    )
    answer = fast_answer(conn, "GERD", now=datetime(2026, 8, 11, tzinfo=timezone.utc))
    assert answer["source_freshness"][0]["freshness_status"] == "CURRENT"


def test_calibration_candidate_creation_and_gate():
    result = assess_calibration_candidate(
        [(100, 10), (110, 11), (120, 12), (130, 13), (140, 14)],
        current_rmse=1,
        minimum_pair_count=5,
        maximum_absolute_bias=0.2,
    )
    assert result.accepted and result.monotonic and result.sample_count == 5


def test_calibration_pair_count_gate():
    result = assess_calibration_candidate(
        [(100, 10), (110, 11)], current_rmse=1, minimum_pair_count=5, maximum_absolute_bias=1
    )
    assert not result.accepted
    assert "INSUFFICIENT_VERIFIED_PAIR_COUNT" in result.reasons


def test_calibration_monotonicity_rejection():
    result = assess_calibration_candidate(
        [(100, 10), (110, 9), (120, 12)], current_rmse=1, minimum_pair_count=3, maximum_absolute_bias=1
    )
    assert "MONOTONICITY_FAILURE" in result.reasons


def test_calibration_regression_rejection():
    result = assess_calibration_candidate(
        [(100, 10), (110, 20), (120, 11), (130, 30), (140, 12)],
        current_rmse=0.1,
        minimum_pair_count=5,
        maximum_absolute_bias=100,
    )
    assert not result.accepted
    assert "MONOTONICITY_FAILURE" in result.reasons


def test_calibration_validation_error_regression_rejection():
    result = assess_calibration_candidate(
        [(100, 10), (110, 10.1), (120, 20), (130, 20.1), (140, 30)],
        current_rmse=0.1,
        minimum_pair_count=5,
        maximum_absolute_bias=100,
    )
    assert not result.accepted
    assert "VALIDATION_ERROR_REGRESSION" in result.reasons


def test_verification_link_and_calibration_pair_are_idempotent(conn, constraints, curve):
    image_id, _ = insert_valid(conn, imagery(level_m=110), constraints, curve)
    level_id, _ = insert_valid(conn, altimetry(acquisition_time="2026-08-10T06:00:00Z"), constraints)
    revision_id, _ = append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="day",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=110,
        storage_km3=2,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="initial",
        evidence_ids=[image_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    link_id, created = link_verification(
        conn,
        estimate_revision_id=revision_id,
        evidence_id=level_id,
        verification_type="DIRECT_ALTIMETRY",
        expected_datum="DATUM-A",
        maximum_time_difference_hours=24,
        maximum_level_difference_m=0.5,
    )
    same_link, created_again = link_verification(
        conn,
        estimate_revision_id=revision_id,
        evidence_id=level_id,
        verification_type="DIRECT_ALTIMETRY",
        expected_datum="DATUM-A",
        maximum_time_difference_hours=24,
        maximum_level_difference_m=0.5,
    )
    pair_id, pair_created = create_calibration_pair(
        conn,
        image_evidence_id=image_id,
        level_evidence_id=level_id,
        expected_datum="DATUM-A",
        maximum_time_difference_hours=24,
        quality="CONTROLLED_TEST",
    )
    assert (same_link, created_again) == (link_id, False)
    assert pair_created and pair_id > 0
    assert conn.execute(
        "SELECT accepted FROM reservoir_verification_link WHERE verification_link_id=?", (link_id,)
    ).fetchone()[0]
    assert conn.execute(
        "SELECT accepted_for_calibration FROM reservoir_calibration_pair WHERE calibration_pair_id=?", (pair_id,)
    ).fetchone()[0]


def test_daily_ninety_day_revision_lookback():
    start = revision_lookback_start(datetime(2026, 8, 11, tzinfo=timezone.utc), 90)
    assert (datetime(2026, 8, 11, tzinfo=timezone.utc) - start).days == 90


def test_fast_answer_p95_below_300_ms(conn, constraints, curve):
    image_id, _ = insert_valid(conn, imagery(), constraints, curve)
    append_revision(
        conn,
        reservoir_id="GERD",
        observation_key="current",
        observation_time="2026-08-10T00:00:00Z",
        area_km2=200,
        level_m=110,
        storage_km3=2,
        scientific_status="PRELIMINARY_SINGLE_SENSOR",
        revision_reason="current",
        evidence_ids=[image_id],
        processing_version="v2",
        constraint_version="constraints-v1",
        hypsometry_version="curve-v1",
        calibration_version="cal-v1",
    )
    durations = []
    for _ in range(50):
        started = time.perf_counter()
        fast_answer(conn, "GERD")
        durations.append(time.perf_counter() - started)
    assert statistics.quantiles(durations, n=20)[18] < 0.3


def test_api_request_path_makes_no_external_provider_call(database, monkeypatch):
    import core.api.reservoir_state as api

    monkeypatch.setattr(api, "DB_PATH", database)
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: pytest.fail("network called"))
    result = api.get_reservoir_state("GERD")
    assert result["data_status"] == "NO_VALID_CURRENT_ESTIMATE"


def test_dashboard_omits_fast_reservoir_state_answer():
    html = (Path(__file__).resolve().parents[1] / "core" / "api" / "static" / "index.html").read_text()
    assert "Fast reservoir-state answer" not in html
    assert "CURRENT BEST ESTIMATE" not in html
    assert "LAST VERIFIED VALUE" not in html
    assert "/api/v1/reservoir/" not in html
    assert "V1 compatibility view · Hydraulic Ladder / Flow Cascade + Propagation Lag" in html


def test_dashboard_requires_live_per_reservoir_kinematics():
    html = (Path(__file__).resolve().parents[1] / "core" / "api" / "static" / "index.html").read_text()

    assert 'fetch("/api/v1/basin-flow")' in html
    assert "const byId={}; data.nodes.forEach(n=>byId[n.asset_id]=n);" in html
    assert "live · per-reservoir records" in html
    assert "const EMBEDDED" not in html
    assert "draw(EMBEDDED)" not in html
    assert "cached snapshot (API offline)" not in html
    assert "Per-reservoir observations unavailable" in html


def test_daily_registry_is_controlled_pilot_disabled():
    import yaml

    registry = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "update_registry.yaml").read_text())
    item = registry["datasets"]["reservoir_evidence_daily"]
    assert item["enabled"] is False
    assert item["poll_daily"] is False
    assert item["activation_status"] == "CONTROLLED_PILOT_PENDING"


def test_reservoir_config_has_independent_versioned_constraints():
    import yaml

    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "basin_kinematics_v2.yaml").read_text())
    reservoirs = config["reservoirs"]
    assert set(reservoirs) == {"GERD", "ROSEIRES", "MEROWE", "NASSER_NUBIA"}
    assert len({item["constraint_version"] for item in reservoirs.values()}) == 4
    assert config["activation"]["switch_production_reads"] is False
    assert config["activation"]["automatic_calibration_promotion"] is False


def _harvester_config():
    return {
        "reservoirs": {
            "GERD": {
                "constraint_version": "constraints-v1",
                "boundary_version": "boundary-v1",
                "boundary_checksum": "abc123",
                "calibration_version": "cal-v1",
                "hypsometry_version": "curve-v1",
                "vertical_datum": "DATUM-A",
                "physical_constraints": {
                    "minimum_area_km2": 100,
                    "maximum_area_km2": 300,
                    "minimum_level_m": 100,
                    "maximum_level_m": 120,
                    "maximum_storage_km3": 3,
                    "minimum_valid_coverage": 0.5,
                },
                "change_rate_rules": {},
                "sensor_rules": {},
            }
        }
    }


def test_daily_harvester_isolates_source_failure(conn):
    class Good:
        source_name = "swot"
        source_family = "DIRECT_SATELLITE_ALTIMETRY"

        def discover(self, connection, reservoir_id):
            return [altimetry()]

    class Bad:
        source_name = "dahiti"
        source_family = "REFERENCE_ALTIMETRY"

        def discover(self, connection, reservoir_id):
            raise RuntimeError("provider timeout")

    report = harvest_evidence(conn, config=_harvester_config(), reservoir_ids=["GERD"], adapters=[Good(), Bad()])
    assert report.status == "PARTIAL_FAILURE"
    assert conn.execute("SELECT COUNT(*) FROM reservoir_evidence").fetchone()[0] == 1
    assert [item.status for item in report.sources] == ["COMPLETED", "FAILED"]


def test_daily_harvester_second_run_is_idempotent(conn):
    class Good:
        source_name = "swot"
        source_family = "DIRECT_SATELLITE_ALTIMETRY"

        def discover(self, connection, reservoir_id):
            return [altimetry()]

    first = harvest_evidence(conn, config=_harvester_config(), reservoir_ids=["GERD"], adapters=[Good()])
    second = harvest_evidence(conn, config=_harvester_config(), reservoir_ids=["GERD"], adapters=[Good()])
    assert first.sources[0].inserted == 1
    assert second.sources[0].inserted == 0
    assert second.sources[0].unchanged == 1


def test_reference_ledger_adapter_preserves_reference_role(conn):
    conn.execute(
        """INSERT INTO insitu_stations(id,reservoir_id,vertical_ref,provider)
           VALUES('station','GERD','geoid','DAHITI')"""
    )
    conn.execute(
        """INSERT INTO altimetry_observation_version(
             station_id,reservoir_id,observation_date,level_m,provider,provider_record_id,
             source_version,record_hash,revision_state,is_current)
           VALUES('station','GERD','2026-08-01',110,'DAHITI','record','v1','hash','final',1)"""
    )
    adapter = AltimetryLedgerAdapter("DAHITI", "dahiti")
    candidate = adapter.discover(conn, "GERD")[0]
    assert candidate.source_family == "REFERENCE_ALTIMETRY"
    assert candidate.source_role == "delayed_validation"
