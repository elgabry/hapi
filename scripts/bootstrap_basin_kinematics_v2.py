#!/usr/bin/env python3
"""Seed controlled Basin Kinematics V2 metadata and reconcile GERD lineage.

This command never invokes providers and never changes V1 production pointers.
It requires schema 9 and is idempotent. By default it reports a plan; ``--apply``
is required for database writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.reservoir_state_v2 import (  # noqa: E402
    EvidenceCandidate,
    append_revision,
    canonical_hash,
    constraints_from_config,
    evaluate_candidate,
    insert_evidence,
    load_config,
    read_curve,
    utc_now,
)
from core.db.migrations import CURRENT_SCHEMA_VERSION, inspect_database  # noqa: E402

DEFAULT_DB = ROOT / "data" / "inwo_observatory.sqlite"
LEGACY_GERD_DB = ROOT / "data" / "gerd_monitoring.db"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_versions(conn: sqlite3.Connection, config: dict) -> dict[str, int]:
    conn.execute(
        """CREATE INDEX IF NOT EXISTS ix_reservoir_evidence_processing
           ON reservoir_evidence(reservoir_id,processing_time DESC)"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS ix_reservoir_revision_current_time
           ON reservoir_quantity_revision(is_current_revision,last_revised_at DESC)"""
    )
    constraints_inserted = 0
    calibrations_inserted = 0
    for reservoir_id, item in config["reservoirs"].items():
        physical = item["physical_constraints"]
        status = item["rollout_status"]
        governed_classes = item.get("constraint_classes") or {}
        all_classes_approved = all(
            value.get("approval_state") == "APPROVED"
            for value in governed_classes.values()
            if isinstance(value, dict)
        )
        constraint_status = (
            "CONTROLLED_PILOT"
            if status == "CONTROLLED_PILOT" and all_classes_approved
            else "SCIENTIFIC_REVIEW_REQUIRED"
        )
        before = conn.total_changes
        conn.execute(
            """INSERT OR IGNORE INTO reservoir_physical_constraint_version(
                 reservoir_id,constraint_version,boundary_version,boundary_checksum,
                 minimum_physical_area_km2,maximum_physical_area_km2,
                 minimum_physical_level_m,maximum_physical_level_m,maximum_physical_storage_km3,
                 dead_storage_level_m,maximum_operating_level_m,dam_crest_level_m,
                 minimum_valid_coverage,change_rate_rules_json,sensor_rules_json,status)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                reservoir_id,
                item["constraint_version"],
                item["boundary_version"],
                item["boundary_checksum"],
                physical["minimum_area_km2"],
                physical["maximum_area_km2"],
                physical["minimum_level_m"],
                physical["maximum_level_m"],
                physical["maximum_storage_km3"],
                physical.get("dead_storage_level_m"),
                physical.get("maximum_operating_level_m"),
                physical.get("dam_crest_level_m"),
                physical["minimum_valid_coverage"],
                json.dumps(item.get("change_rate_rules") or {}, sort_keys=True),
                json.dumps(
                    {
                        **(item.get("sensor_rules") or {}),
                        "constraint_classes": governed_classes,
                        "phase_aware_constraints": item.get("phase_aware_constraints") or {},
                        "analytical_boundary_status": (item.get("analytical_boundary") or {}).get("status"),
                        "target_datum_status": item.get("vertical_datum_approval_status"),
                    },
                    sort_keys=True,
                ),
                constraint_status,
            ),
        )
        constraints_inserted += int(conn.total_changes > before)
        artifact = ROOT / item["hypsometry_artifact"]
        if _sha256(artifact) != item["hypsometry_checksum"]:
            raise RuntimeError(f"hypsometry checksum mismatch for {reservoir_id}")
        before = conn.total_changes
        calibrated_rules = (
            (governed_classes.get("CALIBRATED_HYPSOMETRY_DOMAIN") or {}).get("rules") or {}
        )
        calibrated_area = calibrated_rules.get("area_km2") or [
            physical["minimum_area_km2"], physical["maximum_area_km2"]
        ]
        curve_rows = []
        with artifact.open(encoding="utf-8") as handle:
            curve_rows = [
                row.strip().split(",")
                for row in handle
                if row.strip() and not row.startswith("#")
            ][1:]
        curve_levels = [float(row[0]) for row in curve_rows]
        curve_storage = [float(row[3]) for row in curve_rows]
        conn.execute(
            """INSERT OR IGNORE INTO reservoir_calibration_version(
                 reservoir_id,calibration_version,hypsometry_version,vertical_datum,
                 minimum_area_km2,maximum_area_km2,minimum_level_m,maximum_level_m,
                 minimum_storage_km3,maximum_storage_km3,method,artifact_checksum,
                 metrics_json,promotion_policy_json,status,is_current)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)""",
            (
                reservoir_id,
                item["calibration_version"],
                item["hypsometry_version"],
                item["vertical_datum"],
                calibrated_area[0],
                calibrated_area[1],
                min(curve_levels),
                max(curve_levels),
                min(curve_storage),
                max(curve_storage),
                "VERSIONED_MONOTONIC_HYPSOMETRY_CONTROLLED_ROLLOUT",
                item["hypsometry_checksum"],
                json.dumps(item.get("uncertainty_rules") or {}, sort_keys=True),
                json.dumps(item.get("revision_policy") or {}, sort_keys=True),
                "CONTROLLED_PILOT" if status == "CONTROLLED_PILOT" else "SCIENTIFIC_REVIEW_REQUIRED",
            ),
        )
        calibrations_inserted += int(conn.total_changes > before)
    return {"constraints_inserted": constraints_inserted, "calibrations_inserted": calibrations_inserted}


def seed_source_freshness(conn: sqlite3.Connection, config: dict) -> int:
    """Materialize honest local freshness without implying a provider poll."""
    changed_before = conn.total_changes
    now = utc_now()
    for reservoir_id in config["reservoirs"]:
        for source_name, role in config["source_roles"].items():
            latest_local = None
            status = "NO_NEW_OBSERVATION"
            failed = 0
            if source_name in {"dahiti", "hydroweb"}:
                provider = "DAHITI" if source_name == "dahiti" else "Hydroweb"
                row = conn.execute(
                    """SELECT MAX(observation_date) FROM altimetry_observation_version
                       WHERE reservoir_id=? AND provider=? AND is_current=1""",
                    (reservoir_id, provider),
                ).fetchone()
                latest_local = row[0] if row else None
                # Bootstrap never contacts the provider, so a local row alone
                # cannot honestly establish CURRENT freshness.
                status = "NO_NEW_OBSERVATION"
                audited = conn.execute(
                    """SELECT metadata_json FROM reservoir_evidence
                       WHERE reservoir_id=? AND source_name=? AND is_current_source_revision=1
                       ORDER BY evidence_id DESC LIMIT 1""",
                    (reservoir_id, source_name),
                ).fetchone()
                if audited is not None:
                    evidence_metadata = json.loads(audited[0])
                    if evidence_metadata.get("verification_status") == "REFERENCE_PENDING_DATUM_VALIDATION":
                        status = "DATUM_UNKNOWN"
            else:
                row = conn.execute(
                    """SELECT MAX(acquisition_time),
                              SUM(CASE WHEN qc_state IN ('REJECTED_SENSOR_COLLAPSE',
                                  'REJECTED_PHYSICAL_CONSTRAINT','HARD_PHYSICAL_FAILURE') THEN 1 ELSE 0 END)
                       FROM reservoir_evidence WHERE reservoir_id=? AND source_name=?""",
                    (reservoir_id, source_name),
                ).fetchone()
                latest_local = row[0] if row else None
                failed = int((row[1] if row else 0) or 0)
                if latest_local is None:
                    status = (
                        "BACKLOG_PENDING"
                        if source_name in {"sentinel1", "sentinel2", "landsat"}
                        else "NO_NEW_OBSERVATION"
                    )
                elif failed:
                    status = "FAILED"
            conn.execute(
                """INSERT INTO reservoir_source_freshness(
                     reservoir_id,source_name,source_family,latest_upstream_observation,
                     latest_local_observation,expected_cadence,expected_latency_days,
                     freshness_status,latest_successful_run,pending_records,failed_records,
                     details_json,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(reservoir_id,source_name) DO UPDATE SET
                     source_family=excluded.source_family,
                     latest_local_observation=excluded.latest_local_observation,
                     expected_cadence=excluded.expected_cadence,
                     expected_latency_days=excluded.expected_latency_days,
                     freshness_status=excluded.freshness_status,
                     pending_records=excluded.pending_records,
                     failed_records=excluded.failed_records,
                     details_json=excluded.details_json,
                     updated_at=excluded.updated_at""",
                (
                    reservoir_id,
                    source_name,
                    role["source_family"],
                    None,
                    latest_local,
                    role["expected_cadence"],
                    role["expected_latency_days"],
                    status,
                    None,
                    int(status == "BACKLOG_PENDING"),
                    failed,
                    json.dumps(
                        {
                            "poll_state": "NOT_POLLED_BY_BOOTSTRAP",
                            "activation": config["activation"]["status"],
                        },
                        sort_keys=True,
                    ),
                    now,
                ),
            )
    return conn.total_changes - changed_before


def reconcile_gerd(conn: sqlite3.Connection, config: dict, legacy_db: Path) -> dict[str, object]:
    item = config["reservoirs"]["GERD"]
    constraints = constraints_from_config(config, "GERD")
    curve = read_curve(conn, "GERD", item["hypsometry_version"])
    legacy_checksum = _sha256(legacy_db)
    legacy = sqlite3.connect(legacy_db)
    legacy.row_factory = sqlite3.Row
    try:
        june = legacy.execute(
            """SELECT * FROM monthly_records WHERE year=2026 AND month=6
               AND fusion_method='minimum' AND storage_curve='calibrated' AND curve_version='v6'"""
        ).fetchone()
        july = legacy.execute(
            """SELECT * FROM monthly_records WHERE year=2026 AND month=7
               AND fusion_method='minimum' AND storage_curve='calibrated' AND curve_version='v6'"""
        ).fetchone()
    finally:
        legacy.close()
    if june is None or july is None:
        raise RuntimeError("required GERD June/July controlled lineage is missing")
    previous = EvidenceCandidate(
        reservoir_id="GERD",
        source_family="SURFACE_AREA_REMOTE_SENSING",
        source_name="sentinel1",
        source_role="water_area_estimation",
        source_record_id="gerd-monitoring:2026-06:sentinel1-monthly",
        provider_version=f"legacy-db:{legacy_checksum[:16]}",
        acquisition_time=str(june["date"]) + "T00:00:00Z",
        processing_time=str(june["updated_utc"]),
        processing_version="gerd-monitoring-v6-lineage-audit",
        constraint_version=item["constraint_version"],
        source_hash=canonical_hash(dict(june)),
        area_km2=float(june["sar_area_km2"]),
        level_m=float(june["water_level_m"]),
        storage_km3=float(june["storage_km3"]),
        valid_coverage=None,
        boundary_version=item["boundary_version"],
        boundary_checksum=item["boundary_checksum"],
        hypsometry_version=item["hypsometry_version"],
        calibration_version=item["calibration_version"],
        metadata={"lineage_database": str(legacy_db), "coverage_not_persisted": True},
    )
    pathological = EvidenceCandidate(
        reservoir_id="GERD",
        source_family="SURFACE_AREA_REMOTE_SENSING",
        source_name="sentinel1",
        source_role="water_area_estimation",
        source_record_id="gerd-monitoring:2026-07:sentinel1-monthly",
        provider_version=f"legacy-db:{legacy_checksum[:16]}",
        acquisition_time=str(july["date"]) + "T00:00:00Z",
        processing_time=str(july["updated_utc"]),
        processing_version="gerd-monitoring-v6-lineage-audit",
        constraint_version=item["constraint_version"],
        source_hash=canonical_hash(dict(july)),
        area_km2=float(july["sar_area_km2"]),
        level_m=float(july["water_level_m"]),
        storage_km3=float(july["storage_km3"]),
        valid_coverage=None,
        boundary_version=item["boundary_version"],
        boundary_checksum=item["boundary_checksum"],
        hypsometry_version=item["hypsometry_version"],
        calibration_version=item["calibration_version"],
        metadata={
            "lineage_database": str(legacy_db),
            "coverage_not_persisted": True,
            "legacy_quality_flag": july["quality_flag"],
        },
    )
    pathological_qc = evaluate_candidate(pathological, constraints, curve=curve, previous=previous)
    rejected_id, rejected_inserted = insert_evidence(
        conn,
        pathological,
        pathological_qc,
        eligible_override=False,
    )

    alt = conn.execute(
        """SELECT v.*,s.vertical_ref FROM altimetry_observation_version v
           JOIN insitu_stations s ON s.id=v.station_id
           WHERE v.reservoir_id='GERD' AND v.provider='DAHITI' AND v.is_current=1
           ORDER BY v.observation_date DESC LIMIT 1"""
    ).fetchone()
    reference_revision_id = None
    if alt is not None:
        reference = EvidenceCandidate(
            reservoir_id="GERD",
            source_family="REFERENCE_ALTIMETRY",
            source_name="dahiti",
            source_role="delayed_validation",
            source_record_id=str(alt["provider_record_id"]),
            provider_version=str(alt["source_version"]),
            acquisition_time=str(alt["observation_date"]),
            processing_time=str(alt["created_at"]),
            processing_version=config["processing_version"],
            constraint_version=item["constraint_version"],
            source_hash=str(alt["record_hash"]),
            level_m=float(alt["level_m"]),
            level_uncertainty_m=alt["uncertainty_m"],
            vertical_datum=str(alt["vertical_ref"]) if alt["vertical_ref"] else None,
            hypsometry_version=item["hypsometry_version"],
            calibration_version=item["calibration_version"],
            metadata={
                "station_id": alt["station_id"],
                "provider_vertical_reference": alt["vertical_ref"],
                "role_not_current_authority": True,
                "datum_validation_status": "REFERENCE_PENDING_DATUM_VALIDATION",
                "target_vertical_datum": item["vertical_datum"],
                "datum_transformation_version": None,
                "datum_transformation_uncertainty_m": None,
            },
        )
        reference_qc = evaluate_candidate(reference, constraints)
        reference_id, _ = insert_evidence(conn, reference, reference_qc, eligible_override=False)
        reference_revision_id, _ = append_revision(
            conn,
            reservoir_id="GERD",
            observation_key=f"reference:{reference.acquisition_time}",
            observation_time=reference.acquisition_time,
            area_km2=None,
            level_m=reference.level_m,
            storage_km3=None,
            scientific_status="NO_VALID_CURRENT_ESTIMATE",
            revision_reason=(
                "DAHITI reference preserved but excluded from last verified state "
                "until its vertical datum transformation is scientifically approved"
            ),
            evidence_ids=[reference_id],
            processing_version=config["processing_version"],
            constraint_version=item["constraint_version"],
            hypsometry_version=item["hypsometry_version"],
            calibration_version=item["calibration_version"],
            uncertainty={"level_m": reference.level_uncertainty_m},
            revision_policy=item["revision_policy"],
            revision_action="STATUS_UPGRADE_ONLY",
        )
    return {
        "legacy_database": str(legacy_db),
        "legacy_database_sha256": legacy_checksum,
        "pathological_evidence_id": rejected_id,
        "pathological_inserted": rejected_inserted,
        "pathological_qc_state": pathological_qc.qc_state,
        "pathological_qc_reasons": pathological_qc.reasons,
        "pathological_eligible_for_current_state": pathological_qc.eligible_for_current_state,
        "reference_revision_id": reference_revision_id,
        "last_verified_pointer_created": False,
        "current_pointer_created": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "basin_kinematics_v2.yaml")
    parser.add_argument("--legacy-gerd-db", type=Path, default=LEGACY_GERD_DB)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    status = inspect_database(args.database)
    if status.current_version != CURRENT_SCHEMA_VERSION:
        raise SystemExit(f"schema {status.current_version}; run scripts/migrate_observatory_db.py before V2 bootstrap")
    config = load_config(args.config)
    report: dict[str, object] = {
        "status": "PLAN_ONLY" if not args.apply else "CONTROLLED_RECONCILIATION_APPLIED",
        "database": str(args.database),
        "schema_version": status.current_version,
        "activation": config["activation"],
        "reservoir_rollout": {
            reservoir_id: item["rollout_status"] for reservoir_id, item in config["reservoirs"].items()
        },
    }
    if not args.apply:
        report["next_action"] = "rerun with --apply after reviewing migration and constraints"
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    conn = sqlite3.connect(args.database)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("BEGIN IMMEDIATE")
        report["seed"] = seed_versions(conn, config)
        report["gerd_reconciliation"] = reconcile_gerd(conn, config, args.legacy_gerd_db)
        report["source_freshness_rows_written"] = seed_source_freshness(conn, config)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    report["completed_at"] = utc_now()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
