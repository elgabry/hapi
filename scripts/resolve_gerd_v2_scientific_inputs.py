#!/usr/bin/env python3
"""Resolve GERD V2 scientific inputs in restartable, fail-closed shadow stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.gerd_boundary_inputs import (  # noqa: E402
    prepare_boundary_inputs_live,
    prepare_discovery_aoi_live,
)
from core.analytics.reservoir_governance import load_datum_registry  # noqa: E402
from core.analytics.reservoir_state_v2 import (  # noqa: E402
    EvidenceCandidate,
    constraints_from_config,
    evaluate_candidate,
    fast_answer,
    insert_evidence,
    load_config,
    utc_now,
)
from core.db.migrations import CURRENT_SCHEMA_VERSION, inspect_database  # noqa: E402
from core.ingestion.altimetry_incremental import classify_records, ingest_records  # noqa: E402
from core.ingestion.reservoir_altimetry_collectors import (  # noqa: E402
    ATL13V7Collector,
    Dahiti27208Collector,
    SWOTLakeSPDCollector,
)
from scripts.audit_gerd_vertical_datums import build_audit, write_provider_request  # noqa: E402
from scripts.build_gerd_datum_overlap_report import build_report as build_overlap_report  # noqa: E402
from scripts.build_gerd_boundary_qc import build_package as build_boundary_qc_package  # noqa: E402
from scripts.build_gerd_scientific_decision_package import build_package as build_decision_package  # noqa: E402
from scripts.build_gerd_threshold_evidence import build_report as build_threshold_report  # noqa: E402
from src.validation.dahiti import DAHITIClient  # noqa: E402

DATABASE = ROOT / "data/inwo_observatory.sqlite"
OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd"
PROCESSING_VERSION = "basin-v2-scientific-input-resolution-1.0.0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def db_snapshot(database: Path) -> dict[str, Any]:
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as conn:
        return {
            "path": str(database.resolve()),
            "size_bytes": database.stat().st_size,
            "sha256": sha256(database),
            "schema_version": conn.execute("PRAGMA user_version").fetchone()[0],
            "integrity_check": conn.execute("PRAGMA integrity_check").fetchone()[0],
            "quick_check": conn.execute("PRAGMA quick_check").fetchone()[0],
            "foreign_key_errors": [list(row) for row in conn.execute("PRAGMA foreign_key_check")],
            "counts": {
                table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in (
                    "reservoir_kinematics",
                    "reservoir_evidence",
                    "reservoir_quantity_observation",
                    "reservoir_quantity_revision",
                    "reservoir_current_state",
                    "reservoir_last_verified_state",
                    "reservoir_calibration_pair",
                    "altimetry_observation_version",
                )
            },
            "gerd_v1_count": conn.execute("SELECT COUNT(*) FROM reservoir_kinematics WHERE asset_id='GERD'").fetchone()[
                0
            ],
        }


def create_backup(database: Path) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = ROOT / "data/backups" / f"inwo_observatory.pre-gerd-v2-inputs-{timestamp}.sqlite"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as source, sqlite3.connect(destination) as target:
        source.backup(target)
    report = db_snapshot(destination)
    if report["integrity_check"] != "ok" or report["foreign_key_errors"]:
        destination.unlink(missing_ok=True)
        raise RuntimeError("pre-execution database backup failed integrity validation")
    return report


def _run_id() -> str:
    return "gerd-v2-inputs-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git_commit() -> str:
    return (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
        ).stdout.strip()
        or "unknown"
    )


def _create_shadow_run(conn: sqlite3.Connection, run_id: str) -> None:
    now = utc_now()
    conn.execute(
        """INSERT OR IGNORE INTO daily_update_run(
             daily_run_id,started_at,status,mode,code_commit,configuration_hash,host,scheduler)
           VALUES(?,?,'RUNNING','CONTROLLED_PILOT_SHADOW',?,?,?,'manual-controlled')""",
        (run_id, now, _git_commit(), sha256(ROOT / "config/gerd_scientific_inputs.yaml"), socket.gethostname()),
    )


def _finish_shadow_run(conn: sqlite3.Connection, run_id: str, *, failure: str | None = None) -> None:
    conn.execute(
        """UPDATE daily_update_run SET completed_at=?,status=?,error=? WHERE daily_run_id=?""",
        (utc_now(), "FAILED" if failure else "SUCCESS", failure, run_id),
    )


def collect_dahiti(database: Path, run_id: str) -> dict[str, Any]:
    client = DAHITIClient()
    metadata = client.get_target_metadata(27208)
    payload = client.get_water_level_payload(27208)
    frame = client.get_water_level_timeseries(27208)
    area_error = None
    area_payload = None
    area_frame = pd.DataFrame()
    try:
        area_payload = client.get_surface_area_payload(27208)
        area_frame = client.get_surface_area_timeseries(27208, payload=area_payload)
    except Exception as exc:
        area_error = {"error_type": type(exc).__name__, "error": str(exc)}
    raw_dir = OUTPUT / "provider_metadata/dahiti_27208"
    atomic_json(raw_dir / "target_metadata.json", metadata)
    atomic_json(raw_dir / "water_level_payload.json", payload)
    if area_payload is not None:
        atomic_json(raw_dir / "surface_area_payload.json", area_payload)
    target_text = json.dumps(metadata, sort_keys=True).lower()
    if "grand ethiopian renaissance" not in target_text:
        raise RuntimeError("DAHITI target 27208 reservoir association did not match GERD metadata")
    provider_version = str(
        (payload.get("software_version") or payload.get("version") or "api-v2")
        if isinstance(payload, dict)
        else "api-v2"
    )
    collector = Dahiti27208Collector()
    records = collector.records_from_frame(frame, provider_version=provider_version)
    identities = collector.identities(records)
    raw_by_time = {pd.Timestamp(row["date"]).strftime("%Y-%m-%dT%H:%M:%S"): row for row in frame.to_dict("records")}
    config = load_config()
    constraints = constraints_from_config(config, "GERD")
    item = config["reservoirs"]["GERD"]
    with sqlite3.connect(database) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            new, revised, unchanged = classify_records(conn, records)
            if new or revised:
                _create_shadow_run(conn, run_id)
            ingest = ingest_records(conn, records, daily_run_id=run_id, git_commit=_git_commit())
            changed_keys = {record.logical_source_identity for record in [*new, *revised]}
            evidence_inserted = 0
            for record, identity in zip(records, identities, strict=True):
                if record.logical_source_identity not in changed_keys:
                    continue
                raw = raw_by_time.get(record.observation_date, {})
                metadata_item = {
                    "scientific_status": "LATEST_REFERENCE_OBSERVATION",
                    "datum_validation_status": "REFERENCE_PENDING_DATUM_VALIDATION",
                    "eligible_for_current_state": False,
                    "eligible_for_last_verified_state": False,
                    "target_id": 27208,
                    "target_name": metadata.get("name") or metadata.get("target_name"),
                    "contributing_missions": raw.get("contributing_missions"),
                    "contributing_track_or_pass": raw.get("contributing_track_or_pass"),
                    "reference_processing_version": raw.get("reference_processing_version") or provider_version,
                    "reference_lineage_completeness": raw.get("reference_lineage_completeness", "LINEAGE_UNKNOWN"),
                    "provider_record_metadata": raw.get("provider_record_metadata"),
                }
                candidate = EvidenceCandidate(
                    reservoir_id="GERD",
                    source_family="REFERENCE_ALTIMETRY",
                    source_name="dahiti",
                    source_role="calibration_and_delayed_validation",
                    source_record_id=record.provider_record_id,
                    provider_version=record.provider_version,
                    acquisition_time=record.observation_date,
                    processing_time=utc_now(),
                    processing_version=PROCESSING_VERSION,
                    constraint_version=item["constraint_version"],
                    source_hash=identity.source_hash,
                    level_m=record.level_m,
                    level_uncertainty_m=record.uncertainty_m,
                    vertical_datum="DAHITI_PROVIDER_SPECIFIC_REFERENCE_27208",
                    hypsometry_version=item["hypsometry_version"],
                    calibration_version=item["calibration_version"],
                    metadata=metadata_item,
                )
                qc = evaluate_candidate(candidate, constraints)
                _, inserted = insert_evidence(conn, candidate, qc, daily_run_id=run_id, eligible_override=False)
                evidence_inserted += int(inserted)
            if new or revised:
                _finish_shadow_run(conn, run_id)
            conn.commit()
        except Exception as exc:
            conn.rollback()
            raise RuntimeError(f"DAHITI controlled ingestion failed: {exc}") from exc
    local_path = ROOT / "data/altimetry/dahiti_gerd_27208.csv"
    governed_frame = frame.copy()
    for column in (
        "contributing_missions",
        "contributing_track_or_pass",
        "provider_record_metadata",
    ):
        if column in governed_frame:
            governed_frame[column] = governed_frame[column].map(
                lambda value: json.dumps(value, sort_keys=True, default=str)
                if isinstance(value, (dict, list, tuple))
                else value
            )
    temporary_csv = local_path.with_suffix(".csv.partial")
    governed_frame.to_csv(temporary_csv, index=False)
    temporary_csv.replace(local_path)
    area_path = OUTPUT / "boundary_inputs/dahiti_surface_area_27208.csv"
    if not area_frame.empty:
        area_path.parent.mkdir(parents=True, exist_ok=True)
        governed_area = area_frame.copy()
        if "provider_record_metadata" in governed_area:
            governed_area["provider_record_metadata"] = governed_area["provider_record_metadata"].map(
                lambda value: json.dumps(value, sort_keys=True, default=str)
            )
        area_partial = area_path.with_suffix(".csv.partial")
        governed_area.to_csv(area_partial, index=False)
        area_partial.replace(area_path)
    return {
        "status": "DAHITI_INCREMENTAL_INGESTION_COMPLETE_DATUM_PENDING",
        "target_id": 27208,
        "provider_version": provider_version,
        "latest_provider_observation": records[-1].observation_date if records else None,
        "records_discovered": len(records),
        "records_new": len(new),
        "records_revised": len(revised),
        "records_unchanged": unchanged,
        "v2_evidence_inserted": evidence_inserted,
        "ingestion": ingest,
        "local_snapshot_path": str(local_path.resolve()),
        "local_snapshot_sha256": sha256(local_path),
        "source_ids": [identity.provider_record_id for identity in identities],
        "source_checksums": [identity.content_checksum for identity in identities],
        "datum_metadata": {
            "reported_datum": "DAHITI_PROVIDER_SPECIFIC_REFERENCE_27208",
            "status": "REFERENCE_PENDING_DATUM_VALIDATION",
        },
        "quality_status": "REFERENCE_EVIDENCE_RETAINED_DATUM_PENDING",
        "reservoir_association_status": "APPROVED_TARGET_27208_METADATA_MATCH",
        "surface_area": {
            "status": (
                "DAHITI_SURFACE_AREA_EXPORTED"
                if not area_frame.empty
                else "DAHITI_SURFACE_AREA_PROVIDER_REQUEST_FAILED"
                if area_error
                else "DAHITI_SURFACE_AREA_NOT_AVAILABLE"
            ),
            "observation_count": len(area_frame),
            "newest_observation": (
                pd.Timestamp(area_frame["date"].max()).isoformat() if not area_frame.empty else None
            ),
            "path": str(area_path.resolve()) if area_path.exists() else None,
            "sha256": sha256(area_path) if area_path.exists() else None,
            "provider_error": area_error,
        },
        "eligible_for_last_verified_state": False,
    }


def collect_icesat2(database: Path, run_id: str, *, fetch_latest: bool) -> dict[str, Any]:
    paths_before = sorted((ROOT / "data/altimetry/icesat2_raw").glob("*.h5"))
    provider_poll_error = None
    if fetch_latest:
        from scripts.fetch_altimetry import fetch_icesat2

        latest = max(
            (
                datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
                for path in paths_before
                if (match := __import__("re").search(r"ATL13_(\d{14})", path.name))
            ),
            default=datetime(2018, 10, 1),
        )
        try:
            fetch_icesat2(
                # A bounded lookback discovers delayed provider revisions while
                # overwrite=False preserves earlier raw granules for lineage.
                start=(latest - timedelta(days=90)).isoformat(),
                stop=(datetime.now(timezone.utc) + timedelta(days=1)).replace(tzinfo=None).isoformat(),
                overwrite=False,
            )
        except Exception as exc:
            provider_poll_error = {"error_type": type(exc).__name__, "error": str(exc)}
    paths = sorted((ROOT / "data/altimetry/icesat2_raw").glob("*.h5"))
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    collected = ATL13V7Collector(registry).inventory(paths)
    config = load_config()
    constraints = constraints_from_config(config, "GERD")
    item = config["reservoirs"]["GERD"]
    candidates = []
    for evidence in collected:
        metadata = {
            **dict(evidence.metadata),
            "source_quality": dict(evidence.quality_flags),
            "scientific_status": "DIRECT_ALTIMETRY_PENDING_DATUM_VALIDATION",
            "datum_validation_status": "DIRECT_ALTIMETRY_PENDING_DATUM_VALIDATION",
            "eligible_for_last_verified_state": False,
        }
        candidate = EvidenceCandidate(
            reservoir_id="GERD",
            source_family="DIRECT_SATELLITE_ALTIMETRY",
            source_name="icesat2",
            source_role="independent_level_observation",
            source_record_id=evidence.identity.provider_record_id,
            provider_version=evidence.identity.provider_version,
            acquisition_time=evidence.identity.acquisition_time,
            processing_time=utc_now(),
            processing_version=PROCESSING_VERSION,
            constraint_version=item["constraint_version"],
            source_hash=evidence.identity.source_hash,
            level_m=evidence.level_m,
            level_uncertainty_m=evidence.uncertainty_m,
            vertical_datum=evidence.vertical_datum,
            hypsometry_version=item["hypsometry_version"],
            calibration_version=item["calibration_version"],
            metadata=metadata,
        )
        candidates.append((candidate, evaluate_candidate(candidate, constraints)))
    inserted = 0
    with sqlite3.connect(database) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        existing = {
            tuple(row)
            for row in conn.execute(
                """SELECT source_record_id,provider_version,processing_version,source_hash
                   FROM reservoir_evidence WHERE reservoir_id='GERD' AND source_name='icesat2'"""
            )
        }
        pending = [
            (candidate, qc)
            for candidate, qc in candidates
            if (
                candidate.source_record_id,
                candidate.provider_version,
                candidate.processing_version,
                candidate.source_hash,
            )
            not in existing
        ]
        existing_record_ids = {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT source_record_id FROM reservoir_evidence "
                "WHERE reservoir_id='GERD' AND source_name='icesat2'"
            )
        }
        records_new = sum(candidate.source_record_id not in existing_record_ids for candidate, _ in pending)
        records_revised = len(pending) - records_new
        records_unchanged = len(candidates) - len(pending)
        passed = [value for value in collected if value.quality_flags.get("source_qc_pass")]
        common_report = {
            "provider": "NASA NSIDC / Earthdata",
            "product": "ICESat-2 ATL13",
            "version": "007",
            "granules_before": len(paths_before),
            "granules_after": len(paths),
            "observation_count": len(collected),
            "crossings": len(collected),
            "records_new": records_new,
            "records_revised": records_revised,
            "records_unchanged": records_unchanged,
            "source_qc_pass": len(passed),
            "newest_observation": max((value.identity.acquisition_time for value in collected), default=None),
            "latest_source_qc_pass_observation": max(
                (value.identity.acquisition_time for value in passed), default=None
            ),
            "source_ids": [value.identity.provider_record_id for value in collected],
            "source_checksums": [value.identity.content_checksum for value in collected],
            "datum_metadata": {
                "orthometric_height": "EGM2008_MEAN_TIDE",
                "ellipsoidal_height": "WGS84_ELLIPSOID",
                "status": "DIRECT_ALTIMETRY_PENDING_DATUM_VALIDATION",
            },
            "quality_status": "SOURCE_QC_RETAINED_SEPARATELY_FROM_DATUM_ELIGIBILITY",
            "reservoir_association_status": "QUERY_AOI_CROSSING_CANDIDATE",
            "eligible_for_last_verified_state": 0,
            "provider_poll_status": "FAILED" if provider_poll_error else "NOT_REQUESTED_OR_COMPLETE",
            "provider_poll_error": provider_poll_error,
        }
        if not pending:
            return {
                **common_report,
                "status": "SKIPPED_UNCHANGED",
                "v2_evidence_inserted": 0,
            }
        conn.execute("BEGIN IMMEDIATE")
        try:
            _create_shadow_run(conn, run_id)
            for candidate, qc in pending:
                _, changed = insert_evidence(conn, candidate, qc, daily_run_id=run_id, eligible_override=False)
                inserted += int(changed)
            _finish_shadow_run(conn, run_id)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return {
        **common_report,
        "status": "ATL13_V7_INVENTORY_UPDATED_DATUM_PENDING",
        "v2_evidence_inserted": inserted,
    }


def collect_swot(database: Path, run_id: str, *, fetch_latest: bool) -> dict[str, Any]:
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    approved_ids = tuple(
        ((registry.get("reservoir_associations") or {}).get("GERD") or {}).get("swot_prior_lake_ids") or ()
    )
    collector = SWOTLakeSPDCollector(registry, approved_feature_ids=approved_ids)
    destination = ROOT / "data/altimetry/swot_lakesp_d"
    destination.mkdir(parents=True, exist_ok=True)
    discovered: list[Any] = []
    downloaded: list[Path] = []
    provider_poll_error = None
    if fetch_latest:
        try:
            discovered = collector.discover(
                start_time="2022-12-16T00:00:00Z",
                end_time=utc_now(),
                bounding_box=(34.8, 10.3, 35.4, 11.25),
            )
            downloaded = collector.download(discovered, destination) if discovered else []
        except Exception as exc:
            provider_poll_error = {"error_type": type(exc).__name__, "error": str(exc)}
    feature_files = sorted([*destination.glob("**/*.shp"), *destination.glob("**/*.zip")])
    parsed = []
    for path in feature_files:
        try:
            parsed.extend(collector.collect_shapefile(path, query_geometry=box(34.8, 10.3, 35.4, 11.25)))
        except (ValueError, OSError):
            continue
    approved = [
        item
        for item in parsed
        if item.metadata.get("reservoir_association_status") == "APPROVED_GEOMETRY_AND_IDENTIFIER_MATCH"
    ]
    config = load_config()
    reservoir = config["reservoirs"]["GERD"]
    constraints = constraints_from_config(config, "GERD")
    candidates: list[tuple[EvidenceCandidate, Any]] = []
    for evidence in approved:
        metadata = {
            **dict(evidence.metadata),
            "source_quality": dict(evidence.quality_flags),
            "scientific_status": "DIRECT_ALTIMETRY_PENDING_VALIDATION",
            "datum_validation_status": "DIRECT_ALTIMETRY_PENDING_DATUM_VALIDATION",
            "eligible_for_last_verified_state": False,
        }
        candidate = EvidenceCandidate(
            reservoir_id="GERD",
            source_family="DIRECT_SATELLITE_ALTIMETRY",
            source_name="swot",
            source_role="independent_level_observation",
            source_record_id=evidence.identity.provider_record_id,
            provider_version=evidence.identity.provider_version,
            acquisition_time=evidence.identity.acquisition_time,
            processing_time=utc_now(),
            processing_version=PROCESSING_VERSION,
            constraint_version=reservoir["constraint_version"],
            source_hash=evidence.identity.source_hash,
            level_m=evidence.level_m,
            level_uncertainty_m=evidence.uncertainty_m,
            vertical_datum=evidence.vertical_datum,
            hypsometry_version=reservoir["hypsometry_version"],
            calibration_version=reservoir["calibration_version"],
            metadata=metadata,
        )
        candidates.append((candidate, evaluate_candidate(candidate, constraints)))

    inserted = 0
    records_new = 0
    records_revised = 0
    records_unchanged = 0
    with sqlite3.connect(database) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        existing_rows = list(
            conn.execute(
                """SELECT source_record_id,provider_version,processing_version,source_hash
                   FROM reservoir_evidence WHERE reservoir_id='GERD' AND source_name='swot'"""
            )
        )
        existing = {tuple(row) for row in existing_rows}
        existing_record_ids = {str(row[0]) for row in existing_rows}
        pending = [
            (candidate, qc)
            for candidate, qc in candidates
            if (
                candidate.source_record_id,
                candidate.provider_version,
                candidate.processing_version,
                candidate.source_hash,
            )
            not in existing
        ]
        records_new = sum(candidate.source_record_id not in existing_record_ids for candidate, _ in pending)
        records_revised = len(pending) - records_new
        records_unchanged = len(candidates) - len(pending)
        if pending:
            conn.execute("BEGIN IMMEDIATE")
            try:
                _create_shadow_run(conn, run_id)
                for candidate, qc in pending:
                    _, changed = insert_evidence(
                        conn,
                        candidate,
                        qc,
                        daily_run_id=run_id,
                        eligible_override=False,
                    )
                    inserted += int(changed)
                _finish_shadow_run(conn, run_id)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
    association_candidates = sorted(
        {
            str(item.metadata.get("feature_id"))
            for item in parsed
            if item.metadata.get("feature_id")
        }
    )
    inventory = {
        "provider": "NASA PO.DAAC / Earthdata",
        "product": "SWOT Level 2 Lake Single-Pass Vector Product",
        "version": "D",
        "collection_concept_id": "C3233944983-POCLOUD",
        "observation_count": len(parsed),
        "newest_observation": max((item.identity.acquisition_time for item in parsed), default=None),
        "records_new": records_new,
        "records_revised": records_revised,
        "records_unchanged": records_unchanged,
        "source_ids": [item.identity.provider_record_id for item in parsed],
        "source_checksums": [item.identity.content_checksum for item in parsed],
        "datum_metadata": {
            "reported_datum": "WGS84_ELLIPSOID_PROVIDER_CORRECTED",
            "status": "DIRECT_ALTIMETRY_PENDING_VALIDATION",
        },
        "quality_status": "QUALITY_AND_ASSOCIATION_GATED",
        "reservoir_association_status": (
            "APPROVED_IDENTIFIER_AND_GEOMETRY_MATCH" if approved else "PENDING_PRIOR_LAKE_IDENTIFIER_REVIEW"
        ),
        "approved_prior_lake_ids": list(approved_ids),
        "prior_lake_id_candidates": association_candidates,
        "unassigned_feature_fallback_review_count": sum(
            item.metadata.get("reservoir_association_status") == "AMBIGUOUS_RESERVOIR_ASSOCIATION"
            for item in parsed
        ),
        "eligibility_status": "DIRECT_ALTIMETRY_PENDING_VALIDATION",
    }
    atomic_json(OUTPUT / "swot_lakesp_d_inventory.json", inventory)
    return {
        **inventory,
        "status": "SWOT_DIRECT_ALTIMETRY_PENDING_VALIDATION",
        "collection": "SWOT_L2_HR_LakeSP_D",
        "granules_discovered": len(discovered),
        "files_downloaded": len(downloaded),
        "local_feature_files": len(feature_files),
        "geometry_matches": len(parsed),
        "approved_identifier_and_geometry_matches": len(approved),
        "v2_evidence_inserted": inserted,
        "provider_poll_status": "FAILED" if provider_poll_error else "NOT_REQUESTED_OR_COMPLETE",
        "provider_poll_error": provider_poll_error,
        "reason": (
            "GERD SWOT prior-lake identifier has not been scientifically approved"
            if not approved_ids
            else "approved candidates retained pending datum and physical validation"
        ),
    }


def constraints_report(database: Path, *, apply_record: bool) -> dict[str, Any]:
    config = load_config()
    item = config["reservoirs"]["GERD"]
    report = {
        "status": "PHYSICAL_CONSTRAINTS_AND_PHASES_PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "constraint_version": item["constraint_version"],
        "design_metadata": item["design_metadata"],
        "constraint_classes": item["constraint_classes"],
        "reservoir_phase_table": item["phase_aware_constraints"],
        "legacy_1396_41_classification": "PROVISIONAL_CALIBRATED_DOMAIN_NOT_PHYSICAL_MAXIMUM",
        "minimum_operating_590_classification": "OPERATIONAL_LIMIT_NOT_UNIVERSAL_HISTORICAL_FLOOR",
        "record_inserted": False,
    }
    if apply_record:
        physical = item["physical_constraints"]
        sensor = {
            **item["sensor_rules"],
            "constraint_classes": item["constraint_classes"],
            "phase_aware_constraints": item["phase_aware_constraints"],
            "analytical_boundary_status": item["analytical_boundary"]["status"],
            "target_datum_status": item["vertical_datum_approval_status"],
        }
        with sqlite3.connect(database) as conn:
            before = conn.total_changes
            conn.execute(
                """INSERT OR IGNORE INTO reservoir_physical_constraint_version(
                     reservoir_id,constraint_version,boundary_version,boundary_checksum,
                     minimum_physical_area_km2,maximum_physical_area_km2,minimum_physical_level_m,
                     maximum_physical_level_m,maximum_physical_storage_km3,dead_storage_level_m,
                     maximum_operating_level_m,dam_crest_level_m,minimum_valid_coverage,
                     change_rate_rules_json,sensor_rules_json,status)
                   VALUES('GERD',?,?,?,?,?,?,?,?,?,?,?,?,?,?,'SCIENTIFIC_REVIEW_REQUIRED')""",
                (
                    item["constraint_version"],
                    item["boundary_version"],
                    item["boundary_checksum"],
                    0.0,
                    item["design_metadata"]["design_full_supply_area_km2"],
                    0.0,
                    item["design_metadata"]["full_supply_level_m"],
                    item["design_metadata"]["design_storage_km3"],
                    None,
                    item["design_metadata"]["full_supply_level_m"],
                    None,
                    physical["minimum_valid_coverage"],
                    json.dumps(item["change_rate_rules"], sort_keys=True),
                    json.dumps(sensor, sort_keys=True),
                ),
            )
            report["record_inserted"] = conn.total_changes > before
    path = OUTPUT / "constraint_and_phase_review.json"
    atomic_json(path, report)
    phase_path = OUTPUT / "gerd_reservoir_phase_table.csv"
    pd.DataFrame(
        [
            {
                "phase_id": phase_id,
                "reservoir_id": "GERD",
                "phase_name": phase_id,
                "valid_from": values.get("valid_from"),
                "valid_to": values.get("valid_to"),
                "status": values.get("status"),
                "source": values.get("source"),
                "approval_state": values.get("approval_state"),
            }
            for phase_id, values in item["phase_aware_constraints"]["phases"].items()
        ]
    ).to_csv(phase_path, index=False)
    return {**report, "path": str(path.resolve()), "phase_table_path": str(phase_path.resolve())}


def boundary_stage(args: argparse.Namespace) -> dict[str, Any]:
    discovery_path = OUTPUT / "boundary_discovery/discovery_aoi_manifest.json"
    discovery = json.loads(discovery_path.read_text(encoding="utf-8")) if discovery_path.exists() else {}
    if not (discovery.get("convergence") or {}).get("converged"):
        report = {
            "status": "DISCOVERY_AOI_EXPANSION_REQUIRED",
            "approval_state": "NOT_GENERATED_DISCOVERY_AOI_PENDING",
            "discovery_manifest": str(discovery_path.resolve()),
            "discovery_status": discovery.get("status") or "NOT_STARTED",
            "failure": discovery.get("failure"),
            "dahiti_area_status": "DAHITI_AREA_VALIDATION_PENDING",
            "design_mode_status": "DEM_CONDITIONED_BOUNDARY_DEFERRED_DATUM_PENDING",
        }
        directory = OUTPUT / "boundary_qc"
        atomic_json(directory / "boundary_input_readiness.json", report)
        atomic_json(
            directory / "boundary_qc_manifest.json",
            {
                **report,
                "candidate_variants": [],
                "selected_candidate": None,
                "production_registry_modified": False,
            },
        )
        return report
    final_iteration = discovery["iterations"][-1]
    prepared_root = Path(final_iteration["input_directory"])
    prepared_manifest = (
        json.loads((prepared_root / "boundary_inputs_manifest.json").read_text(encoding="utf-8"))
        if (prepared_root / "boundary_inputs_manifest.json").exists()
        else {}
    )
    aligned = prepared_root / "aligned"
    dam_record = prepared_manifest.get("dam_cut_line") or {}
    seed_record = prepared_manifest.get("upstream_seed") or {}
    required = {
        "dem": args.dem or (aligned / "dem.tif"),
        "sentinel1": args.sentinel1 or (aligned / "sentinel1_frequency.tif"),
        "sentinel2": args.sentinel2 or (aligned / "sentinel2_frequency.tif"),
        "landsat": args.landsat or (aligned / "landsat_frequency.tif"),
        "jrc": args.jrc or (aligned / "jrc_occurrence.tif"),
        "dam_cut_line": args.dam_cut_line or (Path(dam_record["path"]) if dam_record.get("path") else None),
    }
    dahiti_area = args.dahiti_area or (prepared_root / "dahiti_surface_area_27208.csv")
    if not dahiti_area.exists():
        dahiti_area = None
    seed_candidates = [
        item
        for item in seed_record.get("candidates") or []
        if not item.get("query_aoi_edge_clipped") and item.get("observed_water_support")
    ]
    if args.upstream_seed_lonlat:
        longitude, latitude = (float(item) for item in args.upstream_seed_lonlat.split(","))
        seed_candidates = [
            {
                "candidate_rank": "OPERATOR_ARGUMENT",
                "longitude": longitude,
                "latitude": latitude,
                "review_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
            }
        ]
    missing = [
        key for key, value in required.items() if value is None or (isinstance(value, Path) and not value.exists())
    ]
    if not seed_candidates:
        missing.append("qualified_upstream_seed_candidates")
    if missing:
        report = {
            "status": "BOUNDARY_SOURCE_INPUTS_REQUIRED",
            "missing": missing,
            "observed_envelope_only_is_not_an_analytical_boundary": True,
            "approval_state": "NOT_GENERATED_SOURCE_INPUTS_PENDING",
            "planned_boundary_version": "GERD_ANALYTICAL_BOUNDARY_V1_CANDIDATE",
            "required_method": "OBSERVED_CONNECTED_MULTISOURCE_WITH_DAM_BARRIER",
            "observed_mode_available_without_design_datum": True,
            "design_mode_status": "DEM_CONDITIONED_BOUNDARY_DEFERRED_DATUM_PENDING",
        }
        directory = OUTPUT / "boundary_qc"
        atomic_json(directory / "boundary_input_readiness.json", report)
        atomic_json(
            directory / "reviewed_gerd_boundary_qc.template.json",
            {
                "boundary_version": "GERD_ANALYTICAL_BOUNDARY_V1_CANDIDATE",
                "geometry_checksum": None,
                "reviewer": None,
                "review_date": None,
                "decision": "PENDING_CANDIDATE_GENERATION",
                "approved_for_imagery_area": False,
                "specific_checks": {
                    key: "PENDING"
                    for key in (
                        "downstream_exclusion",
                        "disconnected_lowland_exclusion",
                        "unrelated_tributary_exclusion",
                        "dam_closure",
                        "full_supply_area_comparison",
                        "dahiti_maximum_area_comparison",
                        "recent_imagery",
                        "historical_imagery",
                        "uncertainty_belt",
                        "upstream_terminal_margins",
                    )
                },
            },
        )
        return report
    variants = []
    variant_root = OUTPUT / "boundary_qc/variants"
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for index, seed in enumerate(seed_candidates):
        label = alphabet[index] if index < len(alphabet) else str(index + 1)
        boundary_version = f"GERD_ANALYTICAL_BOUNDARY_V1_CANDIDATE_SEED_{label}"
        namespace = SimpleNamespace(
            output_directory=variant_root / f"seed_{label}",
            dem=required["dem"],
            dem_height_error=aligned / "dem_height_error.tif",
            sentinel1=required["sentinel1"],
            sentinel1_valid_count=aligned / "sentinel1_valid_count.tif",
            sentinel2=required["sentinel2"],
            sentinel2_valid_count=aligned / "sentinel2_valid_count.tif",
            landsat=required["landsat"],
            landsat_valid_count=aligned / "landsat_valid_count.tif",
            jrc=required["jrc"],
            observed_envelope=aligned / "observed_water_envelope.tif",
            dam_cut_line=required["dam_cut_line"],
            dahiti_area=dahiti_area,
            upstream_seed_lonlat=(float(seed["longitude"]), float(seed["latitude"])),
            dam_barrier_width_m=90.0,
            evidence_support_buffer_m=900.0,
            uncertainty_width_m=150.0,
            source_periods_json=json.dumps(prepared_manifest.get("source_metadata") or {}),
            mode="OBSERVED_CONNECTED_ENVELOPE",
            dem_datum_compatible=False,
            boundary_version=boundary_version,
        )
        variant = build_boundary_qc_package(namespace)
        variant["seed"] = seed
        variants.append(variant)
    comparison_path = OUTPUT / "boundary_qc/boundary_variant_comparison.csv"
    pd.DataFrame(
        [
            {
                "boundary_version": item["boundary_version"],
                "geometry_checksum": item["geometry_checksum"],
                "area_km2": item["area_km2"],
                "perimeter_km": item["perimeter_km"],
                "seed_rank": item["seed"]["candidate_rank"],
                "seed_longitude": item["seed"]["longitude"],
                "seed_latitude": item["seed"]["latitude"],
                "approval_state": item["approval_state"],
            }
            for item in variants
        ]
    ).to_csv(comparison_path, index=False)
    output = {
        "status": "GERD_ANALYTICAL_BOUNDARY_VARIANTS_GENERATED_AWAITING_HUMAN_REVIEW",
        "approval_state": "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "candidate_variants": variants,
        "variant_comparison_table": str(comparison_path.resolve()),
        "selected_candidate": None,
        "dahiti_area_status": (
            "DAHITI_AREA_AVAILABLE_FOR_VALIDATION_ONLY" if dahiti_area else "DAHITI_AREA_VALIDATION_PENDING"
        ),
        "discovery_aoi": discovery,
        "dam_cut_line_validation": {
            **dam_record,
            "geometry_valid": True,
            "principal_outlet_crossing": dam_record.get("crosses_supported_water"),
            "positional_uncertainty_m": None,
            "positional_uncertainty_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
        },
    }
    output["design_level_terrain_conditioned"] = {
        "status": "DEM_CONDITIONED_BOUNDARY_DEFERRED_DATUM_PENDING",
        "generated": False,
        "reason": "NO_APPROVED_DESIGN_LEVEL_TO_COPERNICUS_EGM2008_TRANSFORMATION",
    }
    atomic_json(OUTPUT / "boundary_qc/boundary_qc_manifest.json", output)
    return output


def shadow_rerun_stage() -> dict[str, Any]:
    approved = OUTPUT / "gerd_scientific_approval_package.approved.yaml"
    if not approved.exists():
        return {
            "status": "SHADOW_RERUN_BLOCKED_HUMAN_APPROVALS",
            "required_approved_package": str(approved.resolve()),
            "v1_reads_changed": False,
            "reservoir_evidence_daily_enabled": False,
        }
    decision = yaml.safe_load(approved.read_text(encoding="utf-8"))
    if (
        not isinstance(decision, dict)
        or not decision.get("controlled_shadow_rerun_authorized")
        or decision.get("production_reads_authorized")
        or decision.get("reservoir_evidence_daily_authorized")
    ):
        return {
            "status": "SHADOW_RERUN_BLOCKED_HUMAN_APPROVALS",
            "reason": "APPROVED_PACKAGE_DOES_NOT_SAFELY_AUTHORIZE_CONTROLLED_SHADOW_RERUN",
            "v1_reads_changed": False,
        }
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_gerd_basin_v2_shadow_pilot.py")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def verify(database: Path, baseline_v1: int | None = None) -> dict[str, Any]:
    status = inspect_database(database)
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        duplicate_evidence = conn.execute(
            """SELECT COUNT(*) FROM (SELECT reservoir_id,source_name,source_record_id,
                      provider_version,processing_version,COUNT(*) n FROM reservoir_evidence
                      GROUP BY 1,2,3,4,5 HAVING n>1)"""
        ).fetchone()[0]
        duplicate_revisions = conn.execute(
            """SELECT COUNT(*) FROM (SELECT observation_id,revision_number,COUNT(*) n
                      FROM reservoir_quantity_revision GROUP BY 1,2 HAVING n>1)"""
        ).fetchone()[0]
        ineligible_pointers = conn.execute(
            """SELECT COUNT(*) FROM (
                 SELECT c.revision_id FROM reservoir_current_state c
                 JOIN reservoir_quantity_revision r ON r.revision_id=c.revision_id
                 WHERE r.physical_qc!='PASS'
                 UNION ALL
                 SELECT v.revision_id FROM reservoir_last_verified_state v
                 JOIN reservoir_quantity_revision r ON r.revision_id=v.revision_id
                 WHERE r.scientific_status NOT IN ('ALTIMETRY_CONFIRMED','VALIDATED_REFERENCE'))"""
        ).fetchone()[0]
        snapshot = db_snapshot(database)
        current_v1 = snapshot["gerd_v1_count"]
        answer = fast_answer(conn, "GERD")
        negative = conn.execute(
            """SELECT acquisition_time,area_km2,level_m,qc_state,qc_reasons_json,
                      eligible_for_current_state,eligible_for_verification,accepted_for_calibration
               FROM reservoir_evidence WHERE reservoir_id='GERD'
                 AND source_record_id='gerd-monitoring:2026-07:sentinel1-monthly'
               ORDER BY evidence_id DESC LIMIT 1"""
        ).fetchone()
    valid = all(
        (
            status.current_version == 9,
            not status.pending_versions,
            snapshot["integrity_check"] == "ok",
            snapshot["quick_check"] == "ok",
            not snapshot["foreign_key_errors"],
            duplicate_evidence == 0,
            duplicate_revisions == 0,
            ineligible_pointers == 0,
            baseline_v1 is None or current_v1 == baseline_v1,
        )
    )
    return {
        "valid": valid,
        "database": snapshot,
        "pending_migrations": list(status.pending_versions),
        "duplicate_evidence_identities": duplicate_evidence,
        "duplicate_revision_numbers": duplicate_revisions,
        "ineligible_pointers": ineligible_pointers,
        "v1_gerd_count_unchanged": baseline_v1 is None or current_v1 == baseline_v1,
        "api_blocked_state": {
            "data_status": answer["data_status"],
            "current_best_estimate": answer["current_best_estimate"],
            "last_verified_value": answer["last_verified_value"],
            "latest_reference_observation": answer["latest_reference_observation"],
            "latest_direct_altimetry": answer["latest_direct_altimetry"],
            "warnings": answer["warnings"],
        },
        "july_negative_control": (
            {
                **dict(negative),
                "qc_reasons": json.loads(negative["qc_reasons_json"]),
            }
            if negative
            else {"status": "NEGATIVE_CONTROL_EVIDENCE_MISSING"}
        ),
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--database", type=Path, default=DATABASE)
    value.add_argument("--collect", action="store_true")
    value.add_argument("--collect-dahiti", action="store_true")
    value.add_argument("--collect-icesat2", action="store_true")
    value.add_argument("--collect-swot", action="store_true")
    value.add_argument("--prepare-boundary-inputs", action="store_true")
    value.add_argument("--expand-discovery-aoi", action="store_true")
    value.add_argument("--build-boundary-candidate", action="store_true")
    value.add_argument("--datum-audit", action="store_true")
    value.add_argument("--constraints-report", action="store_true")
    value.add_argument("--threshold-report", action="store_true")
    value.add_argument("--verify", action="store_true")
    value.add_argument("--decision-package", action="store_true")
    value.add_argument("--shadow-rerun", action="store_true")
    value.add_argument("--inventory-only", action="store_true", help="Do not contact ATL13/SWOT providers")
    value.add_argument("--dem", type=Path)
    value.add_argument("--sentinel1", type=Path)
    value.add_argument("--sentinel2", type=Path)
    value.add_argument("--landsat", type=Path)
    value.add_argument("--jrc", type=Path)
    value.add_argument("--dam-cut-line", type=Path)
    value.add_argument("--dahiti-area", type=Path)
    value.add_argument("--upstream-seed-lonlat")
    return value


def main() -> int:
    args = parser().parse_args()
    if not any(
        (
            args.collect,
            args.collect_dahiti,
            args.collect_icesat2,
            args.collect_swot,
            args.prepare_boundary_inputs,
            args.expand_discovery_aoi,
            args.build_boundary_candidate,
            args.datum_audit,
            args.constraints_report,
            args.threshold_report,
            args.verify,
            args.decision_package,
            args.shadow_rerun,
        )
    ):
        raise SystemExit("select at least one controlled stage")
    if inspect_database(args.database).current_version != CURRENT_SCHEMA_VERSION:
        raise SystemExit("GERD V2 scientific-input resolver requires schema 9")
    before = db_snapshot(args.database)
    mutating = args.collect or args.collect_dahiti or args.collect_icesat2 or args.constraints_report
    report: dict[str, Any] = {
        "status": "GERD_V2_SCIENTIFIC_INPUTS_RESOLUTION_IN_PROGRESS",
        "started_at": utc_now(),
        "database_before": before,
        "production_reads_changed": False,
        "reservoir_evidence_daily_enabled": False,
    }
    if mutating:
        report["backup"] = create_backup(args.database)
    run_id = _run_id()
    report["run_id"] = run_id
    failures: list[dict[str, str]] = []

    def stage(name: str, operation) -> None:
        try:
            result = operation()
            report[name] = result
            if isinstance(result, dict) and result.get("provider_poll_status") == "FAILED":
                failures.append(
                    {
                        "stage": name,
                        "error_type": str((result.get("provider_poll_error") or {}).get("error_type")),
                        "error": str((result.get("provider_poll_error") or {}).get("error")),
                    }
                )
            elif name == "discovery_aoi" and isinstance(result, dict) and result.get("failure"):
                embedded = result["failure"]
                failures.append(
                    {
                        "stage": name,
                        "error_type": str(embedded.get("error_type") or "DiscoveryAOIFailure"),
                        "error": str(embedded.get("error") or result.get("status")),
                    }
                )
        except Exception as exc:  # independent providers must not block one another
            failure = {"stage": name, "error_type": type(exc).__name__, "error": str(exc)}
            failures.append(failure)
            report[name] = {"status": "FAILED", **failure}

    try:
        if args.collect or args.constraints_report:
            stage("constraints", lambda: constraints_report(args.database, apply_record=True))
        if args.collect or args.collect_dahiti:
            stage("dahiti", lambda: collect_dahiti(args.database, run_id + "-dahiti"))
        if args.collect or args.collect_icesat2:
            stage(
                "icesat2",
                lambda: collect_icesat2(args.database, run_id + "-icesat2", fetch_latest=not args.inventory_only),
            )
        if args.collect or args.collect_swot:
            stage(
                "swot",
                lambda: collect_swot(args.database, run_id + "-swot", fetch_latest=not args.inventory_only),
            )
        if args.collect or args.prepare_boundary_inputs:
            stage("boundary_inputs", lambda: prepare_boundary_inputs_live())
        if args.collect or args.prepare_boundary_inputs or args.expand_discovery_aoi:
            stage("discovery_aoi", lambda: prepare_discovery_aoi_live())
        if args.collect or args.build_boundary_candidate:
            stage("boundary", lambda: boundary_stage(args))
        if args.collect or args.datum_audit:

            def datum_stage() -> dict[str, Any]:
                audit = build_audit(ROOT / "config/reservoir_vertical_datums.yaml")
                atomic_json(OUTPUT / "vertical_datum_audit.json", audit)
                request = write_provider_request()
                return {
                    "audit": audit,
                    "overlap": build_overlap_report(OUTPUT),
                    "provider_request": str(request.resolve()),
                }

            stage("datum", datum_stage)
        if args.collect or args.threshold_report:
            stage(
                "thresholds",
                lambda: build_threshold_report(ROOT / "calibration/hypsometry_v6_pairs.csv", OUTPUT),
            )
        if args.collect or args.decision_package:
            stage("scientific_decisions", lambda: build_decision_package(OUTPUT))
        if args.shadow_rerun:
            stage("shadow_rerun", shadow_rerun_stage)
        if args.collect or args.verify:
            stage("verification", lambda: verify(args.database, baseline_v1=before["gerd_v1_count"]))
    finally:
        report["stage_failures"] = failures
        report["database_after"] = db_snapshot(args.database)
        report["completed_at"] = utc_now()
        atomic_json(OUTPUT / "scientific_inputs_resolution_latest.json", report)
        atomic_json(OUTPUT / f"scientific_inputs_resolution_{run_id}.json", report)
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
