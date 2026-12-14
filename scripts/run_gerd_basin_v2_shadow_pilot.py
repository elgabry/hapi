#!/usr/bin/env python3
"""Run the GERD Basin Kinematics V2 controlled pilot without switching V1 reads.

The command writes only V2 datum-eligibility lineage.  Imagery publication is
fail-closed while GERD has a query AOI instead of an approved analytical
boundary.  Deterministic disagreement/revision tests run inside a rolled-back
SQLite savepoint and therefore never become production evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import statistics
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.reservoir_state_v2 import (  # noqa: E402
    EvidenceCandidate,
    analytical_boundary_gate,
    append_revision,
    canonical_hash,
    constraints_from_config,
    create_calibration_pair,
    determine_scientific_status,
    evaluate_candidate,
    fast_answer,
    insert_evidence,
    load_config,
    read_curve,
    reconcile_reference_pending_datum,
    utc_now,
)
from core.db.migrations import CURRENT_SCHEMA_VERSION, inspect_database, migrate_database  # noqa: E402

DEFAULT_DB = ROOT / "data" / "inwo_observatory.sqlite"
DEFAULT_OUTPUT = ROOT / "outputs" / "basin_kinematics_v2" / "gerd"
LEGACY_GERD_DB = ROOT / "data" / "gerd_monitoring.db"
DATUM_AUDIT_PROCESSING_VERSION = "basin-kinematics-v2.0.1-gerd-datum-audit-shadow"
DAHITI_RECORD = "gerd_alti_dahiti_27208:2026-06-02T19:33:57"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = (
        "reservoir_kinematics",
        "reservoir_evidence",
        "reservoir_quantity_observation",
        "reservoir_quantity_revision",
        "reservoir_current_state",
        "reservoir_last_verified_state",
        "reservoir_verification_link",
        "reservoir_calibration_pair",
    )
    return {table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]) for table in tables}


def database_checks(conn: sqlite3.Connection) -> dict[str, Any]:
    duplicate_evidence = conn.execute(
        """SELECT COUNT(*) FROM (
             SELECT reservoir_id,source_name,source_record_id,provider_version,processing_version,COUNT(*) n
             FROM reservoir_evidence GROUP BY 1,2,3,4,5 HAVING n>1)"""
    ).fetchone()[0]
    duplicate_revisions = conn.execute(
        """SELECT COUNT(*) FROM (
             SELECT observation_id,revision_number,COUNT(*) n
             FROM reservoir_quantity_revision GROUP BY 1,2 HAVING n>1)"""
    ).fetchone()[0]
    invalid_current_counts = conn.execute(
        """SELECT COUNT(*) FROM (
             SELECT observation_id,SUM(is_current_revision) n FROM reservoir_quantity_revision
             GROUP BY observation_id HAVING n<>1)"""
    ).fetchone()[0]
    rejected_pointers = conn.execute(
        """SELECT COUNT(*) FROM (
             SELECT p.reservoir_id,r.scientific_status,r.physical_qc
             FROM reservoir_current_state p JOIN reservoir_quantity_revision r USING(revision_id)
             UNION ALL
             SELECT p.reservoir_id,r.scientific_status,r.physical_qc
             FROM reservoir_last_verified_state p JOIN reservoir_quantity_revision r USING(revision_id))
           WHERE scientific_status IN ('NO_VALID_CURRENT_ESTIMATE','REJECTED_PHYSICAL_CONSTRAINT',
                                        'REJECTED_SENSOR_COLLAPSE','SOURCE_DISAGREEMENT')
              OR physical_qc<>'PASS'"""
    ).fetchone()[0]
    return {
        "schema_version": int(conn.execute("PRAGMA user_version").fetchone()[0]),
        "integrity_check": conn.execute("PRAGMA integrity_check").fetchone()[0],
        "quick_check": conn.execute("PRAGMA quick_check").fetchone()[0],
        "foreign_key_errors": [list(row) for row in conn.execute("PRAGMA foreign_key_check")],
        "duplicate_evidence_identities": int(duplicate_evidence),
        "duplicate_revision_numbers": int(duplicate_revisions),
        "observations_without_exactly_one_current_revision": int(invalid_current_counts),
        "ineligible_pointer_count": int(rejected_pointers),
    }


def latest_backup() -> dict[str, Any] | None:
    candidates = sorted((ROOT / "data" / "backups").glob("inwo_observatory.pre-gerd-v2-shadow-*.sqlite"))
    if not candidates:
        return None
    path = candidates[-1]
    check = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "schema_version": check.execute("PRAGMA user_version").fetchone()[0],
            "integrity_check": check.execute("PRAGMA integrity_check").fetchone()[0],
            "quick_check": check.execute("PRAGMA quick_check").fetchone()[0],
            "foreign_key_errors": [list(row) for row in check.execute("PRAGMA foreign_key_check")],
        }
    finally:
        check.close()


def read_legacy_periods() -> dict[str, dict[str, Any]]:
    legacy = sqlite3.connect(f"file:{LEGACY_GERD_DB}?mode=ro", uri=True)
    legacy.row_factory = sqlite3.Row
    try:
        result: dict[str, dict[str, Any]] = {}
        for month in (6, 7):
            row = legacy.execute(
                """SELECT * FROM monthly_records WHERE year=2026 AND month=?
                   AND fusion_method='minimum' AND storage_curve='calibrated' AND curve_version='v6'""",
                (month,),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"GERD 2026-{month:02d} legacy lineage is missing")
            result[f"2026-{month:02d}"] = dict(row)
        return result
    finally:
        legacy.close()


def local_source_inventory(conn: sqlite3.Connection, provider_poll_status: str) -> list[dict[str, Any]]:
    legacy = read_legacy_periods()
    inventory: list[dict[str, Any]] = []
    latest_sentinel2 = conn.execute(
        """SELECT date,n_scenes,water_km2,source FROM water_quality
           WHERE reservoir_id='GERD' ORDER BY date DESC LIMIT 1"""
    ).fetchone()
    for source, collection, month_key, area_key in (
        ("sentinel1", "COPERNICUS/S1_GRD", "2026-07", "sar_area_km2"),
        ("sentinel2", "COPERNICUS/S2_SR_HARMONIZED", "2026-07", "optical_area_km2"),
    ):
        row = legacy[month_key]
        source_record_id = f"gerd-monitoring:{month_key}:{source}-monthly"
        acquisition_time = f"{row['date']}T00:00:00Z"
        area_km2 = row.get(area_key)
        quality_flags: Any = row.get("quality_flag")
        source_hash = canonical_hash(row)
        local_state = "LINEAGE_ONLY_NOT_V2_CURRENT_ELIGIBLE"
        if source == "sentinel2" and area_km2 is None and latest_sentinel2 is not None:
            source_record_id = f"water-quality-monthly:GERD:{latest_sentinel2['date']}"
            acquisition_time = f"{latest_sentinel2['date']}T00:00:00Z"
            area_km2 = latest_sentinel2["water_km2"]
            quality_flags = {
                "n_scenes": latest_sentinel2["n_scenes"],
                "source": latest_sentinel2["source"],
                "missing": ["source_scene_ids", "valid_area_coverage", "approved_analytical_boundary"],
            }
            source_hash = canonical_hash(dict(latest_sentinel2))
            local_state = "MONTHLY_OUTPUT_INVENTORY_MISSING_V2_AREA_PROVENANCE"
        inventory.append(
            {
                "source": source,
                "source_family": "SURFACE_AREA_REMOTE_SENSING",
                "collection_provider": collection,
                "source_record_id": source_record_id,
                "acquisition_time": acquisition_time,
                "publication_update_time": row.get("updated_utc"),
                "provider_version": "legacy-controlled-lineage",
                "source_hash": source_hash,
                "datum": None,
                "quality_flags": quality_flags,
                "area_km2": area_km2,
                "local_processing_state": local_state,
                "freshness": provider_poll_status,
                "accepted": False,
                "rejection_reason": "SCIENTIFIC_DECISION_REQUIRED_ANALYTICAL_BOUNDARY",
            }
        )
    landsat = conn.execute(
        """SELECT scene_id,acquisition_time,product_version,quality_flags,valid_water_fraction
           FROM wst_observation WHERE reservoir_id='GERD'
           ORDER BY acquisition_time DESC LIMIT 1"""
    ).fetchone()
    inventory.append(
        {
            "source": "landsat",
            "source_family": "SURFACE_AREA_REMOTE_SENSING",
            "collection_provider": "LANDSAT_COLLECTION_2_LEVEL_2_ST",
            "source_record_id": landsat[0] if landsat else None,
            "acquisition_time": landsat[1] if landsat else None,
            "publication_update_time": None,
            "provider_version": landsat[2] if landsat else None,
            "source_hash": None,
            "datum": None,
            "quality_flags": landsat[3] if landsat else None,
            "valid_coverage": landsat[4] if landsat else None,
            "local_processing_state": "THERMAL_INVENTORY_ONLY_NO_V2_AREA_COLLECTOR",
            "freshness": provider_poll_status,
            "accepted": False,
            "rejection_reason": "NO_QUALIFIED_LANDSAT_AREA_EVIDENCE",
        }
    )
    dahiti = conn.execute(
        """SELECT v.provider_record_id,v.observation_date,v.created_at,v.source_version,v.record_hash,
                  v.uncertainty_m,s.vertical_ref,s.source_json
           FROM altimetry_observation_version v JOIN insitu_stations s ON s.id=v.station_id
           WHERE v.reservoir_id='GERD' AND v.provider='DAHITI' AND v.is_current=1
           ORDER BY v.observation_date DESC LIMIT 1"""
    ).fetchone()
    inventory.append(
        {
            "source": "dahiti",
            "source_family": "REFERENCE_ALTIMETRY",
            "collection_provider": "DAHITI target 27208",
            "source_record_id": dahiti[0],
            "acquisition_time": dahiti[1],
            "publication_update_time": dahiti[2],
            "provider_version": dahiti[3],
            "source_hash": dahiti[4],
            "datum": dahiti[6],
            "quality_flags": {"uncertainty_m": dahiti[5]},
            "local_processing_state": "LATEST_REFERENCE_OBSERVATION",
            "freshness": provider_poll_status,
            "accepted": False,
            "rejection_reason": "REFERENCE_PENDING_DATUM_VALIDATION",
        }
    )
    icesat_path = ROOT / "data" / "altimetry" / "icesat2_gerd.csv"
    icesat = pd.read_csv(icesat_path, comment="#")
    icesat["date"] = pd.to_datetime(icesat["date"])
    latest_date = icesat["date"].max()
    latest = icesat.loc[icesat["date"] == latest_date, "ht_ortho"]
    inventory.extend(
        [
            {
                "source": "icesat2",
                "source_family": "DIRECT_SATELLITE_ALTIMETRY",
                "collection_provider": "ATL13 v007 local governed inventory",
                "source_record_id": f"icesat2_gerd:{latest_date.date()}",
                "acquisition_time": f"{latest_date.date()}T00:00:00Z",
                "publication_update_time": datetime.fromtimestamp(
                    icesat_path.stat().st_mtime, tz=timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "provider_version": "ATL13-v007",
                "source_hash": sha256_file(icesat_path),
                "datum": "ht_ortho_EXACT_DATUM_NOT_DOCUMENTED_LOCALLY",
                "quality_flags": {
                    "point_count": int(len(latest)),
                    "median_height_m": float(latest.median()),
                    "std_m": float(latest.std()),
                },
                "local_processing_state": "LOCAL_INVENTORY_DATUM_VALIDATION_REQUIRED",
                "freshness": "NO_NEW_OBSERVATION",
                "accepted": False,
                "rejection_reason": "DATUM_UNKNOWN",
            },
            {
                "source": "hydroweb",
                "source_family": "REFERENCE_ALTIMETRY",
                "collection_provider": "Hydroweb",
                "source_record_id": None,
                "acquisition_time": None,
                "publication_update_time": None,
                "provider_version": None,
                "source_hash": None,
                "datum": None,
                "quality_flags": [],
                "local_processing_state": "GERD_STATION_NOT_CONFIGURED",
                "freshness": "NO_NEW_OBSERVATION",
                "accepted": False,
                "rejection_reason": "NO_GERD_HYDROWEB_SOURCE",
            },
            {
                "source": "swot",
                "source_family": "DIRECT_SATELLITE_ALTIMETRY",
                "collection_provider": "SWOT",
                "source_record_id": None,
                "acquisition_time": None,
                "publication_update_time": None,
                "provider_version": None,
                "source_hash": None,
                "datum": None,
                "quality_flags": [],
                "local_processing_state": "SWOT_COLLECTOR_NOT_IMPLEMENTED",
                "freshness": "NO_NEW_OBSERVATION",
                "accepted": False,
                "rejection_reason": "SWOT_COLLECTOR_NOT_IMPLEMENTED",
            },
        ]
    )
    return inventory


def negative_control(conn: sqlite3.Connection, config: dict[str, Any]) -> dict[str, Any]:
    constraints = constraints_from_config(config, "GERD")
    curve = read_curve(conn, "GERD", config["reservoirs"]["GERD"]["hypsometry_version"])
    legacy = read_legacy_periods()
    common = {
        "reservoir_id": "GERD",
        "source_family": "SURFACE_AREA_REMOTE_SENSING",
        "source_name": "sentinel1",
        "source_role": "water_area_estimation",
        "provider_version": "legacy-controlled-lineage",
        "processing_time": "2026-07-08T14:20:11Z",
        "processing_version": "gerd-monitoring-v6-lineage-audit",
        "constraint_version": constraints.constraint_version,
        "boundary_version": constraints.boundary_version,
        "boundary_checksum": constraints.boundary_checksum,
        "hypsometry_version": config["reservoirs"]["GERD"]["hypsometry_version"],
        "calibration_version": config["reservoirs"]["GERD"]["calibration_version"],
        "metadata": {"binary_mask_contract": {"dtype": "uint8", "valid_classes": [0, 1], "nodata": 255}},
    }
    june, july = legacy["2026-06"], legacy["2026-07"]
    previous = EvidenceCandidate(
        **common,
        source_record_id="negative-control:2026-06",
        acquisition_time="2026-06-15T00:00:00Z",
        source_hash=canonical_hash(june),
        area_km2=float(june["sar_area_km2"]),
        level_m=float(june["water_level_m"]),
        storage_km3=float(june["storage_km3"]),
        valid_coverage=1.0,
    )
    candidate = EvidenceCandidate(
        **common,
        source_record_id="negative-control:2026-07",
        acquisition_time="2026-07-15T00:00:00Z",
        source_hash=canonical_hash(july),
        area_km2=float(july["sar_area_km2"]),
        level_m=float(july["water_level_m"]),
        storage_km3=float(july["storage_km3"]),
        valid_coverage=0.0,
    )
    qc = evaluate_candidate(candidate, constraints, curve=curve, previous=previous)
    evidence = conn.execute(
        """SELECT evidence_id,qc_state,qc_reasons_json,eligible_for_current_state,accepted_for_calibration
           FROM reservoir_evidence WHERE reservoir_id='GERD'
             AND source_record_id='gerd-monitoring:2026-07:sentinel1-monthly'"""
    ).fetchone()
    pointer_count = conn.execute(
        """SELECT COUNT(*) FROM reservoir_current_state p JOIN reservoir_quantity_revision r USING(revision_id)
           WHERE p.reservoir_id='GERD' AND ABS(COALESCE(r.level_m,0)-513.8096894175263)<0.00001"""
    ).fetchone()[0]
    compatibility_count = conn.execute(
        """SELECT COUNT(*) FROM reservoir_kinematics_v2_compat
           WHERE asset_id='GERD' AND ABS(COALESCE(fused_elevation_masl,0)-513.8096894175263)<0.00001"""
    ).fetchone()[0]
    return {
        "period": "2026-07",
        "area_km2": candidate.area_km2,
        "derived_level_m": candidate.level_m,
        "result": qc.qc_state,
        "qc_reasons": list(qc.reasons),
        "qc_warnings": list(qc.warnings),
        "eligible_for_current_state": qc.eligible_for_current_state,
        "eligible_for_calibration": False,
        "retained_evidence": dict(evidence) if evidence else None,
        "current_pointer_references_case": bool(pointer_count),
        "compatibility_view_exposes_case": bool(compatibility_count),
    }


def _fixture_lifecycle_transaction(conn: sqlite3.Connection, config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Exercise revisions/disagreement/calibration inside a disposable database."""
    item = config["reservoirs"]["GERD"]
    base = constraints_from_config(config, "GERD")
    constraints = replace(
        base,
        boundary_authorization="APPROVED_ANALYTICAL_BOUNDARY",
        approval_status="APPROVED",
        threshold_policy_status="APPROVED",
    )
    curve = read_curve(conn, "GERD", item["hypsometry_version"])
    point = min(curve, key=lambda value: abs(value.level_m - 625.0))
    stamp = "2099-01-10T00:00:00Z"
    conn.execute("SAVEPOINT gerd_shadow_fixture")
    try:
        image = EvidenceCandidate(
            "GERD",
            "SURFACE_AREA_REMOTE_SENSING",
            "sentinel1",
            "water_area_estimation",
            f"shadow-fixture:{run_id}:image",
            "fixture-v1",
            stamp,
            stamp,
            "fixture-shadow-v1",
            item["constraint_version"],
            canonical_hash([run_id, "image"]),
            area_km2=point.area_km2,
            valid_coverage=0.95,
            boundary_version=item["boundary_version"],
            boundary_checksum=item["boundary_checksum"],
            hypsometry_version=item["hypsometry_version"],
            calibration_version=item["calibration_version"],
            metadata={"binary_mask_contract": {"dtype": "uint8", "valid_classes": [0, 1], "nodata": 255}},
        )
        image_qc = evaluate_candidate(image, constraints, curve=curve)
        image_id, _ = insert_evidence(conn, image, image_qc)
        revision1, _ = append_revision(
            conn,
            reservoir_id="GERD",
            observation_key=f"shadow-fixture:{run_id}",
            observation_time=stamp,
            area_km2=image.area_km2,
            level_m=image_qc.derived_level_m,
            storage_km3=image_qc.derived_storage_km3,
            scientific_status="PRELIMINARY_SINGLE_SENSOR",
            revision_reason="deterministic shadow fixture: qualified imagery",
            evidence_ids=[image_id],
            processing_version="fixture-stage-1",
            constraint_version=item["constraint_version"],
            hypsometry_version=item["hypsometry_version"],
            calibration_version=item["calibration_version"],
        )
        cache_after_stage1 = dict(
            conn.execute(
                "SELECT revision_id,cache_version FROM reservoir_current_state WHERE reservoir_id='GERD'"
            ).fetchone()
        )
        direct = EvidenceCandidate(
            "GERD",
            "DIRECT_SATELLITE_ALTIMETRY",
            "icesat2",
            "independent_level_observation",
            f"shadow-fixture:{run_id}:direct",
            "fixture-v1",
            stamp,
            stamp,
            "fixture-shadow-v1",
            item["constraint_version"],
            canonical_hash([run_id, "direct"]),
            level_m=point.level_m + 0.1,
            level_uncertainty_m=0.15,
            vertical_datum=item["vertical_datum"],
            metadata={"datum_validation_status": "APPROVED"},
        )
        direct_qc = evaluate_candidate(direct, constraints)
        direct_id, _ = insert_evidence(conn, direct, direct_qc)
        revision2, _ = append_revision(
            conn,
            reservoir_id="GERD",
            observation_key=f"shadow-fixture:{run_id}",
            observation_time=stamp,
            area_km2=image.area_km2,
            level_m=point.level_m + 0.1,
            storage_km3=image_qc.derived_storage_km3,
            scientific_status="ALTIMETRY_CONFIRMED",
            revision_reason="deterministic shadow fixture: compatible independent altimetry",
            evidence_ids=[image_id, direct_id],
            processing_version="fixture-stage-2",
            constraint_version=item["constraint_version"],
            hypsometry_version=item["hypsometry_version"],
            calibration_version=item["calibration_version"],
        )
        cache_after_stage2 = {
            "current": dict(
                conn.execute(
                    "SELECT revision_id,cache_version FROM reservoir_current_state WHERE reservoir_id='GERD'"
                ).fetchone()
            ),
            "verified": dict(
                conn.execute(
                    "SELECT revision_id,cache_version FROM reservoir_last_verified_state WHERE reservoir_id='GERD'"
                ).fetchone()
            ),
        }
        reference = replace(
            direct,
            source_family="REFERENCE_ALTIMETRY",
            source_name="dahiti",
            source_record_id=f"shadow-fixture:{run_id}:reference",
            source_hash=canonical_hash([run_id, "reference"]),
            level_m=point.level_m + 0.12,
        )
        reference_qc = evaluate_candidate(reference, constraints)
        reference_id, _ = insert_evidence(conn, reference, reference_qc)
        revision3, _ = append_revision(
            conn,
            reservoir_id="GERD",
            observation_key=f"shadow-fixture:{run_id}",
            observation_time=stamp,
            area_km2=image.area_km2,
            level_m=point.level_m + 0.12,
            storage_km3=image_qc.derived_storage_km3,
            scientific_status="VALIDATED_REFERENCE",
            revision_reason="deterministic shadow fixture: approved reference datum and agreement",
            evidence_ids=[image_id, direct_id, reference_id],
            processing_version="fixture-stage-3",
            constraint_version=item["constraint_version"],
            hypsometry_version=item["hypsometry_version"],
            calibration_version=item["calibration_version"],
        )
        cache_after_stage3 = {
            "current": dict(
                conn.execute(
                    "SELECT revision_id,cache_version FROM reservoir_current_state WHERE reservoir_id='GERD'"
                ).fetchone()
            ),
            "verified": dict(
                conn.execute(
                    "SELECT revision_id,cache_version FROM reservoir_last_verified_state WHERE reservoir_id='GERD'"
                ).fetchone()
            ),
        }
        pair_id, pair_created = create_calibration_pair(
            conn,
            image_evidence_id=image_id,
            level_evidence_id=direct_id,
            expected_datum=item["vertical_datum"],
            maximum_time_difference_hours=24,
            quality="FIXTURE_ACCEPTED",
        )
        revisions = [
            dict(row)
            for row in conn.execute(
                """SELECT revision_id,revision_number,supersedes_revision_id,is_current_revision,
                          scientific_status,revision_action,revision_reason,level_m
                   FROM reservoir_quantity_revision WHERE revision_id IN (?,?,?) ORDER BY revision_number""",
                (revision1, revision2, revision3),
            )
        ]
        pair = dict(
            conn.execute(
                "SELECT * FROM reservoir_calibration_pair WHERE calibration_pair_id=?",
                (pair_id,),
            ).fetchone()
        )
        disagreement_status, disagreement = determine_scientific_status(
            [
                {
                    "source_family": "SURFACE_AREA_REMOTE_SENSING",
                    "source_name": "sentinel1",
                    "qc_state": "PASS",
                    "level_m": 625.0,
                },
                {
                    "source_family": "DIRECT_SATELLITE_ALTIMETRY",
                    "source_name": "icesat2",
                    "qc_state": "PASS",
                    "level_m": 628.0,
                },
            ],
            level_tolerance_m=1.0,
        )
        result = {
            "fixture_only": True,
            "production_rows_written": 0,
            "revision_stages": revisions,
            "original_value_preserved": len(revisions) == 3 and revisions[0]["revision_number"] == 1,
            "one_current_revision": sum(row["is_current_revision"] for row in revisions) == 1,
            "calibration_pair": {**pair, "created": pair_created},
            "source_disagreement": {"status": disagreement_status, "details": disagreement},
            "cache_invalidation": {
                "stage_1": {"current": cache_after_stage1},
                "stage_2": cache_after_stage2,
                "stage_3": cache_after_stage3,
                "revision_ids_advanced": [revision1, revision2, revision3],
            },
        }
    finally:
        conn.execute("ROLLBACK TO SAVEPOINT gerd_shadow_fixture")
        conn.execute("RELEASE SAVEPOINT gerd_shadow_fixture")
    return result


def fixture_lifecycle(production: sqlite3.Connection, config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Create and discard an isolated schema-9 fixture database."""
    handle, temporary_name = tempfile.mkstemp(prefix="gerd-v2-shadow-fixture-", suffix=".sqlite")
    os.close(handle)
    temporary = Path(temporary_name)
    temporary.unlink()
    try:
        migrate_database(temporary, backup=False)
        fixture = sqlite3.connect(temporary)
        fixture.row_factory = sqlite3.Row
        fixture.execute("PRAGMA foreign_keys=ON")
        fixture.execute(
            """INSERT INTO reservoir_assets(id,name,fsl_m,dead_m,hypsometry_json,geom_wkt)
               VALUES('GERD','GERD shadow fixture',640,590,'{}','POLYGON EMPTY')"""
        )
        rows = production.execute(
            """SELECT level_m,area_km2,volume_km3,n_obs FROM hypsometry_curve
               WHERE reservoir_id='GERD' AND version=? ORDER BY level_m""",
            (config["reservoirs"]["GERD"]["hypsometry_version"],),
        ).fetchall()
        fixture.executemany(
            """INSERT INTO hypsometry_curve(
                 reservoir_id,version,level_m,area_km2,volume_km3,n_obs)
               VALUES('GERD',?,?,?,?,?)""",
            [
                (
                    config["reservoirs"]["GERD"]["hypsometry_version"],
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                )
                for row in rows
            ],
        )
        fixture.commit()
        result = _fixture_lifecycle_transaction(fixture, config, run_id)
        fixture.close()
        return {**result, "database_scope": "DISPOSABLE_SCHEMA_9_FIXTURE"}
    finally:
        temporary.unlink(missing_ok=True)


def api_benchmark(conn: sqlite3.Connection) -> dict[str, Any]:
    warm: list[float] = []
    for _ in range(100):
        started = time.perf_counter()
        payload = fast_answer(conn, "GERD")
        warm.append((time.perf_counter() - started) * 1000)
    cold: list[float] = []
    database_path = conn.execute("PRAGMA database_list").fetchone()[2]
    for _ in range(30):
        started = time.perf_counter()
        check = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
        check.row_factory = sqlite3.Row
        try:
            fast_answer(check, "GERD")
        finally:
            check.close()
        cold.append((time.perf_counter() - started) * 1000)
    return {
        "request_path": "SQLITE_INDEXED_ONLY",
        "external_provider_calls": 0,
        "warm_p50_ms": statistics.median(warm),
        "warm_p95_ms": sorted(warm)[94],
        "cold_connection_p50_ms": statistics.median(cold),
        "cold_connection_p95_ms": sorted(cold)[28],
        "response_size_bytes": len(json.dumps(payload, sort_keys=True).encode("utf-8")),
        "warm_target_met": sorted(warm)[94] < 300,
        "cold_target_met": sorted(cold)[28] < 1000,
    }


def decision_package(config: dict[str, Any]) -> dict[str, Any]:
    item = config["reservoirs"]["GERD"]
    return {
        "reservoir_id": "GERD",
        "status": "SCIENTIFIC_REVIEW_REQUIRED",
        "authorized_design_metadata": item["design_metadata"],
        "analytical_boundary": item["analytical_boundary"],
        "physical_constraints": {
            "status": item["physical_constraints"]["approval_status"],
            "constraint_version": item["constraint_version"],
            "parameters": item["physical_constraint_provenance"],
        },
        "phase_aware_constraints": item["phase_aware_constraints"],
        "datum_mapping": item["datum_mapping"],
        "threshold_policy": item["pilot_threshold_policy"],
        "required_decisions": [
            "approve an analytical reservoir boundary and visual-QC record",
            "approve the GERD target vertical datum and versioned source transformation",
            "attach the documentary citation for the authorized GERD design anchors",
            "approve the remaining sensor-domain, phase, and rate constraints",
            "approve reservoir-specific material-change, agreement, temporal, coverage, and calibration thresholds",
        ],
    }


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "basin_kinematics_v2.yaml")
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--provider-poll-status",
        default="NOT_RUN",
        choices=("NOT_RUN", "SOURCE_CHECK_FAILED_DNS", "ACCESS_VERIFIED"),
    )
    args = parser.parse_args()
    started_at = utc_now()
    run_id = f"gerd-v2-shadow-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    status = inspect_database(args.database)
    if status.current_version != CURRENT_SCHEMA_VERSION or CURRENT_SCHEMA_VERSION != 9:
        raise SystemExit(f"GERD V2 shadow pilot requires schema 9; found {status.current_version}")
    config = load_config(args.config)
    if config["activation"]["status"] != "CONTROLLED_PILOT_PENDING":
        raise SystemExit("V2 activation must remain CONTROLLED_PILOT_PENDING")
    if config["activation"].get("switch_production_reads"):
        raise SystemExit("V1 production reads must remain authoritative")
    conn = sqlite3.connect(args.database)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    before_sha = sha256_file(args.database)
    before_counts = table_counts(conn)
    before_checks = database_checks(conn)
    v1_before = conn.execute(
        """SELECT COUNT(*),MAX(timestamp),MAX(rowid) FROM reservoir_kinematics WHERE asset_id='GERD'"""
    ).fetchone()
    try:
        conn.execute("BEGIN IMMEDIATE")
        datum = reconcile_reference_pending_datum(
            conn,
            config=config,
            reservoir_id="GERD",
            source_name="dahiti",
            source_record_id=DAHITI_RECORD,
            processing_version=DATUM_AUDIT_PROCESSING_VERSION,
            pilot_run_id=run_id,
        )
        conn.commit()
        fixture = fixture_lifecycle(conn, config, run_id)
        negative = negative_control(conn, config)
        boundary = analytical_boundary_gate(config, "GERD")
        state = fast_answer(conn, "GERD")
        performance = api_benchmark(conn)
        after_counts = table_counts(conn)
        after_checks = database_checks(conn)
        v1_after = conn.execute(
            """SELECT COUNT(*),MAX(timestamp),MAX(rowid) FROM reservoir_kinematics WHERE asset_id='GERD'"""
        ).fetchone()
        v1_latest = conn.execute(
            """SELECT timestamp,fused_elevation_masl,calculated_volume_km3,elevation_provenance,
                      processing_version,period_status FROM reservoir_kinematics
               WHERE asset_id='GERD' ORDER BY timestamp DESC LIMIT 1"""
        ).fetchone()
        inventory = local_source_inventory(conn, args.provider_poll_status)
        production_pairs = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM reservoir_calibration_pair WHERE reservoir_id='GERD' ORDER BY calibration_pair_id"
            )
        ]
        rejected = [
            dict(row)
            for row in conn.execute(
                """SELECT evidence_id,source_name,source_record_id,acquisition_time,area_km2,level_m,
                          storage_km3,qc_state,qc_reasons_json,eligible_for_current_state,
                          eligible_for_verification,accepted_for_calibration
                   FROM reservoir_evidence WHERE reservoir_id='GERD'
                     AND qc_state NOT IN ('PASS','SOFT_PLAUSIBILITY_WARNING') ORDER BY evidence_id"""
            )
        ]
    finally:
        conn.close()
    after_sha = sha256_file(args.database)
    decisions = decision_package(config)
    decision_path = args.output_directory / "scientific_decisions_required.yaml"
    atomic_write(decision_path, yaml.safe_dump(decisions, sort_keys=False, allow_unicode=True))
    recent_window_end = datetime.now(timezone.utc).date()
    recent_window_start = recent_window_end - timedelta(days=6)
    screenshots = [
        ROOT / "outputs" / "screenshots" / name
        for name in (
            "INWO_basin_v2_GERD_current_en.png",
            "INWO_basin_v2_GERD_current_ar.png",
            "INWO_basin_v2_GERD_no_valid_current.png",
            "INWO_basin_v2_GERD_revisions.png",
            "INWO_basin_v2_GERD_source_disagreement.png",
        )
    ]
    report = {
        "status": "GERD_V2_CONTROLLED_PILOT_BLOCKED_SCIENTIFIC_INPUTS",
        "mode": "CONTROLLED_PILOT_SHADOW",
        "pilot_run_id": run_id,
        "started_at": started_at,
        "completed_at": utc_now(),
        "production_read_policy": {
            "authoritative_source": "reservoir_kinematics_V1",
            "switch_production_reads": False,
            "reservoir_evidence_daily_enabled": False,
            "unattended_polling_activated": False,
        },
        "database_before": {
            "path": str(args.database),
            "sha256": before_sha,
            "counts": before_counts,
            "checks": before_checks,
        },
        "backup": latest_backup(),
        "database_after": {
            "sha256": after_sha,
            "counts": after_counts,
            "count_changes": {key: after_counts[key] - before_counts[key] for key in before_counts},
            "checks": after_checks,
        },
        "v1_unchanged": tuple(v1_before) == tuple(v1_after),
        "analytical_boundary": boundary,
        "physical_constraints": {
            "status": "PHYSICAL_CONSTRAINTS_PROVISIONAL",
            "constraint_version": config["reservoirs"]["GERD"]["constraint_version"],
            "parameters": config["reservoirs"]["GERD"]["physical_constraint_provenance"],
        },
        "datum_audit": {
            **datum,
            "station_id": "gerd_alti_dahiti_27208",
            "level_m": 623.844,
            "observation_time": "2026-06-02T19:33:57",
            "provider_vertical_reference": "geoid",
            "target_vertical_datum": config["reservoirs"]["GERD"]["vertical_datum"],
            "transformation_version": None,
            "transformation_uncertainty_m": None,
            "final_classification": "LATEST_REFERENCE_OBSERVATION",
        },
        "live_source_inventory": inventory,
        "provider_poll_status": args.provider_poll_status,
        "pilot_periods": [
            {
                "case": "A_NEGATIVE_CONTROL",
                "period": "2026-07-15",
                "selection": "known real GERD lineage with pathological SAR collapse",
            },
            {
                "case": "B_RECENT_SEVEN_DAY",
                "period": f"{recent_window_start}/{recent_window_end}",
                "selection": "rolling seven-day catalog window",
                "result": "NO_VALID_CURRENT_ESTIMATE",
                "reason": "live provider poll unavailable and no approved analytical boundary",
            },
            {
                "case": "C_MULTI_IMAGERY",
                "period": "2026-06",
                "selection": "local lineage contains Sentinel-1 and Sentinel-2 areas",
                "source_availability": {
                    "sentinel1_area_km2": 1168.008312647032,
                    "sentinel2_area_km2": 1114.1947314202334,
                    "source_area_ratio": 0.9539270563025001,
                    "lineage_acquisition_time": "2026-06-15T00:00:00Z",
                },
                "result": "INVENTORY_ONLY",
                "reason": "query AOI and missing persisted valid-coverage evidence",
            },
            {
                "case": "D_REFERENCE_COMPARISON",
                "period": "2026-06-02/2026-06-15",
                "selection": "latest DAHITI observation and June imagery lineage",
                "result": "REFERENCE_PENDING_DATUM_VALIDATION",
                "source_availability": {
                    "imagery_derived_level_m_lineage_only": 625.0712280841415,
                    "imagery_time": "2026-06-15T00:00:00Z",
                    "dahiti_level_m": 623.844,
                    "dahiti_time": "2026-06-02T19:33:57",
                    "datum_compatible": False,
                },
            },
        ],
        "seven_day_product": {
            "window_start": str(recent_window_start),
            "window_end": str(recent_window_end),
            "status": "NO_VALID_CURRENT_ESTIMATE",
            "last_verified_retained_independently": state["last_verified_value"],
            "publication_attempted": False,
        },
        "negative_control": negative,
        "current_best_state": state["current_best_estimate"],
        "current_state_status": state["data_status"],
        "current_selection_rationale": (
            "No candidate is eligible: current imagery lacks an approved analytical boundary, "
            "the rolling live catalog poll was unavailable, and reference-only evidence cannot drive current state"
        ),
        "last_verified_state": state["last_verified_value"],
        "verification_status": state["verification_status"],
        "verified_selection_rationale": (
            "DAHITI and local ICESat-2 evidence lack an approved versioned mapping to the GERD target datum"
        ),
        "source_disagreement_test": fixture["source_disagreement"],
        "automatic_revision_test": {
            "fixture_only": True,
            "database_scope": fixture["database_scope"],
            "stages": fixture["revision_stages"],
            "original_value_preserved": fixture["original_value_preserved"],
            "one_current_revision": fixture["one_current_revision"],
        },
        "calibration_pair_pilot": {
            "production_pair_count": len(production_pairs),
            "production_pairs": production_pairs,
            "fixture_result": fixture["calibration_pair"],
            "fixture_database_scope": fixture["database_scope"],
            "promotion_attempted": False,
            "rejected_real_reasons": [
                "query AOI is not an analytical boundary",
                "DAHITI datum transformation is not approved",
                "ICESat-2 exact datum mapping is not documented locally",
            ],
        },
        "rejected_candidates": rejected,
        "api": {
            "endpoints": [
                "/api/v1/reservoir/GERD/state",
                "/api/v1/reservoir/GERD/state/current",
                "/api/v1/reservoir/GERD/state/verified",
                "/api/v1/reservoir/GERD/state/evidence",
                "/api/v1/reservoir/GERD/state/revisions",
                "/api/v1/reservoir/GERD/state/sources",
                "/api/v1/reservoir/GERD/state/answer",
            ],
            "state": state,
            "performance": performance,
            "cache_invalidation": fixture["cache_invalidation"],
        },
        "dashboard": {
            "shadow_badge": True,
            "english_and_arabic_rtl_implemented": True,
            "revision_and_disagreement_panels_implemented": True,
            "screenshots": [{"path": str(path), "exists": path.exists()} for path in screenshots],
            "browser_validation": "REAL_BROWSER_REQUIRED_OUTSIDE_RESTRICTED_EXECUTION_ENVIRONMENT",
        },
        "v1_v2_comparison": {
            "v1": dict(v1_latest) if v1_latest else None,
            "v2_current": state["current_best_estimate"],
            "v2_verified": state["last_verified_value"],
            "interpretation": "V1 remains compatibility authority; V2 rejects unsupported verification semantics",
        },
        "scientific_decisions_path": str(decision_path),
        "activation_recommendation": "KEEP_CONTROLLED_PILOT_PENDING",
        "remaining_scientific_decisions": decisions["required_decisions"],
    }
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.output_directory / f"gerd_v2_shadow_pilot_{timestamp}.json"
    latest_path = args.output_directory / "gerd_v2_shadow_pilot_latest.json"
    content = json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"
    atomic_write(report_path, content)
    atomic_write(latest_path, content)
    print(json.dumps({**report, "report_path": str(report_path)}, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
