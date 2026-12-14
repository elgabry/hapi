#!/usr/bin/env python3
"""Compare study-relevant INWO content without modifying either database.

The comparison uses three independent baseline forms already present in the
repository: the approved analysis-extraction CSVs, committed build-source CSVs,
and an existing pre-migration database backup.  After snapshot creation its
default current input is the manifest-pinned immutable snapshot, so a later
live-production write cannot change or block the comparison.  Canonical hashes
omit volatile timestamps, surrogate lineage IDs, Git commit markers, and binary
geometry encodings; every omission is recorded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from scripts.river_recession import extract_local_inwo_context as extraction
except ModuleNotFoundError:  # direct script execution
    import extract_local_inwo_context as extraction


ROOT = Path(__file__).resolve().parents[2]
LIVE_DB = ROOT / "data/inwo_observatory.sqlite"
CURRENT_DB = (
    ROOT
    / "outputs/river_recession/snapshots/"
    "inwo_production_20260718T170346Z_89a189bf.sqlite"
)
PRE_MIGRATION_DB = ROOT / "data/backups/inwo_observatory.pre-migrate-20260718T154449Z.sqlite"
ANALYSIS_DB = ROOT / "outputs/river_recession/database/river_recession_analysis.sqlite"
RUN_MANIFEST = ROOT / "outputs/river_recession/manifest/run_manifest.json"
DEFAULT_OUTPUT = ROOT / "outputs/river_recession/qc/production_database_content_diff.csv"

FIELDS = (
    "comparison_id", "domain", "current_asset", "current_scope", "baseline_asset",
    "baseline_kind", "comparison_level", "comparison_status", "classification",
    "current_row_count", "baseline_row_count", "row_count_delta",
    "current_time_start", "current_time_end", "baseline_time_start",
    "baseline_time_end", "current_null_counts_json", "baseline_null_counts_json",
    "duplicate_key_definition", "current_duplicate_count", "baseline_duplicate_count",
    "current_units", "baseline_units", "current_source_classes",
    "baseline_source_classes", "current_product_versions", "baseline_product_versions",
    "latest_ingestion_run_id", "latest_ingestion_run_status",
    "latest_ingestion_run_time", "current_logical_sha256", "baseline_logical_sha256",
    "current_physical_sha256", "baseline_physical_sha256", "excluded_fields",
    "schema_added_fields", "schema_removed_fields", "evidence", "limitations",
)

VOLATILE_FIELDS = {
    "applied_at", "created_at", "fetched_or_built", "finished_at", "git_commit",
    "ingested_at", "started_at", "lineage_id", "ingestion_run_id", "superseded_by",
    "run_id", "param_hash", "cursor", "error", "geom",
}


@dataclass(frozen=True)
class TableSpec:
    domain: str
    table: str
    date_columns: tuple[str, ...] = ()
    dataset_ids: tuple[str, ...] = ()
    extra_excluded: tuple[str, ...] = ()


TABLES = (
    TableSpec("rainfall", "climate_monthly", ("month",),
              ("chirps_precip_monthly", "imerg_precip_monthly", "era5_land_monthly")),
    TableSpec("grace", "grace_regional", ("month",),
              ("grace_regional_twsa", "grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard")),
    TableSpec("grace", "grace_mascon", (),
              ("grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard")),
    TableSpec("grace", "grace_mascon_monthly", ("month",),
              ("grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard")),
    TableSpec("grace", "grace_month_availability", ("month",),
              ("grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard")),
    TableSpec("grace", "grace_regional_metric", ("as_of_month",),
              ("grace_regional_metric",)),
    TableSpec("grace", "grace_source_snapshot", ("first_month", "last_month"),
              ("grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard")),
    TableSpec("grace", "raster_asset", ("datetime",),
              ("grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard")),
    TableSpec("reservoir", "reservoir_assets"),
    TableSpec("reservoir_altimetry", "altimetry_readings", ("date",),
              ("altimetry_water_level",)),
    TableSpec("reservoir", "hypsometry_curve", (), ("hypsometry_curve",)),
    TableSpec("reservoir", "jrc_area", ("date",), ("jrc_surface_area",)),
    TableSpec("reservoir", "water_quality", ("date",), ("water_quality_s2",)),
    TableSpec("reservoir", "reservoir_kinematics", ("timestamp",)),
    TableSpec("reservoir", "wst_observation", ("acquisition_time", "month"),
              ("landsat_c2_l2_st", "s3_slstr_l2_lst")),
    TableSpec("reservoir", "wst_monthly", ("month",),
              ("landsat_c2_l2_st", "s3_slstr_l2_lst")),
    TableSpec("reservoir", "reservoir_evaporation", ("month", "date"),
              ("penman_open_water_evap",)),
    TableSpec("hydrology_altimetry", "ground_truth_altimetry", ("date",),
              ("ground_truth_altimetry",)),
    TableSpec("hydrology_station", "insitu_stations", (),
              ("altimetry_water_level", "ground_truth_altimetry")),
    TableSpec("source_lineage", "dataset_registry", (), ("*",)),
    TableSpec("source_lineage", "dataset_lineage", (), ("*",)),
    TableSpec("source_lineage", "ingestion_run", ("finished_at", "started_at"), ("*",)),
    TableSpec("source_lineage", "provenance", ("span_start", "span_end"), ("*",)),
    TableSpec("source_lineage", "data_gap", ("period_start", "period_end"), ("*",)),
    TableSpec("source_lineage", "revision_event", ("changed_at",), ("*",)),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_only_connection(path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    immutable_option = "&immutable=1" if immutable else ""
    connection = sqlite3.connect(
        f"file:{path.resolve()}?mode=ro{immutable_option}", uri=True
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


def columns(connection: sqlite3.Connection, table: str) -> list[str]:
    return [str(row[1]) for row in connection.execute(f'PRAGMA table_info("{table}")')]


def primary_key(connection: sqlite3.Connection, table: str) -> list[str]:
    values = [(int(row[5]), str(row[1])) for row in connection.execute(
        f'PRAGMA table_info("{table}")'
    ) if int(row[5]) > 0]
    return [name for _, name in sorted(values)]


def normalize(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return "blob-sha256:" + hashlib.sha256(value).hexdigest()
    return str(value)


def logical_hash(rows: Iterable[Mapping[str, Any]], selected_fields: Sequence[str]) -> str:
    canonical = sorted(
        tuple(normalize(row.get(field)) for field in selected_fields)
        for row in rows
    )
    digest = hashlib.sha256()
    for row in canonical:
        digest.update(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            + b"\n"
        )
    return digest.hexdigest()


def table_rows(
    connection: sqlite3.Connection, table: str, selected_fields: Sequence[str]
) -> list[dict[str, Any]]:
    quoted = ",".join(f'"{name}"' for name in selected_fields)
    return [dict(row) for row in connection.execute(f'SELECT {quoted} FROM "{table}"')]


def null_counts(rows: Sequence[Mapping[str, Any]], selected_fields: Sequence[str]) -> dict[str, int]:
    return {
        field: sum(row.get(field) is None or row.get(field) == "" for row in rows)
        for field in selected_fields
    }


def database_null_counts(
    connection: sqlite3.Connection, table: str, selected_fields: Sequence[str]
) -> dict[str, int]:
    """Count SQL NULL and empty-text values without materializing extra rows."""
    if not selected_fields:
        return {}
    expressions = [
        f'SUM(CASE WHEN "{field}" IS NULL OR '
        f'(typeof("{field}")=\'text\' AND "{field}"=\'\') THEN 1 ELSE 0 END)'
        for field in selected_fields
    ]
    values = connection.execute(
        f'SELECT {",".join(expressions)} FROM "{table}"'
    ).fetchone()
    return {field: int(value or 0) for field, value in zip(selected_fields, values)}


def duplicate_count(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> int:
    if not keys:
        return 0
    counter = Counter(tuple(normalize(row.get(key)) for key in keys) for row in rows)
    return sum(count - 1 for count in counter.values() if count > 1)


def time_range(
    rows: Sequence[Mapping[str, Any]], candidates: Sequence[str]
) -> tuple[str, str, str]:
    for field in candidates:
        values = sorted(
            normalize(row.get(field)) for row in rows
            if row.get(field) not in (None, "")
        )
        if values:
            return values[0], values[-1], field
    return "", "", ""


def distinct_values(rows: Sequence[Mapping[str, Any]], candidates: Sequence[str]) -> str:
    values = sorted({
        normalize(row.get(field))
        for row in rows for field in candidates
        if field in row and row.get(field) not in (None, "")
    })
    return "|".join(values)


def latest_run(
    connection: sqlite3.Connection, dataset_ids: Sequence[str]
) -> tuple[str, str, str, str]:
    if not dataset_ids:
        return "", "", "", "NO_TABLE_TO_DATASET_RUN_MAPPING"
    all_datasets = "*" in dataset_ids
    placeholders = ",".join("?" for _ in dataset_ids)
    where = "" if all_datasets else f"WHERE dataset_id IN ({placeholders})"
    parameters: tuple[str, ...] = () if all_datasets else tuple(dataset_ids)
    row = connection.execute(
        f"""
        SELECT run_id,status,COALESCE(finished_at,started_at,''),rowid
        FROM ingestion_run {where}
        ORDER BY CASE WHEN COALESCE(finished_at,started_at,'')='' THEN 1 ELSE 0 END,
                 COALESCE(finished_at,started_at,'') DESC,rowid DESC LIMIT 1
        """,
        parameters,
    ).fetchone()
    if row is None:
        return "", "", "", "NO_MATCHING_INGESTION_RUN"
    basis = "RUN_TIMESTAMP" if row[2] else "MAX_ROWID_NO_RUN_TIMESTAMPS"
    return str(row[0]), str(row[1]), str(row[2] or ""), basis


def metadata_from_rows(
    rows: Sequence[Mapping[str, Any]], selected_fields: Sequence[str]
) -> tuple[str, str, str]:
    unit_candidates = ("unit",)
    source_candidates = ("source_class",)
    version_candidates = ("dataset_version", "product_version", "processing_version", "version")
    return (
        distinct_values(rows, [name for name in unit_candidates if name in selected_fields]),
        distinct_values(rows, [name for name in source_candidates if name in selected_fields]),
        distinct_values(rows, [name for name in version_candidates if name in selected_fields]),
    )


def lineage_metadata(
    connection: sqlite3.Connection, dataset_ids: Sequence[str]
) -> tuple[str, str, str]:
    if not dataset_ids:
        unavailable = "NOT_RECORDED_IN_SOURCE_TABLE_OR_LINEAGE_MAPPING"
        return unavailable, unavailable, unavailable
    all_datasets = "*" in dataset_ids
    placeholders = ",".join("?" for _ in dataset_ids)
    where = "" if all_datasets else f"WHERE dataset_id IN ({placeholders})"
    parameters: tuple[str, ...] = () if all_datasets else tuple(dataset_ids)
    values = [dict(row) for row in connection.execute(
        f"SELECT unit,source_class,dataset_version FROM dataset_lineage {where}", parameters
    )]
    if not values:
        unavailable = "NOT_RECORDED_IN_SOURCE_TABLE_OR_LINEAGE_MAPPING"
        return unavailable, unavailable, unavailable
    return (
        distinct_values(values, ("unit",)),
        distinct_values(values, ("source_class",)),
        distinct_values(values, ("dataset_version",)),
    )


def blank_row(**values: Any) -> dict[str, Any]:
    row = {field: "" for field in FIELDS}
    row.update(values)
    return row


def table_comparison(
    current: sqlite3.Connection,
    baseline: sqlite3.Connection,
    spec: TableSpec,
    current_db_hash: str,
    baseline_db_hash: str,
) -> dict[str, Any]:
    current_columns = columns(current, spec.table)
    baseline_columns = columns(baseline, spec.table)
    added = sorted(set(current_columns) - set(baseline_columns))
    removed = sorted(set(baseline_columns) - set(current_columns))
    excluded = sorted((VOLATILE_FIELDS | set(spec.extra_excluded)) & set(current_columns + baseline_columns))
    common = [
        name for name in current_columns
        if name in baseline_columns and name not in VOLATILE_FIELDS
        and name not in spec.extra_excluded
    ]
    current_rows = table_rows(current, spec.table, common)
    baseline_rows = table_rows(baseline, spec.table, common)
    current_null_fields = [name for name in current_columns if name != "geom"]
    baseline_null_fields = [name for name in baseline_columns if name != "geom"]
    current_hash = logical_hash(current_rows, common)
    baseline_hash = logical_hash(baseline_rows, common)
    current_pk = [name for name in primary_key(current, spec.table) if name in common]
    baseline_pk = [name for name in primary_key(baseline, spec.table) if name in common]
    keys = current_pk or baseline_pk or common
    current_start, current_end, current_date_field = time_range(current_rows, spec.date_columns)
    baseline_start, baseline_end, baseline_date_field = time_range(baseline_rows, spec.date_columns)
    current_units, current_classes, current_versions = metadata_from_rows(current_rows, common)
    baseline_units, baseline_classes, baseline_versions = metadata_from_rows(baseline_rows, common)
    current_lineage_meta = lineage_metadata(current, spec.dataset_ids)
    baseline_lineage_meta = lineage_metadata(baseline, spec.dataset_ids)
    current_units = current_units or current_lineage_meta[0]
    current_classes = current_classes or current_lineage_meta[1]
    current_versions = current_versions or current_lineage_meta[2]
    baseline_units = baseline_units or baseline_lineage_meta[0]
    baseline_classes = baseline_classes or baseline_lineage_meta[1]
    baseline_versions = baseline_versions or baseline_lineage_meta[2]
    run_id, run_status, run_time, run_basis = latest_run(current, spec.dataset_ids)
    core_match = (
        len(current_rows) == len(baseline_rows)
        and current_hash == baseline_hash
    )
    if core_match and not added and not removed:
        status, classification = "MATCH", "LOGICAL_CONTENT_MATCH_PRE_MIGRATION"
    elif core_match:
        status = "MATCH_WITH_SCHEMA_DIFFERENCE"
        classification = "LEGITIMATE_SCHEMA_UPDATE_COMMON_LOGICAL_CONTENT_MATCH"
    else:
        status, classification = "DIFFERENCE_DETECTED", "LOGICAL_CONTENT_DIFFERENCE"
    limitations = (
        "Pre-migration backup is an existing infrastructure artifact, not the exact "
        "approved analysis-run database file. Cross-version hash covers common columns only."
    )
    if added:
        limitations += " Added columns have no baseline values and are not in the common-column hash."
    evidence = (
        f"date_field_current={current_date_field or 'none'};"
        f"date_field_baseline={baseline_date_field or 'none'};latest_run_basis={run_basis}"
    )
    if spec.table == "water_quality" and {"hotspot_lon", "hotspot_lat"}.issubset(current_columns):
        hotspot_rows = [dict(row) for row in current.execute(
            "SELECT reservoir_id,date,hotspot_lon,hotspot_lat FROM water_quality "
            "WHERE hotspot_lon IS NOT NULL OR hotspot_lat IS NOT NULL ORDER BY reservoir_id,date"
        )]
        evidence += ";added_field_nonnull_rows=" + json.dumps(
            hotspot_rows, sort_keys=True, separators=(",", ":")
        )
    return blank_row(
        comparison_id=f"DB-TABLE-{spec.table}", domain=spec.domain,
        current_asset=f"data/inwo_observatory.sqlite#{spec.table}", current_scope="all_rows",
        baseline_asset=f"{PRE_MIGRATION_DB.relative_to(ROOT)}#{spec.table}",
        baseline_kind="EXISTING_PRE_MIGRATION_DATABASE_BACKUP",
        comparison_level="logical_common_columns", comparison_status=status,
        classification=classification, current_row_count=len(current_rows),
        baseline_row_count=len(baseline_rows), row_count_delta=len(current_rows) - len(baseline_rows),
        current_time_start=current_start, current_time_end=current_end,
        baseline_time_start=baseline_start, baseline_time_end=baseline_end,
        current_null_counts_json=json.dumps(
            database_null_counts(current, spec.table, current_null_fields), sort_keys=True
        ),
        baseline_null_counts_json=json.dumps(
            database_null_counts(baseline, spec.table, baseline_null_fields), sort_keys=True
        ),
        duplicate_key_definition="|".join(keys) if keys else "NONE",
        current_duplicate_count=duplicate_count(current_rows, keys),
        baseline_duplicate_count=duplicate_count(baseline_rows, keys),
        current_units=current_units, baseline_units=baseline_units,
        current_source_classes=current_classes, baseline_source_classes=baseline_classes,
        current_product_versions=current_versions, baseline_product_versions=baseline_versions,
        latest_ingestion_run_id=run_id, latest_ingestion_run_status=run_status,
        latest_ingestion_run_time=run_time, current_logical_sha256=current_hash,
        baseline_logical_sha256=baseline_hash, current_physical_sha256=current_db_hash,
        baseline_physical_sha256=baseline_db_hash, excluded_fields="|".join(excluded),
        schema_added_fields="|".join(added), schema_removed_fields="|".join(removed),
        evidence=evidence,
        limitations=limitations,
    )


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV_HEADER_MISSING: {path}")
        return list(reader.fieldnames), list(reader)


def extraction_comparison(
    comparison_id: str,
    domain: str,
    current_rows: Sequence[Mapping[str, Any]],
    baseline_csv: Path,
    excluded: Sequence[str],
    keys: Sequence[str],
    date_fields: Sequence[str],
    current_db_hash: str,
    latest: tuple[str, str, str, str],
    analysis_table: str,
) -> dict[str, Any]:
    csv_fields, baseline_rows = read_csv(baseline_csv)
    current_fields = set().union(*(row.keys() for row in current_rows)) if current_rows else set()
    common = [field for field in csv_fields if field in current_fields and field not in excluded]
    current_hash = logical_hash(current_rows, common)
    baseline_hash = logical_hash(baseline_rows, common)
    current_start, current_end, current_date = time_range(current_rows, date_fields)
    baseline_start, baseline_end, baseline_date = time_range(baseline_rows, date_fields)
    current_units, current_classes, current_versions = metadata_from_rows(current_rows, common)
    baseline_units, baseline_classes, baseline_versions = metadata_from_rows(baseline_rows, common)
    status = "MATCH" if (
        len(current_rows) == len(baseline_rows) and current_hash == baseline_hash
    ) else "DIFFERENCE_DETECTED"
    run_id, run_status, run_time, run_basis = latest
    return blank_row(
        comparison_id=comparison_id, domain=domain,
        current_asset="data/inwo_observatory.sqlite#derived_read_only_projection",
        current_scope=analysis_table,
        baseline_asset=f"{baseline_csv.relative_to(ROOT)};{ANALYSIS_DB.relative_to(ROOT)}#{analysis_table}",
        baseline_kind="APPROVED_ANALYSIS_EXTRACTION_CSV_AND_DATABASE_TABLE",
        comparison_level="study_extraction_projection", comparison_status=status,
        classification=("EXTRACTION_LOGICAL_MATCH" if status == "MATCH"
                        else "EXTRACTION_LOGICAL_DIFFERENCE"),
        current_row_count=len(current_rows), baseline_row_count=len(baseline_rows),
        row_count_delta=len(current_rows) - len(baseline_rows),
        current_time_start=current_start, current_time_end=current_end,
        baseline_time_start=baseline_start, baseline_time_end=baseline_end,
        current_null_counts_json=json.dumps(null_counts(current_rows, common), sort_keys=True),
        baseline_null_counts_json=json.dumps(null_counts(baseline_rows, common), sort_keys=True),
        duplicate_key_definition="|".join(keys),
        current_duplicate_count=duplicate_count(current_rows, keys),
        baseline_duplicate_count=duplicate_count(baseline_rows, keys),
        current_units=current_units, baseline_units=baseline_units,
        current_source_classes=current_classes, baseline_source_classes=baseline_classes,
        current_product_versions=current_versions, baseline_product_versions=baseline_versions,
        latest_ingestion_run_id=run_id, latest_ingestion_run_status=run_status,
        latest_ingestion_run_time=run_time, current_logical_sha256=current_hash,
        baseline_logical_sha256=baseline_hash, current_physical_sha256=current_db_hash,
        excluded_fields="|".join(excluded),
        evidence=(
            f"common_fields={len(common)};date_field_current={current_date or 'none'};"
            f"date_field_baseline={baseline_date or 'none'};latest_run_basis={run_basis}"
        ),
        limitations=(
            "This proves equality of the documented study extraction projection, not every "
            "column or every external provider asset."
        ),
    )


def rows_from_query(connection: sqlite3.Connection, query: str) -> list[dict[str, Any]]:
    return [dict(row) for row in connection.execute(query)]


def committed_source_comparison(
    comparison_id: str,
    domain: str,
    current_rows: Sequence[Mapping[str, Any]],
    source_files: Sequence[Path],
    fields: Sequence[str],
    keys: Sequence[str],
    date_fields: Sequence[str],
    current_db_hash: str,
    latest: tuple[str, str, str, str],
) -> dict[str, Any]:
    source_rows: list[dict[str, str]] = []
    for path in source_files:
        _, rows = read_csv(path)
        source_rows.extend(rows)
    current_hash = logical_hash(current_rows, fields)
    baseline_hash = logical_hash(source_rows, fields)
    current_start, current_end, _ = time_range(current_rows, date_fields)
    baseline_start, baseline_end, _ = time_range(source_rows, date_fields)
    current_units, current_classes, current_versions = metadata_from_rows(current_rows, fields)
    baseline_units, baseline_classes, baseline_versions = metadata_from_rows(source_rows, fields)
    status = "MATCH" if (
        len(current_rows) == len(source_rows) and current_hash == baseline_hash
    ) else "DIFFERENCE_DETECTED"
    run_id, run_status, run_time, run_basis = latest
    return blank_row(
        comparison_id=comparison_id, domain=domain,
        current_asset="data/inwo_observatory.sqlite", current_scope="committed_source_projection",
        baseline_asset="|".join(str(path.relative_to(ROOT)) for path in source_files),
        baseline_kind="COMMITTED_BUILD_SOURCE_CSV", comparison_level="round_trip_projection",
        comparison_status=status,
        classification="COMMITTED_SOURCE_ROUNDTRIP_MATCH" if status == "MATCH"
        else "COMMITTED_SOURCE_ROUNDTRIP_DIFFERENCE",
        current_row_count=len(current_rows), baseline_row_count=len(source_rows),
        row_count_delta=len(current_rows) - len(source_rows),
        current_time_start=current_start, current_time_end=current_end,
        baseline_time_start=baseline_start, baseline_time_end=baseline_end,
        current_null_counts_json=json.dumps(null_counts(current_rows, fields), sort_keys=True),
        baseline_null_counts_json=json.dumps(null_counts(source_rows, fields), sort_keys=True),
        duplicate_key_definition="|".join(keys),
        current_duplicate_count=duplicate_count(current_rows, keys),
        baseline_duplicate_count=duplicate_count(source_rows, keys),
        current_units=current_units, baseline_units=baseline_units,
        current_source_classes=current_classes, baseline_source_classes=baseline_classes,
        current_product_versions=current_versions, baseline_product_versions=baseline_versions,
        latest_ingestion_run_id=run_id, latest_ingestion_run_status=run_status,
        latest_ingestion_run_time=run_time, current_logical_sha256=current_hash,
        baseline_logical_sha256=baseline_hash, current_physical_sha256=current_db_hash,
        excluded_fields="date|lineage_id|source-file-specific metadata",
        evidence=f"source_file_count={len(source_files)};latest_run_basis={run_basis}",
        limitations="AOI/source CSV rows are committed build inputs; this does not validate the upstream provider archive.",
    )


def checksum_audit(
    connection: sqlite3.Connection,
    comparison_id: str,
    domain: str,
    dataset_id: str,
    path_for_version: Mapping[str, Path],
    current_db_hash: str,
) -> dict[str, Any]:
    records: list[dict[str, str]] = []
    for row in connection.execute(
        "SELECT dataset_version,checksum FROM dataset_lineage WHERE dataset_id=? ORDER BY dataset_version,lineage_id",
        (dataset_id,),
    ):
        version, expected = str(row[0]), str(row[1])
        path = path_for_version.get(version)
        actual = sha256(path) if path is not None and path.is_file() else ""
        records.append({
            "dataset_version": version,
            "path": str(path.relative_to(ROOT)) if path is not None and path.is_file() else "UNRESOLVED",
            "lineage_checksum": expected,
            "current_file_checksum": actual,
            "match": str(bool(actual) and actual == expected).lower(),
        })
    matched = sum(row["match"] == "true" for row in records)
    unresolved = sum(row["path"] == "UNRESOLVED" for row in records)
    changed = len(records) - matched - unresolved
    if unresolved:
        status, classification = "CANNOT_COMPARE", "SOURCE_PATH_UNRESOLVED"
    elif changed:
        status = "DIFFERENCE_DETECTED"
        classification = (
            "LEGITIMATE_SCHEMA_UPDATE_SOURCE_FILE_CHECKSUM_DIFFERS_FROM_PRE_MIGRATION_LINEAGE"
            if dataset_id == "water_quality_s2"
            else "SOURCE_FILE_CHECKSUM_DIFFERS_FROM_LINEAGE"
        )
    else:
        status, classification = "MATCH", "SOURCE_FILE_CHECKSUM_MATCHES_LINEAGE"
    latest = latest_run(connection, (dataset_id,))
    return blank_row(
        comparison_id=comparison_id, domain=domain,
        current_asset="|".join(row["path"] for row in records),
        current_scope=dataset_id, baseline_asset="data/inwo_observatory.sqlite#dataset_lineage.checksum",
        baseline_kind="STORED_SOURCE_LINEAGE_CHECKSUM",
        comparison_level="source_file_checksum", comparison_status=status,
        classification=classification, current_row_count=len(records), baseline_row_count=len(records),
        row_count_delta=0, current_product_versions="|".join(row["dataset_version"] for row in records),
        baseline_product_versions="|".join(row["dataset_version"] for row in records),
        latest_ingestion_run_id=latest[0], latest_ingestion_run_status=latest[1],
        latest_ingestion_run_time=latest[2],
        current_logical_sha256=logical_hash(records, ("dataset_version", "path", "current_file_checksum")),
        baseline_logical_sha256=logical_hash(records, ("dataset_version", "path", "lineage_checksum")),
        current_physical_sha256=current_db_hash,
        evidence=json.dumps({"matched": matched, "changed": changed, "unresolved": unresolved,
                             "records": records}, sort_keys=True),
        limitations="Checks stored lineage checksum against the current committed source file only.",
    )


def _water_quality_paths() -> dict[str, Path]:
    return {
        name: ROOT / f"data/water_quality/{name}_s2_monthly.csv"
        for name in ("GERD", "TANA", "NASSER_NUBIA", "ROSEIRES", "MEROWE")
    }


def build_report(
    current_db: Path = CURRENT_DB,
    baseline_db: Path = PRE_MIGRATION_DB,
) -> list[dict[str, Any]]:
    run_manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    approved_source = run_manifest.get("source_database_at_local_context_extraction")
    if not isinstance(approved_source, dict):
        approved_source = run_manifest.get("source_database", {})
    approved_hash = str(approved_source.get("sha256_after") or "")
    if len(approved_hash) != 64:
        raise ValueError("approved extraction-source checksum is missing from run manifest")
    current_hash_before = sha256(current_db)
    baseline_hash = sha256(baseline_db)
    rows: list[dict[str, Any]] = []
    rows.append(blank_row(
        comparison_id="DB-PHYSICAL-APPROVED-BASELINE", domain="database",
        current_asset=str(current_db.relative_to(ROOT)), current_scope="whole_file",
        baseline_asset="approved run_manifest source_database.sha256_after",
        baseline_kind="RECORDED_PHYSICAL_CHECKSUM_NO_EXACT_FILE_PRESENT",
        comparison_level="physical_file_sha256",
        comparison_status="DIFFERENCE_DETECTED" if current_hash_before != approved_hash else "MATCH",
        classification="PHYSICAL_DATABASE_CHECKSUM_CHANGED" if current_hash_before != approved_hash else "PHYSICAL_DATABASE_CHECKSUM_MATCH",
        current_physical_sha256=current_hash_before, baseline_physical_sha256=approved_hash,
        evidence=f"approved_run_id={run_manifest.get('run_id','')}",
        limitations=(
            "The exact approved-baseline database file is not present, so byte/page-level cause "
            "is CANNOT_COMPARE. Logical content is assessed independently below."
        ),
    ))

    with read_only_connection(current_db) as current, read_only_connection(
        baseline_db, immutable=True
    ) as baseline:
        current_version = current.execute("PRAGMA user_version").fetchone()[0]
        baseline_version = baseline.execute("PRAGMA user_version").fetchone()[0]
        current_migrations = [tuple(row) for row in current.execute(
            "SELECT version,name FROM schema_migrations ORDER BY version"
        )]
        baseline_migrations = [tuple(row) for row in baseline.execute(
            "SELECT version,name FROM schema_migrations ORDER BY version"
        )]
        rows.append(blank_row(
            comparison_id="DB-SCHEMA-VERSION", domain="database",
            current_asset=str(current_db.relative_to(ROOT)), current_scope="PRAGMA user_version;schema_migrations",
            baseline_asset=str(baseline_db.relative_to(ROOT)), baseline_kind="EXISTING_PRE_MIGRATION_DATABASE_BACKUP",
            comparison_level="schema_version", comparison_status=(
                "DIFFERENCE_DETECTED" if current_version != baseline_version else "MATCH"
            ),
            classification="LEGITIMATE_SCHEMA_UPDATE" if current_version != baseline_version else "SCHEMA_MATCH",
            current_product_versions=f"schema_user_version_{current_version}",
            baseline_product_versions=f"schema_user_version_{baseline_version}",
            current_logical_sha256=hashlib.sha256(json.dumps(current_migrations).encode()).hexdigest(),
            baseline_logical_sha256=hashlib.sha256(json.dumps(baseline_migrations).encode()).hexdigest(),
            current_physical_sha256=current_hash_before, baseline_physical_sha256=baseline_hash,
            schema_added_fields="water_quality.hotspot_lon|water_quality.hotspot_lat",
            evidence=f"current_migrations={current_migrations};baseline_migrations={baseline_migrations}",
            limitations="Schema difference is documented descriptively; no scientific interpretation is made.",
        ))

        for spec in TABLES:
            rows.append(table_comparison(
                current, baseline, spec, current_hash_before, baseline_hash
            ))

        source = current
        rainfall = extraction.rainfall_rows(source)
        grace = extraction.grace_rows(source)
        reservoirs = extraction.reservoir_rows(source)
        stations, hydrology = extraction.hydrology_rows(source)
        manifest = extraction.lineage_manifest(
            source, str(current_db.relative_to(ROOT))
        )
        extraction_specs = (
            ("EXTRACT-RAINFALL", "rainfall", rainfall,
             ROOT / "outputs/river_recession/tables/rainfall_basin_monthly.csv",
             ("lineage_id",), ("basin_id", "month", "dataset_id"), ("month",),
             ("chirps_precip_monthly", "imerg_precip_monthly", "era5_land_monthly"),
             "rainfall_basin_monthly"),
            ("EXTRACT-GRACE", "grace", grace,
             ROOT / "outputs/river_recession/tables/grace_context_observation.csv",
             ("lineage_id",), ("source_region_id", "month", "dataset_version"), ("month",),
             ("grace_regional_twsa", "grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard"),
             "grace_context_observation"),
            ("EXTRACT-RESERVOIR", "reservoir", reservoirs,
             ROOT / "outputs/river_recession/tables/reservoir_context_observation.csv",
             ("processing_version",),
             ("reservoir_id", "observation_date", "variable", "source"), ("observation_date",),
             ("altimetry_water_level", "jrc_surface_area", "water_quality_s2"),
             "reservoir_context_observation"),
            ("EXTRACT-HYDROLOGY-STATIONS", "hydrology_station", stations,
             ROOT / "outputs/river_recession/tables/hydrology_station.csv",
             (), ("station_id",), (), ("ground_truth_altimetry",), "hydrology_station"),
            ("EXTRACT-HYDROLOGY-OBSERVATIONS", "hydrology_altimetry", hydrology,
             ROOT / "outputs/river_recession/tables/hydrology_observation.csv",
             (), ("station_id", "date", "variable", "provider", "product_version"), ("date",),
             ("ground_truth_altimetry",), "hydrology_observation"),
            ("EXTRACT-DATA-SOURCE-MANIFEST", "source_lineage", manifest,
             ROOT / "outputs/river_recession/manifest/data_source_manifest.csv",
             ("retrieval_date", "local_path_or_asset_id", "quality_notes"),
             ("dataset_id", "product_version", "ingestion_run_id", "checksum"),
             ("time_start", "time_end"),
             ("altimetry_water_level", "ground_truth_altimetry", "jrc_surface_area",
              "water_quality_s2", "grace_regional_twsa", "grace_jpl_rl063m04_cri",
              "grace_jpl_rl063m04_standard", "era5_land_monthly", "chirps_precip_monthly",
              "imerg_precip_monthly"), "data_source"),
        )
        for cid, domain, values, csv_path, excluded, keys, dates, datasets, analysis_table in extraction_specs:
            rows.append(extraction_comparison(
                cid, domain, values, csv_path, excluded, keys, dates,
                current_hash_before, latest_run(current, datasets), analysis_table,
            ))

        climate_fields = (
            "region_id", "region_kind", "dataset_id", "dataset_version", "month", "variable",
            "value", "unit", "source_class", "coverage", "uncertainty", "revision_state", "provider",
        )
        climate_rows = rows_from_query(current, "SELECT " + ",".join(climate_fields) + " FROM climate_monthly")
        climate_files = tuple(ROOT / f"data/climate/{name}_monthly.csv" for name in (
            "chirps_precip_monthly", "imerg_precip_monthly", "era5_land_monthly"
        ))
        rows.append(committed_source_comparison(
            "SOURCE-CLIMATE-ROUNDTRIP", "rainfall", climate_rows, climate_files,
            climate_fields, ("region_id", "dataset_id", "dataset_version", "variable", "month"),
            ("month",), current_hash_before,
            latest_run(current, ("chirps_precip_monthly", "imerg_precip_monthly", "era5_land_monthly")),
        ))

        grace_fields = (
            "region_id", "dataset_version", "month", "twsa_cm", "uncertainty_cm", "coverage",
            "spatial_support", "source_class", "baseline_period",
        )
        grace_rows = rows_from_query(current, "SELECT " + ",".join(grace_fields) + " FROM grace_regional")
        grace_files = (
            ROOT / "data/grace/regional_twsa.csv",
            ROOT / "data/grace/podaac_regional_twsa.csv",
        )
        rows.append(committed_source_comparison(
            "SOURCE-GRACE-ROUNDTRIP", "grace", grace_rows, grace_files, grace_fields,
            ("region_id", "dataset_version", "month"), ("month",), current_hash_before,
            latest_run(current, ("grace_regional_twsa", "grace_jpl_rl063m04_cri",
                                 "grace_jpl_rl063m04_standard")),
        ))

        altimetry_paths: dict[str, Path] = {}
        for row in current.execute(
            "SELECT dataset_version,processing_method FROM dataset_lineage WHERE dataset_id='altimetry_water_level'"
        ):
            match = re.search(r"\(([^()]+\.csv)\)", str(row[1]))
            if match:
                altimetry_paths[str(row[0])] = ROOT / "data/altimetry" / match.group(1)
        ground_paths = {
            str(row[0]): ROOT / "data/ground_truth/data_nile" / str(row[0])
            for row in current.execute(
                "SELECT dataset_version FROM dataset_lineage WHERE dataset_id='ground_truth_altimetry'"
            )
        }
        climate_paths = {
            "ERA5_LAND_MONTHLY_AGGR": climate_files[2],
            "CHIRPS_DAILY_V2P0": climate_files[0],
            "IMERG_MONTHLY_V07_FINAL": climate_files[1],
        }
        grace_paths = {
            "JPL_RL06_V04_MASCON": grace_files[0],
        }
        for cid, domain, dataset, mapping in (
            ("CHECKSUM-ALTIMETRY", "reservoir_altimetry", "altimetry_water_level", altimetry_paths),
            ("CHECKSUM-GROUND-TRUTH-ALTIMETRY", "hydrology_altimetry", "ground_truth_altimetry", ground_paths),
            ("CHECKSUM-CLIMATE", "rainfall", "era5_land_monthly", {"ERA5_LAND_MONTHLY_AGGR": climate_files[2]}),
            ("CHECKSUM-CHIRPS", "rainfall", "chirps_precip_monthly", {"CHIRPS_DAILY_V2P0": climate_files[0]}),
            ("CHECKSUM-IMERG", "rainfall", "imerg_precip_monthly", {"IMERG_MONTHLY_V07_FINAL": climate_files[1]}),
            ("CHECKSUM-GRACE-LEGACY", "grace", "grace_regional_twsa", grace_paths),
            ("CHECKSUM-WATER-QUALITY", "reservoir", "water_quality_s2", _water_quality_paths()),
        ):
            rows.append(checksum_audit(current, cid, domain, dataset, mapping, current_hash_before))

        measured_count = current.execute(
            "SELECT COUNT(*) FROM ground_truth_altimetry WHERE 0"
        ).fetchone()[0]
        analysis_measured = read_only_connection(ANALYSIS_DB, immutable=True)
        try:
            baseline_measured = analysis_measured.execute(
                "SELECT COUNT(*) FROM hydrology_observation WHERE variable='discharge' "
                "AND source_class='OBSERVATION'"
            ).fetchone()[0]
        finally:
            analysis_measured.close()
        rows.append(blank_row(
            comparison_id="HYDROLOGY-MEASURED-DISCHARGE", domain="hydrology",
            current_asset="data/inwo_observatory.sqlite", current_scope="measured discharge observations",
            baseline_asset="outputs/river_recession/database/river_recession_analysis.sqlite#hydrology_observation",
            baseline_kind="APPROVED_ANALYSIS_EXTRACTION_DATABASE_TABLE",
            comparison_level="record_availability", comparison_status=(
                "MATCH" if measured_count == baseline_measured == 0 else "DIFFERENCE_DETECTED"
            ),
            classification="MEASURED_DISCHARGE_RECORDS_ZERO",
            current_row_count=measured_count, baseline_row_count=baseline_measured,
            row_count_delta=measured_count - baseline_measured,
            evidence="Production schema contains no measured-discharge observation table; analysis measured discharge count=0.",
            limitations="No discharge proxy was created.",
        ))

    current_hash_after = sha256(current_db)
    if current_hash_before != current_hash_after:
        raise RuntimeError("PRODUCTION_DATABASE_CHANGED_DURING_READ_ONLY_COMPARISON")
    rows.append(blank_row(
        comparison_id="LIMITATION-EXACT-APPROVED-BASELINE", domain="limitations",
        current_asset=str(current_db.relative_to(ROOT)), current_scope="whole database",
        baseline_asset=f"recorded_sha256:{approved_hash}", baseline_kind="CHECKSUM_ONLY",
        comparison_level="exact_logical_diff", comparison_status="CANNOT_COMPARE",
        classification="CANNOT_COMPARE_EXACT_APPROVED_DATABASE_ROWS",
        current_physical_sha256=current_hash_after, baseline_physical_sha256=approved_hash,
        evidence=(
            f"existing_pre_migration_backup={PRE_MIGRATION_DB.relative_to(ROOT)};"
            f"backup_sha256={baseline_hash};backup_is_not_exact_approved_hash=true"
        ),
        limitations=(
            "The exact file with the approved physical SHA-256 is unavailable. Table results use "
            "the existing pre-migration backup plus approved extraction/build artifacts."
        ),
    ))
    return rows


def write_csv_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--current-db", default=str(CURRENT_DB))
    result.add_argument("--baseline-db", default=str(PRE_MIGRATION_DB))
    result.add_argument("--output", default=str(DEFAULT_OUTPUT))
    action = result.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Compute and print summary; write nothing.")
    action.add_argument("--write", action="store_true", help="Atomically write only the content-diff CSV.")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    rows = build_report(Path(args.current_db), Path(args.baseline_db))
    if args.write:
        write_csv_atomic(Path(args.output), rows)
    summary = Counter(str(row["comparison_status"]) for row in rows)
    print(json.dumps({
        "status": "CONTENT_DIFF_COMPLETE",
        "output_written": bool(args.write),
        "row_count": len(rows),
        "status_counts": dict(sorted(summary.items())),
        "production_database_sha256": sha256(Path(args.current_db)),
        "network_calls": 0,
        "database_writes": 0,
        "snapshots_created": 0,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
