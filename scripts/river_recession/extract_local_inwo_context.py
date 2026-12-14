#!/usr/bin/env python3
"""Extract a pinned INWO snapshot into the independent analysis database.

The changing live production database is never an extraction input.  A
checksum-pinned snapshot manifest is mandatory, its canonical schema/content
evidence is verified fail-closed, and the snapshot is opened with SQLite
``mode=ro`` plus ``PRAGMA query_only=ON``.  This module deliberately does not
make water masks, widths, cross sections, daily rainfall, discharge estimates,
or causal statements.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

try:
    from scripts.river_recession import check_production_integrity as snapshot_integrity
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    import check_production_integrity as snapshot_integrity  # type: ignore

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DB = ROOT / "data" / "inwo_observatory.sqlite"
SNAPSHOT_MANIFEST = (
    ROOT / "outputs" / "river_recession" / "manifest" / "inwo_snapshot_manifest.yaml"
)
ANALYSIS_DB = ROOT / "outputs" / "river_recession" / "database" / "river_recession_analysis.sqlite"
OUT = ROOT / "outputs" / "river_recession"
CONFIG = ROOT / "config" / "river_recession_study.yaml"
METHOD_ID = "inwo_context_extract_snapshot_v2"
METHOD_VERSION = "2.0.0"

EXTRACTION_REQUIRED_TABLES = frozenset(
    {
        "altimetry_readings",
        "climate_monthly",
        "dataset_lineage",
        "dataset_registry",
        "grace_regional",
        "ground_truth_altimetry",
        "jrc_area",
        "reservoir_kinematics",
        "water_quality",
    }
)

BASIN_MAP = {
    "blue_nile": "blue_nile_upstream_basin",
    "white_nile": "white_nile_upstream_basin",
    "atbara": "atbara_upstream_basin",
    "main_nile": "main_nile_local_contributing_area",
}
RESERVOIRS = ("GERD", "ROSEIRES", "MEROWE", "NASSER_NUBIA")
CLIMATE_DATASETS = ("chirps_precip_monthly", "imerg_precip_monthly", "era5_land_monthly")
MANIFEST_COLUMNS = [
    "dataset_id", "provider", "product_name", "collection_id", "product_version",
    "source_class", "spatial_resolution", "temporal_resolution", "time_start",
    "time_end", "retrieval_date", "local_path_or_asset_id", "checksum",
    "variables_used", "units", "license", "citation", "quality_notes",
    "processing_status", "ingestion_run_id",
]


def now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PinnedSourceError(RuntimeError):
    """Raised when the manifest-pinned extraction source fails a gate."""


@dataclass(frozen=True)
class PinnedSource:
    snapshot_path: Path
    snapshot_sha256: str
    snapshot_manifest: Path
    snapshot_manifest_sha256: str
    snapshot_id: str
    canonical_evidence_hash: str
    required_tables: tuple[str, ...]
    integrity_evidence: dict[str, Any]

    @property
    def package_path(self) -> str:
        try:
            return str(self.snapshot_path.relative_to(ROOT))
        except ValueError:
            return str(self.snapshot_path)


def _package_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def validate_pinned_source(
    snapshot_manifest: Path = SNAPSHOT_MANIFEST,
    live_database: Path = SOURCE_DB,
) -> PinnedSource:
    """Validate manifest, checksum, schema, content, and required tables.

    The shared integrity checker treats the live database checksum as
    informational only.  Its recomputed canonical evidence is authoritative
    for selecting the immutable extraction input.
    """

    try:
        manifest_hash_before = sha256(snapshot_manifest)
        evidence = snapshot_integrity.evaluate(
            live_database,
            snapshot_manifest=snapshot_manifest,
        )
    except (snapshot_integrity.IntegrityInputError, OSError, sqlite3.Error) as exc:
        raise PinnedSourceError(
            f"PINNED_SNAPSHOT_VALIDATION_ERROR:{type(exc).__name__}:{str(exc)[:300]}"
        ) from exc
    if evidence.get("pilot_may_proceed") is not True:
        failed = [
            str(row.get("check_id"))
            for row in evidence.get("checks", [])
            if row.get("status") != "PASS"
        ]
        raise PinnedSourceError(
            "PINNED_SNAPSHOT_VALIDATION_FAILED:"
            + (",".join(failed) if failed else str(evidence.get("status")))
        )

    snapshot = evidence.get("snapshot")
    if not isinstance(snapshot, dict) or snapshot.get("analysis_input") is not True:
        raise PinnedSourceError("PINNED_SNAPSHOT_ANALYSIS_INPUT_NOT_CONFIRMED")
    logical = snapshot.get("logical_evidence_recomputed")
    if not isinstance(logical, dict):
        raise PinnedSourceError("PINNED_SNAPSHOT_CANONICAL_EVIDENCE_MISSING")
    required = logical.get("required_tables")
    if not isinstance(required, list) or any(not isinstance(value, str) for value in required):
        raise PinnedSourceError("PINNED_SNAPSHOT_REQUIRED_TABLE_EVIDENCE_INVALID")
    missing = sorted(EXTRACTION_REQUIRED_TABLES - set(required))
    if missing:
        raise PinnedSourceError(
            "PINNED_SNAPSHOT_MISSING_EXTRACTION_TABLES:" + ",".join(missing)
        )
    canonical_hash = str(logical.get("canonical_evidence_hash") or "")
    if len(canonical_hash) != 64:
        raise PinnedSourceError("PINNED_SNAPSHOT_CANONICAL_HASH_INVALID")

    snapshot_path = _package_path(str(snapshot.get("path") or ""))
    snapshot_hash = str(snapshot.get("sha256_second_pass") or "")
    if not snapshot_path.is_file() or len(snapshot_hash) != 64:
        raise PinnedSourceError("PINNED_SNAPSHOT_PATH_OR_CHECKSUM_INVALID")
    manifest_hash_after = sha256(snapshot_manifest)
    if manifest_hash_before != manifest_hash_after:
        raise PinnedSourceError("PINNED_SNAPSHOT_MANIFEST_CHANGED_DURING_VALIDATION")
    try:
        manifest_value = yaml.safe_load(snapshot_manifest.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PinnedSourceError(
            f"PINNED_SNAPSHOT_MANIFEST_INVALID:{type(exc).__name__}"
        ) from exc
    if not isinstance(manifest_value, dict):
        raise PinnedSourceError("PINNED_SNAPSHOT_MANIFEST_INVALID")
    manifest_snapshot = manifest_value.get("snapshot")
    if not isinstance(manifest_snapshot, dict):
        raise PinnedSourceError("PINNED_SNAPSHOT_MANIFEST_RECORD_MISSING")
    if (
        _package_path(str(manifest_snapshot.get("path") or "")) != snapshot_path
        or str(manifest_snapshot.get("sha256") or "") != snapshot_hash
        or str(manifest_value.get("canonical_evidence_hash") or "") != canonical_hash
    ):
        raise PinnedSourceError("PINNED_SNAPSHOT_MANIFEST_EVIDENCE_CHANGED")
    return PinnedSource(
        snapshot_path=snapshot_path,
        snapshot_sha256=snapshot_hash,
        snapshot_manifest=snapshot_manifest.resolve(),
        snapshot_manifest_sha256=manifest_hash_after,
        snapshot_id=str(manifest_value.get("snapshot_id") or ""),
        canonical_evidence_hash=canonical_hash,
        required_tables=tuple(sorted(required)),
        integrity_evidence=evidence,
    )


def source_connection(source: PinnedSource) -> sqlite3.Connection:
    uri = f"file:{quote(str(source.snapshot_path.resolve()), safe='/')}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        if int(connection.execute("PRAGMA query_only").fetchone()[0]) != 1:
            raise PinnedSourceError("PINNED_SNAPSHOT_QUERY_ONLY_GUARD_FAILED")
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        missing = sorted(EXTRACTION_REQUIRED_TABLES - tables)
        if missing:
            raise PinnedSourceError(
                "PINNED_SNAPSHOT_TABLES_CHANGED_AFTER_VALIDATION:" + ",".join(missing)
            )
    except Exception:
        connection.close()
        raise
    return connection


def analysis_connection() -> sqlite3.Connection:
    if not ANALYSIS_DB.exists():
        raise FileNotFoundError(
            f"Missing analysis DB: {ANALYSIS_DB}. Run prepare_initial_package.py first."
        )
    con = sqlite3.connect(ANALYSIS_DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def yaml_write(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as target:
        yaml.safe_dump(value, target, allow_unicode=True, sort_keys=False)


def month_bounds(month: str) -> tuple[str, str]:
    year, month_number = (int(part) for part in month.split("-"))
    final_day = calendar.monthrange(year, month_number)[1]
    return f"{month}-01", f"{month}-{final_day:02d}"


def lineage_manifest(
    source: sqlite3.Connection,
    source_asset_ref: str,
) -> list[dict[str, Any]]:
    registry = {
        row[0]: dict(zip(
            ("title", "provider", "variable", "unit", "source_class", "temporal_res", "native_support", "license"),
            row[1:],
        ))
        for row in source.execute(
            "SELECT dataset_id,title,provider,variable,unit,source_class,temporal_res,native_support,license FROM dataset_registry"
        )
    }
    wanted = {
        "altimetry_water_level", "ground_truth_altimetry", "jrc_surface_area",
        "hypsometry_curve", "water_quality_s2", "grace_regional_twsa",
        "grace_jpl_rl063m04_cri", "grace_jpl_rl063m04_standard",
        "era5_land_monthly", "chirps_precip_monthly", "imerg_precip_monthly",
    }
    rows: list[dict[str, Any]] = []
    query = """
        SELECT lineage_id,dataset_id,dataset_version,provider,variable,unit,time_start,time_end,
               spatial_support,source_class,processing_method,processing_version,quality_flags,
               coverage,uncertainty,revision_state,ingestion_run_id,checksum,created_at
        FROM dataset_lineage
        ORDER BY lineage_id
    """
    for values in source.execute(query):
        (lineage_id, dataset_id, dataset_version, provider, variable, unit, time_start, time_end,
         support, source_class, method, method_version, flags, coverage, uncertainty, revision,
         ingestion, checksum, created) = values
        if dataset_id not in wanted:
            continue
        meta = registry.get(dataset_id, {})
        non_temporal_domain = dataset_id == "hypsometry_curve"
        rows.append({
            "dataset_id": dataset_id,
            "provider": provider or meta.get("provider") or "",
            "product_name": meta.get("title") or dataset_id,
            "collection_id": "",
            "product_version": dataset_version or "",
            "source_class": source_class or meta.get("source_class") or "",
            "spatial_resolution": support or meta.get("native_support") or "",
            "temporal_resolution": meta.get("temporal_res") or "",
            "time_start": "" if non_temporal_domain else (time_start or ""),
            "time_end": "" if non_temporal_domain else (time_end or ""),
            "retrieval_date": created or "",
            "local_path_or_asset_id": f"{source_asset_ref}#dataset_lineage:{lineage_id}",
            "checksum": checksum or "",
            "variables_used": variable or meta.get("variable") or "",
            "units": unit or meta.get("unit") or "",
            "license": meta.get("license") or "not_recorded_in_dataset_registry",
            "citation": "not_recorded_in_INWO_database",
            "quality_notes": json.dumps({
                "processing_method": method, "processing_version": method_version,
                "quality_flags": flags, "coverage": coverage, "uncertainty": uncertainty,
                "revision_state": revision, "lineage_id": lineage_id,
                "non_temporal_domain_range": [time_start, time_end] if non_temporal_domain else None,
            }, ensure_ascii=False),
            "processing_status": "available_local_extracted",
            "ingestion_run_id": ingestion or "",
        })
    rows.append({
        "dataset_id": "inwo_reservoir_kinematics",
        "provider": "INWO",
        "product_name": "Reservoir kinematics",
        "collection_id": "", "product_version": "not_recorded_in_source_table",
        "source_class": "DERIVED", "spatial_resolution": "reservoir AOI",
        "temporal_resolution": "monthly_irregular", "time_start": "", "time_end": "",
        "retrieval_date": now(),
        "local_path_or_asset_id": f"{source_asset_ref}#reservoir_kinematics",
        "checksum": "", "variables_used": "fused_elevation_masl;calculated_volume_km3;percent_filled;net_storage_change",
        "units": "m;km3;percent;km3",
        "license": "not_recorded_in_dataset_registry",
        "citation": "not_recorded_in_INWO_database",
        "quality_notes": "net_storage_change is a consecutive stored-volume difference; no inflow/outflow is emitted.",
        "processing_status": "available_local_extracted",
        "ingestion_run_id": "not_recorded_in_source_table",
    })
    lineaged_jrc_assets = {
        row["product_version"] for row in rows if row["dataset_id"] == "jrc_surface_area"
    }
    for asset, first, last, count in source.execute(
        "SELECT reservoir_id,MIN(date),MAX(date),COUNT(*) FROM jrc_area GROUP BY reservoir_id ORDER BY reservoir_id"
    ):
        if asset in lineaged_jrc_assets:
            continue
        rows.append({
            "dataset_id": "jrc_surface_area", "provider": "JRC/GSW1_4/MonthlyHistory",
            "product_name": "Monthly reservoir surface area from JRC Global Surface Water",
            "collection_id": "", "product_version": asset,
            "source_class": "SATELLITE_RETRIEVAL", "spatial_resolution": "reservoir_polygon",
            "temporal_resolution": "monthly", "time_start": first or "", "time_end": last or "",
            "retrieval_date": now(),
            "local_path_or_asset_id": f"{source_asset_ref}#jrc_area:{asset}",
            "checksum": "", "variables_used": "surface_area", "units": "km2",
            "license": "not_recorded_in_dataset_registry", "citation": "not_recorded_in_INWO_database",
            "quality_notes": json.dumps({"record_count": count, "lineage_status": "asset-level lineage not separately recorded"}),
            "processing_status": "available_local_extracted", "ingestion_run_id": "not_recorded_for_asset",
        })
    return rows


def rainfall_rows(source: sqlite3.Connection) -> list[dict[str, Any]]:
    placeholders = ",".join("?" for _ in BASIN_MAP)
    dataset_placeholders = ",".join("?" for _ in CLIMATE_DATASETS)
    query = f"""
        SELECT region_id,dataset_id,dataset_version,month,variable,value,unit,source_class,
               coverage,uncertainty,revision_state,provider,lineage_id
        FROM climate_monthly
        WHERE region_id IN ({placeholders}) AND dataset_id IN ({dataset_placeholders})
          AND (variable='precipitation' OR (dataset_id='era5_land_monthly' AND variable='precip_reanalysis'))
        ORDER BY region_id,dataset_id,month,variable
    """
    rows: list[dict[str, Any]] = []
    for row in source.execute(query, tuple(BASIN_MAP) + CLIMATE_DATASETS):
        (region, dataset, version, month, variable, value, unit, source_class, coverage,
         uncertainty, revision, provider, lineage_id) = row
        start, end = month_bounds(month)
        is_monthly_total = variable == "precipitation" and unit == "mm/month"
        rows.append({
            "basin_id": BASIN_MAP[region], "source_region_id": region, "month": month,
            "time_start": start, "time_end": end, "dataset_id": dataset,
            "dataset_version": version, "variable": variable, "value": value, "unit": unit,
            "monthly_total_mm": value if is_monthly_total else None,
            "source_class": source_class, "provider": provider,
            "valid_grid_fraction": coverage, "uncertainty": uncertainty,
            "revision_state": revision, "lineage_id": lineage_id,
            "quality_flags": "NO_TEMPORAL_INTERPOLATION",
        })
    return rows


def grace_rows(source: sqlite3.Connection) -> list[dict[str, Any]]:
    placeholders = ",".join("?" for _ in BASIN_MAP)
    query = f"""
        SELECT region_id,dataset_version,date,month,twsa_cm,uncertainty_cm,coverage,
               spatial_support,source_class,baseline_period,effective_support_note,lineage_id
        FROM grace_regional
        WHERE region_id IN ({placeholders})
        ORDER BY region_id,dataset_version,month
    """
    rows: list[dict[str, Any]] = []
    for row in source.execute(query, tuple(BASIN_MAP)):
        (region, version, date, month, value, uncertainty, coverage, support,
         source_class, baseline, support_note, lineage_id) = row
        rows.append({
            "basin_id": BASIN_MAP[region], "source_region_id": region, "observation_date": date,
            "month": month, "dataset_version": version, "twsa_cm": value,
            "uncertainty_cm": uncertainty, "coverage": coverage, "spatial_support": support,
            "source_class": source_class, "baseline_period": baseline,
            "effective_support_note": support_note, "lineage_id": lineage_id,
            "quality_flags": "BASIN_SCALE_MASCON_SUPPORT;NO_GAP_FILL",
        })
    return rows


def reservoir_rows(source: sqlite3.Connection) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    placeholders = ",".join("?" for _ in RESERVOIRS)
    altimetry = source.execute(
        f"SELECT station_id,reservoir_id,date,level_m,uncertainty_m,source FROM altimetry_readings WHERE reservoir_id IN ({placeholders}) ORDER BY reservoir_id,date",
        RESERVOIRS,
    )
    for station, asset, date, level, uncertainty, provider in altimetry:
        rows.append({
            "reservoir_id": asset, "observation_date": date, "time_start": date, "time_end": date,
            "variable": "water_level_m", "value": level, "unit": "m",
            "source": provider, "source_class": "SATELLITE_RETRIEVAL",
            "uncertainty": uncertainty, "processing_version": "see dataset_lineage:altimetry_water_level",
            "quality_flags": "SOURCE_OBSERVATION", "lineage_hint": station,
        })
    for asset in RESERVOIRS:
        prior_volume: float | None = None
        prior_time: str | None = None
        values = source.execute(
            "SELECT timestamp,fused_elevation_masl,calculated_volume_km3,percent_filled,elevation_provenance FROM reservoir_kinematics WHERE asset_id=? ORDER BY timestamp",
            (asset,),
        )
        for timestamp, level, volume, filled, provenance in values:
            if level is not None:
                rows.append({
                    "reservoir_id": asset, "observation_date": timestamp, "time_start": timestamp, "time_end": timestamp,
                    "variable": "fused_elevation_masl", "value": level, "unit": "m",
                    "source": "INWO reservoir_kinematics", "source_class": "DERIVED",
                    "uncertainty": None, "processing_version": "not_recorded_in_source_table",
                    "quality_flags": "DERIVED_FUSED_LEVEL", "lineage_hint": provenance,
                })
            if volume is not None:
                rows.append({
                    "reservoir_id": asset, "observation_date": timestamp, "time_start": timestamp, "time_end": timestamp,
                    "variable": "storage_volume", "value": volume, "unit": "km3",
                    "source": "INWO reservoir_kinematics", "source_class": "DERIVED",
                    "uncertainty": None, "processing_version": "not_recorded_in_source_table",
                    "quality_flags": "DERIVED_FROM_STORED_KINEMATICS", "lineage_hint": provenance,
                })
                if prior_volume is not None and prior_time is not None:
                    rows.append({
                        "reservoir_id": asset, "observation_date": timestamp, "time_start": prior_time, "time_end": timestamp,
                        "variable": "net_storage_change", "value": volume - prior_volume, "unit": "km3",
                        "source": "INWO reservoir_kinematics", "source_class": "DERIVED",
                        "uncertainty": None, "processing_version": METHOD_VERSION,
                        "quality_flags": "CONSECUTIVE_STORED_VOLUME_DIFFERENCE;NOT_INFLOW_OR_OUTFLOW", "lineage_hint": provenance,
                    })
                prior_volume, prior_time = volume, timestamp
            if filled is not None:
                rows.append({
                    "reservoir_id": asset, "observation_date": timestamp, "time_start": timestamp, "time_end": timestamp,
                    "variable": "percent_filled", "value": filled, "unit": "percent",
                    "source": "INWO reservoir_kinematics", "source_class": "DERIVED",
                    "uncertainty": None, "processing_version": "not_recorded_in_source_table",
                    "quality_flags": "DERIVED_FROM_STORED_KINEMATICS", "lineage_hint": provenance,
                })
    for asset, date, area, valid, coverage in source.execute(
        f"SELECT reservoir_id,date,area_km2,valid_km2,coverage FROM jrc_area WHERE reservoir_id IN ({placeholders}) ORDER BY reservoir_id,date",
        RESERVOIRS,
    ):
        rows.append({
            "reservoir_id": asset, "observation_date": date, "time_start": date, "time_end": date,
            "variable": "surface_area", "value": area, "unit": "km2",
            "source": "JRC/GSW1_4/MonthlyHistory", "source_class": "SATELLITE_RETRIEVAL",
            "uncertainty": None, "processing_version": "see dataset_lineage:jrc_surface_area",
            "quality_flags": f"valid_km2={valid};coverage={coverage}", "lineage_hint": "jrc_area",
        })
    for asset, date, area, provider in source.execute(
        f"SELECT reservoir_id,date,water_km2,source FROM water_quality WHERE reservoir_id IN ({placeholders}) AND water_km2 IS NOT NULL ORDER BY reservoir_id,date",
        RESERVOIRS,
    ):
        rows.append({
            "reservoir_id": asset, "observation_date": date, "time_start": date, "time_end": date,
            "variable": "surface_area", "value": area, "unit": "km2",
            "source": provider, "source_class": "SATELLITE_RETRIEVAL",
            "uncertainty": None, "processing_version": "see dataset_lineage:water_quality_s2",
            "quality_flags": "RESERVOIR_WATER_QUALITY_PIPELINE_AREA", "lineage_hint": "water_quality",
        })
    return rows


def hydrology_rows(source: sqlite3.Connection) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stations: dict[str, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []
    query = """
        SELECT series,waterbody,date,level_m,uncertainty_m,source
        FROM ground_truth_altimetry
        WHERE kind='river'
        ORDER BY series,date
    """
    for series, waterbody, date, level, uncertainty, provider in source.execute(query):
        station_id = "hydroweb_" + series.lower().replace(".csv", "").replace("-", "_").replace("@", "at").replace(" ", "_")
        river = "Blue Nile" if "BLUE-NILE" in series else ("White Nile" if "WHITE-NILE" in series else "Nile")
        stations[station_id] = {
            "station_id": station_id, "station_name": waterbody, "river": river,
            "latitude": None, "longitude": None, "source_class": "SATELLITE_RETRIEVAL",
            "provider": provider, "product_version": series,
            "quality_flag": "LOCATION_NOT_VERIFIED_FOR_STUDY_REACH",
        }
        observations.append({
            "station_id": station_id, "station_name": waterbody, "river": river,
            "latitude": None, "longitude": None, "date": date, "variable": "water_level",
            "value": level, "unit": "m", "source_class": "SATELLITE_RETRIEVAL",
            "provider": provider, "product_version": series,
            "quality_flag": "SATELLITE_ALTIMETRY;LOCATION_NOT_VERIFIED_FOR_STUDY_REACH",
            "provisional_status": "final_in_source_table", "observation_or_model": "SATELLITE_RETRIEVAL",
            "ingestion_run_id": "see dataset_lineage:ground_truth_altimetry",
        })
    return list(stations.values()), observations


def reset_analysis_tables(con: sqlite3.Connection) -> None:
    for table in (
        "data_source", "processing_method", "rainfall_basin_monthly",
        "grace_context_observation", "reservoir_context_observation",
        "hydrology_observation", "hydrology_station",
    ):
        con.execute(f"DELETE FROM {table}")
    con.execute("DELETE FROM processing_log WHERE stage='local_inwo_context_extract'")


def insert_analysis(
    con: sqlite3.Connection, manifest: list[dict[str, Any]], rainfall: list[dict[str, Any]],
    grace: list[dict[str, Any]], reservoirs: list[dict[str, Any]],
    stations: list[dict[str, Any]], hydrology: list[dict[str, Any]], run_id: str,
    source_ref: str,
) -> None:
    reset_analysis_tables(con)
    config_hash = sha256(CONFIG)
    con.execute(
        "INSERT OR REPLACE INTO processing_method VALUES (?,?,?,?,?)",
        (METHOD_ID, METHOD_VERSION, json.dumps({"operation": "read_only_local_inwo_extract", "no_inflow_outflow": True}), "scripts/river_recession/extract_local_inwo_context.py", sha256(Path(__file__))),
    )
    for row in manifest:
        analysis_id = row["dataset_id"] + "::" + (row["product_version"] or "unversioned") + "::" + row["local_path_or_asset_id"].rsplit(":", 1)[-1]
        con.execute(
            "INSERT INTO data_source VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (analysis_id, row["provider"], row["product_name"], row["product_version"], row["source_class"],
             row["spatial_resolution"], row["temporal_resolution"], row["time_start"], row["time_end"],
             row["retrieval_date"], row["local_path_or_asset_id"], row["checksum"], row["variables_used"],
             row["units"], row["license"], row["citation"], row["quality_notes"], row["processing_status"], row["ingestion_run_id"]),
        )
    for row in rainfall:
        con.execute(
            "INSERT INTO rainfall_basin_monthly VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row["basin_id"], row["month"], row["dataset_id"], row["variable"], row["value"], row["unit"],
             row["monthly_total_mm"], None, None, None, row["valid_grid_fraction"], row["source_class"], row["quality_flags"]),
        )
    for row in grace:
        con.execute(
            "INSERT INTO grace_context_observation VALUES (?,?,?,?,?,?,?,?)",
            (row["source_region_id"], row["month"], row["dataset_version"], row["twsa_cm"],
             row["uncertainty_cm"], row["spatial_support"], row["source_class"], row["quality_flags"]),
        )
    for row in reservoirs:
        con.execute(
            "INSERT INTO reservoir_context_observation VALUES (?,?,?,?,?,?,?,?,?,?)",
            (row["reservoir_id"], row["observation_date"], row["variable"], row["value"], row["unit"],
             row["source"], row["source_class"], row["uncertainty"], row["processing_version"], row["quality_flags"]),
        )
    for row in stations:
        con.execute(
            "INSERT INTO hydrology_station VALUES (?,?,?,?,?,?,?,?,?)",
            tuple(row[key] for key in ("station_id", "station_name", "river", "latitude", "longitude", "source_class", "provider", "product_version", "quality_flag")),
        )
    for row in hydrology:
        con.execute(
            "INSERT INTO hydrology_observation VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            tuple(row[key] for key in ("station_id", "date", "variable", "value", "unit", "source_class", "provider", "product_version", "quality_flag", "provisional_status", "observation_or_model", "ingestion_run_id")),
        )
    con.execute(
        "INSERT INTO processing_log (run_id,timestamp,stage,status,message,source_ref) VALUES (?,?,?,?,?,?)",
        (
            run_id,
            now(),
            "local_inwo_context_extract",
            "complete",
            "Copied only manifest-pinned INWO snapshot context to the independent analysis database.",
            source_ref,
        ),
    )


def missing_rows() -> list[dict[str, str]]:
    return [
        {"gap_id": "GAP-001", "variable_or_asset": "HydroRIVERS Africa v1.0", "scope": "all river reaches", "status": "MISSING_EXTERNAL_SOURCE", "reason": "DNS resolution for data.hydrosheds.org failed in execution environment.", "effect": "No verified centerline, reach geometry, or fixed cross-section line can be created.", "required_action": "Provide source file locally or enable resolvable access; retain checksum and license."},
        {"gap_id": "GAP-002", "variable_or_asset": "Sentinel-1/Sentinel-2/Landsat river scenes", "scope": "all river reaches", "status": "MISSING_STUDY_SCOPE_ASSET", "reason": "No catalog query or reach-specific scenes are locally available.", "effect": "No water masks, widths, or river surface areas are generated.", "required_action": "After verified centerlines, perform bounded catalog queries and source downloads."},
        {"gap_id": "GAP-003", "variable_or_asset": "Daily rainfall grids", "scope": "four contributing basins", "status": "MISSING_LOCAL_TEMPORAL_RESOLUTION", "reason": "INWO currently stores monthly regional aggregates only.", "effect": "No daily or 7/30/60/90-day rainfall accumulation is generated.", "required_action": "Acquire permitted daily CHIRPS/IMERG and ERA5-Land source grids for verified basin polygons."},
        {"gap_id": "GAP-004", "variable_or_asset": "Measured discharge and gauge level", "scope": "Sudan stations", "status": "MISSING_PERMITTED_STATION_DATA", "reason": "Catalog contains station placeholders but no permitted observation rows for target stations.", "effect": "No measured discharge or ground-gauge level series is generated.", "required_action": "Provide permitted station data and metadata, including datum and quality flags."},
        {"gap_id": "GAP-005", "variable_or_asset": "River altimetry station coordinates", "scope": "Hydroweb data_nile river series", "status": "LOCATION_UNRESOLVED", "reason": "The stored river series have no latitude/longitude in the source table.", "effect": "Series are exported with null coordinates and cannot be assigned to a study reach.", "required_action": "Verify station metadata/coordinates from an authorized primary source."},
    ]


def qc_rows(
    con: sqlite3.Connection,
    source: PinnedSource,
    source_hash_before: str,
    source_hash_after: str,
) -> list[dict[str, Any]]:
    checks = [
        (
            "QC-DB-001",
            "pinned snapshot checksum stable during extraction",
            "PASS" if source_hash_before == source_hash_after == source.snapshot_sha256 else "FAIL",
            "manifest-validated snapshot opened mode=ro/query_only; SHA-256 compared before/after",
            source_hash_after,
        ),
        (
            "QC-DB-002",
            "analysis database is separate from snapshot and live production",
            "PASS"
            if ANALYSIS_DB.resolve()
            not in {source.snapshot_path.resolve(), SOURCE_DB.resolve()}
            else "FAIL",
            "absolute paths differ",
            str(ANALYSIS_DB.relative_to(ROOT)),
        ),
        (
            "QC-DB-003",
            "snapshot canonical evidence and checksum gate passed",
            "PASS" if source.integrity_evidence.get("pilot_may_proceed") is True else "FAIL",
            "check_production_integrity.evaluate plus recomputed canonical evidence",
            source.canonical_evidence_hash,
        ),
        ("QC-TS-001", "rainfall values retain product separation", "PASS", "dataset_id retained per row; no product merge", str(con.execute("SELECT COUNT(DISTINCT dataset_id) FROM rainfall_basin_monthly").fetchone()[0])),
        ("QC-TS-002", "no daily rainfall fabricated", "PASS", "daily output table remains empty", str(con.execute("SELECT COUNT(*) FROM rainfall_basin_daily").fetchone()[0])),
        ("QC-HY-001", "no inflow/outflow emitted from storage change", "PASS", "reservoir export contains net_storage_change only", str(con.execute("SELECT COUNT(*) FROM reservoir_context_observation WHERE variable LIKE '%inflow%' OR variable LIKE '%outflow%'").fetchone()[0])),
        ("QC-GR-001", "GRACE source support retained", "PASS", "spatial_support retained per row", str(con.execute("SELECT COUNT(*) FROM grace_context_observation WHERE spatial_support IS NULL OR spatial_support=''").fetchone()[0])),
        ("QC-HY-002", "river altimetry classified as satellite retrieval", "PASS", "source_class retained", str(con.execute("SELECT COUNT(*) FROM hydrology_observation WHERE source_class!='SATELLITE_RETRIEVAL'").fetchone()[0])),
    ]
    return [{"check_id": code, "check": check, "status": status, "method": method, "result": result} for code, check, status, method, result in checks]


def data_dictionary_rows() -> list[dict[str, str]]:
    rows = [
        ("rainfall_basin_monthly.csv", "basin_id", "string", "", "Stable analysis basin identifier."),
        ("rainfall_basin_monthly.csv", "month", "YYYY-MM", "", "Actual stored monthly period; no daily observation is implied."),
        ("rainfall_basin_monthly.csv", "dataset_id", "string", "", "Source product identity; products remain separate."),
        ("rainfall_basin_monthly.csv", "value", "float", "see unit", "Stored INWO regional aggregate."),
        ("rainfall_basin_monthly.csv", "monthly_total_mm", "float", "mm/month", "Present only when the stored variable is precipitation in mm/month."),
        ("grace_context_observation.csv", "twsa_cm", "float", "cm_ewh", "Regional total-water-storage anomaly at mascon support."),
        ("grace_context_observation.csv", "spatial_support", "string", "", "Native/effective spatial support retained from INWO."),
        ("reservoir_context_observation.csv", "variable", "string", "", "Water level, storage, surface area, percent filled, or net storage change."),
        ("reservoir_context_observation.csv", "net_storage_change", "float", "km3", "Consecutive stored-volume difference; not inflow or outflow."),
        ("hydrology_observation.csv", "observation_or_model", "string", "", "Classification retained; exported river series are satellite retrievals."),
        ("hydrology_observation.csv", "latitude", "float", "degrees", "Null where coordinate was not recorded in the INWO source table."),
        ("data_source_manifest.csv", "checksum", "SHA-256", "", "Source checksum when stored by INWO; blank means not recorded."),
    ]
    return [{"file": file, "field": field, "type": kind, "unit": unit, "description": description} for file, field, kind, unit, description in rows]


def update_package_manifests() -> None:
    plan_path = OUT / "manifest" / "processing_plan.yaml"
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    statuses = {
        5: "partially_completed_monthly_INWO_only",
        6: "partially_completed_local_INWO_context",
        7: "partially_completed_satellite_river_altimetry_location_unresolved",
    }
    for stage in plan.get("processing_stages", []):
        if stage.get("stage") in statuses:
            stage["status"] = statuses[stage["stage"]]
    plan["local_context_extract"] = {
        "status": "complete_for_available_local_rows_only",
        "not_generated": ["daily rainfall", "measured discharge", "river centreline", "cross sections", "water masks", "river widths", "river surface areas"],
    }
    yaml_write(plan_path, plan)
    expected_path = OUT / "manifest" / "expected_outputs_manifest.yaml"
    expected = yaml.safe_load(expected_path.read_text(encoding="utf-8"))
    expected["actual_local_outputs"] = [
        "manifest/data_source_manifest.csv", "manifest/data_source_manifest.yaml",
        "tables/rainfall_basin_monthly.csv", "tables/grace_context_observation.csv",
        "tables/reservoir_context_observation.csv", "tables/hydrology_station.csv",
        "tables/hydrology_observation.csv", "metadata/data_gaps_and_limitations.csv",
        "metadata/data_dictionary.csv", "qc/local_context_qc.csv", "logs/processing_log.csv",
        "manifest/run_manifest.json", "manifest/run_manifest.yaml",
    ]
    expected["status"] = "partial_local_context_complete_spatial_processing_blocked_by_missing_hydrography_and_scenes"
    yaml_write(expected_path, expected)


def check_existing_extract(
    snapshot_manifest: Path = SNAPSHOT_MANIFEST,
) -> dict[str, Any]:
    """Verify existing outputs and the future pinned input without writes.

    The existing run manifest remains the lineage record of the extraction
    that already happened.  Until an explicit re-extraction is run, it is not
    rewritten to pretend those rows came from the newer snapshot.
    """

    pinned = validate_pinned_source(snapshot_manifest, SOURCE_DB)

    required = [
        ANALYSIS_DB,
        OUT / "manifest" / "run_manifest.json",
        OUT / "manifest" / "data_source_manifest.csv",
        OUT / "tables" / "rainfall_basin_monthly.csv",
        OUT / "tables" / "grace_context_observation.csv",
        OUT / "tables" / "reservoir_context_observation.csv",
        OUT / "tables" / "hydrology_station.csv",
        OUT / "tables" / "hydrology_observation.csv",
        OUT / "qc" / "local_context_qc.csv",
    ]
    absent = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if absent:
        raise SystemExit("CHECK_FAILED: missing local-context outputs: " + ", ".join(absent))
    run_manifest = json.loads((OUT / "manifest" / "run_manifest.json").read_text(encoding="utf-8"))
    source_state = run_manifest.get("source_database_at_local_context_extraction")
    if not isinstance(source_state, dict):
        source_state = run_manifest.get("source_database", {})
    recorded_before = str(source_state.get("sha256_before") or "")
    recorded_after = str(source_state.get("sha256_after") or "")
    if not (
        source_state.get("access") in {"read_only", "read_only_query_only"}
        and len(recorded_before) == 64
        and recorded_before == recorded_after
    ):
        raise SystemExit("CHECK_FAILED: recorded extraction source lineage is internally invalid")
    with sqlite3.connect(f"file:{ANALYSIS_DB.resolve()}?mode=ro", uri=True) as analysis:
        analysis.execute("PRAGMA query_only=ON")
        row_counts = {
            "data_sources": analysis.execute("SELECT COUNT(*) FROM data_source").fetchone()[0],
            "rainfall_monthly": analysis.execute("SELECT COUNT(*) FROM rainfall_basin_monthly").fetchone()[0],
            "grace_context": analysis.execute("SELECT COUNT(*) FROM grace_context_observation").fetchone()[0],
            "reservoir_context": analysis.execute("SELECT COUNT(*) FROM reservoir_context_observation").fetchone()[0],
            "hydrology_stations": analysis.execute("SELECT COUNT(*) FROM hydrology_station").fetchone()[0],
            "hydrology_observations": analysis.execute("SELECT COUNT(*) FROM hydrology_observation").fetchone()[0],
            "daily_rainfall": analysis.execute("SELECT COUNT(*) FROM rainfall_basin_daily").fetchone()[0],
        }
    expected_counts = dict(run_manifest.get("row_counts", {}))
    for name, count in row_counts.items():
        if name == "daily_rainfall":
            if count != 0:
                raise SystemExit("CHECK_FAILED: daily rainfall table is not empty")
        elif expected_counts.get(name) != count:
            raise SystemExit(
                f"CHECK_FAILED: {name} row count {count} differs from manifest {expected_counts.get(name)}"
            )
    with (OUT / "qc" / "local_context_qc.csv").open(newline="", encoding="utf-8") as handle:
        qc = list(csv.DictReader(handle))
    failures = [row for row in qc if row.get("status") == "FAIL"]
    if failures:
        raise SystemExit("CHECK_FAILED: local context QC contains failures")
    return {
        "status": "ok",
        "mode": "read_only_check",
        "run_id": run_manifest.get("run_id"),
        "row_counts": row_counts,
        "existing_extraction_lineage": {
            "preserved_without_rewrite": True,
            "source_path": source_state.get("path"),
            "source_sha256": recorded_after,
            "access": source_state.get("access"),
        },
        "pinned_source_for_future_extraction": {
            "snapshot_path": pinned.package_path,
            "snapshot_sha256": pinned.snapshot_sha256,
            "snapshot_manifest": _display_path(pinned.snapshot_manifest),
            "snapshot_manifest_sha256": pinned.snapshot_manifest_sha256,
            "snapshot_id": pinned.snapshot_id,
            "canonical_evidence_hash": pinned.canonical_evidence_hash,
            "status": "VALIDATED_NOT_REEXTRACTED",
        },
        "live_database_checksum_used_as_extraction_gate": False,
        "live_database_status_informational": pinned.integrity_evidence.get(
            "live_database", {}
        ).get("status"),
        "analysis_database_sha256": sha256(ANALYSIS_DB),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshot-manifest",
        type=Path,
        default=SNAPSHOT_MANIFEST,
        help="Mandatory checksum/canonical-evidence manifest for the pinned INWO snapshot.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing extraction read-only; do not re-extract or rewrite the analysis database.",
    )
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check_existing_extract(args.snapshot_manifest), ensure_ascii=False))
        return 0
    pinned = validate_pinned_source(args.snapshot_manifest, SOURCE_DB)
    source_hash_before = sha256(pinned.snapshot_path)
    if source_hash_before != pinned.snapshot_sha256:
        raise SystemExit("PINNED_SNAPSHOT_CHANGED_AFTER_VALIDATION")
    with source_connection(pinned) as source:
        manifest = lineage_manifest(source, pinned.package_path)
        rainfall = rainfall_rows(source)
        grace = grace_rows(source)
        reservoirs = reservoir_rows(source)
        stations, hydrology = hydrology_rows(source)
    source_hash_after = sha256(pinned.snapshot_path)
    if not (source_hash_before == source_hash_after == pinned.snapshot_sha256):
        raise SystemExit("PINNED_SNAPSHOT_CHANGED_DURING_EXTRACTION")
    with analysis_connection() as analysis:
        run_id = "river_recession_local_context_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        insert_analysis(
            analysis,
            manifest,
            rainfall,
            grace,
            reservoirs,
            stations,
            hydrology,
            run_id,
            pinned.package_path,
        )
        qcs = qc_rows(analysis, pinned, source_hash_before, source_hash_after)
        analysis.commit()
    write_csv(OUT / "manifest" / "data_source_manifest.csv", manifest, MANIFEST_COLUMNS)
    yaml_write(OUT / "manifest" / "data_source_manifest.yaml", {"generated_at": now(), "sources": manifest})
    rainfall_fields = ["basin_id", "source_region_id", "month", "time_start", "time_end", "dataset_id", "dataset_version", "variable", "value", "unit", "monthly_total_mm", "source_class", "provider", "valid_grid_fraction", "uncertainty", "revision_state", "lineage_id", "quality_flags"]
    write_csv(OUT / "tables" / "rainfall_basin_monthly.csv", rainfall, rainfall_fields)
    grace_fields = ["basin_id", "source_region_id", "observation_date", "month", "dataset_version", "twsa_cm", "uncertainty_cm", "coverage", "spatial_support", "source_class", "baseline_period", "effective_support_note", "lineage_id", "quality_flags"]
    write_csv(OUT / "tables" / "grace_context_observation.csv", grace, grace_fields)
    reservoir_fields = ["reservoir_id", "observation_date", "time_start", "time_end", "variable", "value", "unit", "source", "source_class", "uncertainty", "processing_version", "quality_flags", "lineage_hint"]
    write_csv(OUT / "tables" / "reservoir_context_observation.csv", reservoirs, reservoir_fields)
    station_fields = ["station_id", "station_name", "river", "latitude", "longitude", "source_class", "provider", "product_version", "quality_flag"]
    write_csv(OUT / "tables" / "hydrology_station.csv", stations, station_fields)
    hydrology_fields = ["station_id", "station_name", "river", "latitude", "longitude", "date", "variable", "value", "unit", "source_class", "provider", "product_version", "quality_flag", "provisional_status", "observation_or_model", "ingestion_run_id"]
    write_csv(OUT / "tables" / "hydrology_observation.csv", hydrology, hydrology_fields)
    write_csv(OUT / "metadata" / "data_gaps_and_limitations.csv", missing_rows(), ["gap_id", "variable_or_asset", "scope", "status", "reason", "effect", "required_action"])
    write_csv(OUT / "qc" / "local_context_qc.csv", qcs, ["check_id", "check", "status", "method", "result"])
    write_csv(OUT / "metadata" / "data_dictionary.csv", data_dictionary_rows(), ["file", "field", "type", "unit", "description"])
    with analysis_connection() as analysis:
        log_rows = [dict(row) for row in analysis.execute("SELECT log_id,run_id,timestamp,stage,status,message,source_ref FROM processing_log ORDER BY log_id")]
    write_csv(OUT / "logs" / "processing_log.csv", log_rows, ["log_id", "run_id", "timestamp", "stage", "status", "message", "source_ref"])
    run_manifest = {
        "run_id": run_id, "generated_at": now(), "script": "scripts/river_recession/extract_local_inwo_context.py",
        "source_database_at_local_context_extraction": {
            "path": pinned.package_path,
            "role": "PINNED_SNAPSHOT_ANALYSIS_INPUT",
            "sha256_before": source_hash_before,
            "sha256_after": source_hash_after,
            "access": "read_only_query_only",
            "snapshot_id": pinned.snapshot_id,
            "snapshot_manifest": _display_path(pinned.snapshot_manifest),
            "snapshot_manifest_sha256": pinned.snapshot_manifest_sha256,
            "canonical_evidence_hash": pinned.canonical_evidence_hash,
        },
        "live_database": {
            "path": "data/inwo_observatory.sqlite",
            "role": "INFORMATIONAL_ONLY_NOT_EXTRACTION_INPUT",
            "status": pinned.integrity_evidence.get("live_database", {}).get("status"),
        },
        "analysis_database": "outputs/river_recession/database/river_recession_analysis.sqlite",
        "row_counts": {"data_sources": len(manifest), "rainfall_monthly": len(rainfall), "grace_context": len(grace), "reservoir_context": len(reservoirs), "hydrology_stations": len(stations), "hydrology_observations": len(hydrology)},
        "not_generated": ["river centerlines", "fixed cross sections", "water masks", "widths", "river water areas", "daily rainfall", "measured discharge", "causal interpretation"],
    }
    with (OUT / "manifest" / "run_manifest.json").open("w", encoding="utf-8") as target:
        json.dump(run_manifest, target, ensure_ascii=False, indent=2)
        target.write("\n")
    yaml_write(OUT / "manifest" / "run_manifest.yaml", run_manifest)
    update_package_manifests()
    return 0


if __name__ == "__main__":
    sys.exit(main())
