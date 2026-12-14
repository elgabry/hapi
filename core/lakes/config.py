"""Strict loaders for lake and monitoring-zone configuration."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from core.lakes.models import DECISION_REQUIRED, LakeDefinition, LakeGeometry, LakeZone

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LAKES = ROOT / "config" / "northern_lakes.yaml"
DEFAULT_ZONES = ROOT / "config" / "lake_zones.yaml"


def _mapping(value: Any, location: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a mapping")
    return value


def _polygon_geometry(path: Path) -> None:
    if not path.exists():
        raise ValueError(f"geometry does not exist: {path}")
    if path.suffix.lower() == ".gpkg":
        import geopandas as gpd

        frame = gpd.read_file(path)
        if len(frame) != 1 or frame.geometry.iloc[0] is None:
            raise ValueError("boundary GeoPackage must contain exactly one feature")
        if frame.geometry.iloc[0].geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError("boundary GeoPackage must contain a Polygon or MultiPolygon")
        if not frame.geometry.iloc[0].is_valid:
            raise ValueError("boundary GeoPackage geometry is invalid")
        return
    document = json.loads(path.read_text(encoding="utf-8"))
    geometry = document.get("geometry", document)
    if document.get("type") == "FeatureCollection":
        features = document.get("features") or []
        if len(features) != 1:
            raise ValueError("approved boundary FeatureCollection must contain exactly one feature")
        geometry = features[0].get("geometry") or {}
    if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError("approved boundary must be Polygon or MultiPolygon GeoJSON")


def load_lakes(path: str | Path = DEFAULT_LAKES, *, root: str | Path = ROOT) -> tuple[LakeDefinition, ...]:
    config_path = Path(path)
    project_root = Path(root)
    document = _mapping(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}, "document")
    raw_lakes = document.get("lakes")
    if not isinstance(raw_lakes, list) or not raw_lakes:
        raise ValueError("northern_lakes.yaml must contain a non-empty lakes list")
    configuration_version = str(document.get("configuration_id") or document.get("version") or "unknown")
    definitions = []
    seen = set()
    for index, raw_value in enumerate(raw_lakes):
        raw = _mapping(raw_value, f"lakes[{index}]")
        lake_id = str(raw.get("id") or "").strip().lower()
        if not lake_id or lake_id in seen:
            raise ValueError(f"invalid or duplicate lake id: {lake_id!r}")
        seen.add(lake_id)
        names = _mapping(raw.get("name"), f"lakes.{lake_id}.name")
        geometry_raw = _mapping(raw.get("geometry"), f"lakes.{lake_id}.geometry")
        query_aoi = _mapping(geometry_raw.get("query_aoi"), f"lakes.{lake_id}.geometry.query_aoi")
        provisional = _mapping(
            geometry_raw.get("provisional_monitoring_boundary"),
            f"lakes.{lake_id}.geometry.provisional_monitoring_boundary",
        )
        boundary_generation = _mapping(
            provisional.get("boundary_generation"),
            f"lakes.{lake_id}.geometry.provisional_monitoring_boundary.boundary_generation",
        )
        export_config = _mapping(
            boundary_generation.get("export"),
            f"lakes.{lake_id}.geometry.provisional_monitoring_boundary.boundary_generation.export",
        )
        destination = str(export_config.get("destination") or "").strip().lower()
        if destination not in {"drive", "cloud_storage", "earth_engine_asset"}:
            raise ValueError(f"lake {lake_id} boundary export destination is invalid: {destination!r}")
        if destination == "drive" and not export_config.get("drive_folder"):
            raise ValueError(f"lake {lake_id} Drive boundary export requires drive_folder")
        if destination == "cloud_storage" and not export_config.get("cloud_storage_bucket"):
            raise ValueError(f"lake {lake_id} Cloud Storage boundary export requires cloud_storage_bucket")
        if destination == "earth_engine_asset" and not export_config.get("earth_engine_asset_root"):
            raise ValueError(f"lake {lake_id} Earth Engine boundary export requires earth_engine_asset_root")
        authoritative = _mapping(
            geometry_raw.get("authoritative_boundary"),
            f"lakes.{lake_id}.geometry.authoritative_boundary",
        )
        bbox = query_aoi.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(value, (int, float)) for value in bbox):
            raise ValueError(f"lakes.{lake_id}.geometry.query_aoi.bbox must contain four numbers")
        if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
            raise ValueError(f"lakes.{lake_id} query AOI bbox is invalid")
        if query_aoi.get("status") != "QUERY_AOI_ONLY":
            raise ValueError(f"lake {lake_id} query AOI must be QUERY_AOI_ONLY")
        if query_aoi.get("analytical_area_use") != "PROHIBITED":
            raise ValueError(f"lake {lake_id} query AOI analytical area use must be prohibited")
        provisional_path = project_root / str(provisional["boundary_path"])
        metadata_path = project_root / str(provisional["metadata_path"])
        uncertainty_path = project_root / str(provisional["uncertainty_path"])
        if provisional.get("status") != "AUTHORIZED_FOR_MVP_DEVELOPMENT":
            raise ValueError(f"lake {lake_id} provisional monitoring boundary is not authorized")
        if provisional_path.exists():
            _polygon_geometry(provisional_path)
            if not metadata_path.exists():
                raise ValueError(f"lake {lake_id} generated boundary lacks metadata")
        authoritative_value = authoritative.get("boundary_path")
        authoritative_path = project_root / str(authoritative_value) if authoritative_value else None
        if authoritative.get("status") == "APPROVED":
            if (
                authoritative_path is None
                or not authoritative.get("source")
                or not authoritative.get("boundary_version")
            ):
                raise ValueError(f"approved authoritative boundary for {lake_id} lacks source/version/path")
            _polygon_geometry(authoritative_path)
        thresholds = _mapping(raw.get("quality_thresholds"), f"lakes.{lake_id}.quality_thresholds")
        alerts = _mapping(raw.get("alerts"), f"lakes.{lake_id}.alerts")
        update = _mapping(raw.get("update"), f"lakes.{lake_id}.update")
        activation = _mapping(
            update.get("production_activation"),
            f"lakes.{lake_id}.update.production_activation",
        )
        activation_status = str(activation.get("status") or "")
        if activation_status not in {
            "CONTROLLED_PILOT_PENDING",
            "DAILY_INCREMENTAL_ENABLED",
            "DISABLED",
        }:
            raise ValueError(f"lake {lake_id} production activation status is invalid")
        legacy_activation_status = update.get("production_activation_status")
        if legacy_activation_status and str(legacy_activation_status) != activation_status:
            raise ValueError(
                f"lake {lake_id} production activation status aliases do not match"
            )
        cutover_date = activation.get("cutover_date")
        if activation_status == "DAILY_INCREMENTAL_ENABLED" and not cutover_date:
            raise ValueError(f"lake {lake_id} enabled daily processing requires cutover_date")
        if cutover_date:
            try:
                date.fromisoformat(str(cutover_date))
            except ValueError as exc:
                raise ValueError(f"lake {lake_id} production cutover_date is invalid") from exc
        if not isinstance(activation.get("process_pre_cutover_backlog"), bool):
            raise ValueError(
                f"lake {lake_id} process_pre_cutover_backlog must be boolean"
            )
        transfer = _mapping(
            update.get("earth_engine_transfer"),
            f"lakes.{lake_id}.update.earth_engine_transfer",
        )
        if int(transfer.get("synchronous_download_max_bytes") or 0) <= 0:
            raise ValueError(f"lake {lake_id} synchronous Earth Engine transfer threshold must be positive")
        if transfer.get("large_raster_method") != "drive_export":
            raise ValueError(f"lake {lake_id} large Earth Engine rasters must use drive_export")
        if not transfer.get("drive_folder"):
            raise ValueError(f"lake {lake_id} large Earth Engine Drive export requires drive_folder")
        if int(transfer.get("file_dimensions") or 0) <= 0:
            raise ValueError(f"lake {lake_id} Earth Engine file_dimensions must be positive")
        if thresholds.get("status") not in {"APPROVED", "PROVISIONAL_MVP_AUTHORIZED"} and any(
            thresholds.get(key) is not None
            for key in (
                "sentinel1_water_method",
                "sentinel2_water_method",
                "turbidity_method",
                "vegetation_classification",
            )
        ):
            raise ValueError(f"lake {lake_id} contains unapproved analytical thresholds")
        if alerts.get("thresholds_status") != "APPROVED" and alerts.get("enabled"):
            raise ValueError(f"lake {lake_id} alerts cannot be enabled without approved thresholds")
        definitions.append(
            LakeDefinition(
                lake_id=lake_id,
                name_en=str(names.get("en") or lake_id),
                name_ar=str(names.get("ar") or names.get("en") or lake_id),
                asset_type=str(raw.get("asset_type") or "coastal_lagoon"),
                enabled=bool(raw.get("enabled", False)),
                geometry=LakeGeometry(
                    crs=str(geometry_raw.get("crs") or "EPSG:4326"),
                    query_aoi_status=str(query_aoi["status"]),
                    query_aoi_bbox=tuple(float(value) for value in bbox),
                    query_aoi_source=str(query_aoi.get("source") or "unspecified"),
                    query_aoi_buffer_m=float(query_aoi.get("external_buffer_m") or 0),
                    provisional_status=str(provisional["status"]),
                    provisional_role=str(provisional["geometry_role"]),
                    provisional_version=str(provisional["boundary_version"]),
                    provisional_path=provisional_path,
                    provisional_metadata_path=metadata_path,
                    provisional_uncertainty_path=uncertainty_path,
                    provisional_method_id=str(provisional["method_id"]),
                    provisional_processing_version=str(provisional["processing_version"]),
                    approved_geometry_checksum=(
                        str(provisional["approved_geometry_checksum"])
                        if provisional.get("approved_geometry_checksum")
                        else None
                    ),
                    baseline_start=str(provisional["baseline_start"]),
                    baseline_end=str(provisional["baseline_end"]),
                    seed_point=tuple(float(value) for value in provisional["seed_point"]),
                    input_datasets=tuple(str(value) for value in provisional["input_datasets"]),
                    boundary_generation=dict(boundary_generation),
                    generation_parameters=dict(_mapping(
                        provisional.get("generation_parameters"),
                        f"lakes.{lake_id}.geometry.provisional_monitoring_boundary.generation_parameters",
                    )),
                    approved_for=tuple(str(value) for value in provisional.get("approved_for") or ()),
                    not_approved_for=tuple(str(value) for value in provisional.get("not_approved_for") or ()),
                    authoritative_status=str(authoritative.get("status") or "PENDING_EXTERNAL_APPROVAL"),
                    authoritative_path=authoritative_path,
                    authoritative_version=authoritative.get("boundary_version"),
                    authoritative_source=authoritative.get("source"),
                ),
                monitoring_start={
                    str(key): str(value)
                    for key, value in _mapping(
                        raw.get("monitoring_start"),
                        f"lakes.{lake_id}.monitoring_start",
                    ).items()
                },
                analysis=dict(_mapping(raw.get("analysis"), f"lakes.{lake_id}.analysis")),
                datasets=dict(_mapping(raw.get("datasets"), f"lakes.{lake_id}.datasets")),
                reference_periods=dict(_mapping(raw.get("reference_periods"), f"lakes.{lake_id}.reference_periods")),
                quality_thresholds=dict(thresholds),
                alerts=dict(alerts),
                calibration=dict(_mapping(raw.get("calibration"), f"lakes.{lake_id}.calibration")),
                update=dict(update),
                scientific_decisions_required=tuple(
                    str(item)
                    for item in raw.get("scientific_decisions_required") or ()
                ),
                configuration_version=configuration_version,
            )
        )
    return tuple(definitions)


def load_lake_zones(path: str | Path = DEFAULT_ZONES, *, root: str | Path = ROOT) -> dict[str, tuple[LakeZone, ...]]:
    document = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}, "document")
    result: dict[str, tuple[LakeZone, ...]] = {}
    for lake_id, raw_value in _mapping(document.get("lakes"), "lakes").items():
        raw = _mapping(raw_value, f"lakes.{lake_id}")
        status = str(raw.get("status") or DECISION_REQUIRED)
        zones = raw.get("zones") or []
        if not isinstance(zones, list):
            raise ValueError(f"lakes.{lake_id}.zones must be a list")
        if status != "APPROVED" and zones:
            raise ValueError(f"unapproved lake {lake_id} must not define operational zones")
        parsed = []
        seen = set()
        for item in zones:
            zone = _mapping(item, f"lakes.{lake_id}.zones")
            zone_id = str(zone.get("zone_id") or "")
            if not zone_id or zone_id in seen:
                raise ValueError(f"invalid or duplicate zone id for {lake_id}: {zone_id!r}")
            seen.add(zone_id)
            geometry_path = Path(root) / str(zone["geometry_path"])
            _polygon_geometry(geometry_path)
            names = _mapping(zone.get("name"), f"zones.{zone_id}.name")
            parsed.append(
                LakeZone(
                    lake_id=str(lake_id),
                    zone_id=zone_id,
                    name_en=str(names["en"]),
                    name_ar=str(names["ar"]),
                    zone_type=str(zone["zone_type"]),
                    geometry_source=str(zone["geometry_source"]),
                    geometry_version=str(zone["geometry_version"]),
                    geometry_path=geometry_path,
                    purpose=str(zone["purpose"]),
                    valid_from=str(zone["valid_from"]),
                )
            )
        result[str(lake_id)] = tuple(parsed)
    return result
