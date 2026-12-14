"""Bounded, resumable Earth Engine generation for provisional lake boundaries.

Large Earth Engine values are persisted through explicit batch-export
destinations and handed off as rasters. Vectorization, connected-component
selection, and area calculation are deliberately local; no complex
raster-derived geometry is fetched with ``getInfo()``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from core.lakes.models import LakeDefinition

LOGGER = logging.getLogger("inwo.manzala_boundary")
STAGE_STATUSES = {
    "PENDING",
    "RUNNING",
    "EXPORTED",
    "DOWNLOADED",
    "VALIDATED",
    "FAILED",
    "SKIPPED_UNCHANGED",
    "EXPORT_SUBMITTED",
    "EXPORT_RUNNING",
    "EXPORT_COMPLETED",
    "AWAITING_LOCAL_FILE",
    "AUTHENTICATING",
    "AWAITING_DRIVE_FILE",
    "FOUND",
    "DOWNLOADING",
    "SKIPPED_EXISTING_VALID",
}
STAGE_ORDER = ("composites", "fused-raster", "drive-download", "download", "vectorize", "qc")
BOUNDARY_BANDS = ("candidate", "boundary_uncertainty", "source_vote_fraction")
EXPECTED_VOTE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
NORMALIZATION_METHOD = "NONFINITE_TO_DECLARED_NODATA"
NORMALIZATION_VERSION = "1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log_event(event: str, **fields: Any) -> None:
    LOGGER.info("%s %s", event, json.dumps(fields, sort_keys=True, default=str))


@dataclass(frozen=True)
class BoundaryRunPaths:
    run_dir: Path
    manifest: Path
    staging_raster: Path
    boundary: Path
    metadata: Path
    uncertainty: Path
    qc_dir: Path


def boundary_run_paths(lake: LakeDefinition, *, pilot: bool) -> BoundaryRunPaths:
    root = Path(__file__).resolve().parents[3]
    run_dir = root / "outputs" / "lakes" / lake.lake_id / "boundary_generation" / ("pilot" if pilot else "full")
    if pilot:
        artifacts = run_dir / "artifacts"
        boundary = artifacts / "manzala_provisional_monitoring_boundary_v1.pilot.gpkg"
        metadata = artifacts / "manzala_provisional_monitoring_boundary_v1.pilot.metadata.json"
        uncertainty = artifacts / "manzala_boundary_uncertainty_v1.pilot.tif"
        qc_dir = run_dir / "boundary_qc"
    else:
        boundary = lake.geometry.provisional_path
        metadata = lake.geometry.provisional_metadata_path
        uncertainty = lake.geometry.provisional_uncertainty_path
        qc_dir = root / "outputs" / "lakes" / lake.lake_id / "boundary_qc"
    return BoundaryRunPaths(
        run_dir=run_dir,
        manifest=run_dir / "manifest.json",
        staging_raster=run_dir / "staging" / "fused_boundary_evidence.tif",
        boundary=boundary,
        metadata=metadata,
        uncertainty=uncertainty,
        qc_dir=qc_dir,
    )


class StageManifest:
    """Atomic manifest for restarting export and local processing stages."""

    def __init__(self, path: Path, *, run_kind: str, input_hash: str):
        self.path = path
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))
            if self.data.get("input_hash") != input_hash:
                previous_hash = str(self.data.get("input_hash") or "unknown")[:12]
                archive = path.with_name(f"{path.stem}.superseded-{previous_hash}{path.suffix}")
                if not archive.exists():
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    archive.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                self.data = self._new(run_kind, input_hash)
        else:
            self.data = self._new(run_kind, input_hash)
        self.data["schema_version"] = max(int(self.data.get("schema_version") or 1), 2)
        stages = self.data.setdefault("stages", {})
        for stage in STAGE_ORDER:
            stages.setdefault(stage, {"status": "PENDING", "items": {}})
        self.write()

    @staticmethod
    def _new(run_kind: str, input_hash: str) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "run_kind": run_kind,
            "input_hash": input_hash,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "stages": {stage: {"status": "PENDING", "items": {}} for stage in STAGE_ORDER},
        }

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = _utc_now()
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def stage(self, name: str) -> dict[str, Any]:
        return self.data["stages"][name]

    def set_stage(self, name: str, status: str, **fields: Any) -> None:
        if status not in STAGE_STATUSES:
            raise ValueError(f"invalid stage status: {status}")
        entry = self.stage(name)
        entry.update(fields)
        entry["status"] = status
        entry["updated_at"] = _utc_now()
        self.write()

    def set_item(self, stage: str, item_id: str, status: str, **fields: Any) -> None:
        if status not in STAGE_STATUSES:
            raise ValueError(f"invalid item status: {status}")
        item = self.stage(stage)["items"].setdefault(item_id, {})
        item.update(fields)
        item["status"] = status
        item["updated_at"] = _utc_now()
        self.write()

    def archive(self, label: str) -> Path:
        """Preserve the current manifest before a versioned local-stage rewrite."""
        archive = self.path.with_name(f"{self.path.stem}.superseded-{label}{self.path.suffix}")
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return archive


def poll_export_task(
    status_getter: Callable[[], dict[str, Any]],
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Poll an EE export task and surface provider failure or bounded timeout."""
    started = clock()
    while True:
        status = status_getter()
        if on_status is not None:
            on_status(status)
        state = str(status.get("state") or "UNKNOWN").upper()
        if state == "COMPLETED":
            return status
        if state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            message = status.get("error_message") or status.get("error_message") or "unknown Earth Engine error"
            raise RuntimeError(f"Earth Engine export {state}: {message}")
        if clock() - started >= timeout_seconds:
            raise TimeoutError(f"Earth Engine export task timed out after {timeout_seconds:g} seconds (state={state})")
        sleeper(poll_interval_seconds)


def _date_periods(start: str, end: str, *, pilot: bool, params: dict[str, Any]) -> list[tuple[str, str, str]]:
    if pilot:
        pilot_start = str(params["pilot_start"])
        pilot_end = str(params["pilot_end"])
        return [("pilot", pilot_start, (date.fromisoformat(pilot_end) + timedelta(days=1)).isoformat())]
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    periods = []
    for year in range(start_date.year, end_date.year + 1):
        period_start = max(start_date, date(year, 1, 1))
        period_end = min(end_date, date(year, 12, 31)) + timedelta(days=1)
        periods.append((str(year), period_start.isoformat(), period_end.isoformat()))
    return periods


def generation_input_hash(lake: LakeDefinition, *, pilot: bool) -> str:
    params = lake.geometry.generation_parameters
    generation_graph = {
        key: value
        for key, value in lake.geometry.boundary_generation.items()
        if key not in {"drive_download", "visual_qc_reference_exports"}
    }
    return _canonical_hash(
        {
            "lake_id": lake.lake_id,
            "run_kind": "pilot" if pilot else "full",
            "method_id": lake.geometry.provisional_method_id,
            "processing_version": lake.geometry.provisional_processing_version,
            "aoi": lake.geometry.query_aoi_bbox,
            "aoi_buffer_m": lake.geometry.query_aoi_buffer_m,
            "baseline": [lake.geometry.baseline_start, lake.geometry.baseline_end],
            "pilot_period": [params.get("pilot_start"), params.get("pilot_end")] if pilot else None,
            "collections": lake.geometry.input_datasets,
            "boundary_generation": generation_graph,
            "parameters": params,
        }
    )


def resolve_export_config(
    lake: LakeDefinition,
    *,
    destination: str | None = None,
    drive_folder: str | None = None,
) -> dict[str, Any]:
    """Resolve and validate an explicit export destination without fallback."""
    configured = dict(lake.geometry.boundary_generation.get("export") or {})
    if destination is not None:
        configured["destination"] = destination
    if drive_folder is not None:
        configured["drive_folder"] = drive_folder
    selected = str(configured.get("destination") or "").strip().lower()
    if selected not in {"drive", "cloud_storage", "earth_engine_asset"}:
        raise ValueError(f"unsupported boundary export destination: {selected!r}")
    if selected == "drive" and not configured.get("drive_folder"):
        raise ValueError("Drive boundary export requires drive_folder")
    if selected == "cloud_storage" and not configured.get("cloud_storage_bucket"):
        raise ValueError("Cloud Storage boundary export requires cloud_storage_bucket")
    if selected == "earth_engine_asset" and not configured.get("earth_engine_asset_root"):
        raise ValueError("Earth Engine asset export requires an explicit verified writable asset root")
    sync_path = configured.get("drive_local_sync_path")
    if sync_path and not Path(str(sync_path)).expanduser().is_absolute():
        raise ValueError("drive_local_sync_path must be an approved absolute path")
    configured["destination"] = selected
    return configured


def resolve_drive_download_config(
    lake: LakeDefinition,
    export_config: dict[str, Any],
    *,
    enabled: bool | None = None,
    token_path: Path | None = None,
    client_secret_path: Path | None = None,
    folder_id: str | None = None,
    download_directory: Path | None = None,
    poll_interval_seconds: float | None = None,
    appearance_timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Resolve delivery-only Drive settings without changing the EE graph hash."""
    from core.integrations.google_drive import credential_paths_from_environment

    configured = dict(lake.geometry.boundary_generation.get("drive_download") or {})
    if enabled is not None:
        configured["enabled"] = enabled
    configured.setdefault("enabled", False)
    configured.setdefault("folder_name", export_config.get("drive_folder"))
    if folder_id is not None:
        configured["folder_id"] = folder_id
    if poll_interval_seconds is not None:
        configured["poll_interval_seconds"] = poll_interval_seconds
    if appearance_timeout_seconds is not None:
        configured["appearance_timeout_seconds"] = appearance_timeout_seconds
    configured.setdefault("poll_interval_seconds", 15)
    configured.setdefault("appearance_timeout_seconds", 600)
    configured.setdefault("chunk_size_bytes", 8 * 1024 * 1024)
    if configured["enabled"] and export_config.get("destination") != "drive":
        raise ValueError("automatic Google Drive download requires export destination drive")
    if configured["enabled"] and not configured.get("folder_name"):
        raise ValueError("automatic Google Drive download requires a folder name")
    if float(configured["poll_interval_seconds"]) <= 0:
        raise ValueError("drive poll interval must be positive")
    if float(configured["appearance_timeout_seconds"]) <= 0:
        raise ValueError("drive appearance timeout must be positive")
    if int(configured["chunk_size_bytes"]) <= 0:
        raise ValueError("Drive download chunk size must be positive")
    token, client_secret = credential_paths_from_environment(
        token_path=token_path,
        client_secret_path=client_secret_path,
    )
    configured["token_path"] = token
    configured["client_secret_path"] = client_secret
    configured["download_directory"] = download_directory
    return configured


def _aoi_area_km2(lake: LakeDefinition) -> float:
    from pyproj import Transformer
    from shapely.geometry import box
    from shapely.ops import transform

    polygon = box(*lake.geometry.query_aoi_bbox)
    projected = transform(Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True).transform, polygon)
    return projected.buffer(lake.geometry.query_aoi_buffer_m).area / 1_000_000


def _asset_exists(ee: Any, asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception as exc:
        if "not found" in str(exc).lower() or "does not exist" in str(exc).lower():
            return False
        raise


def _ensure_asset_folder(ee: Any, asset_id: str) -> None:
    if _asset_exists(ee, asset_id):
        return
    ee.data.createAsset({"type": "FOLDER"}, asset_id)


def _export_image(
    ee: Any,
    *,
    image: Any,
    description: str,
    file_name_prefix: str,
    export_config: dict[str, Any],
    region: Any,
    region_checksum: str,
    scale: int,
    crs: str,
    tile_scale: int,
    timeout_seconds: float,
    poll_interval_seconds: float,
    on_started: Callable[[str], None] | None = None,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    destination = export_config["destination"]
    common = {
        "image": ee.Image(image),
        "description": description,
        "region": region,
        "scale": scale,
        "crs": crs,
        "maxPixels": 10_000_000_000_000,
    }
    if destination == "drive":
        task = ee.batch.Export.image.toDrive(
            **common,
            folder=str(export_config["drive_folder"]),
            fileNamePrefix=file_name_prefix,
            fileFormat="GeoTIFF",
            formatOptions={"cloudOptimized": True, "noData": float(export_config.get("nodata", -9999))},
        )
        destination_details = {"drive_folder": export_config["drive_folder"]}
    elif destination == "cloud_storage":
        task = ee.batch.Export.image.toCloudStorage(
            **common,
            bucket=str(export_config["cloud_storage_bucket"]),
            fileNamePrefix=file_name_prefix,
            fileFormat="GeoTIFF",
            formatOptions={"cloudOptimized": True, "noData": float(export_config.get("nodata", -9999))},
        )
        destination_details = {"cloud_storage_bucket": export_config["cloud_storage_bucket"]}
    else:
        asset_id = str(export_config["asset_id"])
        task = ee.batch.Export.image.toAsset(
            **common,
            assetId=asset_id,
            pyramidingPolicy={".": "mean"},
        )
        destination_details = {"asset_id": asset_id}
    task.start()
    task_id = str(task.id)
    if on_started is not None:
        on_started(task_id)
    _log_event(
        "export_task_started",
        description=description,
        task_id=task_id,
        destination=destination,
        file_name_prefix=file_name_prefix,
        region_checksum=region_checksum,
        scale=scale,
        crs=crs,
        tileScale=tile_scale,
        **destination_details,
    )
    status = poll_export_task(
        task.status,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        on_status=on_status,
    )
    return task_id, status


def _provider_task_status(ee: Any, task_id: str) -> dict[str, Any]:
    statuses = ee.data.getTaskStatus(task_id)
    if not statuses:
        raise RuntimeError(f"Earth Engine task status unavailable: {task_id}")
    return dict(statuses[0])


def _completed_export_status(destination: str) -> str:
    return "EXPORTED" if destination == "earth_engine_asset" else "AWAITING_LOCAL_FILE"


def _s1_period(ee: Any, aoi: Any, start: str, end: str, params: dict[str, Any]) -> tuple[Any, Any]:
    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
    )
    threshold = ee.Image.constant(float(params["sentinel1_vv_water_max_db"]))

    def water(image):
        return ee.Image(image).lt(threshold).rename("water")

    mapped = collection.map(water)
    evidence = ee.Image.cat(
        mapped.sum().rename("water_sum"),
        mapped.count().rename("valid_count"),
    ).toFloat()
    return collection, evidence


def _s2_period(ee: Any, aoi: Any, start: str, end: str, params: dict[str, Any]) -> tuple[Any, Any]:
    from core.analytics.lakes.boundary import _mask_sentinel2

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .map(_mask_sentinel2)
    )
    water_threshold = ee.Image.constant(float(params["sentinel2_mndwi_min"]))
    ndvi_threshold = ee.Image.constant(float(params["wetland_ndvi_min"]))
    wetland_threshold = ee.Image.constant(float(params["wetland_mndwi_min"]))

    def metrics(image):
        source = ee.Image(image)
        mndwi = source.normalizedDifference(["B3", "B11"])
        ndvi = source.normalizedDifference(["B8", "B4"])
        water = mndwi.gt(water_threshold).rename("water")
        wetland = ndvi.gte(ndvi_threshold).And(mndwi.gte(wetland_threshold)).rename("wetland")
        result = ee.Image.cat(water, wetland).copyProperties(source, ["system:time_start", "system:index"])
        return ee.Image(result)

    mapped = ee.ImageCollection(collection.map(metrics))
    evidence = ee.Image.cat(
        mapped.select("water").sum().rename("water_sum"),
        mapped.select("wetland").sum().rename("wetland_sum"),
        mapped.select("water").count().rename("valid_count"),
    ).toFloat()
    return collection, evidence


def _landsat_period(ee: Any, aoi: Any, start: str, end: str, params: dict[str, Any]) -> tuple[Any, Any]:
    from core.analytics.lakes.boundary import _landsat_water

    collection = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC08/C02/T1_L2"))
        .filterBounds(aoi)
        .filterDate(start, end)
        .map(lambda image: ee.Image(ee.Image(image).set("inwo:mndwi_threshold", float(params["landsat_mndwi_min"]))))
    )
    mapped = ee.ImageCollection(collection.map(_landsat_water))
    evidence = ee.Image.cat(
        mapped.sum().rename("water_sum"),
        mapped.count().rename("valid_count"),
    ).toFloat()
    return collection, evidence


def _build_period_evidence(
    ee: Any,
    sensor: str,
    aoi: Any,
    start: str,
    end: str,
    params: dict[str, Any],
) -> tuple[Any, Any]:
    builders = {"sentinel1": _s1_period, "sentinel2": _s2_period, "landsat": _landsat_period}
    return builders[sensor](ee, aoi, start, end, params)


def _run_composites(
    ee: Any,
    lake: LakeDefinition,
    manifest: StageManifest,
    *,
    pilot: bool,
    export_config: dict[str, Any],
    asset_dir: str | None,
    aoi: Any,
) -> dict[str, list[dict[str, Any]]]:
    params = lake.geometry.generation_parameters
    scale = int(params["export_scale_m"])
    crs = str(params["export_crs"])
    tile_scale = int(params["export_tile_scale"])
    timeout = float(params["task_timeout_seconds"])
    interval = float(params["task_poll_interval_seconds"])
    destination = export_config["destination"]
    references: dict[str, list[dict[str, Any]]] = {"sentinel1": [], "sentinel2": [], "landsat": []}
    manifest.set_stage("composites", "RUNNING", started_at=_utc_now())
    _log_event("stage_start", stage="collection_discovery", aoi_area_km2=_aoi_area_km2(lake), scale=scale)
    for sensor in references:
        for label, start, end in _date_periods(
            lake.geometry.baseline_start,
            lake.geometry.baseline_end,
            pilot=pilot,
            params=params,
        ):
            item_id = f"{sensor}_{label}"
            item_hash = _canonical_hash({"root": manifest.data["input_hash"], "sensor": sensor, "period": [start, end]})
            reference = {"item_id": item_id, "input_hash": item_hash, "start": start, "end": end}
            asset_id = f"{asset_dir}/{item_id}_{item_hash[:12]}" if asset_dir else None
            if asset_id:
                reference["asset_id"] = asset_id
            references[sensor].append(reference)
            existing = manifest.stage("composites")["items"].get(item_id, {})
            if destination == "earth_engine_asset" and existing.get("input_hash") == item_hash and _asset_exists(
                ee, str(asset_id)
            ):
                manifest.set_item(
                    "composites", item_id, "SKIPPED_UNCHANGED", input_hash=item_hash, asset_id=asset_id
                )
                continue
            if (
                destination == "earth_engine_asset"
                and
                existing.get("input_hash") == item_hash
                and existing.get("status") == "RUNNING"
                and existing.get("task_id")
            ):
                try:
                    provider_status = poll_export_task(
                        lambda task_id=str(existing["task_id"]): _provider_task_status(ee, task_id),
                        timeout_seconds=timeout,
                        poll_interval_seconds=interval,
                    )
                except Exception as exc:
                    manifest.set_item("composites", item_id, "FAILED", error=str(exc), completed_at=_utc_now())
                    raise
                manifest.set_item(
                    "composites",
                    item_id,
                    "EXPORTED",
                    provider_status=provider_status,
                    completed_at=_utc_now(),
                )
                continue
            started = time.monotonic()
            _log_event(
                "stage_start",
                stage=f"{sensor}_composite",
                period=label,
                scale=scale,
                tileScale=tile_scale,
            )
            collection, evidence = _build_period_evidence(ee, sensor, aoi, start, end, params)
            scene_count = int(collection.size().getInfo())
            _log_event(
                "collection_discovered",
                sensor=sensor,
                period=label,
                scene_count=scene_count,
                scale=scale,
                tileScale=tile_scale,
            )
            if scene_count == 0:
                raise ValueError(f"no {sensor} scenes for {start} through {end}")
            reference["scene_count"] = scene_count
            if destination != "earth_engine_asset":
                manifest.set_item(
                    "composites",
                    item_id,
                    "VALIDATED",
                    input_hash=item_hash,
                    scene_count=scene_count,
                    period_start=start,
                    period_end=end,
                    destination=destination,
                    completed_at=_utc_now(),
                )
                _log_event(
                    "stage_end",
                    stage=f"{sensor}_composite_plan",
                    period=label,
                    scene_count=scene_count,
                    elapsed_seconds=round(time.monotonic() - started, 3),
                )
                continue
            manifest.set_item(
                "composites",
                item_id,
                "RUNNING",
                input_hash=item_hash,
                asset_id=asset_id,
                scene_count=scene_count,
                started_at=_utc_now(),
            )
            try:
                asset_export = {**export_config, "asset_id": asset_id}
                task_id, status = _export_image(
                    ee,
                    image=evidence.clip(aoi),
                    description=f"inwo_manzala_{item_id}_{item_hash[:8]}",
                    file_name_prefix=f"inwo_manzala_{item_id}_{item_hash[:8]}",
                    export_config=asset_export,
                    region=aoi,
                    region_checksum=_canonical_hash(
                        {"bbox": lake.geometry.query_aoi_bbox, "buffer_m": lake.geometry.query_aoi_buffer_m}
                    ),
                    scale=scale,
                    crs=crs,
                    tile_scale=tile_scale,
                    timeout_seconds=timeout,
                    poll_interval_seconds=interval,
                    on_started=lambda task_id, item_id=item_id: manifest.set_item(
                        "composites", item_id, "RUNNING", task_id=task_id
                    ),
                )
            except Exception as exc:
                manifest.set_item("composites", item_id, "FAILED", error=str(exc), completed_at=_utc_now())
                manifest.set_stage("composites", "FAILED", error=str(exc), completed_at=_utc_now())
                raise
            manifest.set_item(
                "composites",
                item_id,
                "EXPORTED",
                task_id=task_id,
                provider_status=status,
                elapsed_seconds=round(time.monotonic() - started, 3),
                completed_at=_utc_now(),
            )
            _log_event(
                "stage_end",
                stage=f"{sensor}_composite",
                period=label,
                scene_count=scene_count,
                asset_id=asset_id,
                task_id=task_id,
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
    final_status = "EXPORTED" if destination == "earth_engine_asset" else "VALIDATED"
    manifest.set_stage(
        "composites",
        final_status,
        completed_at=_utc_now(),
        references=references,
        destination=destination,
    )
    _log_event(
        "stage_end",
        stage="composites",
        reference_count=sum(map(len, references.values())),
        destination=destination,
    )
    return references


def _references_from_manifest(manifest: StageManifest) -> dict[str, list[dict[str, Any]]]:
    references = manifest.stage("composites").get("references")
    if not references:
        raise RuntimeError("composite references are incomplete; run --stage composites first")
    return {key: [dict(item) for item in value] for key, value in references.items()}


def _frequency_from_assets(ee: Any, assets: list[str], sum_band: str) -> Any:
    images = ee.ImageCollection.fromImages([ee.Image(asset) for asset in assets])
    total = images.select(sum_band).sum()
    count = images.select("valid_count").sum()
    return total.divide(count).updateMask(count.gt(ee.Image.constant(0)))


def _frequency_from_images(ee: Any, images: list[Any], sum_band: str) -> Any:
    collection = ee.ImageCollection.fromImages([ee.Image(image) for image in images])
    total = collection.select(sum_band).sum()
    count = collection.select("valid_count").sum()
    return total.divide(count).updateMask(count.gt(ee.Image.constant(0)))


def _run_fused_export(
    ee: Any,
    lake: LakeDefinition,
    manifest: StageManifest,
    *,
    pilot: bool,
    export_config: dict[str, Any],
    asset_dir: str | None,
    aoi: Any,
) -> dict[str, Any]:
    params = lake.geometry.generation_parameters
    destination = export_config["destination"]
    references = _references_from_manifest(manifest)
    item_hash = _canonical_hash(
        {"root": manifest.data["input_hash"], "composites": references, "export": export_config}
    )
    run_label = "pilot" if pilot else "full"
    base_prefix = str(export_config.get("file_name_prefix") or "manzala_provisional_boundary")
    file_name_prefix = f"{base_prefix}_{run_label}_{item_hash[:12]}"
    description = f"inwo_manzala_{run_label}_{item_hash[:10]}"
    region_checksum = _canonical_hash(
        {"bbox": lake.geometry.query_aoi_bbox, "buffer_m": lake.geometry.query_aoi_buffer_m}
    )
    fused_asset = f"{asset_dir}/fused_{item_hash[:12]}" if asset_dir else None
    export_reference = {
        "destination": destination,
        "file_name_prefix": file_name_prefix,
        "expected_filename": f"{file_name_prefix}.tif",
        "drive_folder": export_config.get("drive_folder"),
        "cloud_storage_bucket": export_config.get("cloud_storage_bucket"),
        "asset_id": fused_asset,
    }
    stage = manifest.stage("fused-raster")
    if destination == "earth_engine_asset" and stage.get("input_hash") == item_hash and _asset_exists(
        ee, str(fused_asset)
    ):
        manifest.set_stage(
            "fused-raster", "SKIPPED_UNCHANGED", input_hash=item_hash, asset_id=fused_asset
        )
        return export_reference
    if stage.get("input_hash") == item_hash and stage.get("status") in {
        "AWAITING_LOCAL_FILE",
        "EXPORT_COMPLETED",
    }:
        return {**export_reference, "task_id": stage.get("task_id"), "task_state": "COMPLETED"}
    if (
        stage.get("input_hash") == item_hash
        and stage.get("status") in {"RUNNING", "EXPORT_SUBMITTED", "EXPORT_RUNNING"}
        and stage.get("task_id")
    ):
        manifest.set_stage("fused-raster", "EXPORT_RUNNING", task_state="RUNNING")
        try:
            provider_status = poll_export_task(
                lambda: _provider_task_status(ee, str(stage["task_id"])),
                timeout_seconds=float(params["task_timeout_seconds"]),
                poll_interval_seconds=float(params["task_poll_interval_seconds"]),
            )
        except Exception as exc:
            manifest.set_stage(
                "fused-raster",
                "FAILED",
                task_state="FAILED",
                error=str(exc),
                completed_at=_utc_now(),
            )
            raise
        completed_status = _completed_export_status(destination)
        manifest.set_stage(
            "fused-raster",
            completed_status,
            asset_id=fused_asset,
            task_state="COMPLETED",
            provider_status=provider_status,
            completed_at=_utc_now(),
        )
        return {**export_reference, "task_id": stage.get("task_id"), "task_state": "COMPLETED"}
    started = time.monotonic()
    manifest.set_stage("fused-raster", "RUNNING", input_hash=item_hash, started_at=_utc_now())
    _log_event(
        "stage_start",
        stage="multi-source_fusion",
        scale=params["export_scale_m"],
        tileScale=params["export_tile_scale"],
        aoi_area_km2=_aoi_area_km2(lake),
    )
    temporal_frequency = ee.Image.constant(float(params["minimum_temporal_water_frequency"]))
    _log_event("stage_start", stage="jrc_mask", collection="JRC/GSW1_4/GlobalSurfaceWater")
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    jrc_candidate = jrc.gte(ee.Image.constant(float(params["jrc_occurrence_min_percent"]))).rename("jrc")
    _log_event("stage_end", stage="jrc_mask", collection="JRC/GSW1_4/GlobalSurfaceWater")

    def frequency(sensor: str, sum_band: str):
        sensor_references = references[sensor]
        if destination == "earth_engine_asset":
            return _frequency_from_assets(
                ee,
                [str(item["asset_id"]) for item in sensor_references],
                sum_band,
            )
        images = [
            _build_period_evidence(ee, sensor, aoi, str(item["start"]), str(item["end"]), params)[1]
            for item in sensor_references
        ]
        return _frequency_from_images(ee, images, sum_band)

    s1_candidate = frequency("sentinel1", "water_sum").gte(temporal_frequency).rename("s1")
    s2_candidate = frequency("sentinel2", "water_sum").gte(temporal_frequency).rename("s2")
    wetland = frequency("sentinel2", "wetland_sum").gte(temporal_frequency)
    landsat_candidate = frequency("landsat", "water_sum").gte(temporal_frequency).rename("landsat")
    votes = (
        jrc_candidate.unmask(0)
        .add(s1_candidate.unmask(0))
        .add(s2_candidate.unmask(0))
        .add(landsat_candidate.unmask(0))
        .rename("source_votes")
    )
    vote_fraction = votes.divide(ee.Image.constant(4)).rename("source_vote_fraction")
    water_envelope = votes.gte(ee.Image.constant(int(params["minimum_source_votes"])))
    wetland_adjacent = wetland.And(water_envelope.focalMax(radius=300, units="meters"))
    candidate = water_envelope.Or(wetland_adjacent).rename("candidate")
    _log_event("stage_start", stage="uncertainty_calculation")
    uncertainty = vote_fraction.gte(
        ee.Image.constant(float(params["uncertainty_vote_fraction_low"]))
    ).And(
        vote_fraction.lte(ee.Image.constant(float(params["uncertainty_vote_fraction_high"])))
    ).rename("boundary_uncertainty")
    _log_event(
        "stage_end",
        stage="uncertainty_calculation",
        method="MULTI_SOURCE_DISAGREEMENT_AND_THRESHOLD_SENSITIVITY",
    )
    fused = ee.Image.cat(
        candidate.unmask(0).toFloat(),
        uncertainty.unmask(0).toFloat(),
        vote_fraction.unmask(float(export_config.get("nodata", -9999))).toFloat(),
    ).clip(aoi)
    try:
        task_export_config = dict(export_config)
        if destination == "earth_engine_asset":
            task_export_config["asset_id"] = fused_asset

        def record_started(task_id: str) -> None:
            manifest.set_stage(
                "fused-raster",
                "EXPORT_SUBMITTED",
                stage="fused-raster",
                task_id=task_id,
                task_description=description,
                destination=destination,
                drive_folder=export_config.get("drive_folder"),
                cloud_storage_bucket=export_config.get("cloud_storage_bucket"),
                asset_id=fused_asset,
                file_name_prefix=file_name_prefix,
                expected_filename=f"{file_name_prefix}.tif",
                input_dependency_hash=item_hash,
                scale=int(params["export_scale_m"]),
                crs=str(params["export_crs"]),
                region_checksum=region_checksum,
                started_at=_utc_now(),
                task_state="READY",
                state="READY",
            )

        def record_status(provider_status: dict[str, Any]) -> None:
            state = str(provider_status.get("state") or "UNKNOWN").upper()
            if state in {"READY", "RUNNING"}:
                manifest.set_stage(
                    "fused-raster",
                    "EXPORT_RUNNING",
                    task_state=state,
                    state=state,
                    provider_status=provider_status,
                )

        task_id, status = _export_image(
            ee,
            image=fused,
            description=description,
            file_name_prefix=file_name_prefix,
            export_config=task_export_config,
            region=aoi,
            region_checksum=region_checksum,
            scale=int(params["export_scale_m"]),
            crs=str(params["export_crs"]),
            tile_scale=int(params["export_tile_scale"]),
            timeout_seconds=float(params["task_timeout_seconds"]),
            poll_interval_seconds=float(params["task_poll_interval_seconds"]),
            on_started=record_started,
            on_status=record_status,
        )
    except Exception as exc:
        manifest.set_stage("fused-raster", "FAILED", error=str(exc), completed_at=_utc_now())
        raise
    completed_status = _completed_export_status(destination)
    manifest.set_stage(
        "fused-raster",
        completed_status,
        input_hash=item_hash,
        asset_id=fused_asset,
        task_id=task_id,
        task_state="COMPLETED",
        state="COMPLETED",
        provider_status=status,
        elapsed_seconds=round(time.monotonic() - started, 3),
        completed_at=_utc_now(),
    )
    _log_event(
        "stage_end",
        stage="multi-source_fusion",
        destination=destination,
        asset_id=fused_asset,
        drive_folder=export_config.get("drive_folder"),
        file_name_prefix=file_name_prefix,
        task_id=task_id,
    )
    return {**export_reference, "task_id": task_id, "task_state": "COMPLETED"}


def _download_asset(ee: Any, asset_id: str, output: Path, lake: LakeDefinition) -> None:
    import rasterio
    import requests
    from rasterio.shutil import copy as raster_copy

    params = lake.geometry.generation_parameters
    image = ee.Image(asset_id).select(["candidate", "boundary_uncertainty", "source_vote_fraction"])
    aoi = ee.Geometry.Rectangle(list(lake.geometry.query_aoi_bbox), proj="EPSG:4326", geodesic=False).buffer(
        lake.geometry.query_aoi_buffer_m
    )
    url = image.getDownloadURL(
        {
            "name": output.stem,
            "region": aoi,
            "scale": int(params["export_scale_m"]),
            "crs": str(params["export_crs"]),
            "format": "GEO_TIFF",
            "filePerBand": False,
        }
    )
    with tempfile.TemporaryDirectory(prefix="inwo-manzala-staged-") as temp_dir:
        downloaded = Path(temp_dir) / "download"
        with requests.get(url, timeout=(30, 300), stream=True) as response:
            response.raise_for_status()
            with downloaded.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        source = downloaded
        if zipfile.is_zipfile(downloaded):
            with zipfile.ZipFile(downloaded) as archive:
                archive.extractall(temp_dir)
            source = next(Path(temp_dir).glob("*.tif"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(source) as dataset:
            if dataset.count != 3 or dataset.crs is None:
                raise ValueError("downloaded fused raster lacks three bands or CRS")
            raster_copy(dataset, output, driver="COG", compress="DEFLATE", overview_resampling="nearest")


def _drive_download_destination(
    lake: LakeDefinition,
    export_config: dict[str, Any],
    drive_config: dict[str, Any],
    *,
    pilot: bool,
    expected_filename: str,
) -> Path:
    configured = drive_config.get("download_directory")
    if configured is not None:
        directory = Path(configured).expanduser()
    else:
        local_input = export_config.get("local_input_dir")
        if not local_input:
            raise ValueError("automatic Drive download requires download_directory or local_input_dir")
        directory = Path(str(local_input)).expanduser() / ("pilot" if pilot else "full")
    if not directory.is_absolute():
        directory = Path(__file__).resolve().parents[3] / directory
    return directory / expected_filename


def _run_drive_download(
    lake: LakeDefinition,
    manifest: StageManifest,
    paths: BoundaryRunPaths,
    *,
    export_config: dict[str, Any],
    drive_config: dict[str, Any],
    pilot: bool,
    redownload: bool,
) -> Path:
    """Locate, atomically download, and validate one completed Drive export."""
    from core.integrations.google_drive import (
        DriveIntegrationError,
        download_drive_export,
        find_folder_by_name,
        get_drive_client,
        sanitized_error_status,
        wait_for_drive_file,
    )

    fused = manifest.stage("fused-raster")
    if str(fused.get("task_state") or fused.get("state") or "").upper() != "COMPLETED":
        raise RuntimeError("automatic Drive download requires a COMPLETED Earth Engine export task")
    expected_filename = str(fused.get("expected_filename") or "")
    expected_prefix = str(fused.get("file_name_prefix") or Path(expected_filename).stem)
    if not expected_filename or not expected_prefix:
        raise RuntimeError("completed Earth Engine export lacks expected Drive filename metadata")
    destination = _drive_download_destination(
        lake,
        export_config,
        drive_config,
        pilot=pilot,
        expected_filename=expected_filename,
    )
    previous = dict(manifest.stage("drive-download"))
    safe_common = {
        "task_id": fused.get("task_id"),
        "expected_filename": expected_filename,
        "expected_filename_prefix": expected_prefix,
        "folder_name": drive_config.get("folder_name"),
        "destination": "drive",
        "local_path": str(destination),
    }
    manifest.set_stage("drive-download", "AUTHENTICATING", **safe_common, started_at=_utc_now())
    _log_event(
        "stage_start",
        stage="drive-download",
        task_id=fused.get("task_id"),
        folder_name=drive_config.get("folder_name"),
        expected_filename=expected_filename,
    )
    try:
        service = get_drive_client(token_path=Path(drive_config["token_path"]))
        configured_folder_id = drive_config.get("folder_id") or previous.get("folder_id")
        folder = find_folder_by_name(
            service,
            str(drive_config["folder_name"]),
            folder_id=str(configured_folder_id) if configured_folder_id else None,
            shared_drive_id=drive_config.get("shared_drive_id"),
        )
        folder_id = str(folder["id"])
        manifest.set_stage(
            "drive-download",
            "AWAITING_DRIVE_FILE",
            **safe_common,
            folder_id=folder_id,
        )

        def record_visibility(status: str, files: list[Any]) -> None:
            stage_status = "FOUND" if status == "DRIVE_FILE_FOUND" else "AWAITING_DRIVE_FILE"
            manifest.set_stage(
                "drive-download",
                stage_status,
                **safe_common,
                folder_id=folder_id,
                matched_file_count=len(files),
            )

        drive_files = wait_for_drive_file(
            service,
            folder_id,
            expected_filename=expected_filename,
            expected_filename_prefix=expected_prefix,
            task_started_at=fused.get("started_at"),
            expected_size=fused.get("expected_size"),
            shared_drive_id=drive_config.get("shared_drive_id"),
            timeout_seconds=float(drive_config["appearance_timeout_seconds"]),
            poll_interval_seconds=float(drive_config["poll_interval_seconds"]),
            on_status=record_visibility,
        )
        manifest.set_stage(
            "drive-download",
            "DOWNLOADING",
            **safe_common,
            folder_id=folder_id,
            drive_file_ids=[item.file_id for item in drive_files],
            drive_file_names=[item.name for item in drive_files],
            drive_size=sum(item.size for item in drive_files),
        )

        def validate_provider_raster(path: Path) -> dict[str, Any]:
            return _raster_contract(path, lake, export_config, allow_nonfinite=True)

        downloaded = download_drive_export(
            service,
            drive_files,
            destination,
            validator=validate_provider_raster,
            previous=previous,
            redownload=redownload,
            chunk_size=int(drive_config["chunk_size_bytes"]),
        )
        final_status = (
            "SKIPPED_EXISTING_VALID"
            if downloaded["status"] == "SKIPPED_EXISTING_VALID"
            else "VALIDATED"
        )
        manifest.set_stage(
            "drive-download",
            final_status,
            **safe_common,
            folder_id=folder_id,
            shared_drive_id=drive_config.get("shared_drive_id"),
            drive_files=downloaded["drive_files"],
            drive_file_ids=[item.file_id for item in drive_files],
            drive_file_names=[item.name for item in drive_files],
            drive_size=sum(item.size for item in drive_files),
            drive_md5=[item.md5_checksum for item in drive_files],
            local_sha256=downloaded["local_sha256"],
            validation_status="VALIDATED",
            download_completed_at=downloaded.get("download_completed_at") or _utc_now(),
        )
    except Exception as exc:
        safe_error = sanitized_error_status(exc)
        manifest.set_stage(
            "drive-download",
            "FAILED",
            **safe_common,
            error_status=safe_error["status"],
            error=safe_error["error"],
            completed_at=_utc_now(),
        )
        if isinstance(exc, DriveIntegrationError):
            raise
        raise
    _log_event(
        "stage_end",
        stage="drive-download",
        task_id=fused.get("task_id"),
        local_path=destination,
        local_sha256=downloaded["local_sha256"],
        status=final_status,
    )
    return destination


def _run_download(
    ee: Any,
    lake: LakeDefinition,
    manifest: StageManifest,
    paths: BoundaryRunPaths,
    *,
    export_config: dict[str, Any],
    input_raster: Path | None,
) -> Path | None:
    fused = manifest.stage("fused-raster")
    destination = export_config["destination"]
    if destination != "earth_engine_asset":
        expected_filename = str(fused.get("expected_filename") or "")
        candidates: list[Path] = []
        if input_raster is not None:
            if not input_raster.is_absolute():
                raise ValueError("--input-raster must be an absolute path")
            candidates.append(input_raster)
        sync_path = export_config.get("drive_local_sync_path")
        if sync_path:
            candidates.append(Path(str(sync_path)).expanduser() / expected_filename)
        local_input = export_config.get("local_input_dir")
        if local_input:
            local_path = Path(str(local_input))
            if not local_path.is_absolute():
                local_path = Path(__file__).resolve().parents[3] / local_path
            candidates.append(local_path / expected_filename)
        source = next((candidate for candidate in candidates if candidate.is_file()), None)
        if source is None:
            manifest.set_stage(
                "download",
                "AWAITING_LOCAL_FILE",
                destination=destination,
                drive_folder=export_config.get("drive_folder"),
                cloud_storage_bucket=export_config.get("cloud_storage_bucket"),
                expected_filename=expected_filename,
                checked_paths=[str(candidate) for candidate in candidates],
            )
            return None
        return _accept_local_raster(source, paths.staging_raster, lake, manifest, export_config)

    asset_id = fused.get("asset_id")
    if not asset_id:
        raise RuntimeError("fused raster asset is incomplete; run --stage fused-raster first")
    input_hash = _canonical_hash({"asset_id": asset_id, "root": manifest.data["input_hash"]})
    stage = manifest.stage("download")
    if (
        stage.get("input_hash") == input_hash
        and stage.get("normalization_version") == NORMALIZATION_VERSION
        and paths.staging_raster.exists()
    ):
        manifest.set_stage(
            "download",
            "SKIPPED_UNCHANGED",
            input_hash=input_hash,
            output_path=str(paths.staging_raster),
            checksum=_file_sha256(paths.staging_raster),
        )
        return paths.staging_raster
    manifest.set_stage("download", "RUNNING", input_hash=input_hash, started_at=_utc_now())
    downloaded_asset = paths.run_dir / "inputs" / "earth_engine_asset_export.tif"
    _log_event("stage_start", stage="file_export", asset_id=asset_id, output_path=downloaded_asset)
    try:
        _download_asset(ee, asset_id, downloaded_asset, lake)
        accepted = _accept_local_raster(downloaded_asset, paths.staging_raster, lake, manifest, export_config)
    except Exception as exc:
        manifest.set_stage("download", "FAILED", error=str(exc), completed_at=_utc_now())
        raise
    _log_event("stage_end", stage="file_export", output_path=paths.staging_raster)
    return accepted


def _raster_contract(
    path: Path,
    lake: LakeDefinition,
    export_config: dict[str, Any],
    *,
    allow_nonfinite: bool = False,
    require_dataset_mask: bool = False,
) -> dict[str, Any]:
    """Validate the three-band evidence raster and return serializable diagnostics."""
    import numpy as np
    import rasterio

    params = lake.geometry.generation_parameters
    with rasterio.open(path) as dataset:
        expected_crs = rasterio.crs.CRS.from_string(str(params["export_crs"]))
        if dataset.crs != expected_crs:
            raise ValueError(f"local raster CRS mismatch: expected {expected_crs}, got {dataset.crs}")
        expected_scale = float(params["export_scale_m"])
        resolution = (abs(float(dataset.transform.a)), abs(float(dataset.transform.e)))
        if not all(math.isclose(value, expected_scale, rel_tol=0, abs_tol=1e-6) for value in resolution):
            raise ValueError(f"local raster resolution mismatch: expected {expected_scale}, got {resolution}")
        if dataset.count != 3 or dataset.width <= 0 or dataset.height <= 0:
            raise ValueError("local raster must contain three nonempty fused-evidence bands")
        expected_nodata = float(export_config.get("nodata", -9999))
        if dataset.nodata is None or not math.isclose(float(dataset.nodata), expected_nodata):
            raise ValueError(f"local raster nodata mismatch: expected {expected_nodata}, got {dataset.nodata}")
        descriptions = tuple(dataset.descriptions)
        if descriptions != BOUNDARY_BANDS:
            raise ValueError(f"local raster band descriptions mismatch: expected {BOUNDARY_BANDS}, got {descriptions}")
        arrays = dataset.read()
        if len(set(dataset.dtypes)) != 1:
            raise ValueError(f"local raster bands have incompatible types: {dataset.dtypes}")
        finite_masks = np.isfinite(arrays)
        valid_masks = finite_masks & (arrays != expected_nodata)
        first_valid = valid_masks[0]
        common_valid_mask = all(np.array_equal(first_valid, mask) for mask in valid_masks[1:])
        if not common_valid_mask:
            raise ValueError("local raster bands do not share a common valid-data mask")
        nonfinite_counts = [int(np.count_nonzero(~mask)) for mask in finite_masks]
        if not allow_nonfinite and any(nonfinite_counts):
            raise ValueError(f"normalized staging raster contains non-finite values: {nonfinite_counts}")
        valid_counts = [int(np.count_nonzero(mask)) for mask in valid_masks]
        if not all(valid_counts):
            raise ValueError("local raster contains a band with no finite valid pixels")
        dataset_mask = dataset.dataset_mask() > 0
        dataset_mask_consistent = np.array_equal(dataset_mask, first_valid)
        if require_dataset_mask and not dataset_mask_consistent:
            raise ValueError("normalized staging raster dataset mask does not match the common valid-data mask")

        candidate = arrays[0][valid_masks[0]]
        candidate_values, candidate_counts = np.unique(candidate, return_counts=True)
        if not np.all(np.isin(candidate_values, (0.0, 1.0))):
            raise ValueError(f"candidate band contains unexpected classes: {candidate_values.tolist()}")
        candidate_value_counts = {
            str(int(value)): int(count) for value, count in zip(candidate_values, candidate_counts, strict=True)
        }
        if candidate_value_counts.get("1", 0) == 0:
            raise ValueError("candidate band contains no class-1 pixels")

        uncertainty = arrays[1][valid_masks[1]]
        uncertainty_range = [float(uncertainty.min()), float(uncertainty.max())]
        if uncertainty_range[0] < 0 or uncertainty_range[1] > 1:
            raise ValueError(f"boundary uncertainty values are outside [0, 1]: {uncertainty_range}")

        vote_fraction = arrays[2][valid_masks[2]]
        vote_range = [float(vote_fraction.min()), float(vote_fraction.max())]
        if vote_range[0] < 0 or vote_range[1] > 1:
            raise ValueError(f"source vote fractions are outside [0, 1]: {vote_range}")
        vote_values = np.unique(vote_fraction)
        expected_votes = np.asarray(EXPECTED_VOTE_FRACTIONS)
        if not all(bool(np.any(np.isclose(value, expected_votes, rtol=0, atol=1e-6))) for value in vote_values):
            raise ValueError(f"source vote band contains unexpected fractions: {vote_values.tolist()}")

        nan_counts = [int(np.count_nonzero(np.isnan(array))) for array in arrays]
        positive_infinity_counts = [int(np.count_nonzero(np.isposinf(array))) for array in arrays]
        negative_infinity_counts = [int(np.count_nonzero(np.isneginf(array))) for array in arrays]
        nodata_counts = [int(np.count_nonzero(array == expected_nodata)) for array in arrays]
        return {
            "checksum": _file_sha256(path),
            "crs": dataset.crs.to_string(),
            "resolution": list(resolution),
            "width": dataset.width,
            "height": dataset.height,
            "count": dataset.count,
            "nodata": dataset.nodata,
            "dtypes": list(dataset.dtypes),
            "band_descriptions": list(descriptions),
            "valid_pixel_count": valid_counts[0],
            "valid_pixel_count_per_band": dict(zip(BOUNDARY_BANDS, valid_counts, strict=True)),
            "nan_count_per_band": dict(zip(BOUNDARY_BANDS, nan_counts, strict=True)),
            "positive_infinity_count_per_band": dict(
                zip(BOUNDARY_BANDS, positive_infinity_counts, strict=True)
            ),
            "negative_infinity_count_per_band": dict(
                zip(BOUNDARY_BANDS, negative_infinity_counts, strict=True)
            ),
            "declared_nodata_count_per_band": dict(zip(BOUNDARY_BANDS, nodata_counts, strict=True)),
            "common_valid_mask": common_valid_mask,
            "dataset_mask_consistent": dataset_mask_consistent,
            "candidate_value_counts": candidate_value_counts,
            "candidate_one_pixel_count": candidate_value_counts.get("1", 0),
            "uncertainty_range": uncertainty_range,
            "source_vote_fraction_range": vote_range,
            "source_vote_fraction_values": [float(value) for value in vote_values],
            "transform": list(dataset.transform)[:6],
        }


def _grid_identity(contract: dict[str, Any]) -> dict[str, Any]:
    return {
        key: contract[key]
        for key in ("crs", "resolution", "width", "height", "count", "nodata", "transform")
    }


def _normalize_boundary_raster(
    source: Path,
    output: Path,
    lake: LakeDefinition,
    export_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy a provider raster to staging while normalizing all non-finite cells."""
    import numpy as np
    import rasterio
    from rasterio.shutil import copy as raster_copy

    source_contract = _raster_contract(source, lake, export_config, allow_nonfinite=True)
    declared_nodata = float(source_contract["nodata"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source) as dataset:
        arrays = dataset.read()
        finite = np.isfinite(arrays)
        normalized = np.where(finite, arrays, declared_nodata).astype(arrays.dtype, copy=False)
        valid_masks = np.isfinite(normalized) & (normalized != declared_nodata)
        common_valid = valid_masks[0]
        if not all(np.array_equal(common_valid, mask) for mask in valid_masks[1:]):
            raise ValueError("source bands do not produce a common valid-data mask after normalization")
        profile = dataset.profile.copy()
        profile.update(driver="GTiff", nodata=declared_nodata, compress="DEFLATE")
        if not profile.get("tiled"):
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
        descriptions = tuple(dataset.descriptions)
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False, dir=output.parent) as temporary:
            temporary_path = Path(temporary.name)
        try:
            with rasterio.open(temporary_path, "w", **profile) as target:
                target.write(normalized)
                target.write_mask(common_valid.astype("uint8") * 255)
                for band, description in enumerate(descriptions, 1):
                    target.set_band_description(band, description)
                target.update_tags(
                    normalization_method=NORMALIZATION_METHOD,
                    normalization_version=NORMALIZATION_VERSION,
                    source_checksum=source_contract["checksum"],
                )
            raster_copy(
                temporary_path,
                output,
                driver="COG",
                compress="DEFLATE",
                overview_resampling="nearest",
            )
        finally:
            temporary_path.unlink(missing_ok=True)
    normalized_contract = _raster_contract(
        output,
        lake,
        export_config,
        allow_nonfinite=False,
        require_dataset_mask=True,
    )
    return source_contract, normalized_contract


def _accept_local_raster(
    source: Path,
    output: Path,
    lake: LakeDefinition,
    manifest: StageManifest,
    export_config: dict[str, Any],
) -> Path:
    source_contract = _raster_contract(source, lake, export_config, allow_nonfinite=True)
    previous = manifest.stage("download")
    source_grid = _grid_identity(source_contract)
    if previous.get("source_checksum") and previous["source_checksum"] != source_contract["checksum"]:
        raise ValueError("local raster checksum differs from the previously accepted Drive export")
    previous_grid = previous.get("source_grid") or previous.get("grid")
    if previous_grid and any(previous_grid.get(key) != value for key, value in source_grid.items()):
        raise ValueError("local raster grid differs from the previously accepted Drive export")
    if previous.get("normalization_version") != NORMALIZATION_VERSION:
        manifest.archive(f"local-normalization-v{NORMALIZATION_VERSION}")
    source_contract, normalized_contract = _normalize_boundary_raster(source, output, lake, export_config)
    normalization = {
        "source_nodata": source_contract["nodata"],
        "source_nan_count": source_contract["nan_count_per_band"],
        "source_positive_infinity_count": source_contract["positive_infinity_count_per_band"],
        "source_negative_infinity_count": source_contract["negative_infinity_count_per_band"],
        "source_declared_nodata_count": source_contract["declared_nodata_count_per_band"],
        "normalized_nodata": normalized_contract["nodata"],
        "normalized_nodata_count": normalized_contract["declared_nodata_count_per_band"],
        "normalization_method": NORMALIZATION_METHOD,
        "normalization_version": NORMALIZATION_VERSION,
    }
    manifest.set_stage(
        "download",
        "DOWNLOADED",
        source_path=str(source),
        output_path=str(output),
        source_checksum=source_contract["checksum"],
        normalized_staging_checksum=normalized_contract["checksum"],
        output_checksum=normalized_contract["checksum"],
        source_grid=source_grid,
        grid=normalized_contract,
        source_contract=source_contract,
        normalized_contract=normalized_contract,
        normalization=normalization,
        normalization_method=NORMALIZATION_METHOD,
        normalization_version=NORMALIZATION_VERSION,
        completed_at=_utc_now(),
    )
    fused_stage = manifest.stage("fused-raster")
    if fused_stage.get("status") == "AWAITING_LOCAL_FILE":
        manifest.set_stage(
            "fused-raster",
            "EXPORT_COMPLETED",
            task_state="COMPLETED",
            state="COMPLETED",
            local_file_checksum=source_contract["checksum"],
            local_file_path=str(source),
        )
    return output


def _polygon_parts(geometry: Any) -> list[Any]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type == "MultiPolygon":
        return list(geometry.geoms)
    if geometry.geom_type == "GeometryCollection":
        return [part for item in geometry.geoms for part in _polygon_parts(item)]
    return []


def polygonize_boundary_raster(
    raster_path: Path,
    *,
    seed_lon_lat: tuple[float, float],
    bridge_radius_m: float,
    restore_buffer_m: float,
    minimum_component_area_km2: float,
) -> tuple[Any, dict[str, Any]]:
    """Apply the configured morphology and component rules to a local raster."""
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from rasterio.features import shapes
    from scipy.ndimage import binary_erosion
    from shapely import make_valid
    from shapely.geometry import Point, Polygon, shape
    from shapely.ops import transform, unary_union

    with rasterio.open(raster_path) as dataset:
        if dataset.crs is None or dataset.count < 1:
            raise ValueError("boundary evidence raster requires a CRS and candidate band")
        candidate_values = dataset.read(1)
        nodata = dataset.nodata
        candidate_valid = np.isfinite(candidate_values)
        if nodata is not None:
            candidate_valid &= candidate_values != nodata
        unexpected = candidate_values[candidate_valid & ~np.isin(candidate_values, (0.0, 1.0))]
        if unexpected.size:
            raise ValueError(f"candidate band contains unexpected classes: {np.unique(unexpected).tolist()}")
        candidate = candidate_valid & (candidate_values == 1)
        candidate_one_pixel_count = int(np.count_nonzero(candidate))
        if candidate_one_pixel_count == 0:
            raise ValueError("candidate band contains no class-1 pixels")
        transform_affine = dataset.transform
        raster_crs = dataset.crs
        resolution = max(abs(dataset.transform.a), abs(dataset.transform.e))
    radius_pixels = max(1, int(math.ceil(bridge_radius_m / resolution)))
    yy, xx = np.ogrid[-radius_pixels : radius_pixels + 1, -radius_pixels : radius_pixels + 1]
    kernel = (xx * xx + yy * yy) <= radius_pixels * radius_pixels
    core_mask = binary_erosion(candidate, structure=kernel, border_value=0)

    def polygons(mask: Any) -> list[Any]:
        return [
            make_valid(shape(geometry))
            for geometry, value in shapes(mask.astype("uint8"), mask=mask, transform=transform_affine)
            if int(value) == 1
        ]

    core_parts = [part for geometry in polygons(core_mask) for part in _polygon_parts(geometry)]
    if not core_parts:
        raise ValueError("morphology removed every candidate component")
    seed_transformer = Transformer.from_crs("EPSG:4326", raster_crs, always_xy=True)
    seed = Point(*seed_transformer.transform(*seed_lon_lat))
    seeded = [part for part in core_parts if part.intersects(seed)]
    if not seeded:
        raise ValueError("configured seed does not intersect a morphology core component")
    selected_core = max(seeded, key=lambda item: item.area)
    restored_domain = selected_core.buffer(restore_buffer_m)
    candidate_parts = [part for geometry in polygons(candidate) for part in _polygon_parts(geometry)]
    clipped = [make_valid(part.intersection(restored_domain)) for part in candidate_parts]
    before_filtering = [
        part
        for item in clipped
        for part in _polygon_parts(item)
        if not part.is_empty and part.is_valid and part.area > 0
    ]
    min_area_m2 = minimum_component_area_km2 * 1_000_000
    accepted = [part for part in before_filtering if part.area >= min_area_m2]
    excluded = [part for part in before_filtering if part.area < min_area_m2]
    if not accepted:
        raise ValueError("no candidate components satisfy the configured minimum area")
    final_projected = make_valid(unary_union(accepted))
    if final_projected.is_empty or not final_projected.is_valid:
        raise ValueError("local boundary polygonization produced invalid geometry")
    to_wgs84 = Transformer.from_crs(raster_crs, "EPSG:4326", always_xy=True)
    final_wgs84 = make_valid(transform(to_wgs84.transform, final_projected))
    component_rows = []
    ordered_components = sorted(_polygon_parts(final_projected), key=lambda item: item.area, reverse=True)
    for index, component in enumerate(ordered_components, 1):
        component_rows.append(
            {
                "component_id": index,
                "area_km2": component.area / 1_000_000,
                "hole_count": len(component.interiors),
                "hole_area_km2": sum(Polygon(ring).area for ring in component.interiors) / 1_000_000,
            }
        )
    return final_wgs84, {
        "area_km2": final_projected.area / 1_000_000,
        "component_count": len(component_rows),
        "polygon_count_before_dissolve": len(before_filtering),
        "polygon_count_after_filtering": len(accepted),
        "polygon_count_after_dissolve": len(ordered_components),
        "area_before_filtering_km2": sum(part.area for part in before_filtering) / 1_000_000,
        "area_after_filtering_km2": sum(part.area for part in accepted) / 1_000_000,
        "excluded_component_count": len(excluded),
        "excluded_component_area_km2": sum(part.area for part in excluded) / 1_000_000,
        "final_feature_count": 1,
        "candidate_one_pixel_count": candidate_one_pixel_count,
        "polygonized_band": "candidate",
        "polygonized_condition": "candidate == 1",
        "nodata_excluded": True,
        "components": component_rows,
        "raster_crs": str(raster_crs),
        "raster_resolution_m": resolution,
    }


def _write_uncertainty(source: Path, output: Path, boundary_wgs84: Any, *, restore_buffer_m: float) -> None:
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from rasterio.features import rasterize
    from rasterio.shutil import copy as raster_copy
    from shapely.ops import transform

    with rasterio.open(source) as dataset:
        source_uncertainty = dataset.read(2)
        valid = np.isfinite(source_uncertainty)
        if dataset.nodata is not None:
            valid &= source_uncertainty != dataset.nodata
        uncertainty = np.full(source_uncertainty.shape, 255, dtype="uint8")
        uncertainty[valid] = source_uncertainty[valid].astype("uint8")
        to_raster = Transformer.from_crs("EPSG:4326", dataset.crs, always_xy=True)
        clip_geometry = transform(to_raster.transform, boundary_wgs84).buffer(restore_buffer_m)
        inside = rasterize(
            [(clip_geometry, 1)],
            out_shape=(dataset.height, dataset.width),
            transform=dataset.transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        uncertainty[~inside] = 255
        profile = dataset.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="DEFLATE")
        if not profile.get("tiled"):
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False, dir=output.parent) as temporary:
            temporary_path = Path(temporary.name)
        try:
            with rasterio.open(temporary_path, "w", **profile) as target:
                target.write(uncertainty, 1)
                target.write_mask((uncertainty != 255).astype("uint8") * 255)
                target.set_band_description(1, "boundary_uncertainty")
            raster_copy(temporary_path, output, driver="COG", compress="DEFLATE", overview_resampling="nearest")
        finally:
            temporary_path.unlink(missing_ok=True)


def _compare_previous_boundary(
    boundary_path: Path,
    new_geometry_wgs84: Any,
    *,
    projected_crs: str,
    new_area_km2: float,
    raster_resolution_m: float,
) -> dict[str, Any]:
    """Compare a regenerated pilot geometry before its existing file is replaced."""
    if not boundary_path.exists():
        return {
            "previous_area_km2": None,
            "new_area_km2": new_area_km2,
            "absolute_difference_km2": None,
            "relative_difference_percent": None,
            "geometry_equals": None,
            "geometry_symmetric_difference_km2": None,
            "material_change": False,
        }

    import geopandas as gpd
    from pyproj import Transformer
    from shapely import make_valid
    from shapely.ops import transform, unary_union

    previous_frame = gpd.read_file(boundary_path)
    if previous_frame.empty or previous_frame.geometry.isna().any() or previous_frame.geometry.is_empty.any():
        raise ValueError("previous pilot boundary cannot be used for area consistency comparison")
    previous_projected = make_valid(unary_union(previous_frame.to_crs(projected_crs).geometry.tolist()))
    to_projected = Transformer.from_crs("EPSG:4326", projected_crs, always_xy=True)
    new_projected = make_valid(transform(to_projected.transform, new_geometry_wgs84))
    previous_area_km2 = previous_projected.area / 1_000_000
    absolute_difference_km2 = abs(new_area_km2 - previous_area_km2)
    relative_difference_percent = (
        absolute_difference_km2 / previous_area_km2 * 100 if previous_area_km2 else None
    )
    symmetric_difference_km2 = previous_projected.symmetric_difference(new_projected).area / 1_000_000
    one_pixel_km2 = raster_resolution_m * raster_resolution_m / 1_000_000
    material_change = max(absolute_difference_km2, symmetric_difference_km2) > one_pixel_km2
    return {
        "previous_area_km2": previous_area_km2,
        "new_area_km2": new_area_km2,
        "absolute_difference_km2": absolute_difference_km2,
        "relative_difference_percent": relative_difference_percent,
        "geometry_equals": bool(previous_projected.equals(new_projected)),
        "geometry_symmetric_difference_km2": symmetric_difference_km2,
        "material_change": material_change,
        "material_change_tolerance_km2": one_pixel_km2,
    }


def _validate_boundary_vector(
    path: Path,
    *,
    expected_crs: str,
    projected_crs: str,
    expected_checksum: str,
) -> dict[str, Any]:
    """Validate the written vector artifact, not merely its existence."""
    import geopandas as gpd
    from shapely.ops import unary_union

    frame = gpd.read_file(path)
    if frame.empty:
        raise ValueError("boundary GeoPackage contains no features")
    if frame.geometry.isna().any():
        raise ValueError("boundary GeoPackage contains null geometry")
    if frame.geometry.is_empty.any():
        raise ValueError("boundary GeoPackage contains empty geometry")
    if not frame.geometry.is_valid.all():
        raise ValueError("boundary GeoPackage contains invalid geometry")
    if frame.crs is None or frame.crs.to_string() != expected_crs:
        raise ValueError(f"boundary GeoPackage CRS mismatch: expected {expected_crs}, got {frame.crs}")
    geometry = unary_union(frame.geometry.tolist())
    checksum = hashlib.sha256(geometry.normalize().wkb).hexdigest()
    if checksum != expected_checksum:
        raise ValueError("boundary GeoPackage geometry checksum changed during file serialization")
    total_area_km2 = float(frame.to_crs(projected_crs).geometry.area.sum() / 1_000_000)
    if not math.isfinite(total_area_km2) or total_area_km2 <= 0:
        raise ValueError("boundary GeoPackage total area is not finite and positive")
    return {
        "feature_count": int(len(frame)),
        "null_geometry_count": int(frame.geometry.isna().sum()),
        "empty_geometry_count": int(frame.geometry.is_empty.sum()),
        "invalid_geometry_count": int((~frame.geometry.is_valid).sum()),
        "total_area_km2": total_area_km2,
        "crs": frame.crs.to_string(),
        "geometry_checksum": checksum,
    }


def _write_boundary_outputs(
    lake: LakeDefinition,
    paths: BoundaryRunPaths,
    manifest: StageManifest,
    *,
    pilot: bool,
) -> dict[str, Any]:
    import geopandas as gpd

    params = lake.geometry.generation_parameters
    morphology_started = time.monotonic()
    _log_event(
        "stage_start",
        stage="morphology",
        bridge_radius_m=params["bridge_break_radius_m"],
        restore_buffer_m=params["shoreline_restore_buffer_m"],
    )
    geometry, metrics = polygonize_boundary_raster(
        paths.staging_raster,
        seed_lon_lat=lake.geometry.seed_point,
        bridge_radius_m=float(params["bridge_break_radius_m"]),
        restore_buffer_m=float(params["shoreline_restore_buffer_m"]),
        minimum_component_area_km2=float(params["minimum_component_area_km2"]),
    )
    _log_event(
        "stage_end",
        stage="raster_to_vector_and_component_filtering",
        elapsed_seconds=round(time.monotonic() - morphology_started, 3),
        component_count=metrics["component_count"],
    )
    _log_event(
        "stage_end",
        stage="area_calculation",
        area_km2=metrics["area_km2"],
        crs=metrics["raster_crs"],
    )
    area_consistency = _compare_previous_boundary(
        paths.boundary,
        geometry,
        projected_crs=metrics["raster_crs"],
        new_area_km2=metrics["area_km2"],
        raster_resolution_m=metrics["raster_resolution_m"],
    )
    if area_consistency["material_change"]:
        raise RuntimeError(f"pilot boundary changed materially after nodata normalization: {area_consistency}")
    checksum = hashlib.sha256(geometry.normalize().wkb).hexdigest()
    created_at = _utc_now()
    scene_counts = {
        item_id: item.get("scene_count")
        for item_id, item in manifest.stage("composites")["items"].items()
    }
    metadata = {
        "lake_id": lake.lake_id,
        "geometry_role": lake.geometry.provisional_role,
        "geometry_status": "PILOT_GENERATED_NOT_FOR_REGISTRATION" if pilot else "GENERATED",
        "visual_qc_status": "PENDING",
        "approval_status": "PILOT_NOT_FOR_REGISTRATION" if pilot else "PROVISIONAL_PENDING_REVIEW",
        "source_class": "DERIVED",
        "method_id": lake.geometry.provisional_method_id,
        "baseline_start": str(params["pilot_start"]) if pilot else lake.geometry.baseline_start,
        "baseline_end": str(params["pilot_end"]) if pilot else lake.geometry.baseline_end,
        "input_datasets": list(lake.geometry.input_datasets),
        "input_scene_counts": scene_counts,
        "generation_parameters": params,
        "processing_version": lake.geometry.provisional_processing_version,
        "created_at": created_at,
        "crs": "EPSG:4326",
        "source_raster_crs": metrics["raster_crs"],
        "source_raster_resolution_m": metrics["raster_resolution_m"],
        "area_km2": metrics["area_km2"],
        "area_label": "provisional monitoring-domain area; not official lake area",
        "geometry_checksum": checksum,
        "uncertainty_status": "MULTI_SOURCE_DISAGREEMENT_AND_THRESHOLD_SENSITIVITY",
        "valid_from": created_at[:10],
        "approved_for": [] if pilot else list(lake.geometry.approved_for),
        "not_approved_for": list(lake.geometry.not_approved_for),
        "authoritative_boundary_status": lake.geometry.authoritative_status,
        "visual_qc": {"status": "PENDING", "evidence": []},
        "generation_manifest": str(paths.manifest),
        "raster_normalization": manifest.stage("download").get("normalization", {}),
        "raster_validation": manifest.stage("download").get("normalized_contract", {}),
        "vectorization_metrics": {
            key: metrics[key]
            for key in (
                "polygon_count_before_dissolve",
                "polygon_count_after_filtering",
                "polygon_count_after_dissolve",
                "area_before_filtering_km2",
                "area_after_filtering_km2",
                "excluded_component_count",
                "excluded_component_area_km2",
                "final_feature_count",
                "candidate_one_pixel_count",
                "polygonized_band",
                "polygonized_condition",
                "nodata_excluded",
            )
        },
        "area_consistency": area_consistency,
        "fused_raster_export": {
            key: manifest.stage("fused-raster").get(key)
            for key in (
                "destination",
                "task_id",
                "task_description",
                "drive_folder",
                "cloud_storage_bucket",
                "asset_id",
                "file_name_prefix",
                "expected_filename",
                "input_dependency_hash",
                "region_checksum",
            )
        },
        "superseded_by": None,
    }
    paths.boundary.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame(
        [
            {
                **metadata,
                "input_datasets": json.dumps(metadata["input_datasets"]),
                "input_scene_counts": json.dumps(metadata["input_scene_counts"], sort_keys=True),
                "generation_parameters": json.dumps(metadata["generation_parameters"], sort_keys=True),
                "raster_normalization": json.dumps(metadata["raster_normalization"], sort_keys=True),
                "raster_validation": json.dumps(metadata["raster_validation"], sort_keys=True),
                "vectorization_metrics": json.dumps(metadata["vectorization_metrics"], sort_keys=True),
                "area_consistency": json.dumps(metadata["area_consistency"], sort_keys=True),
                "fused_raster_export": json.dumps(metadata["fused_raster_export"], sort_keys=True),
                "approved_for": json.dumps(metadata["approved_for"]),
                "not_approved_for": json.dumps(metadata["not_approved_for"]),
                "visual_qc": json.dumps(metadata["visual_qc"]),
            }
        ],
        geometry=[geometry],
        crs="EPSG:4326",
    )
    _log_event("stage_start", stage="geometry_validation_and_file_export", output_path=paths.boundary)
    frame.to_file(paths.boundary, layer="provisional_monitoring_boundary", driver="GPKG")
    vector_file_validation = _validate_boundary_vector(
        paths.boundary,
        expected_crs="EPSG:4326",
        projected_crs=metrics["raster_crs"],
        expected_checksum=checksum,
    )
    metadata["vector_file_validation"] = vector_file_validation
    metrics["vector_file_validation"] = vector_file_validation
    metrics["area_consistency"] = area_consistency
    _log_event("stage_end", stage="geometry_validation", output_path=paths.boundary, checksum=checksum)
    uncertainty_started = time.monotonic()
    _write_uncertainty(
        paths.staging_raster,
        paths.uncertainty,
        geometry,
        restore_buffer_m=float(params["shoreline_restore_buffer_m"]),
    )
    _log_event(
        "stage_end",
        stage="uncertainty_file_export",
        output_path=paths.uncertainty,
        elapsed_seconds=round(time.monotonic() - uncertainty_started, 3),
    )
    paths.metadata.parent.mkdir(parents=True, exist_ok=True)
    _log_event("stage_start", stage="metadata_generation", output_path=paths.metadata)
    paths.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _log_event("stage_end", stage="metadata_generation", output_path=paths.metadata)
    return {"metadata": metadata, "metrics": metrics}


def _write_qc_package(paths: BoundaryRunPaths, result: dict[str, Any], *, pilot: bool) -> list[str]:
    paths.qc_dir.mkdir(parents=True, exist_ok=True)
    metadata = result["metadata"]
    metrics = result["metrics"]
    components_path = paths.qc_dir / "manzala_boundary_components.csv"
    with components_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["component_id", "area_km2", "hole_count", "hole_area_km2"])
        writer.writeheader()
        writer.writerows(metrics["components"])
    metrics_path = paths.qc_dir / "manzala_boundary_qc_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        scalar_metrics = (
            "area_km2",
            "component_count",
            "raster_crs",
            "raster_resolution_m",
            "polygon_count_before_dissolve",
            "polygon_count_after_filtering",
            "polygon_count_after_dissolve",
            "area_before_filtering_km2",
            "area_after_filtering_km2",
            "excluded_component_count",
            "excluded_component_area_km2",
            "final_feature_count",
            "candidate_one_pixel_count",
            "polygonized_band",
            "polygonized_condition",
            "nodata_excluded",
        )
        for key in scalar_metrics:
            writer.writerow([key, metrics.get(key)])
        for key, value in metrics.get("area_consistency", {}).items():
            writer.writerow([f"area_consistency.{key}", value])
    review_path = paths.qc_dir / "reviewed_qc.template.json"
    review_path.write_text(
        json.dumps(
            {
                "boundary_version": "manzala_provisional_monitoring_boundary_v1",
                "reviewer": None,
                "review_date": None,
                "decision": "PENDING",
                "accepted_for_whole_lake_mvp": False,
                "requires_regeneration": False,
                "issues": [],
                "comments": None,
                "reviewed_figures": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path = paths.qc_dir / "manzala_boundary_qc_summary.md"
    summary_path.write_text(
        "# Lake Manzala provisional boundary QC\n\n"
        f"Status: **{'PILOT — NOT FOR REGISTRATION' if pilot else 'VISUAL_QC_REVIEW_REQUIRED'}**\n\n"
        f"Boundary checksum: `{metadata['geometry_checksum']}`\n\n"
        "The raster-first generation and programmatic component checks completed. "
        "Human review of recent optical/SAR imagery, historical references, uncertain margins, "
        "aquaculture confusion, and sea-exchange edges remains required.\n",
        encoding="utf-8",
    )
    manifest_path = paths.qc_dir / "manzala_boundary_qc_manifest.yaml"
    outputs = [summary_path, metrics_path, components_path, review_path, paths.boundary, paths.uncertainty]
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "status": "PENDING_HUMAN_REVIEW",
                "pilot": pilot,
                "boundary_checksum": metadata["geometry_checksum"],
                "outputs": [str(path) for path in outputs],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return [str(path) for path in [*outputs, manifest_path]]


def _select_generation_stages(
    *,
    resume: bool,
    requested_stage: str,
    input_raster: Path | None,
    manifest: StageManifest,
    paths: BoundaryRunPaths,
    auto_download: bool = False,
    download_only: bool = False,
) -> tuple[str, ...]:
    """Select resume work without involving Earth Engine for an explicit local handoff."""
    if download_only:
        return ("drive-download",)
    if resume and requested_stage == "all" and input_raster is not None:
        return ("download", "vectorize", "qc")
    if resume and requested_stage == "all":
        fused_status = manifest.stage("fused-raster").get("status")
        if fused_status in {"RUNNING", "EXPORT_SUBMITTED", "EXPORT_RUNNING"}:
            return ("fused-raster",)
        if fused_status in {"AWAITING_LOCAL_FILE", "EXPORT_COMPLETED"} and auto_download:
            return ("drive-download", "download", "vectorize", "qc")
        if fused_status in {"AWAITING_LOCAL_FILE", "EXPORT_COMPLETED"}:
            return ("download", "vectorize", "qc")
        if paths.staging_raster.exists():
            return ("vectorize", "qc")
        return STAGE_ORDER
    return STAGE_ORDER if requested_stage == "all" else (requested_stage,)


def run_staged_boundary_generation(
    lake: LakeDefinition,
    *,
    stage: str = "all",
    pilot: bool = False,
    resume: bool = False,
    export_destination: str | None = None,
    drive_folder: str | None = None,
    input_raster: Path | None = None,
    auto_download: bool = False,
    drive_token: Path | None = None,
    drive_client_secret: Path | None = None,
    drive_folder_id: str | None = None,
    download_directory: Path | None = None,
    drive_poll_interval: float | None = None,
    drive_appearance_timeout: float | None = None,
    redownload: bool = False,
    download_only: bool = False,
) -> dict[str, Any]:
    """Execute one or all resumable boundary-generation stages."""
    if stage not in {*STAGE_ORDER, "all"}:
        raise ValueError(f"unknown boundary generation stage: {stage}")
    params = lake.geometry.generation_parameters
    export_config = resolve_export_config(lake, destination=export_destination, drive_folder=drive_folder)
    drive_config = resolve_drive_download_config(
        lake,
        export_config,
        enabled=auto_download,
        token_path=drive_token,
        client_secret_path=drive_client_secret,
        folder_id=drive_folder_id,
        download_directory=download_directory,
        poll_interval_seconds=drive_poll_interval,
        appearance_timeout_seconds=drive_appearance_timeout,
    )
    input_hash = _canonical_hash(
        {"scientific": generation_input_hash(lake, pilot=pilot), "export": export_config}
    )
    paths = boundary_run_paths(lake, pilot=pilot)
    manifest = StageManifest(paths.manifest, run_kind="pilot" if pilot else "full", input_hash=input_hash)
    destination = export_config["destination"]
    asset_dir = None
    ee = None

    def initialize_ee():
        nonlocal ee, asset_dir
        if ee is not None:
            return ee
        from core.analytics.lakes.boundary import _ee_initialize

        ee = _ee_initialize()
        if destination == "earth_engine_asset":
            root = str(export_config["earth_engine_asset_root"])
            if not _asset_exists(ee, root):
                raise ValueError(f"configured Earth Engine asset root is unavailable: {root}")
            asset_dir = f"{root}/{'pilot' if pilot else 'full'}_{input_hash[:12]}"
            _ensure_asset_folder(ee, asset_dir)
        return ee

    selected = _select_generation_stages(
        resume=resume,
        requested_stage=stage,
        input_raster=input_raster,
        manifest=manifest,
        paths=paths,
        auto_download=auto_download,
        download_only=download_only,
    )
    result: dict[str, Any] = {
        "status": "STAGED_GENERATION_INCOMPLETE",
        "pilot": pilot,
        "input_hash": input_hash,
        "manifest_path": str(paths.manifest),
        "export_destination": destination,
        "drive_folder": export_config.get("drive_folder"),
        "cloud_storage_bucket": export_config.get("cloud_storage_bucket"),
        "scale_m": int(params["export_scale_m"]),
        "crs": str(params["export_crs"]),
    }
    for current in selected:
        if current == "composites":
            ee_module = initialize_ee()
            aoi = ee_module.Geometry.Rectangle(
                list(lake.geometry.query_aoi_bbox), proj="EPSG:4326", geodesic=False
            ).buffer(lake.geometry.query_aoi_buffer_m)
            _run_composites(
                ee_module,
                lake,
                manifest,
                pilot=pilot,
                export_config=export_config,
                asset_dir=asset_dir,
                aoi=aoi,
            )
        elif current == "fused-raster":
            ee_module = initialize_ee()
            aoi = ee_module.Geometry.Rectangle(
                list(lake.geometry.query_aoi_bbox), proj="EPSG:4326", geodesic=False
            ).buffer(lake.geometry.query_aoi_buffer_m)
            export_reference = _run_fused_export(
                ee_module,
                lake,
                manifest,
                pilot=pilot,
                export_config=export_config,
                asset_dir=asset_dir,
                aoi=aoi,
            )
            result.update(export_reference)
            if destination in {"drive", "cloud_storage"} and not auto_download:
                result["status"] = "DRIVE_EXPORT_COMPLETED_LOCAL_FILE_REQUIRED"
                result["manifest"] = manifest.data
                return result
        elif current == "drive-download":
            if input_raster is not None:
                manifest.set_stage(
                    "drive-download",
                    "SKIPPED_UNCHANGED",
                    reason="MANUAL_LOCAL_HANDOFF",
                    local_path=str(input_raster),
                    completed_at=_utc_now(),
                )
            elif destination != "drive":
                manifest.set_stage(
                    "drive-download",
                    "SKIPPED_UNCHANGED",
                    reason=f"NOT_A_DRIVE_EXPORT:{destination}",
                    completed_at=_utc_now(),
                )
            elif not auto_download:
                result["status"] = "DRIVE_EXPORT_COMPLETED_LOCAL_FILE_REQUIRED"
                result["manifest"] = manifest.data
                return result
            else:
                input_raster = _run_drive_download(
                    lake,
                    manifest,
                    paths,
                    export_config=export_config,
                    drive_config=drive_config,
                    pilot=pilot,
                    redownload=redownload,
                ).resolve()
                result["downloaded_raster"] = str(input_raster)
                if download_only:
                    result["status"] = "AUTOMATIC_DRIVE_DOWNLOAD_VALIDATED"
        elif current == "download":
            accepted = _run_download(
                ee,
                lake,
                manifest,
                paths,
                export_config=export_config,
                input_raster=input_raster,
            )
            if accepted is None:
                fused = manifest.stage("fused-raster")
                result.update(
                    {
                        "status": "DRIVE_EXPORT_COMPLETED_LOCAL_FILE_REQUIRED",
                        "task_id": fused.get("task_id"),
                        "task_state": fused.get("task_state"),
                        "expected_filename": fused.get("expected_filename"),
                    }
                )
                result["manifest"] = manifest.data
                return result
        elif current == "vectorize":
            if not paths.staging_raster.exists():
                raise RuntimeError("downloaded fused raster is missing; run --stage download first")
            manifest.set_stage("vectorize", "RUNNING", started_at=_utc_now())
            _log_event("stage_start", stage="morphology_and_local_vectorization", raster=paths.staging_raster)
            try:
                vector_result = _write_boundary_outputs(lake, paths, manifest, pilot=pilot)
            except Exception as exc:
                manifest.set_stage("vectorize", "FAILED", error=str(exc), completed_at=_utc_now())
                raise
            manifest.set_stage(
                "vectorize",
                "VALIDATED",
                output_path=str(paths.boundary),
                area_km2=vector_result["metadata"]["area_km2"],
                checksum=vector_result["metadata"]["geometry_checksum"],
                vectorization_metrics=vector_result["metadata"]["vectorization_metrics"],
                vector_file_validation=vector_result["metadata"]["vector_file_validation"],
                area_consistency=vector_result["metadata"]["area_consistency"],
                completed_at=_utc_now(),
            )
            result.update(vector_result)
            _log_event(
                "stage_end",
                stage="morphology_and_local_vectorization",
                output_path=paths.boundary,
                area_km2=vector_result["metadata"]["area_km2"],
            )
        elif current == "qc":
            if not paths.metadata.exists() or not paths.boundary.exists() or not paths.uncertainty.exists():
                raise RuntimeError("validated boundary outputs are missing; run --stage vectorize first")
            metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
            vector_stage = manifest.stage("vectorize")
            vector_result = {
                "metadata": metadata,
                "metrics": {
                    "area_km2": metadata["area_km2"],
                    "component_count": None,
                    "raster_crs": metadata["source_raster_crs"],
                    "raster_resolution_m": metadata["source_raster_resolution_m"],
                    "components": [],
                    "area_consistency": metadata.get("area_consistency", {}),
                    **metadata.get("vectorization_metrics", {}),
                },
            }
            if vector_stage.get("status") == "VALIDATED":
                geometry, metrics = polygonize_boundary_raster(
                    paths.staging_raster,
                    seed_lon_lat=lake.geometry.seed_point,
                    bridge_radius_m=float(params["bridge_break_radius_m"]),
                    restore_buffer_m=float(params["shoreline_restore_buffer_m"]),
                    minimum_component_area_km2=float(params["minimum_component_area_km2"]),
                )
                del geometry
                metrics["area_consistency"] = metadata.get("area_consistency", {})
                vector_result["metrics"] = metrics
            manifest.set_stage("qc", "RUNNING", started_at=_utc_now())
            qc_outputs = _write_qc_package(paths, vector_result, pilot=pilot)
            manifest.set_stage("qc", "VALIDATED", outputs=qc_outputs, completed_at=_utc_now())
            result["qc_outputs"] = qc_outputs
    complete_statuses = {
        "EXPORTED",
        "EXPORT_COMPLETED",
        "DOWNLOADED",
        "VALIDATED",
        "SKIPPED_UNCHANGED",
        "SKIPPED_EXISTING_VALID",
    }
    if stage == "all" and all(manifest.stage(name)["status"] in complete_statuses for name in STAGE_ORDER):
        result["metadata"] = json.loads(paths.metadata.read_text(encoding="utf-8"))
        result["qc_outputs"] = manifest.stage("qc").get("outputs", [])
        result["status"] = "PILOT_GENERATED_NOT_FOR_REGISTRATION" if pilot else "BOUNDARY_GENERATED_AWAITING_HUMAN_QC"
    result["manifest"] = manifest.data
    return result
