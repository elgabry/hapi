"""Earth Engine reference-image exports for Manzala boundary visual review.

These images are review evidence only. They do not change the generated
boundary or any scientific threshold, and this module never records approval.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.analytics.lakes.boundary_qc import REFERENCE_FILES, review_paths
from core.analytics.lakes.boundary_staged import (
    _canonical_hash,
    _export_image,
    _provider_task_status,
    poll_export_task,
)
from core.integrations.google_drive import (
    download_drive_export,
    find_folder_by_name,
    get_drive_client,
    sanitized_error_status,
    wait_for_drive_file,
)
from core.lakes.models import LakeDefinition


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_manifest(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document["updated_at"] = _utc_now()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_manifest(path: Path, lake: LakeDefinition) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "lake_id": lake.lake_id,
        "purpose": "BOUNDARY_VISUAL_QC_REFERENCE_ONLY",
        "created_at": _utc_now(),
        "items": {},
    }


def _scene_metadata(image: Any, *, properties: tuple[str, ...]) -> dict[str, Any]:
    return dict(image.toDictionary(list(properties)).getInfo() or {})


def _s2_reference(ee: Any, aoi: Any, start: str, end: str) -> tuple[Any, dict[str, Any]]:
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    count = int(collection.size().getInfo())
    if count == 0:
        raise ValueError(f"no Sentinel-2 QC reference scenes for {start} through {end}")
    source = ee.Image(collection.first())
    scl = source.select("SCL")
    zero = ee.Image.constant(0)
    valid = (
        scl.neq(zero)
        .And(scl.neq(ee.Image.constant(1)))
        .And(scl.neq(ee.Image.constant(3)))
        .And(scl.neq(ee.Image.constant(8)))
        .And(scl.neq(ee.Image.constant(9)))
        .And(scl.neq(ee.Image.constant(10)))
        .And(scl.neq(ee.Image.constant(11)))
    )
    image = (
        source.select(["B4", "B3", "B2"])
        .multiply(0.0001)
        .updateMask(valid)
        .rename(["red", "green", "blue"])
    )
    metadata = _scene_metadata(
        source,
        properties=("system:index", "system:time_start", "CLOUDY_PIXEL_PERCENTAGE", "SPACECRAFT_NAME"),
    )
    return image.clip(aoi), {"scene_count": count, "source_metadata": metadata}


def _s1_reference(ee: Any, aoi: Any, start: str, end: str) -> tuple[Any, dict[str, Any]]:
    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .sort("system:time_start", False)
    )
    count = int(collection.size().getInfo())
    if count == 0:
        raise ValueError(f"no Sentinel-1 QC reference scenes for {start} through {end}")
    source = ee.Image(collection.first())
    metadata = _scene_metadata(
        source,
        properties=(
            "system:index",
            "system:time_start",
            "orbitProperties_pass",
            "relativeOrbitNumber_start",
            "transmitterReceiverPolarisation",
        ),
    )
    return source.select("VV").rename("VV").clip(aoi), {"scene_count": count, "source_metadata": metadata}


def _landsat_reference(ee: Any, aoi: Any, start: str, end: str) -> tuple[Any, dict[str, Any]]:
    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(aoi)
        .filterDate(start, end)
        .sort("CLOUD_COVER")
    )
    count = int(collection.size().getInfo())
    if count == 0:
        raise ValueError(f"no Landsat QC reference scenes for {start} through {end}")
    source = ee.Image(collection.first())
    zero = ee.Image.constant(0)
    qa = source.select("QA_PIXEL")
    valid = (
        qa.bitwiseAnd(1 << 0)
        .eq(zero)
        .And(qa.bitwiseAnd(1 << 3).eq(zero))
        .And(qa.bitwiseAnd(1 << 4).eq(zero))
    )
    image = (
        source.select(["SR_B4", "SR_B3", "SR_B2"])
        .multiply(0.0000275)
        .add(-0.2)
        .updateMask(valid)
        .rename(["red", "green", "blue"])
    )
    metadata = _scene_metadata(
        source,
        properties=("system:index", "system:time_start", "CLOUD_COVER", "SPACECRAFT_ID"),
    )
    return image.clip(aoi), {"scene_count": count, "source_metadata": metadata}


def _jrc_reference(ee: Any, aoi: Any) -> tuple[Any, dict[str, Any]]:
    image = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").rename("occurrence")
    return image.clip(aoi), {
        "scene_count": 1,
        "source_metadata": {"system:index": "JRC/GSW1_4/GlobalSurfaceWater", "period": "1984-2021"},
    }


def _reference_specs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    recent = list(config["recent_period"])
    return {
        "sentinel2": {
            "builder": "sentinel2",
            "period": recent,
            "bands": ["red", "green", "blue"],
            "collection": "COPERNICUS/S2_SR_HARMONIZED",
        },
        "sentinel1": {
            "builder": "sentinel1",
            "period": list(config["sentinel1_period"]),
            "bands": ["VV"],
            "collection": "COPERNICUS/S1_GRD",
        },
        "jrc": {
            "builder": "jrc",
            "period": ["1984-01-01", "2021-12-31"],
            "bands": ["occurrence"],
            "collection": "JRC/GSW1_4/GlobalSurfaceWater",
        },
        "landsat": {
            "builder": "landsat",
            "period": list(config["landsat_historical_period"]),
            "bands": ["red", "green", "blue"],
            "collection": "LANDSAT/LC08,C09/C02/T1_L2",
        },
        "wet_season": {
            "builder": "sentinel2",
            "period": list(config["wet_season_period"]),
            "bands": ["red", "green", "blue"],
            "collection": "COPERNICUS/S2_SR_HARMONIZED",
        },
        "dry_season": {
            "builder": "sentinel2",
            "period": list(config["dry_season_period"]),
            "bands": ["red", "green", "blue"],
            "collection": "COPERNICUS/S2_SR_HARMONIZED",
        },
        "recent": {
            "builder": "sentinel2",
            "period": recent,
            "bands": ["red", "green", "blue"],
            "collection": "COPERNICUS/S2_SR_HARMONIZED",
        },
    }


def _build_reference(ee: Any, aoi: Any, spec: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    start, end = spec["period"]
    if spec["builder"] == "sentinel2":
        return _s2_reference(ee, aoi, start, end)
    if spec["builder"] == "sentinel1":
        return _s1_reference(ee, aoi, start, end)
    if spec["builder"] == "landsat":
        return _landsat_reference(ee, aoi, start, end)
    return _jrc_reference(ee, aoi)


def _reference_validator(
    path: Path,
    lake: LakeDefinition,
    *,
    expected_crs: str,
    expected_scale: float,
    bands: list[str],
) -> dict[str, Any]:
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from shapely.geometry import box
    from shapely.ops import transform

    with rasterio.open(path) as dataset:
        if dataset.crs is None or dataset.crs.to_string() != expected_crs:
            raise ValueError(f"QC reference CRS mismatch: expected {expected_crs}, got {dataset.crs}")
        resolution = (abs(float(dataset.transform.a)), abs(float(dataset.transform.e)))
        if any(abs(value - expected_scale) > 1e-6 for value in resolution):
            raise ValueError(f"QC reference resolution mismatch: expected {expected_scale}, got {resolution}")
        if dataset.count != len(bands) or list(dataset.descriptions) != bands:
            raise ValueError(
                f"QC reference bands mismatch: expected {bands}, got {list(dataset.descriptions)}"
            )
        arrays = dataset.read()
        valid = np.all(np.isfinite(arrays), axis=0)
        if dataset.nodata is not None:
            valid &= np.all(arrays != dataset.nodata, axis=0)
        valid_count = int(np.count_nonzero(valid))
        if valid_count == 0:
            raise ValueError("QC reference raster has no valid pixels")
        bounds = box(*dataset.bounds)
        to_wgs84 = Transformer.from_crs(dataset.crs, "EPSG:4326", always_xy=True).transform
        if not transform(to_wgs84, bounds).intersects(box(*lake.geometry.query_aoi_bbox)):
            raise ValueError("QC reference raster does not overlap the configured Manzala AOI")
        return {
            "crs": dataset.crs.to_string(),
            "resolution": list(resolution),
            "width": dataset.width,
            "height": dataset.height,
            "bands": list(dataset.descriptions),
            "valid_pixel_count": valid_count,
            "nonfinite_value_count": int(np.count_nonzero(~np.isfinite(arrays))),
        }


def export_boundary_qc_references(
    lake: LakeDefinition,
    *,
    drive_folder: str | None = None,
    auto_download: bool = False,
    drive_token: Path | None = None,
    drive_folder_id: str | None = None,
    download_directory: Path | None = None,
    poll_interval_seconds: float = 15,
    appearance_timeout_seconds: float = 600,
    redownload: bool = False,
    download_only: bool = False,
) -> dict[str, Any]:
    """Export and optionally download all configured reference rasters."""
    from core.analytics.lakes.boundary import _ee_initialize
    from core.integrations.google_drive import credential_paths_from_environment

    paths = review_paths(lake)
    config = dict(lake.geometry.boundary_generation.get("visual_qc_reference_exports") or {})
    if not config:
        raise ValueError("visual_qc_reference_exports configuration is missing")
    folder_name = drive_folder or str(config["drive_folder"])
    destination = download_directory or (
        paths.root / "data" / "lakes" / lake.lake_id / "boundary_generation" / "reference_rasters"
    )
    if not destination.is_absolute():
        destination = paths.root / destination
    manifest_path = paths.reference_dir.parent / "qc_reference_exports_manifest.json"
    manifest = _load_manifest(manifest_path, lake)
    specs = _reference_specs(config)
    ee = None if download_only else _ee_initialize()
    aoi = None
    if ee is not None:
        aoi = ee.Geometry.Rectangle(list(lake.geometry.query_aoi_bbox), proj="EPSG:4326", geodesic=False).buffer(
            lake.geometry.query_aoi_buffer_m
        )
    service = None
    folder = None
    if auto_download:
        token, _ = credential_paths_from_environment(token_path=drive_token)
        service = get_drive_client(token_path=token)
    completed = []
    for key, spec in specs.items():
        scale = int(config["scale_m"][key])
        dependency_hash = _canonical_hash(
            {
                "purpose": "BOUNDARY_VISUAL_QC_REFERENCE_ONLY",
                "boundary_checksum": json.loads(
                    lake.geometry.provisional_metadata_path.read_text(encoding="utf-8")
                )["geometry_checksum"],
                "key": key,
                "spec": spec,
                "scale": scale,
                "crs": config["crs"],
            }
        )
        item = manifest["items"].setdefault(key, {})
        prefix = f"manzala_boundary_qc_{key}_{dependency_hash[:12]}"
        if item.get("dependency_hash") != dependency_hash:
            item.clear()
            item.update(
                {
                    "status": "PENDING",
                    "dependency_hash": dependency_hash,
                    "file_name_prefix": prefix,
                    "expected_filename": f"{prefix}.tif",
                    "destination_path": str(destination / REFERENCE_FILES[key]),
                    "specification": spec,
                    "scale": scale,
                    "crs": config["crs"],
                }
            )
            _write_manifest(manifest_path, manifest)
        task_complete = item.get("task_state") == "COMPLETED"
        if not task_complete and download_only:
            raise RuntimeError(f"QC reference {key} has no completed Earth Engine export")
        if not task_complete and item.get("task_id") and item.get("task_state") in {"READY", "RUNNING"}:
            status = poll_export_task(
                lambda task_id=item["task_id"]: _provider_task_status(ee, str(task_id)),
                timeout_seconds=7200,
                poll_interval_seconds=15,
            )
            item.update(task_state="COMPLETED", provider_status=status, export_completed_at=_utc_now())
            _write_manifest(manifest_path, manifest)
            task_complete = True
        if not task_complete:
            image, source_metadata = _build_reference(ee, aoi, spec)
            item.update(status="EXPORT_RUNNING", source_metadata=source_metadata, export_started_at=_utc_now())
            _write_manifest(manifest_path, manifest)

            def record_started(task_id: str, item: dict[str, Any] = item) -> None:
                item.update(task_id=task_id, task_state="READY")
                _write_manifest(manifest_path, manifest)

            task_id, provider_status = _export_image(
                ee,
                image=image,
                description=f"inwo_manzala_qc_{key}_{dependency_hash[:8]}",
                file_name_prefix=prefix,
                export_config={
                    "destination": "drive",
                    "drive_folder": folder_name,
                    "nodata": config["nodata"],
                },
                region=aoi,
                region_checksum=_canonical_hash(lake.geometry.query_aoi_bbox),
                scale=scale,
                crs=str(config["crs"]),
                tile_scale=4,
                timeout_seconds=7200,
                poll_interval_seconds=15,
                on_started=record_started,
            )
            item.update(
                status="EXPORT_COMPLETED",
                task_id=task_id,
                task_state="COMPLETED",
                provider_status=provider_status,
                export_completed_at=_utc_now(),
            )
            _write_manifest(manifest_path, manifest)
        if not auto_download:
            completed.append({"key": key, "status": "EXPORT_COMPLETED", "task_id": item.get("task_id")})
            continue
        try:
            if folder is None:
                folder = find_folder_by_name(
                    service,
                    folder_name,
                    folder_id=drive_folder_id or manifest.get("folder_id"),
                )
                manifest["folder_id"] = folder["id"]
                manifest["folder_name"] = folder.get("name")
                _write_manifest(manifest_path, manifest)
            drive_files = wait_for_drive_file(
                service,
                str(folder["id"]),
                expected_filename=item["expected_filename"],
                expected_filename_prefix=item["file_name_prefix"],
                task_started_at=item.get("export_started_at"),
                timeout_seconds=appearance_timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
            item["status"] = "DOWNLOADING"
            _write_manifest(manifest_path, manifest)

            def validator(path: Path, spec: dict[str, Any] = spec, scale: int = scale) -> dict[str, Any]:
                return _reference_validator(
                    path,
                    lake,
                    expected_crs=str(config["crs"]),
                    expected_scale=scale,
                    bands=spec["bands"],
                )

            downloaded = download_drive_export(
                service,
                drive_files,
                destination / REFERENCE_FILES[key],
                validator=validator,
                previous=item.get("drive_download"),
                redownload=redownload,
            )
            item.update(status=downloaded["status"], drive_download=downloaded)
            _write_manifest(manifest_path, manifest)
            completed.append({"key": key, "status": downloaded["status"], "task_id": item.get("task_id")})
        except Exception as exc:
            safe_error = sanitized_error_status(exc)
            item.update(status="FAILED", error_status=safe_error["status"], error=safe_error["error"])
            _write_manifest(manifest_path, manifest)
            raise
    status = "QC_REFERENCE_RASTERS_DOWNLOADED" if auto_download else "REFERENCE_EXPORTS_COMPLETED_LOCAL_FILES_REQUIRED"
    return {
        "status": status,
        "manifest_path": str(manifest_path),
        "folder_id": manifest.get("folder_id"),
        "download_directory": str(destination),
        "items": completed,
    }
