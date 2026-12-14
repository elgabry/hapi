"""Size-aware Earth Engine raster delivery with a governed Drive handoff.

Small bounded rasters may use Earth Engine's synchronous download endpoint.
Larger rasters are exported as batch tasks, located through the read-only
Google Drive adapter, downloaded atomically, normalized, and validated before
the caller is allowed to publish scientific database records.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from core.integrations.google_drive import (
    credential_paths_from_environment,
    download_drive_export,
    find_folder_by_name,
    get_drive_client,
    wait_for_drive_file,
)

DEFAULT_SYNCHRONOUS_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_NODATA = -9999.0
BINARY_UINT8_NODATA = 255.0
BINARY_UINT8_TRANSPORT_CONTRACT_VERSION = 3
MAX_MANIFEST_UNIQUE_VALUES = 256

DTYPE_BYTES = {
    "uint8": 1,
    "int8": 1,
    "uint16": 2,
    "int16": 2,
    "uint32": 4,
    "int32": 4,
    "float32": 4,
    "uint64": 8,
    "int64": 8,
    "float64": 8,
    "double": 8,
}


def compatible_nodata(configured: float, band_dtypes: Iterable[str]) -> float:
    """Return a representable sentinel outside the valid binary class range."""
    dtypes = tuple(str(value).lower() for value in band_dtypes)
    if dtypes and all(value == "uint8" for value in dtypes):
        return float(configured) if 0 <= configured <= 255 else 255.0
    return float(configured)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _numeric_summary(values: np.ndarray) -> dict[str, Any]:
    """Return bounded numeric provenance without serializing every unique float."""
    finite = np.asarray(values)[np.isfinite(values)]
    return {
        "count": int(finite.size),
        "minimum": float(np.min(finite)) if finite.size else None,
        "maximum": float(np.max(finite)) if finite.size else None,
    }


@dataclass(frozen=True)
class RasterTransferPlan:
    width: int
    height: int
    band_dtypes: tuple[str, ...]
    estimated_bytes: int
    synchronous_max_bytes: int
    method: str

    def manifest_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RasterProductContract:
    """Transport metadata and governed pixel contract for one raster layer."""

    expected_bands: tuple[str, ...]
    band_dtypes: tuple[str, ...]
    valid_values: tuple[float, ...] | None = None
    valid_range: tuple[float, float] | None = None
    required_values: tuple[float, ...] = ()
    embedded_nodata: float | None = None
    inclusive_min: bool = True
    inclusive_max: bool = True
    source_class: str | None = None
    transport_contract_version: int = 2
    require_provider_nodata_metadata: bool = False

    @property
    def is_binary_uint8(self) -> bool:
        return self.valid_values == (0.0, 1.0) and all(value == "uint8" for value in self.band_dtypes)

    @property
    def valid_zero_is_scientific(self) -> bool:
        if self.valid_values is not None:
            return 0.0 in self.valid_values
        return bool(
            self.valid_range is not None
            and self.inclusive_min
            and self.valid_range[0] <= 0.0 <= self.valid_range[1]
        )


def binary_uint8_raster_contract(
    expected_band: str,
    *,
    required_values: tuple[float, ...] = (),
    source_class: str | None = None,
) -> RasterProductContract:
    """Return the shared 0/1/255 transport contract for a binary product."""
    return RasterProductContract(
        expected_bands=(expected_band,),
        band_dtypes=("uint8",),
        valid_values=(0.0, 1.0),
        required_values=required_values,
        embedded_nodata=BINARY_UINT8_NODATA,
        source_class=source_class,
        transport_contract_version=BINARY_UINT8_TRANSPORT_CONTRACT_VERSION,
        require_provider_nodata_metadata=True,
    )


def audit_provider_mask(path: Path, contract: RasterProductContract) -> dict[str, Any]:
    """Determine whether provider validity can preserve a colliding valid zero."""
    import rasterio

    with rasterio.open(path) as dataset:
        values = dataset.read()
        mask = dataset.dataset_mask()
        flag_names = sorted({flag.name for flags in dataset.mask_flag_enums for flag in flags})
        collect_unique = contract.valid_values is not None or contract.valid_range is not None
        unique_values = sorted(float(value) for value in np.unique(values)) if collect_unique else None
        valid_unique_values = (
            sorted(float(value) for value in np.unique(values[:, mask == 255])) if collect_unique else None
        )
        independent_mask = bool({"per_dataset", "alpha"} & set(flag_names))
        valid_zero_count = int(np.count_nonzero((values == 0) & (mask[np.newaxis, :, :] == 255)))
        invalid_zero_count = int(np.count_nonzero((values == 0) & (mask[np.newaxis, :, :] == 0)))
        embedded_nodata_count = (
            int(np.count_nonzero(values == contract.embedded_nodata))
            if contract.embedded_nodata is not None
            else 0
        )
        nodata_collision = bool(
            dataset.nodata is not None
            and (
                (
                    contract.valid_values is not None
                    and float(dataset.nodata) in contract.valid_values
                )
                or (
                    contract.valid_range is not None
                    and contract.valid_range[0] <= float(dataset.nodata) <= contract.valid_range[1]
                )
            )
        )
        scientific_values = [
            value for value in (unique_values or ()) if value != contract.embedded_nodata
        ]
        values_match_contract = bool(
            (contract.valid_values is not None and set(scientific_values).issubset(set(contract.valid_values)))
            or (
                contract.valid_range is not None
                and all(contract.valid_range[0] <= value <= contract.valid_range[1] for value in scientific_values)
            )
        )
        explicitly_encoded = bool(
            contract.embedded_nodata is not None
            and embedded_nodata_count > 0
            and values_match_contract
        )
        provider_nodata_contract_mismatch = bool(
            contract.require_provider_nodata_metadata
            and contract.embedded_nodata is not None
            and dataset.nodata != contract.embedded_nodata
        )
        preserves_valid_zero = bool(
            (not provider_nodata_contract_mismatch and (not nodata_collision or explicitly_encoded))
            or (independent_mask and valid_zero_count > 0)
        )
        if provider_nodata_contract_mismatch and not independent_mask:
            validity_source = "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
        elif explicitly_encoded:
            validity_source = "EMBEDDED_NODATA"
        elif independent_mask:
            validity_source = "INDEPENDENT_GDAL_MASK"
        elif not nodata_collision:
            validity_source = "PROVIDER_NODATA_MASK"
        else:
            validity_source = "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
        return {
            "source_nodata": dataset.nodata,
            "mask_flag_enums": flag_names,
            "independent_mask": independent_mask,
            "nodata_collision": nodata_collision,
            "provider_nodata_contract_mismatch": provider_nodata_contract_mismatch,
            "provider_mask_preserves_valid_zero": preserves_valid_zero,
            "validity_source": validity_source,
            "unique_values": unique_values,
            "valid_unique_values": valid_unique_values,
            "unique_value_summary": _numeric_summary(values),
            "valid_unique_value_summary": _numeric_summary(values[:, mask == 255]),
            "valid_zero_count": valid_zero_count,
            "invalid_zero_count": invalid_zero_count,
            "embedded_nodata_count": embedded_nodata_count,
            "source_sha256": _sha256(path),
        }


def estimate_raster_bytes(width: int, height: int, band_dtypes: Iterable[str]) -> int:
    """Return the uncompressed pixel payload for all bands."""
    if width <= 0 or height <= 0:
        raise ValueError("raster width and height must be positive")
    dtypes = tuple(str(value).lower() for value in band_dtypes)
    if not dtypes:
        raise ValueError("at least one raster band dtype is required")
    try:
        bytes_per_pixel = sum(DTYPE_BYTES[value] for value in dtypes)
    except KeyError as exc:
        raise ValueError(f"unsupported raster dtype for transfer planning: {exc.args[0]}") from exc
    return int(width) * int(height) * bytes_per_pixel


def plan_raster_transfer(
    *,
    bounds: tuple[float, float, float, float],
    scale: float,
    band_dtypes: Iterable[str],
    synchronous_max_bytes: int = DEFAULT_SYNCHRONOUS_MAX_BYTES,
) -> RasterTransferPlan:
    """Choose a transfer method deterministically from grid and band types."""
    if scale <= 0:
        raise ValueError("raster scale must be positive")
    if synchronous_max_bytes <= 0:
        raise ValueError("synchronous download threshold must be positive")
    min_x, min_y, max_x, max_y = (float(value) for value in bounds)
    if min_x >= max_x or min_y >= max_y:
        raise ValueError("raster planning bounds are invalid")
    width = math.ceil((max_x - min_x) / scale)
    height = math.ceil((max_y - min_y) / scale)
    dtypes = tuple(str(value).lower() for value in band_dtypes)
    estimated = estimate_raster_bytes(width, height, dtypes)
    return RasterTransferPlan(
        width=width,
        height=height,
        band_dtypes=dtypes,
        estimated_bytes=estimated,
        synchronous_max_bytes=int(synchronous_max_bytes),
        method="synchronous" if estimated <= synchronous_max_bytes else "drive_export",
    )


def compact_manifest_validation_arrays(
    path: Path,
    *,
    maximum_values: int = MAX_MANIFEST_UNIQUE_VALUES,
    minimum_size_bytes: int = 1024 * 1024,
) -> bool:
    """Stream-compact legacy continuous unique-value arrays in a manifest.

    Earlier validation serialized millions of unique DEM floats. Exact
    count/min/max summaries preserve useful QC while keeping restart manifests
    small. Small categorical lists remain unchanged.
    """
    if not path.exists() or path.stat().st_size < minimum_size_bytes:
        return False
    start_pattern = re.compile(r'^(\s*)"(valid_unique_values|unique_values)": \[$')
    temporary = path.with_suffix(path.suffix + ".compact")
    changed = False
    with path.open("r", encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
        iterator = iter(source)
        for line in iterator:
            match = start_pattern.match(line.rstrip("\n"))
            if match is None:
                target.write(line)
                continue
            buffered: list[str] = []
            count = 0
            minimum: float | None = None
            maximum: float | None = None
            closing = "]"
            for value_line in iterator:
                stripped = value_line.strip()
                if stripped.startswith("]"):
                    closing = stripped
                    break
                if count <= maximum_values:
                    buffered.append(value_line)
                token = stripped.rstrip(",")
                try:
                    value = float(json.loads(token))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                count += 1
                minimum = value if minimum is None else min(minimum, value)
                maximum = value if maximum is None else max(maximum, value)
            if count <= maximum_values:
                target.write(line)
                target.writelines(buffered)
                target.write(f"{match.group(1)}{closing}\n")
                continue
            changed = True
            suffix = "," if closing.endswith(",") else ""
            key = match.group(2)
            summary = json.dumps({"count": count, "minimum": minimum, "maximum": maximum}, sort_keys=True)
            target.write(f'{match.group(1)}"{key}": null,\n')
            target.write(f'{match.group(1)}"{key}_summary": {summary}{suffix}\n')
    if changed:
        temporary.replace(path)
    else:
        temporary.unlink(missing_ok=True)
    return changed


class TransferManifest:
    """Small atomic manifest for retrying export/download without resubmission."""

    def __init__(self, path: Path, *, dependency_hash: str, layer_id: str):
        self.path = path
        if path.exists():
            compact_manifest_validation_arrays(path)
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if loaded.get("dependency_hash") == dependency_hash and loaded.get("layer_id") == layer_id:
                self.data = loaded
            else:
                archive = path.with_name(f"{path.name}.superseded-{str(loaded.get('dependency_hash'))[:12]}")
                if not archive.exists():
                    archive.write_text(json.dumps(loaded, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                self.data = self._new(dependency_hash, layer_id)
        else:
            self.data = self._new(dependency_hash, layer_id)
        self.write()

    @staticmethod
    def _new(dependency_hash: str, layer_id: str) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "dependency_hash": dependency_hash,
            "layer_id": layer_id,
            "status": "PENDING",
            "created_at": _utc_now(),
        }

    def update(self, status: str, **fields: Any) -> None:
        self.data.update(fields)
        self.data["status"] = status
        self.data["updated_at"] = _utc_now()
        self.write()

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = _utc_now()
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.path)


def poll_earth_engine_task(
    status_getter: Callable[[], dict[str, Any]],
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll one batch task and preserve its provider failure message."""
    started = clock()
    while True:
        status = dict(status_getter())
        state = str(status.get("state") or "UNKNOWN").upper()
        if state == "COMPLETED":
            return status
        if state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            error = status.get("error_message") or status.get("error") or "unknown Earth Engine error"
            raise RuntimeError(f"Earth Engine export {state}: {error}")
        if clock() - started >= timeout_seconds:
            raise TimeoutError(
                f"Earth Engine export task timed out after {timeout_seconds:g} seconds (state={state})"
            )
        sleeper(poll_interval_seconds)


def raster_contract(
    path: Path,
    *,
    expected_crs: str,
    expected_scale: float,
    expected_bands: tuple[str, ...],
    boundary_path: Path,
    allow_nonfinite: bool,
    allow_missing_descriptions: bool = False,
    expected_dtypes: tuple[str, ...] | None = None,
    expected_nodata: float | None = None,
    valid_values: tuple[float, ...] | None = None,
    valid_range: tuple[float, float] | None = None,
    required_values: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Validate the scientific raster grid, schema, overlap, and pixel mask."""
    import geopandas as gpd
    import rasterio
    from shapely.geometry import box

    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("raster file is missing or empty")
    with rasterio.open(path) as dataset:
        if dataset.crs is None or dataset.crs.to_string() != expected_crs:
            raise ValueError(f"raster CRS {dataset.crs} does not match {expected_crs}")
        if not all(math.isclose(abs(value), expected_scale, abs_tol=1e-6) for value in dataset.res):
            raise ValueError(f"raster resolution {dataset.res} does not match {expected_scale}")
        if dataset.count != len(expected_bands):
            raise ValueError(f"raster has {dataset.count} bands; expected {len(expected_bands)}")
        descriptions = tuple(value or "" for value in dataset.descriptions)
        missing_descriptions = all(not value for value in descriptions)
        if descriptions != expected_bands and not (allow_missing_descriptions and missing_descriptions):
            raise ValueError(f"raster bands {descriptions!r} do not match {expected_bands!r}")
        if expected_dtypes and tuple(dataset.dtypes) != expected_dtypes:
            raise ValueError(f"raster dtypes {dataset.dtypes!r} do not match {expected_dtypes!r}")
        if expected_nodata is not None and dataset.nodata != expected_nodata:
            raise ValueError(f"raster nodata {dataset.nodata!r} does not match {expected_nodata!r}")
        boundary = gpd.read_file(boundary_path).to_crs(dataset.crs)
        if not boundary.geometry.iloc[0].intersects(box(*dataset.bounds)):
            raise ValueError("raster does not overlap the approved lake boundary")
        valid_pixels = 0
        nonfinite_valid_pixels = 0
        observed_valid: set[float] = set()
        observed_min: float | None = None
        observed_max: float | None = None
        collect_unique = valid_values is not None or bool(required_values)
        for _, window in dataset.block_windows(1):
            values = dataset.read(window=window)
            valid = np.logical_and.reduce(dataset.read_masks(window=window) > 0, axis=0)
            finite = np.logical_and.reduce(np.isfinite(values), axis=0)
            valid_pixels += int(np.count_nonzero(valid & finite))
            nonfinite_valid_pixels += int(np.count_nonzero(valid & ~finite))
            if collect_unique:
                observed = set(float(value) for value in np.unique(values[:, valid & finite]))
                observed_valid.update(observed)
                if valid_values is not None and not observed.issubset(set(valid_values)):
                    raise ValueError(f"raster valid values {sorted(observed)!r} violate {valid_values!r}")
            has_valid_values = bool(np.any(valid & finite))
            if has_valid_values:
                observed_values = values[:, valid & finite]
                window_min = float(np.min(observed_values))
                window_max = float(np.max(observed_values))
                observed_min = window_min if observed_min is None else min(observed_min, window_min)
                observed_max = window_max if observed_max is None else max(observed_max, window_max)
            if (
                valid_range is not None
                and has_valid_values
                and (window_min < valid_range[0] or window_max > valid_range[1])
            ):
                raise ValueError(f"raster valid values fall outside {valid_range!r}")
            if dataset.nodata is not None and np.any(values[:, ~valid] != dataset.nodata):
                raise ValueError("raster invalid-mask pixels do not contain declared nodata")
        if valid_pixels <= 0:
            raise ValueError("raster has no valid finite pixels")
        if nonfinite_valid_pixels and not allow_nonfinite:
            raise ValueError("normalized raster contains non-finite valid pixels")
        missing_required = set(required_values) - observed_valid
        if missing_required:
            raise ValueError(f"raster lacks required valid values: {sorted(missing_required)!r}")
        if any(not np.array_equal(dataset.read_masks(index), dataset.dataset_mask()) for index in dataset.indexes):
            raise ValueError("raster band masks disagree with the dataset mask")
        return {
            "width": dataset.width,
            "height": dataset.height,
            "count": dataset.count,
            "dtypes": list(dataset.dtypes),
            "crs": dataset.crs.to_string(),
            "resolution": list(dataset.res),
            "nodata": dataset.nodata,
            "bands": list(descriptions),
            "valid_pixels": valid_pixels,
            "nonfinite_valid_pixels": nonfinite_valid_pixels,
            "valid_unique_values": sorted(observed_valid) if collect_unique else None,
            "valid_value_summary": {
                "count": valid_pixels,
                "minimum": observed_min,
                "maximum": observed_max,
            },
            "bounds": list(dataset.bounds),
        }


def normalize_raster_to_cog(
    source: Path,
    destination: Path,
    *,
    nodata: float = DEFAULT_NODATA,
    expected_bands: tuple[str, ...] | None = None,
    embedded_nodata: float | None = None,
) -> dict[str, Any]:
    """Convert non-finite pixels to declared nodata and atomically write a COG."""
    import rasterio
    from rasterio.shutil import copy as raster_copy

    destination.parent.mkdir(parents=True, exist_ok=True)
    working = destination.with_name(f".{destination.stem}.normalized.tif")
    partial = destination.with_name(f".{destination.stem}.partial.tif")
    working.unlink(missing_ok=True)
    partial.unlink(missing_ok=True)
    nonfinite_count = 0
    try:
        with rasterio.open(source) as src:
            descriptions = expected_bands or tuple(value or "" for value in src.descriptions)
            if len(descriptions) != src.count:
                raise ValueError("expected band-description count does not match source raster")
            profile = src.profile.copy()
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
            profile.update(driver="GTiff", nodata=nodata, tiled=False, compress="DEFLATE")
            with rasterio.open(working, "w", **profile) as target:
                for index, description in enumerate(descriptions, 1):
                    if description:
                        target.set_band_description(index, description)
                for _, window in src.block_windows(1):
                    values = src.read(window=window)
                    finite = np.logical_and.reduce(np.isfinite(values), axis=0)
                    if embedded_nodata is not None:
                        source_valid = np.logical_and.reduce(values != embedded_nodata, axis=0)
                    else:
                        source_valid = np.logical_and.reduce(src.read_masks(window=window) > 0, axis=0)
                    valid = source_valid & finite
                    invalid = ~valid
                    nonfinite_count += int(np.count_nonzero(~np.isfinite(values)))
                    normalized = np.where(invalid[np.newaxis, :, :], nodata, values).astype(values.dtype)
                    target.write(normalized, window=window)
                    target.write_mask((valid.astype("uint8") * 255), window=window)
        raster_copy(
            working,
            partial,
            driver="COG",
            compress="DEFLATE",
            overview_resampling="nearest",
        )
        partial.replace(destination)
    finally:
        working.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    return {
        "source_sha256": _sha256(source),
        "local_sha256": _sha256(destination),
        "normalized_nonfinite_values": nonfinite_count,
        "normalization_method": "NONFINITE_TO_DECLARED_NODATA",
        "nodata": nodata,
        "embedded_source_nodata": embedded_nodata,
        "expected_bands": list(expected_bands or ()),
    }


def submit_drive_export(
    ee: Any,
    *,
    image: Any,
    description: str,
    file_name_prefix: str,
    folder: str,
    region: Any,
    scale: float,
    crs: str,
    nodata: float,
    file_dimensions: int,
) -> Any:
    """Submit one scientific raster without changing its pixel grid or bands."""
    task = ee.batch.Export.image.toDrive(
        image=ee.Image(image),
        description=description,
        folder=folder,
        fileNamePrefix=file_name_prefix,
        region=region,
        scale=scale,
        crs=crs,
        maxPixels=10_000_000_000_000,
        fileFormat="GeoTIFF",
        fileDimensions=file_dimensions,
        skipEmptyTiles=True,
        formatOptions={"cloudOptimized": True, "noData": nodata},
    )
    task.start()
    return task


def transfer_large_raster_via_drive(
    ee: Any,
    *,
    image: Any,
    region: Any,
    output: Path,
    provider_output: Path,
    manifest: TransferManifest,
    plan: RasterTransferPlan,
    layer_id: str,
    dependency_hash: str,
    contract: RasterProductContract,
    boundary_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Export, download, normalize, and validate one large raster."""
    folder_name = str(config["drive_folder"])
    version_marker = (
        f"_transport_v{contract.transport_contract_version}"
        if contract.transport_contract_version > 2
        else ""
    )
    prefix = f"inwo_{layer_id}{version_marker}_{dependency_hash[:12]}"
    expected_filename = f"{prefix}.tif"
    manifest.update(
        "PLANNED_DRIVE_EXPORT",
        plan=plan.manifest_record(),
        expected_filename=expected_filename,
        expected_filename_prefix=prefix,
        drive_folder=folder_name,
        expected_bands=list(contract.expected_bands),
        local_path=str(output),
        provider_local_path=str(provider_output),
    )
    task_id = manifest.data.get("earth_engine_task_id")
    task_state = str(manifest.data.get("earth_engine_task_state") or "").upper()
    started_at = manifest.data.get("earth_engine_task_started_at")
    if task_id and task_state == "COMPLETED":
        provider_status = {"state": "COMPLETED", "id": task_id}
    else:
        started_at = _utc_now()
        task = submit_drive_export(
            ee,
            image=image,
            description=prefix,
            file_name_prefix=prefix,
            folder=folder_name,
            region=region,
            scale=float(config["scale"]),
            crs=str(config["crs"]),
            nodata=float(config["nodata"]),
            file_dimensions=int(config["file_dimensions"]),
        )
        task_id = str(task.id)
        manifest.update(
            "EXPORT_RUNNING",
            earth_engine_task_id=task_id,
            earth_engine_task_state="RUNNING",
            earth_engine_task_started_at=started_at,
        )
        try:
            provider_status = poll_earth_engine_task(
                task.status,
                timeout_seconds=float(config["task_timeout_seconds"]),
                poll_interval_seconds=float(config["task_poll_interval_seconds"]),
            )
        except Exception as exc:
            manifest.update("FAILED", error=str(exc), earth_engine_task_id=task_id)
            raise
        manifest.update(
            "EXPORT_COMPLETED",
            earth_engine_task_id=task_id,
            earth_engine_task_state="COMPLETED",
            earth_engine_status=provider_status,
        )

    token, _ = credential_paths_from_environment()
    service = get_drive_client(token_path=token)
    folder = find_folder_by_name(
        service,
        folder_name,
        folder_id=config.get("drive_folder_id") or manifest.data.get("drive_folder_id"),
        shared_drive_id=config.get("shared_drive_id"),
    )
    folder_id = str(folder["id"])
    manifest.update("AWAITING_DRIVE_FILE", drive_folder_id=folder_id)
    drive_files = wait_for_drive_file(
        service,
        folder_id,
        expected_filename=expected_filename,
        expected_filename_prefix=prefix,
        task_started_at=started_at,
        shared_drive_id=config.get("shared_drive_id"),
        timeout_seconds=float(config["drive_appearance_timeout_seconds"]),
        poll_interval_seconds=float(config["drive_poll_interval_seconds"]),
    )

    def provider_validator(path: Path) -> dict[str, Any]:
        return raster_contract(
            path,
            expected_crs=str(config["crs"]),
            expected_scale=float(config["scale"]),
            expected_bands=contract.expected_bands,
            boundary_path=boundary_path,
            allow_nonfinite=True,
            allow_missing_descriptions=True,
            expected_dtypes=contract.band_dtypes,
            expected_nodata=(
                float(config["nodata"])
                if contract.require_provider_nodata_metadata
                else None
            ),
        )

    manifest.update(
        "DOWNLOADING",
        drive_file_ids=[item.file_id for item in drive_files],
        drive_file_names=[item.name for item in drive_files],
    )
    downloaded = download_drive_export(
        service,
        drive_files,
        provider_output,
        validator=provider_validator,
        previous=manifest.data.get("drive_download"),
        chunk_size=int(config["drive_chunk_size_bytes"]),
        chunk_retries=int(config["drive_chunk_retry_count"]),
    )
    provider_audit = audit_provider_mask(provider_output, contract)
    if contract.valid_zero_is_scientific and not provider_audit[
        "provider_mask_preserves_valid_zero"
    ]:
        raise ValueError(
            "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION: Drive provider raster cannot distinguish "
            "valid zero from nodata"
        )
    embedded = contract.embedded_nodata if provider_audit["validity_source"] == "EMBEDDED_NODATA" else None
    normalization = normalize_raster_to_cog(
        provider_output,
        output,
        nodata=float(config["nodata"]),
        expected_bands=contract.expected_bands,
        embedded_nodata=embedded,
    )
    validation = raster_contract(
        output,
        expected_crs=str(config["crs"]),
        expected_scale=float(config["scale"]),
        expected_bands=contract.expected_bands,
        boundary_path=boundary_path,
        allow_nonfinite=False,
        expected_dtypes=contract.band_dtypes,
        expected_nodata=float(config["nodata"]),
        valid_values=contract.valid_values,
        valid_range=contract.valid_range,
        required_values=contract.required_values,
    )
    manifest.update(
        "VALIDATED",
        earth_engine_task_id=task_id,
        earth_engine_task_state="COMPLETED",
        drive_folder_id=folder_id,
        drive_download=downloaded,
        normalization=normalization,
        provider_mask_audit=provider_audit,
        validation=validation,
        local_sha256=normalization["local_sha256"],
    )
    return dict(manifest.data)


def projected_boundary_bounds(boundary_path: Path, crs: str) -> tuple[float, float, float, float]:
    """Return deterministic local planning bounds without fetching raster pixels."""
    import geopandas as gpd

    values = gpd.read_file(boundary_path).to_crs(crs).total_bounds
    return tuple(float(value) for value in values)


def transfer_config(raw: dict[str, Any], *, scale: float) -> dict[str, Any]:
    """Resolve validated runtime transfer configuration without secrets in output."""
    configured = dict(raw)
    configured.setdefault("synchronous_download_max_bytes", DEFAULT_SYNCHRONOUS_MAX_BYTES)
    configured.setdefault("large_raster_method", "drive_export")
    configured.setdefault("drive_folder", "INWO_Manzala")
    configured.setdefault("drive_folder_id", None)
    configured.setdefault("shared_drive_id", None)
    configured.setdefault("drive_poll_interval_seconds", 15)
    configured.setdefault("drive_appearance_timeout_seconds", 600)
    configured.setdefault("drive_chunk_size_bytes", 8 * 1024 * 1024)
    configured.setdefault("drive_chunk_retry_count", 3)
    configured.setdefault("task_poll_interval_seconds", 15)
    configured.setdefault("task_timeout_seconds", 7200)
    configured.setdefault("file_dimensions", 4096)
    configured.setdefault("nodata", DEFAULT_NODATA)
    configured.setdefault("crs", "EPSG:32636")
    configured["scale"] = scale
    if configured["large_raster_method"] != "drive_export":
        raise ValueError("large_raster_method must be drive_export")
    if not configured.get("drive_folder"):
        raise ValueError("Drive export requires drive_folder")
    if int(configured["synchronous_download_max_bytes"]) <= 0:
        raise ValueError("synchronous download threshold must be positive")
    if int(configured["file_dimensions"]) <= 0:
        raise ValueError("Drive file_dimensions must be positive")
    if int(configured["drive_chunk_retry_count"]) < 0:
        raise ValueError("Drive chunk retry count must be non-negative")
    return configured
