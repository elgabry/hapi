"""Bounded, incremental whole-lake processors for the Northern Lakes MVP."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.analytics.lakes.boundary import (
    _download_geotiff,
    _ee_initialize,
    _mask_sentinel2,
    validate_materialized_boundary,
)
from core.ingestion.climate import ClimateRegion
from core.ingestion.era5 import Era5Provider
from core.ingestion.imerg import COLLECTION_ID as IMERG_COLLECTION_ID
from core.ingestion.imerg import ImergProvider, ImergSourceSchemaChangedError
from core.integrations.earth_engine_transfer import (
    DEFAULT_NODATA,
    RasterProductContract,
    TransferManifest,
    audit_provider_mask,
    binary_uint8_raster_contract,
    compatible_nodata,
    normalize_raster_to_cog,
    plan_raster_transfer,
    projected_boundary_bounds,
    raster_contract,
    transfer_config,
    transfer_large_raster_via_drive,
)
from core.lakes.models import LakeDefinition
from core.lakes.repository import LakeRepository

PROCESSING_VERSIONS = {
    "sentinel1": "inwo-lake-s1-water-1.0.0",
    "sentinel2": "inwo-lake-s2-condition-1.1.0",
    "landsat": "inwo-lake-landsat-1.0.0",
    "landsat_condition": "inwo-lake-landsat-condition-1.0.0",
    "era5": "inwo-lake-era5-1.0.0",
    "imerg": "inwo-lake-imerg-1.0.0",
    "jrc": "inwo-lake-jrc-reference-1.0.0",
}

SENTINEL2_TOA_COLLECTION = "COPERNICUS/S2_HARMONIZED"
SENTINEL2_SR_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SENTINEL2_TOA_LAST_MONTH = "2017-03"

JRC_SOURCE_COVERAGE = {
    "start": "1984-03-16",
    "end": "2021-12-31",
    "source_dataset": "JRC/GSW1_4/GlobalSurfaceWater",
    "source_class": "STATIC_REFERENCE",
    "processing_method": "JRC_GSW_V1_4_HISTORICAL_REFERENCE_ONLY",
}

RASTER_LAYERS = {
    "sentinel1": {
        "sentinel1_water_ascending",
        "sentinel1_water_descending",
    },
    "sentinel2": {
        "sentinel2_true_colour",
        "sentinel2_water_mndwi",
        "sentinel2_mndwi",
        "sentinel2_awei",
        "sentinel2_ndci_proxy",
        "sentinel2_fai_proxy",
        "sentinel2_turbidity_proxy",
        "sentinel2_aquatic_vegetation_candidate",
    },
    "landsat": {"landsat_water_extent", "landsat_wst"},
    "landsat_condition": {
        "landsat_turbidity_proxy",
        "landsat_fai_proxy",
        "landsat_aquatic_vegetation_candidate",
    },
    "era5": set(),
    "imerg": set(),
    "jrc": {
        "jrc_historical_water_occurrence",
        "jrc_historical_water_envelope",
    },
}

RASTER_TRANSFER_SPECS = {
    "sentinel1_water_ascending": binary_uint8_raster_contract("water"),
    "sentinel1_water_descending": binary_uint8_raster_contract("water"),
    "sentinel2_true_colour": RasterProductContract(
        ("blue", "green", "red"), ("float64", "float64", "float64")
    ),
    "sentinel2_water_mndwi": binary_uint8_raster_contract(
        "water",
        required_values=(0.0, 1.0),
    ),
    "sentinel2_mndwi": RasterProductContract(
        ("mndwi",),
        ("float64",),
        valid_range=(-1.0, 1.0),
        embedded_nodata=DEFAULT_NODATA,
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "sentinel2_awei": RasterProductContract(
        ("awei",),
        ("float64",),
        embedded_nodata=DEFAULT_NODATA,
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "sentinel2_ndci_proxy": RasterProductContract(
        ("ndci",),
        ("float64",),
        valid_range=(-1.0, 1.0),
        embedded_nodata=DEFAULT_NODATA,
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "sentinel2_fai_proxy": RasterProductContract(
        ("fai",),
        ("float64",),
        embedded_nodata=DEFAULT_NODATA,
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "sentinel2_turbidity_proxy": RasterProductContract(
        ("turbidity_proxy",),
        ("float64",),
        embedded_nodata=DEFAULT_NODATA,
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "sentinel2_aquatic_vegetation_candidate": binary_uint8_raster_contract(
        "vegetation_candidate"
    ),
    "landsat_water_extent": binary_uint8_raster_contract("water"),
    "landsat_wst": RasterProductContract(("wst_c",), ("float64",)),
    "landsat_turbidity_proxy": RasterProductContract(
        ("turbidity_proxy",),
        ("float64",),
        embedded_nodata=DEFAULT_NODATA,
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "landsat_fai_proxy": RasterProductContract(
        ("fai",),
        ("float64",),
        embedded_nodata=DEFAULT_NODATA,
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "landsat_aquatic_vegetation_candidate": binary_uint8_raster_contract("vegetation_candidate"),
    "jrc_historical_water_occurrence": RasterProductContract(
        ("occurrence",),
        ("uint8",),
        valid_range=(0.0, 100.0),
        required_values=(0.0, 100.0),
        embedded_nodata=255.0,
        source_class="STATIC_REFERENCE",
        transport_contract_version=3,
        require_provider_nodata_metadata=True,
    ),
    "jrc_historical_water_envelope": binary_uint8_raster_contract(
        "historical_water_envelope",
        source_class="STATIC_REFERENCE",
    ),
}


def _product_contract_manifest(
    contract: RasterProductContract,
    nodata: float,
    *,
    product_id: str,
    crs: str,
    scale: float,
    dependency_hash: str,
) -> dict[str, Any]:
    """Return explicit transport semantics without inferring science from GDAL metadata."""
    scientific_min = None
    scientific_max = None
    if contract.valid_range is not None:
        scientific_min, scientific_max = contract.valid_range
    elif contract.valid_values:
        scientific_min, scientific_max = min(contract.valid_values), max(contract.valid_values)
    return {
        "product_id": product_id,
        "expected_bands": list(contract.expected_bands),
        "dtype": contract.band_dtypes[0] if len(set(contract.band_dtypes)) == 1 else list(contract.band_dtypes),
        "scientific_valid_values": list(contract.valid_values) if contract.valid_values is not None else None,
        "scientific_min": scientific_min,
        "scientific_max": scientific_max,
        "inclusive_min": contract.inclusive_min,
        "inclusive_max": contract.inclusive_max,
        "nodata": nodata,
        "crs": crs,
        "scale": scale,
        "dependency_hash": dependency_hash,
        "source_class": contract.source_class,
    }


def _month_bounds(month: str) -> tuple[str, str]:
    year, number = map(int, month.split("-"))
    if not 1 <= number <= 12:
        raise ValueError("month must be YYYY-MM")
    if number == 12:
        return f"{year:04d}-12-01", f"{year + 1:04d}-01-01"
    return f"{year:04d}-{number:02d}-01", f"{year:04d}-{number + 1:02d}-01"


def _period_status(month: str) -> str:
    current = datetime.now(timezone.utc).strftime("%Y-%m")
    return "PRELIMINARY" if month >= current else "FINAL"


def _boundary_context(lake: LakeDefinition):
    import geopandas as gpd

    if not lake.processing_ready:
        raise ValueError("provisional boundary files and passed visual QC are required")
    validation = validate_materialized_boundary(lake)
    if validation.get("status") != "READY":
        failed = sorted(
            key for key, passed in (validation.get("checks") or {}).items() if not passed
        )
        raise ValueError(
            "provisional boundary approval is invalid; scientific publication disabled: "
            + ", ".join(failed)
        )
    frame = gpd.read_file(lake.geometry.provisional_path)
    metadata = validation["metadata"]
    geometry_json = frame.geometry.iloc[0].__geo_interface__
    ee = _ee_initialize()
    return ee, ee.Geometry(geometry_json, proj="EPSG:4326", geodesic=False), metadata


def prepare_processing_context(lake: LakeDefinition) -> tuple[Any, Any, dict[str, Any]]:
    """Build one validated Earth Engine context for a multi-month batch."""
    return _boundary_context(lake)


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _landsat_collections(ee, region, start: str, end: str):
    """Return raw Landsat groups with the exact spatial/temporal filters used downstream."""
    modern = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC08/C02/T1_L2"))
        .filterBounds(region)
        .filterDate(start, end)
    )
    older = (
        ee.ImageCollection("LANDSAT/LE07/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LT05/C02/T1_L2"))
        .filterBounds(region)
        .filterDate(start, end)
    )
    return modern, older


def _collection_source_inputs(ee, collection) -> tuple[list[str], list[dict[str, Any]]]:
    """Read only compact scene identity metadata from one bounded collection."""
    count = int(collection.size().getInfo())
    if count == 0:
        return [], []

    def identity(element):
        image = ee.Image(element)
        return ee.Dictionary({
            "scene_id": image.get("system:index"),
            "system_id": image.id(),
            "system_time_start": image.get("system:time_start"),
            "system_version": image.get("system:version"),
        })

    values = ee.List(collection.toList(count).map(identity)).getInfo()
    identities = sorted(
        (dict(value) for value in values),
        key=lambda value: (
            str(value.get("system_id") or ""),
            str(value.get("scene_id") or ""),
        ),
    )
    scene_ids = sorted(
        str(value.get("scene_id") or value.get("system_id"))
        for value in identities
    )
    return scene_ids, identities


def _discover_source_inputs(ee, region, dataset: str, month: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Discover compact source identities without evaluating scientific output pixels."""
    start, end = _month_bounds(month)
    if dataset == "sentinel1":
        collection = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(region)
            .filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        )
        return _collection_source_inputs(ee, collection)
    if dataset == "sentinel2":
        collection_id, _level = _sentinel2_collection_spec(month)
        collection = (
            ee.ImageCollection(collection_id)
            .filterBounds(region)
            .filterDate(start, end)
        )
        return _collection_source_inputs(ee, collection)
    if dataset in {"landsat", "landsat_condition"}:
        modern, older = _landsat_collections(ee, region, start, end)
        return _collection_source_inputs(ee, modern.merge(older))
    if dataset in {"era5", "imerg"}:
        collection_id = (
            "ECMWF/ERA5_LAND/MONTHLY_AGGR"
            if dataset == "era5"
            else "NASA/GPM_L3/IMERG_MONTHLY_V07"
        )
        collection = ee.ImageCollection(collection_id).filterBounds(region).filterDate(start, end)
        return _collection_source_inputs(ee, collection)
    asset_id = "JRC/GSW1_4/GlobalSurfaceWater"
    asset_metadata = ee.data.getAsset(asset_id)
    return [asset_id], [{
        "scene_id": asset_id,
        "system_id": asset_metadata.get("name", asset_id),
        "system_time_start": asset_metadata.get("startTime"),
        "system_version": asset_metadata.get("updateTime") or asset_metadata.get("name"),
    }]


def _dependency_hash(
    lake: LakeDefinition,
    metadata: dict[str, Any],
    *,
    dataset: str,
    month: str,
    source_identities: list[dict[str, Any]],
    upstream_input_hash: str | None,
    materialize_rasters: bool = True,
) -> str:
    payload = {
        "dataset": dataset,
        "month": month,
        "source_identities": source_identities,
        "upstream_input_hash": upstream_input_hash,
        "boundary_checksum": metadata["geometry_checksum"],
        "boundary_processing_version": lake.geometry.provisional_processing_version,
        "processing_version": PROCESSING_VERSIONS[dataset],
        "configuration_version": lake.configuration_version,
        "configuration": {
            "analysis": lake.analysis,
            "dataset": lake.datasets.get(dataset) or lake.datasets.get(f"{dataset}_land"),
            "quality_thresholds": lake.quality_thresholds,
            "geometry_generation_parameters": lake.geometry.generation_parameters,
        },
    }
    # Keep the established production dependency identity unchanged. Historical
    # scalar-only backfills are a distinct processing contract because they do
    # not create local raster assets.
    if not materialize_rasters:
        payload["materialize_rasters"] = False
    if dataset == "jrc":
        payload["raster_transport_contracts"] = {
            layer_id: {
                "version": RASTER_TRANSFER_SPECS[layer_id].transport_contract_version,
                "nodata": RASTER_TRANSFER_SPECS[layer_id].embedded_nodata,
                "source_class": RASTER_TRANSFER_SPECS[layer_id].source_class,
            }
            for layer_id in sorted(RASTER_LAYERS[dataset])
        }
    return _hash(payload)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raster_file_is_readable(path: Path) -> bool:
    try:
        import rasterio

        with rasterio.open(path) as dataset:
            return bool(
                dataset.width > 0
                and dataset.height > 0
                and dataset.count > 0
                and dataset.crs is not None
                and dataset.read_masks(1).any()
            )
    except (OSError, ValueError):
        return False


def _transfer_manifest_path(output: Path) -> Path:
    return output.with_suffix(".transfer.json")


def _validated_existing_transfer(
    output: Path,
    *,
    manifest: TransferManifest,
    lake: LakeDefinition,
    contract: RasterProductContract,
    scale: float,
    crs: str,
) -> dict[str, Any] | None:
    if manifest.data.get("transport_contract_version") != contract.transport_contract_version:
        return None
    if manifest.data.get("status") != "VALIDATED" or not output.is_file():
        return None
    if manifest.data.get("local_sha256") != _sha256_file(output):
        return None
    try:
        validation = raster_contract(
            output,
            expected_crs=crs,
            expected_scale=scale,
            expected_bands=contract.expected_bands,
            boundary_path=lake.geometry.provisional_path,
            allow_nonfinite=False,
            expected_dtypes=contract.band_dtypes,
            expected_nodata=compatible_nodata(
                contract.embedded_nodata if contract.embedded_nodata is not None else DEFAULT_NODATA,
                contract.band_dtypes,
            ),
            valid_values=contract.valid_values,
            valid_range=contract.valid_range,
            required_values=contract.required_values,
        )
    except ValueError:
        return None
    manifest.update("VALIDATED", validation=validation, transfer_resume_status="SKIPPED_EXISTING_VALID")
    return dict(manifest.data)


def _prepare_transport_image(ee: Any, image: Any, contract: RasterProductContract) -> Any:
    """Encode transport-only nodata while leaving finite scientific values unchanged."""
    result = ee.Image(image)
    if contract.embedded_nodata is not None:
        result = result.unmask(contract.embedded_nodata)
    if all(value == "uint8" for value in contract.band_dtypes):
        result = result.toUint8()
    return result.rename(list(contract.expected_bands))


def _validate_governed_raster(
    path: Path,
    *,
    lake: LakeDefinition,
    contract: RasterProductContract,
    scale: float,
    crs: str,
    nodata: float,
) -> dict[str, Any]:
    return raster_contract(
        path,
        expected_crs=crs,
        expected_scale=scale,
        expected_bands=contract.expected_bands,
        boundary_path=lake.geometry.provisional_path,
        allow_nonfinite=False,
        expected_dtypes=contract.band_dtypes,
        expected_nodata=nodata,
        valid_values=contract.valid_values,
        valid_range=contract.valid_range,
        required_values=contract.required_values,
    )


def _reuse_provider_raster(
    provider_output: Path,
    output: Path,
    *,
    lake: LakeDefinition,
    contract: RasterProductContract,
    manifest: TransferManifest,
    scale: float,
    crs: str,
    nodata: float,
) -> dict[str, Any] | None:
    """Rebuild governed metadata locally only when provider validity is unambiguous."""
    if not provider_output.is_file():
        return None
    audit = audit_provider_mask(provider_output, contract)
    manifest.update(
        "PROVIDER_AUDITED",
        expected_bands=list(contract.expected_bands),
        provider_mask_audit=audit,
        provider_local_path=str(provider_output),
    )
    if (
        contract.require_provider_nodata_metadata
        and audit["source_nodata"] != nodata
        and not audit["independent_mask"]
    ):
        invalid_reason = (
            "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
            if audit["validity_source"] == "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
            else "PROVIDER_NODATA_METADATA_MISMATCH"
        )
        manifest.update(
            "INVALID_PROVIDER_REEXPORT_REQUIRED",
            expected_bands=list(contract.expected_bands),
            provider_mask_audit=audit,
            invalid_provider_path=str(provider_output),
            invalid_provider_sha256=audit["source_sha256"],
            invalid_reason=invalid_reason,
        )
        return None
    if contract.valid_zero_is_scientific and not audit["provider_mask_preserves_valid_zero"]:
        manifest.update(
            "INVALID_PROVIDER_REEXPORT_REQUIRED",
            expected_bands=list(contract.expected_bands),
            provider_mask_audit=audit,
            invalid_provider_path=str(provider_output),
            invalid_provider_sha256=audit["source_sha256"],
            invalid_reason="AMBIGUOUS_VALID_ZERO_NODATA_COLLISION",
        )
        return None
    embedded = contract.embedded_nodata if audit["validity_source"] == "EMBEDDED_NODATA" else None
    normalization = normalize_raster_to_cog(
        provider_output,
        output,
        nodata=nodata,
        expected_bands=contract.expected_bands,
        embedded_nodata=embedded,
    )
    validation = _validate_governed_raster(
        output,
        lake=lake,
        contract=contract,
        scale=scale,
        crs=crs,
        nodata=nodata,
    )
    manifest.update(
        "VALIDATED",
        transfer_resume_status="REUSED_EXISTING_PROVIDER_NO_EXPORT",
        expected_bands=list(contract.expected_bands),
        provider_mask_audit=audit,
        normalization=normalization,
        validation=validation,
        local_sha256=normalization["local_sha256"],
    )
    return dict(manifest.data)


def _transfer_raster(
    lake: LakeDefinition,
    ee: Any,
    image: Any,
    *,
    region: Any,
    output: Path,
    scale: int,
    layer_id: str,
    dependency_hash: str,
) -> dict[str, Any]:
    """Route one raster by estimated payload and return complete provenance."""
    contract = RASTER_TRANSFER_SPECS[layer_id]
    band_dtypes = contract.band_dtypes
    config = transfer_config(dict(lake.update["earth_engine_transfer"]), scale=scale)
    config["nodata"] = compatible_nodata(float(config["nodata"]), band_dtypes)
    bounds = projected_boundary_bounds(lake.geometry.provisional_path, str(config["crs"]))
    plan = plan_raster_transfer(
        bounds=bounds,
        scale=scale,
        band_dtypes=band_dtypes,
        synchronous_max_bytes=int(config["synchronous_download_max_bytes"]),
    )
    if contract.require_provider_nodata_metadata and plan.method != "drive_export":
        plan = replace(plan, method="drive_export")
    manifest = TransferManifest(
        _transfer_manifest_path(output),
        dependency_hash=dependency_hash,
        layer_id=layer_id,
    )
    previous_contract_version = manifest.data.get("transport_contract_version")
    manifest.update(
        "PLANNED",
        plan=plan.manifest_record(),
        local_path=str(output),
        expected_bands=list(contract.expected_bands),
        product_contract=_product_contract_manifest(
            contract,
            float(config["nodata"]),
            product_id=layer_id,
            crs=str(config["crs"]),
            scale=float(scale),
            dependency_hash=dependency_hash,
        ),
        transport_contract_version=contract.transport_contract_version,
    )
    existing = None
    if previous_contract_version == contract.transport_contract_version:
        existing = _validated_existing_transfer(
            output,
            manifest=manifest,
            lake=lake,
            contract=contract,
            scale=scale,
            crs=str(config["crs"]),
        )
    if existing is not None:
        return existing

    provider_dir = output.parent / ".provider_exports"
    legacy_provider_output = provider_dir / output.name
    provider_output = (
        provider_dir / f"{output.stem}.transport-v{contract.transport_contract_version}.tif"
        if contract.embedded_nodata is not None
        else legacy_provider_output
    )
    reused = _reuse_provider_raster(
        provider_output if provider_output.exists() else legacy_provider_output,
        output,
        lake=lake,
        contract=contract,
        manifest=manifest,
        scale=scale,
        crs=str(config["crs"]),
        nodata=float(config["nodata"]),
    )
    if reused is not None:
        return reused
    transport_image = _prepare_transport_image(ee, image, contract)
    try:
        if plan.method == "drive_export":
            return transfer_large_raster_via_drive(
                ee,
                image=transport_image,
                region=region,
                output=output,
                provider_output=provider_output,
                manifest=manifest,
                plan=plan,
                layer_id=layer_id,
                dependency_hash=dependency_hash,
                contract=contract,
                boundary_path=lake.geometry.provisional_path,
                config=config,
            )
        provider_output.parent.mkdir(parents=True, exist_ok=True)
        manifest.update("SYNCHRONOUS_DOWNLOADING", transfer_method="synchronous")
        temporary_provider = provider_output.with_name(f".{provider_output.name}.partial")
        temporary_provider.unlink(missing_ok=True)
        _download_geotiff(transport_image, region=region, output=temporary_provider, scale=scale)
        temporary_provider.replace(provider_output)
        provider_audit = audit_provider_mask(provider_output, contract)
        if contract.valid_zero_is_scientific and not provider_audit[
            "provider_mask_preserves_valid_zero"
        ]:
            raise ValueError(
                "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION: provider raster cannot distinguish "
                "valid zero from nodata after transport encoding"
            )
        embedded = contract.embedded_nodata if provider_audit["validity_source"] == "EMBEDDED_NODATA" else None
        normalization = normalize_raster_to_cog(
            provider_output,
            output,
            nodata=float(config["nodata"]),
            expected_bands=contract.expected_bands,
            embedded_nodata=embedded,
        )
        validation = _validate_governed_raster(
            output,
            lake=lake,
            contract=contract,
            scale=scale,
            crs=str(config["crs"]),
            nodata=float(config["nodata"]),
        )
        manifest.update(
            "VALIDATED",
            transfer_method="synchronous",
            normalization=normalization,
            provider_mask_audit=provider_audit,
            validation=validation,
            local_sha256=normalization["local_sha256"],
        )
        return dict(manifest.data)
    except Exception as exc:
        manifest.update("FAILED", error=str(exc))
        raise


def _record_failed_run(
    database: Path,
    *,
    lake: LakeDefinition,
    dataset: str,
    month: str,
    dependency_hash: str,
    daily_run_id: str | None,
    started_at: str,
    error: str,
    output: dict[str, Any],
) -> None:
    """Record a failed processing unit without publishing partial science rows."""
    repository = LakeRepository(database)
    with repository.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,daily_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json,error)
               VALUES(?,?,?,?,?,?,'FAILED',?,?,?,?)
               ON CONFLICT(lake_id,dataset_id,period_start,dependency_hash)
               DO UPDATE SET status='FAILED',completed_at=excluded.completed_at,
                             output_json=excluded.output_json,error=excluded.error""",
            (
                f"lake-{lake.lake_id}-{dataset}-{month}-{dependency_hash[:12]}",
                daily_run_id,
                lake.lake_id,
                dataset,
                month,
                dependency_hash,
                started_at,
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                json.dumps(output, sort_keys=True, default=str),
                error,
            ),
        )
        conn.commit()


def _record_nonpublication_run(
    database: Path,
    *,
    lake: LakeDefinition,
    dataset: str,
    month: str,
    dependency_hash: str,
    daily_run_id: str | None,
    started_at: str,
    status: str,
    output: dict[str, Any],
    error: str | None = None,
) -> None:
    """Record an explicit upstream/no-observation state without science publication."""
    allowed = {"UPSTREAM_DATA_NOT_AVAILABLE", "NO_VALID_OBSERVATION", "SOURCE_SCHEMA_CHANGED"}
    if status not in allowed:
        raise ValueError(f"unsupported non-publication processing status {status!r}")
    repository = LakeRepository(database)
    with repository.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,daily_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json,error)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(lake_id,dataset_id,period_start,dependency_hash)
               DO UPDATE SET status=excluded.status,completed_at=excluded.completed_at,
                             output_json=excluded.output_json,error=excluded.error""",
            (
                f"lake-{lake.lake_id}-{dataset}-{month}-{dependency_hash[:12]}",
                daily_run_id,
                lake.lake_id,
                dataset,
                month,
                dependency_hash,
                status,
                started_at,
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                json.dumps(output, sort_keys=True, default=str),
                error,
            ),
        )
        conn.commit()


def _existing_nonpublication_run(
    database: Path,
    lake: LakeDefinition,
    *,
    dataset: str,
    month: str,
    dependency_hash: str,
) -> tuple[str, dict[str, Any]] | None:
    """Return a stable no-data result for an unchanged dependency identity."""
    if not database.exists():
        return None
    repository = LakeRepository(database)
    with repository.connect() as conn:
        row = conn.execute(
            """SELECT status,output_json FROM lake_processing_run
               WHERE lake_id=? AND dataset_id=? AND period_start=? AND dependency_hash=?
                 AND status IN ('UPSTREAM_DATA_NOT_AVAILABLE','NO_VALID_OBSERVATION')""",
            (lake.lake_id, dataset, month, dependency_hash),
        ).fetchone()
    if row is None:
        return None
    try:
        output = json.loads(row["output_json"] or "{}")
    except ValueError:
        return None
    return str(row["status"]), output


def _completed_run_is_valid(
    database: Path,
    lake: LakeDefinition,
    *,
    dataset: str,
    month: str,
    dependency_hash: str,
) -> dict[str, Any] | None:
    """Return the completed result only when all recorded local artifacts still validate."""
    if not database.exists():
        return None
    repository = LakeRepository(database)
    with repository.connect() as conn:
        run = conn.execute(
            """SELECT output_json FROM lake_processing_run
               WHERE lake_id=? AND dataset_id=? AND period_start=? AND dependency_hash=?
                 AND status='COMPLETED'""",
            (lake.lake_id, dataset, month, dependency_hash),
        ).fetchone()
        if not run:
            return None
        try:
            output = json.loads(run["output_json"] or "{}")
        except ValueError:
            return None
        expected_observations = int(output.get("observation_count", -1))
        expected_rasters = int(output.get("raster_count", output.get("rasters", -1)))
        if expected_observations < 0 or expected_rasters < 0:
            return None
        observation_count = conn.execute(
            """SELECT COUNT(*) FROM lake_observation
               WHERE lake_id=? AND substr(observation_time,1,7)=?
                 AND processing_version=? AND geometry_checksum=? AND is_current=1""",
            (
                lake.lake_id,
                month,
                PROCESSING_VERSIONS[dataset],
                output.get("boundary_checksum"),
            ),
        ).fetchone()[0]
        if int(observation_count) != expected_observations:
            return None
        raster_rows = conn.execute(
            """SELECT layer_id,asset_uri,checksum FROM lake_raster_asset
               WHERE lake_id=? AND substr(period_start,1,7)=?
                 AND processing_version=? AND dependency_hash=? AND is_current=1
               ORDER BY layer_id""",
            (lake.lake_id, month, PROCESSING_VERSIONS[dataset], dependency_hash),
        ).fetchall()
        if len(raster_rows) != expected_rasters:
            return None
        if any(row["layer_id"] not in RASTER_LAYERS[dataset] for row in raster_rows):
            return None
        for row in raster_rows:
            path = Path(row["asset_uri"])
            if (
                not path.is_file()
                or _sha256_file(path) != row["checksum"]
                or not _raster_file_is_readable(path)
            ):
                return None
        return output


def _coverage(ee, image, region, scale: int) -> float:
    valid = image.mask().reduce(ee.Reducer.min()).rename("valid")
    values = valid.addBands(ee.Image.constant(1).rename("total")).reduceRegion(
        ee.Reducer.sum(), region, scale, maxPixels=1_000_000_000, bestEffort=True
    ).getInfo()
    total = float(values.get("total") or 0)
    return min(1.0, float(values.get("valid") or 0) / total) if total else 0.0


def _area_km2(ee, mask, region, scale: int) -> float | None:
    value = mask.selfMask().multiply(ee.Image.pixelArea()).rename("area").reduceRegion(
        ee.Reducer.sum(), region, scale, maxPixels=1_000_000_000, bestEffort=True
    ).get("area").getInfo()
    return None if value is None else float(value) / 1_000_000


def _mean(ee, image, region, scale: int) -> float | None:
    value = image.reduceRegion(
        ee.Reducer.mean(), region, scale, maxPixels=1_000_000_000, bestEffort=True
    ).values().get(0).getInfo()
    return None if value is None else float(value)


def _observation(
    lake: LakeDefinition,
    metadata: dict[str, Any],
    *,
    month: str,
    variable: str,
    value: float | None,
    unit: str,
    source_dataset: str,
    source_class: str,
    scene_ids: list[str],
    method: str,
    processing_version: str,
    valid_fraction: float | None,
    calibration_status: str = "NOT_APPLICABLE",
    operational_status: str = "PROVISIONAL",
    quality_state: str = "VALID",
    uncertainty: float | None = None,
    daily_run_id: str | None = None,
) -> dict[str, Any]:
    return {
        "lake_id": lake.lake_id,
        "zone_id": "WHOLE_LAKE",
        "variable": variable,
        "value": value,
        "unit": unit,
        "observation_time": f"{month}-01T00:00:00Z",
        "source_dataset": source_dataset,
        "source_class": source_class,
        "calibration_status": calibration_status,
        "operational_status": operational_status,
        "source_scene_ids_json": json.dumps(scene_ids),
        "geometry_role": lake.geometry.provisional_role,
        "geometry_version": lake.geometry.provisional_version,
        "geometry_checksum": metadata["geometry_checksum"],
        "product_version": source_dataset,
        "processing_method": method,
        "processing_version": processing_version,
        "valid_fraction": valid_fraction,
        "uncertainty": uncertainty,
        "quality_state": quality_state,
        "period_status": "NO_VALID_OBSERVATION" if value is None else _period_status(month),
        "ingestion_run_id": daily_run_id,
    }


def _sentinel1(lake, ee, region, metadata, month, daily_run_id):
    start, end = _month_bounds(month)
    threshold = float(lake.quality_thresholds["sentinel1_water_method"]["vv_max_db"])
    base = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
    )
    observations, rasters, all_ids = [], {}, []
    for pass_name in ("ASCENDING", "DESCENDING"):
        collection = base.filter(ee.Filter.eq("orbitProperties_pass", pass_name))
        ids = [str(value) for value in collection.aggregate_array("system:index").getInfo()]
        all_ids.extend(ids)
        if not ids:
            continue
        composite = collection.median().clip(region)
        valid_fraction = _coverage(ee, composite, region, 20)
        water = composite.lt(threshold).rename("water")
        value = _area_km2(ee, water, region, 20)
        observations.append(_observation(
            lake, metadata, month=month,
            variable=f"s1_open_water_area_km2_{pass_name.lower()}", value=value, unit="km2",
            source_dataset="COPERNICUS/S1_GRD", source_class="SATELLITE_RETRIEVAL",
            scene_ids=ids, method=f"S1_VV_FIXED_THRESHOLD_PROVISIONAL_V1:{pass_name}",
            processing_version=PROCESSING_VERSIONS["sentinel1"], valid_fraction=valid_fraction,
            daily_run_id=daily_run_id,
        ))
        rasters[f"sentinel1_water_{pass_name.lower()}"] = water.uint8()
    return observations, rasters, sorted(all_ids)


def _sentinel2_collection_spec(month: str) -> tuple[str, str]:
    """Select the governed monthly Sentinel-2 source without mixing L1C and L2A pixels."""
    if month <= SENTINEL2_TOA_LAST_MONTH:
        return SENTINEL2_TOA_COLLECTION, "L1C_TOA"
    return SENTINEL2_SR_COLLECTION, "L2A_SURFACE_REFLECTANCE"


def _mask_sentinel2_toa(image):
    """Scale L1C TOA reflectance and mask QA60 cloud/cirrus pixels for the 2015–2017 bridge."""
    import ee

    source_image = ee.Image(image)
    qa = source_image.select("QA60")
    valid = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
    scaled = source_image.select(["B2", "B3", "B4", "B5", "B8", "B11", "B12"]).multiply(0.0001)
    return ee.Image(
        scaled.updateMask(valid).copyProperties(source_image, ["system:time_start", "system:index"])
    )


def _sentinel2(lake, ee, region, metadata, month, daily_run_id):
    start, end = _month_bounds(month)
    collection_id, source_level = _sentinel2_collection_spec(month)
    mask = _mask_sentinel2_toa if source_level == "L1C_TOA" else _mask_sentinel2
    collection = (
        ee.ImageCollection(collection_id)
        .filterBounds(region)
        .filterDate(start, end)
        .map(mask)
    )
    ids = [str(value) for value in collection.aggregate_array("system:index").getInfo()]
    if not ids:
        return [], {}, []
    image = collection.median().clip(region)
    valid_fraction = _coverage(ee, image.select("B3"), region, 20)
    if valid_fraction < float(lake.quality_thresholds["minimum_valid_water_fraction"]):
        null_variables = (
            ("open_water_area_km2", "km2", "NOT_APPLICABLE"),
            ("ndci", "dimensionless_proxy", "NOT_FIELD_CALIBRATED"),
            ("fai", "dimensionless_proxy", "NOT_FIELD_CALIBRATED"),
            ("turbidity_proxy", "dimensionless_reflectance", "NOT_FIELD_CALIBRATED"),
            ("aquatic_vegetation_candidate_area_km2", "km2", "NOT_FIELD_VALIDATED"),
        )
        return [
            _observation(
                lake, metadata, month=month, variable=variable, value=None,
                unit=unit, source_dataset=collection_id,
                source_class="SATELLITE_RETRIEVAL", scene_ids=ids,
                method=f"S2_{source_level}_CLOUD_MASKED_PROVISIONAL_V1",
                processing_version=PROCESSING_VERSIONS["sentinel2"],
                valid_fraction=valid_fraction, quality_state="INSUFFICIENT_VALID_COVERAGE",
                calibration_status=calibration_status,
                daily_run_id=daily_run_id,
            )
            for variable, unit, calibration_status in null_variables
        ], {}, ids
    blue, green, red = image.select("B2"), image.select("B3"), image.select("B4")
    red_edge, nir, swir1, swir2 = image.select("B5"), image.select("B8"), image.select("B11"), image.select("B12")
    mndwi = green.subtract(swir1).divide(green.add(swir1)).rename("mndwi")
    awei = green.subtract(swir1).multiply(4).subtract(nir.multiply(0.25).add(swir2.multiply(2.75))).rename("awei")
    water = mndwi.gt(float(lake.quality_thresholds["sentinel2_water_method"]["mndwi_min"])).rename("water")
    ndci = red_edge.subtract(red).divide(red_edge.add(red)).rename("ndci").updateMask(water)
    fai = nir.subtract(
        red.add(swir1.subtract(red).multiply((842 - 665) / (1610 - 665)))
    ).rename("fai").updateMask(water)
    turbidity = red.rename("turbidity_proxy").updateMask(water)
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
    vegetation = ndvi.gte(float(lake.quality_thresholds["vegetation_classification"]["ndvi_candidate_min"])).And(
        mndwi.gte(
            float(lake.quality_thresholds["vegetation_classification"]["mndwi_mixed_min"])
        ).rename("vegetation_candidate")
    )
    values = {
        "open_water_area_km2": (_area_km2(ee, water, region, 20), "km2", "NOT_APPLICABLE"),
        "ndci": (_mean(ee, ndci, region, 20), "dimensionless_proxy", "NOT_FIELD_CALIBRATED"),
        "fai": (_mean(ee, fai, region, 20), "dimensionless_proxy", "NOT_FIELD_CALIBRATED"),
        "turbidity_proxy": (_mean(ee, turbidity, region, 20), "dimensionless_reflectance", "NOT_FIELD_CALIBRATED"),
        "aquatic_vegetation_candidate_area_km2": (
            _area_km2(ee, vegetation, region, 20), "km2", "NOT_FIELD_VALIDATED"
        ),
    }
    observations = [
        _observation(
            lake, metadata, month=month, variable=variable, value=value, unit=unit,
            source_dataset=collection_id, source_class="SATELLITE_RETRIEVAL",
            scene_ids=ids,
            method=(f"SATELLITE_{source_level}_RED_REFLECTANCE_PROXY_V1" if variable == "turbidity_proxy" else
                    f"PROVISIONAL_REMOTE_SENSING_CLASSIFICATION_{source_level}_V1" if "vegetation" in variable else
                    f"S2_{source_level}_MNDWI_AWEI_NDCI_FAI_PROVISIONAL_V1"),
            processing_version=PROCESSING_VERSIONS["sentinel2"], valid_fraction=valid_fraction,
            calibration_status=calibration, daily_run_id=daily_run_id,
        )
        for variable, (value, unit, calibration) in values.items()
    ]
    true_colour = blue.addBands(green).addBands(red).rename(["blue", "green", "red"])
    return observations, {
        "sentinel2_true_colour": true_colour,
        "sentinel2_water_mndwi": water.uint8(),
        "sentinel2_mndwi": mndwi,
        "sentinel2_awei": awei,
        "sentinel2_ndci_proxy": ndci,
        "sentinel2_fai_proxy": fai,
        "sentinel2_turbidity_proxy": turbidity,
        "sentinel2_aquatic_vegetation_candidate": vegetation.uint8(),
    }, ids


def _standardize_landsat(image, *, older: bool):
    qa = image.select("QA_PIXEL")
    valid = qa.bitwiseAnd(1 << 0).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0))
    bands = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "ST_B6"] if older else [
        "SR_B3", "SR_B4", "SR_B5", "SR_B6", "ST_B10"
    ]
    reflectance = image.select(bands[:4], ["green", "red", "nir", "swir1"]).multiply(
        0.0000275
    ).add(-0.2)
    thermal = image.select([bands[4]], ["thermal"]).multiply(0.00341802).add(149.0)
    return reflectance.addBands(thermal).updateMask(valid).copyProperties(
        image, ["system:index", "system:time_start"]
    )


def _landsat(lake, ee, region, metadata, month, daily_run_id):
    start, end = _month_bounds(month)
    modern, older = _landsat_collections(ee, region, start, end)
    modern = modern.map(lambda image: _standardize_landsat(image, older=False))
    older = older.map(lambda image: _standardize_landsat(image, older=True))
    collection = modern.merge(older)
    ids = [str(value) for value in collection.aggregate_array("system:index").getInfo()]
    if not ids:
        return [], {}, []
    image = collection.median().clip(region)
    valid_fraction = _coverage(ee, image.select("green"), region, 30)
    if valid_fraction < float(lake.quality_thresholds["minimum_valid_water_fraction"]):
        return [
            _observation(
                lake,
                metadata,
                month=month,
                variable=variable,
                value=None,
                unit=unit,
                source_dataset="LANDSAT_COLLECTION_2_LEVEL_2",
                source_class="SATELLITE_RETRIEVAL",
                scene_ids=ids,
                method="LANDSAT_C2_QA_MNDWI_THERMAL_PROVISIONAL_V1",
                processing_version=PROCESSING_VERSIONS["landsat"],
                valid_fraction=valid_fraction,
                calibration_status=calibration_status,
                quality_state="INSUFFICIENT_VALID_COVERAGE",
                daily_run_id=daily_run_id,
            )
            for variable, unit, calibration_status in (
                ("landsat_open_water_area_km2", "km2", "NOT_APPLICABLE"),
                ("wst_mean_c", "degC", "NOT_FIELD_CALIBRATED"),
            )
        ], {}, ids
    mndwi = image.normalizedDifference(["green", "swir1"]).rename("mndwi")
    water = mndwi.gt(float(lake.geometry.generation_parameters["landsat_mndwi_min"])).rename("water")
    wst = image.select("thermal").subtract(273.15).rename("wst_c").updateMask(water)
    values = (
        ("landsat_open_water_area_km2", _area_km2(ee, water, region, 30), "km2"),
        ("wst_mean_c", _mean(ee, wst, region, 30), "degC"),
    )
    observations = [
        _observation(
            lake, metadata, month=month, variable=variable, value=value, unit=unit,
            source_dataset="LANDSAT_COLLECTION_2_LEVEL_2", source_class="SATELLITE_RETRIEVAL",
            scene_ids=ids, method="LANDSAT_C2_QA_MNDWI_THERMAL_PROVISIONAL_V1",
            processing_version=PROCESSING_VERSIONS["landsat"], valid_fraction=valid_fraction,
            calibration_status="NOT_FIELD_CALIBRATED" if variable == "wst_mean_c" else "NOT_APPLICABLE",
            daily_run_id=daily_run_id,
        )
        for variable, value, unit in values
    ]
    return observations, {"landsat_water_extent": water.uint8(), "landsat_wst": wst}, ids


# Band-centre wavelengths (nm) for the FAI baseline: red, NIR, SWIR1.
# TM/ETM+ (Landsat 5/7) and OLI/OLI-2 (Landsat 8/9) differ, so FAI is computed
# per scene with its own sensor's wavelengths, then composited.
LANDSAT_FAI_WAVELENGTHS = {"older": (660.0, 835.0, 1650.0), "modern": (655.0, 865.0, 1610.0)}
LANDSAT_CONDITION_VARIABLES = (
    ("landsat_turbidity_proxy", "dimensionless_reflectance", "NOT_FIELD_CALIBRATED",
     "LANDSAT_C2_L2_RED_REFLECTANCE_PROXY_NOT_CROSS_SENSOR_HARMONIZED_V1"),
    ("landsat_fai", "dimensionless_proxy", "NOT_FIELD_CALIBRATED",
     "LANDSAT_C2_L2_FAI_SENSOR_WAVELENGTHS_NOT_CROSS_SENSOR_HARMONIZED_V1"),
    ("landsat_aquatic_vegetation_candidate_area_km2", "km2", "NOT_FIELD_VALIDATED",
     "LANDSAT_C2_L2_PROVISIONAL_REMOTE_SENSING_CLASSIFICATION_V1"),
)


def _landsat_with_fai(image, *, older: bool):
    import ee

    standard = ee.Image(_standardize_landsat(image, older=older))  # copyProperties returns an Element
    red_nm, nir_nm, swir_nm = LANDSAT_FAI_WAVELENGTHS["older" if older else "modern"]
    red, nir, swir1 = standard.select("red"), standard.select("nir"), standard.select("swir1")
    fai = nir.subtract(red.add(swir1.subtract(red).multiply((nir_nm - red_nm) / (swir_nm - red_nm))))
    return standard.addBands(fai.rename("fai"))


def _landsat_condition(lake, ee, region, metadata, month, daily_run_id):
    """Landsat lake-condition proxies (turbidity, FAI, vegetation), 1984 onwards.

    The pre-Sentinel-2 counterpart of the Sentinel-2 proxies, kept as its own
    record (``landsat_*`` variables). Same composite, QA mask and coverage gate
    as ``_landsat``. Reflectances are Collection 2 L2 as delivered: TM/ETM+ and
    OLI are NOT cross-sensor harmonized, so sensor transitions must be read with
    care. No chlorophyll index: Landsat has no red-edge band.
    """
    start, end = _month_bounds(month)
    modern, older = _landsat_collections(ee, region, start, end)
    collection = modern.map(lambda image: _landsat_with_fai(image, older=False)).merge(
        older.map(lambda image: _landsat_with_fai(image, older=True))
    )
    ids = [str(value) for value in collection.aggregate_array("system:index").getInfo()]
    if not ids:
        return [], {}, []
    image = collection.median().clip(region)
    valid_fraction = _coverage(ee, image.select("green"), region, 30)

    def observation(variable, value, unit, calibration, method, **extra):
        return _observation(
            lake, metadata, month=month, variable=variable, value=value, unit=unit,
            source_dataset="LANDSAT_COLLECTION_2_LEVEL_2", source_class="SATELLITE_RETRIEVAL",
            scene_ids=ids, method=method, processing_version=PROCESSING_VERSIONS["landsat_condition"],
            valid_fraction=valid_fraction, calibration_status=calibration, daily_run_id=daily_run_id, **extra,
        )

    if valid_fraction < float(lake.quality_thresholds["minimum_valid_water_fraction"]):
        return [
            observation(variable, None, unit, calibration, method, quality_state="INSUFFICIENT_VALID_COVERAGE")
            for variable, unit, calibration, method in LANDSAT_CONDITION_VARIABLES
        ], {}, ids
    green, red, nir, swir1 = (image.select(band) for band in ("green", "red", "nir", "swir1"))
    mndwi = green.subtract(swir1).divide(green.add(swir1)).rename("mndwi")
    water = mndwi.gt(float(lake.geometry.generation_parameters["landsat_mndwi_min"])).rename("water")
    turbidity = red.rename("turbidity_proxy").updateMask(water)
    fai = image.select("fai").updateMask(water)
    ndvi = nir.subtract(red).divide(nir.add(red))
    thresholds = lake.quality_thresholds["vegetation_classification"]
    vegetation = ndvi.gte(float(thresholds["ndvi_candidate_min"])).And(
        mndwi.gte(float(thresholds["mndwi_mixed_min"]))
    ).rename("vegetation_candidate")
    values = {
        "landsat_turbidity_proxy": _mean(ee, turbidity, region, 30),
        "landsat_fai": _mean(ee, fai, region, 30),
        "landsat_aquatic_vegetation_candidate_area_km2": _area_km2(ee, vegetation, region, 30),
    }
    observations = [
        observation(variable, values[variable], unit, calibration, method)
        for variable, unit, calibration, method in LANDSAT_CONDITION_VARIABLES
    ]
    return observations, {
        "landsat_turbidity_proxy": turbidity,
        "landsat_fai_proxy": fai,
        "landsat_aquatic_vegetation_candidate": vegetation.uint8(),
    }, ids


def _climate(lake, metadata, month, daily_run_id, *, dataset, scene_ids):
    import geopandas as gpd

    frame = gpd.read_file(lake.geometry.provisional_path).to_crs("EPSG:4326")
    region = ClimateRegion(
        region_id=f"lake:{lake.lake_id}",
        kind="coastal_lagoon_provisional_monitoring_boundary",
        name=lake.name_en,
        geometry=frame.geometry.iloc[0].__geo_interface__,
    )
    provider = Era5Provider() if dataset == "era5" else ImergProvider()
    rows = provider.reduce_region_months(region, start=month, end=month)
    variable_map = {
        "air_temperature_2m": "air_temperature_c",
        "dewpoint_temperature_2m": "dewpoint_temperature_c",
        "wind_speed_10m": "wind_speed_m_s",
        "net_radiation": "net_radiation_w_m2",
        "precipitation": "rainfall_monthly_mm",
    }
    observations = []
    for row in rows:
        variable = variable_map.get(row.variable, row.variable)
        observations.append(_observation(
            lake, metadata, month=month, variable=variable, value=row.value, unit=row.unit,
            source_dataset=row.dataset_id, source_class=row.source_class, scene_ids=scene_ids,
            method=f"WHOLE_LAKE_AREA_WEIGHTED_{row.variable}",
            processing_version=PROCESSING_VERSIONS[dataset], valid_fraction=row.coverage,
            uncertainty=row.uncertainty, operational_status="PROVISIONAL", daily_run_id=daily_run_id,
        ))
    return observations, {}, scene_ids


def _jrc(lake, ee, region, metadata, month, daily_run_id):
    image = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    occurrence = image.select("occurrence").clip(region)
    envelope = image.select("max_extent").eq(1).rename("historical_water_envelope").clip(region)
    rasters = {
        "jrc_historical_water_occurrence": occurrence,
        "jrc_historical_water_envelope": envelope.uint8(),
    }
    return [], rasters, ["JRC/GSW1_4/GlobalSurfaceWater"]


def process_month(
    lake: LakeDefinition,
    *,
    dataset: str,
    month: str,
    database: Path,
    daily_run_id: str | None,
    upstream_input_hash: str | None = None,
    materialize_rasters: bool = True,
    processing_context: tuple[Any, Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Process one lake/source/month and publish one atomic SQLite transaction."""
    if dataset not in PROCESSING_VERSIONS:
        raise ValueError(f"unsupported lake dataset {dataset!r}")
    ee, region, metadata = processing_context or _boundary_context(lake)
    discovered_scene_ids, source_identities = _discover_source_inputs(ee, region, dataset, month)
    dependency_hash = _dependency_hash(
        lake,
        metadata,
        dataset=dataset,
        month=month,
        source_identities=source_identities,
        upstream_input_hash=upstream_input_hash,
        materialize_rasters=materialize_rasters,
    )
    completed = _completed_run_is_valid(
        database,
        lake,
        dataset=dataset,
        month=month,
        dependency_hash=dependency_hash,
    )
    if completed is not None:
        return {
            "status": "SKIPPED_UNCHANGED",
            "dataset": dataset,
            "month": month,
            "dependency_hash": dependency_hash,
            "scene_count": len(discovered_scene_ids),
            "inserted": 0,
            "revised": 0,
            "unchanged": int(completed.get("observation_count", 0)) + int(completed.get("raster_count", 0)),
            "rasters": 0,
            "outputs_recomputed": 0,
            "materialize_rasters": materialize_rasters,
        }
    no_data_run = _existing_nonpublication_run(
        database,
        lake,
        dataset=dataset,
        month=month,
        dependency_hash=dependency_hash,
    )
    if no_data_run is not None:
        source_status, output = no_data_run
        return {
            "status": "SKIPPED_UNCHANGED",
            "source_status": source_status,
            "dataset": dataset,
            "month": month,
            "dependency_hash": dependency_hash,
            "scene_count": len(discovered_scene_ids),
            "inserted": 0,
            "revised": 0,
            "unchanged": int(output.get("observation_count", 0)),
            "rasters": 0,
            "outputs_recomputed": 0,
            "materialize_rasters": materialize_rasters,
        }
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if dataset in {"sentinel1", "sentinel2", "landsat", "landsat_condition", "imerg"} and not discovered_scene_ids:
        collection_id = {
            "sentinel1": "COPERNICUS/S1_GRD",
            "sentinel2": _sentinel2_collection_spec(month)[0],
            "landsat": "LANDSAT_COLLECTION_2_LEVEL_2",
            "landsat_condition": "LANDSAT_COLLECTION_2_LEVEL_2",
            "imerg": IMERG_COLLECTION_ID,
        }[dataset]
        output = {
            "boundary_checksum": metadata["geometry_checksum"],
            "dependency_hash": dependency_hash,
            "observation_count": 0,
            "raster_count": 0,
            "scene_count": 0,
            "scene_ids": [],
            "collection_id": collection_id,
            "requested_period_start": f"{month}-01",
            "requested_period_end": _month_bounds(month)[1],
            "source_class": "SATELLITE_RETRIEVAL",
            "availability_status": "UPSTREAM_DATA_NOT_AVAILABLE",
            "materialize_rasters": materialize_rasters,
        }
        _record_nonpublication_run(
            database,
            lake=lake,
            dataset=dataset,
            month=month,
            dependency_hash=dependency_hash,
            daily_run_id=daily_run_id,
            started_at=started_at,
            status="UPSTREAM_DATA_NOT_AVAILABLE",
            output=output,
        )
        return {
            "status": "UPSTREAM_DATA_NOT_AVAILABLE",
            "dataset": dataset,
            "month": month,
            "dependency_hash": dependency_hash,
            "scene_count": 0,
            "inserted": 0,
            "revised": 0,
            "unchanged": 0,
            "rasters": 0,
            "outputs_recomputed": 0,
            "materialize_rasters": materialize_rasters,
        }
    transfer_records: dict[str, Any] = {}
    try:
        if dataset == "sentinel1":
            observations, rasters, scene_ids = _sentinel1(lake, ee, region, metadata, month, daily_run_id)
        elif dataset == "sentinel2":
            observations, rasters, scene_ids = _sentinel2(lake, ee, region, metadata, month, daily_run_id)
        elif dataset == "landsat":
            observations, rasters, scene_ids = _landsat(lake, ee, region, metadata, month, daily_run_id)
        elif dataset == "landsat_condition":
            observations, rasters, scene_ids = _landsat_condition(lake, ee, region, metadata, month, daily_run_id)
        elif dataset in {"era5", "imerg"}:
            observations, rasters, scene_ids = _climate(
                lake,
                metadata,
                month,
                daily_run_id,
                dataset=dataset,
                scene_ids=discovered_scene_ids,
            )
        else:
            observations, rasters, scene_ids = _jrc(lake, ee, region, metadata, month, daily_run_id)
        if sorted(scene_ids) != sorted(discovered_scene_ids):
            raise RuntimeError(
                f"source scene identity changed during {dataset} processing for {month}; retry required"
            )
        if dataset == "imerg" and not observations:
            output = {
                "boundary_checksum": metadata["geometry_checksum"],
                "dependency_hash": dependency_hash,
                "observation_count": 0,
                "raster_count": 0,
                "scene_count": len(discovered_scene_ids),
                "scene_ids": discovered_scene_ids,
                "collection_id": IMERG_COLLECTION_ID,
                "source_class": "SATELLITE_RETRIEVAL",
                "availability_status": "NO_VALID_OBSERVATION",
            }
            _record_nonpublication_run(
                database,
                lake=lake,
                dataset=dataset,
                month=month,
                dependency_hash=dependency_hash,
                daily_run_id=daily_run_id,
                started_at=started_at,
                status="NO_VALID_OBSERVATION",
                output=output,
            )
            return {
                "status": "NO_VALID_OBSERVATION",
                "dataset": dataset,
                "month": month,
                "dependency_hash": dependency_hash,
                "scene_count": len(discovered_scene_ids),
                "inserted": 0,
                "revised": 0,
                "unchanged": 0,
                "rasters": 0,
                "outputs_recomputed": 0,
            }
        output_dir = database.resolve().parent / "rasters" / "lakes" / lake.lake_id / dataset / month
        raster_records = []
        fallback_source = JRC_SOURCE_COVERAGE if dataset == "jrc" else {
            "source_dataset": dataset,
            "source_class": "DERIVED",
            "processing_method": dataset,
        }
        raster_items = rasters.items() if materialize_rasters else ()
        for layer_id, image in raster_items:
            output = output_dir / f"{layer_id}_{dependency_hash[:12]}.tif"
            transfer_records[layer_id] = _transfer_raster(
                lake,
                ee,
                image,
                region=region,
                output=output,
                scale=20 if dataset == "sentinel2" else 30,
                layer_id=layer_id,
                dependency_hash=dependency_hash,
            )
            checksum = _sha256_file(output)
            raster_records.append({
                "lake_id": lake.lake_id,
                "zone_id": "WHOLE_LAKE",
                "layer_id": layer_id,
                "period_start": f"{month}-01",
                "source_dataset": (
                    observations[0]["source_dataset"] if observations else fallback_source["source_dataset"]
                ),
                "source_class": (
                    observations[0]["source_class"] if observations else fallback_source["source_class"]
                ),
                "source_scene_ids_json": json.dumps(scene_ids),
                "geometry_role": lake.geometry.provisional_role,
                "geometry_version": lake.geometry.provisional_version,
                "geometry_checksum": metadata["geometry_checksum"],
                "product_version": dataset,
                "processing_method": (
                    observations[0]["processing_method"]
                    if observations
                    else fallback_source["processing_method"]
                ),
                "processing_version": PROCESSING_VERSIONS[dataset],
                "dependency_hash": dependency_hash,
                "asset_uri": str(output),
                "checksum": checksum,
                "status": "PROVISIONAL",
                "valid_fraction": observations[0].get("valid_fraction") if observations else None,
            })
    except ImergSourceSchemaChangedError as exc:
        output = {
            "boundary_checksum": metadata["geometry_checksum"],
            "dependency_hash": dependency_hash,
            "observation_count": 0,
            "raster_count": 0,
            "scene_count": len(discovered_scene_ids),
            "scene_ids": discovered_scene_ids,
            "collection_id": IMERG_COLLECTION_ID,
            "required_band": "precipitation",
            "actual_bands": exc.actual_bands,
            "availability_status": exc.status,
        }
        _record_nonpublication_run(
            database,
            lake=lake,
            dataset=dataset,
            month=month,
            dependency_hash=dependency_hash,
            daily_run_id=daily_run_id,
            started_at=started_at,
            status=exc.status,
            output=output,
            error=str(exc),
        )
        return {
            "status": exc.status,
            "dataset": dataset,
            "month": month,
            "dependency_hash": dependency_hash,
            "scene_count": len(discovered_scene_ids),
            "actual_bands": exc.actual_bands,
            "inserted": 0,
            "revised": 0,
            "unchanged": 0,
            "rasters": 0,
            "outputs_recomputed": 0,
        }
    except Exception as exc:
        _record_failed_run(
            database,
            lake=lake,
            dataset=dataset,
            month=month,
            dependency_hash=dependency_hash,
            daily_run_id=daily_run_id,
            started_at=started_at,
            error=str(exc),
            output={
                "boundary_checksum": metadata["geometry_checksum"],
                "dependency_hash": dependency_hash,
                "scene_count": len(discovered_scene_ids),
                "scene_ids": discovered_scene_ids,
                "transfers": transfer_records,
            },
        )
        raise

    repository = LakeRepository(database)
    counts = {"inserted": 0, "revised": 0, "unchanged": 0, "rasters": len(raster_records)}
    output_summary = {
        "boundary_checksum": metadata["geometry_checksum"],
        "dependency_hash": dependency_hash,
        "observation_count": len(observations),
        "raster_count": len(raster_records),
        "scene_count": len(discovered_scene_ids),
        "scene_ids": discovered_scene_ids,
        "source_identities": source_identities,
        "upstream_input_hash": upstream_input_hash,
        "transfers": transfer_records,
        "materialize_rasters": materialize_rasters,
    }
    if dataset == "jrc":
        output_summary.update({
            "processing_context_month": month,
            "source_observation_period_start": JRC_SOURCE_COVERAGE["start"],
            "source_observation_period_end": JRC_SOURCE_COVERAGE["end"],
            "source_class": JRC_SOURCE_COVERAGE["source_class"],
        })
    with repository.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for record in observations:
            record["dependency_hash"] = dependency_hash
            state, _ = repository.upsert_observation(conn, record)
            counts[{"INSERTED": "inserted", "REVISED": "revised", "SKIPPED_UNCHANGED": "unchanged"}[state]] += 1
        for record in raster_records:
            state, _ = repository.upsert_raster_asset(conn, record)
            counts[{"INSERTED": "inserted", "REVISED": "revised", "SKIPPED_UNCHANGED": "unchanged"}[state]] += 1
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,daily_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json)
               VALUES(?,?,?,?,?,?,'COMPLETED',?,?,?)
               ON CONFLICT(lake_id,dataset_id,period_start,dependency_hash)
               DO UPDATE SET status='COMPLETED',completed_at=excluded.completed_at,
                             output_json=excluded.output_json,error=NULL""",
            (
                f"lake-{lake.lake_id}-{dataset}-{month}-{dependency_hash[:12]}",
                daily_run_id, lake.lake_id, dataset, month, dependency_hash,
                started_at,
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                json.dumps({**counts, **output_summary}, sort_keys=True),
            ),
        )
        conn.commit()
    return {
        "status": "COMPLETED",
        "dataset": dataset,
        "month": month,
        "dependency_hash": dependency_hash,
        "scene_count": len(discovered_scene_ids),
        "outputs_recomputed": len(observations) + len(raster_records),
        "materialize_rasters": materialize_rasters,
        **counts,
    }
