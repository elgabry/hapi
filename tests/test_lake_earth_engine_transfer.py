from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from core.analytics.lakes import processor
from core.integrations.earth_engine_transfer import (
    BINARY_UINT8_NODATA,
    BINARY_UINT8_TRANSPORT_CONTRACT_VERSION,
    DEFAULT_SYNCHRONOUS_MAX_BYTES,
    RasterProductContract,
    TransferManifest,
    audit_provider_mask,
    estimate_raster_bytes,
    normalize_raster_to_cog,
    plan_raster_transfer,
    poll_earth_engine_task,
    raster_contract,
    submit_drive_export,
    transfer_config,
)
from core.lakes.config import load_lakes


def _boundary_raster(path: Path, *, nonfinite: bool = False) -> Path:
    values = np.ones((3, 4, 4), dtype="float64")
    if nonfinite:
        values[:, 0, 0] = np.nan
        values[:, 0, 1] = np.inf
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=3,
        dtype="float64",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, 20, 20),
        nodata=-9999,
    ) as dataset:
        dataset.write(values)
        for index, name in enumerate(("blue", "green", "red"), 1):
            dataset.set_band_description(index, name)
    return path


def _binary_provider(
    path: Path,
    *,
    independent_mask: bool,
    embedded_nodata: bool = False,
    description: str | None = None,
) -> Path:
    values = np.array([[0, 1], [0, 1]], dtype="uint8")
    if embedded_nodata:
        values[1, 1] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, 20, 20),
        nodata=0,
    ) as dataset:
        dataset.write(values, 1)
        if description:
            dataset.set_band_description(1, description)
        if independent_mask:
            valid = np.array([[255, 255], [0, 255]], dtype="uint8")
            dataset.write_mask(valid)
    return path


def test_transfer_size_below_threshold_uses_synchronous_path():
    plan = plan_raster_transfer(
        bounds=(0, 0, 1000, 1000),
        scale=10,
        band_dtypes=("uint8",),
    )
    assert plan.estimated_bytes == 10_000
    assert plan.method == "synchronous"


def test_transfer_size_above_threshold_uses_drive_batch_path():
    plan = plan_raster_transfer(
        bounds=(0, 0, 10_000, 10_000),
        scale=10,
        band_dtypes=("float64",) * 3,
    )
    assert plan.estimated_bytes == 24_000_000
    assert plan_raster_transfer(
        bounds=(0, 0, 20_000, 20_000),
        scale=10,
        band_dtypes=("float64",) * 3,
    ).method == "drive_export"


@pytest.mark.parametrize(
    ("bytes_value", "expected"),
    [
        (DEFAULT_SYNCHRONOUS_MAX_BYTES, "synchronous"),
        (DEFAULT_SYNCHRONOUS_MAX_BYTES + 1, "drive_export"),
        (48 * 1024 * 1024, "drive_export"),
    ],
)
def test_transfer_threshold_boundaries(bytes_value, expected):
    plan = plan_raster_transfer(
        bounds=(0, 0, bytes_value, 1),
        scale=1,
        band_dtypes=("uint8",),
    )
    assert plan.method == expected


def test_multiband_and_dtype_byte_estimation():
    assert estimate_raster_bytes(100, 200, ("uint8", "float32", "float64")) == 260_000
    assert estimate_raster_bytes(2115, 1899, ("float64",) * 3) == 96_393_240


def test_large_sentinel2_transfer_does_not_call_synchronous_download(tmp_path, monkeypatch):
    lake = load_lakes()[0]
    output = tmp_path / "true_colour.tif"
    seen = {}

    def fail_sync(*args, **kwargs):
        raise AssertionError("large Sentinel-2 raster used getDownloadURL")

    def fake_drive(*args, **kwargs):
        seen.update(kwargs)
        return {"status": "VALIDATED", "local_sha256": "test"}

    monkeypatch.setattr(processor, "_download_geotiff", fail_sync)
    monkeypatch.setattr(processor, "transfer_large_raster_via_drive", fake_drive)
    monkeypatch.setattr(processor, "_prepare_transport_image", lambda ee, image, contract: image)
    result = processor._transfer_raster(
        lake,
        SimpleNamespace(),
        object(),
        region=object(),
        output=output,
        scale=20,
        layer_id="sentinel2_true_colour",
        dependency_hash="a" * 64,
    )

    assert result["status"] == "VALIDATED"
    assert seen["plan"].method == "drive_export"
    assert seen["contract"].expected_bands == ("blue", "green", "red")


def test_drive_export_uses_tiling_without_changing_scale_or_crs():
    calls = {}

    class Task:
        id = "ee-task"

        def start(self):
            calls["started"] = True

    class ImageExport:
        @staticmethod
        def toDrive(**kwargs):
            calls.update(kwargs)
            return Task()

    ee = SimpleNamespace(
        Image=lambda value: value,
        batch=SimpleNamespace(Export=SimpleNamespace(image=ImageExport())),
    )
    task = submit_drive_export(
        ee,
        image=object(),
        description="description",
        file_name_prefix="prefix",
        folder="INWO_Manzala",
        region=object(),
        scale=20,
        crs="EPSG:32636",
        nodata=-9999,
        file_dimensions=4096,
    )

    assert task.id == "ee-task"
    assert calls["started"] is True
    assert calls["scale"] == 20
    assert calls["crs"] == "EPSG:32636"
    assert calls["fileDimensions"] == 4096
    assert calls["skipEmptyTiles"] is True
    assert "dimensions" not in calls
    assert "crsTransform" not in calls


def test_export_failure_and_timeout_are_surfaced():
    with pytest.raises(RuntimeError, match="provider failed"):
        poll_earth_engine_task(
            lambda: {"state": "FAILED", "error_message": "provider failed"},
            timeout_seconds=10,
            poll_interval_seconds=0,
        )
    ticks = iter((0, 11))
    with pytest.raises(TimeoutError, match="timed out"):
        poll_earth_engine_task(
            lambda: {"state": "RUNNING"},
            timeout_seconds=10,
            poll_interval_seconds=0,
            clock=lambda: next(ticks),
            sleeper=lambda _: None,
        )


def test_nodata_normalization_and_raster_validation(tmp_path):
    lake = load_lakes()[0]
    source = _boundary_raster(tmp_path / "source.tif", nonfinite=True)
    output = tmp_path / "normalized.tif"
    report = normalize_raster_to_cog(source, output, nodata=-9999)
    validation = raster_contract(
        output,
        expected_crs="EPSG:32636",
        expected_scale=20,
        expected_bands=("blue", "green", "red"),
        boundary_path=lake.geometry.provisional_path,
        allow_nonfinite=False,
    )

    assert report["normalized_nonfinite_values"] == 6
    assert validation["nonfinite_valid_pixels"] == 0
    with rasterio.open(output) as dataset:
        values = dataset.read()
        assert np.count_nonzero(values == -9999) == 6
        assert not np.any(~np.isfinite(values))
        assert dataset.dataset_mask()[0, 0] == 0
        assert dataset.dataset_mask()[0, 1] == 0


def test_uint8_valid_zero_is_preserved_by_independent_provider_mask(tmp_path):
    source = _binary_provider(tmp_path / "provider.tif", independent_mask=True)
    contract = RasterProductContract(
        ("water",),
        ("uint8",),
        valid_values=(0.0, 1.0),
        required_values=(0.0, 1.0),
        embedded_nodata=255.0,
    )
    audit = audit_provider_mask(source, contract)
    assert audit["provider_mask_preserves_valid_zero"] is True
    assert audit["validity_source"] == "INDEPENDENT_GDAL_MASK"
    assert audit["valid_zero_count"] == 1


def test_nodata_zero_collision_without_independent_mask_requires_reexport(tmp_path):
    source = _binary_provider(tmp_path / "ambiguous.tif", independent_mask=False)
    contract = processor.RASTER_TRANSFER_SPECS["sentinel2_water_mndwi"]
    audit = audit_provider_mask(source, contract)
    assert audit["provider_mask_preserves_valid_zero"] is False
    assert audit["validity_source"] == "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
    assert audit["valid_zero_count"] == 0


def test_binary_normalization_preserves_zero_and_one_and_sets_water_contract(tmp_path):
    lake = load_lakes()[0]
    source = _binary_provider(tmp_path / "provider.tif", independent_mask=True)
    source_checksum = processor._sha256_file(source)
    output = tmp_path / "governed.tif"
    normalize_raster_to_cog(source, output, nodata=255, expected_bands=("water",))
    validation = raster_contract(
        output,
        expected_crs="EPSG:32636",
        expected_scale=20,
        expected_bands=("water",),
        boundary_path=lake.geometry.provisional_path,
        allow_nonfinite=False,
        expected_dtypes=("uint8",),
        expected_nodata=255,
        valid_values=(0.0, 1.0),
        required_values=(0.0, 1.0),
    )
    assert processor._sha256_file(source) == source_checksum
    assert validation["bands"] == ["water"]
    assert validation["valid_unique_values"] == [0.0, 1.0]
    with rasterio.open(output) as dataset:
        assert dataset.descriptions == ("water",)
        assert dataset.nodata == 255
        assert dataset.read(1)[0, 0] == 0
        assert dataset.read(1)[0, 1] == 1
        assert dataset.read(1)[1, 0] == 255
        assert dataset.dataset_mask()[1, 0] == 0


def test_embedded_255_does_not_override_colliding_provider_nodata_metadata(tmp_path):
    source = _binary_provider(
        tmp_path / "encoded.tif",
        independent_mask=False,
        embedded_nodata=True,
    )
    contract = processor.RASTER_TRANSFER_SPECS["sentinel2_water_mndwi"]
    audit = audit_provider_mask(source, contract)
    assert audit["provider_mask_preserves_valid_zero"] is False
    assert audit["validity_source"] == "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
    assert audit["provider_nodata_contract_mismatch"] is True


def test_jrc_occurrence_inclusive_range_preserves_zero_and_one_hundred(tmp_path):
    lake = load_lakes()[0]
    source = tmp_path / "jrc-provider.tif"
    values = np.array([[0, 1], [100, 255]], dtype="uint8")
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, 30, 30),
        nodata=255,
    ) as dataset:
        dataset.write(values, 1)
    contract = processor.RASTER_TRANSFER_SPECS["jrc_historical_water_occurrence"]
    audit = audit_provider_mask(source, contract)
    assert audit["nodata_collision"] is False
    assert audit["provider_nodata_contract_mismatch"] is False
    assert audit["provider_mask_preserves_valid_zero"] is True
    assert audit["validity_source"] == "EMBEDDED_NODATA"
    output = tmp_path / "jrc-governed.tif"
    normalize_raster_to_cog(
        source,
        output,
        nodata=255,
        expected_bands=contract.expected_bands,
        embedded_nodata=255,
    )
    validation = raster_contract(
        output,
        expected_crs="EPSG:32636",
        expected_scale=30,
        expected_bands=("occurrence",),
        boundary_path=lake.geometry.provisional_path,
        allow_nonfinite=False,
        expected_dtypes=("uint8",),
        expected_nodata=255,
        valid_range=(0.0, 100.0),
        required_values=(0.0, 100.0),
    )
    assert validation["valid_unique_values"] == [0.0, 1.0, 100.0]
    with rasterio.open(output) as dataset:
        assert dataset.nodata == 255
        assert dataset.read(1)[0, 0] == 0
        assert dataset.read(1)[1, 0] == 100
        assert dataset.read(1)[1, 1] == 255


def test_jrc_nodata_zero_without_independent_mask_is_ambiguous_even_with_255_pixels(tmp_path):
    source = tmp_path / "ambiguous-jrc-provider.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, 30, 30),
        nodata=0,
    ) as dataset:
        dataset.write(np.array([[0, 1], [100, 255]], dtype="uint8"), 1)
    contract = processor.RASTER_TRANSFER_SPECS["jrc_historical_water_occurrence"]
    audit = audit_provider_mask(source, contract)
    assert contract.valid_zero_is_scientific is True
    assert audit["nodata_collision"] is True
    assert audit["embedded_nodata_count"] == 1
    assert audit["provider_nodata_contract_mismatch"] is True
    assert audit["provider_mask_preserves_valid_zero"] is False
    assert audit["validity_source"] == "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
    source_checksum = processor._sha256_file(source)
    output = tmp_path / "governed.tif"
    manifest = TransferManifest(tmp_path / "transfer.json", dependency_hash="hash", layer_id="occurrence")
    result = processor._reuse_provider_raster(
        source,
        output,
        lake=load_lakes()[0],
        contract=contract,
        manifest=manifest,
        scale=30,
        crs="EPSG:32636",
        nodata=255,
    )
    assert result is None
    assert manifest.data["status"] == "INVALID_PROVIDER_REEXPORT_REQUIRED"
    assert processor._sha256_file(source) == source_checksum
    assert not output.exists()


def test_jrc_independent_mask_can_distinguish_valid_zero(tmp_path):
    source = tmp_path / "masked-jrc-provider.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, 30, 30),
        nodata=0,
    ) as dataset:
        dataset.write(np.array([[0, 1], [50, 100]], dtype="uint8"), 1)
        dataset.write_mask(np.array([[255, 255], [0, 255]], dtype="uint8"))
    audit = audit_provider_mask(
        source,
        processor.RASTER_TRANSFER_SPECS["jrc_historical_water_occurrence"],
    )
    assert audit["independent_mask"] is True
    assert audit["valid_zero_count"] == 1
    assert audit["provider_mask_preserves_valid_zero"] is True
    assert audit["validity_source"] == "INDEPENDENT_GDAL_MASK"


def test_jrc_transport_contract_is_explicit_and_forces_drive():
    occurrence = processor.RASTER_TRANSFER_SPECS["jrc_historical_water_occurrence"]
    envelope = processor.RASTER_TRANSFER_SPECS["jrc_historical_water_envelope"]
    manifest_contract = processor._product_contract_manifest(
        occurrence,
        255,
        product_id="jrc_historical_water_occurrence",
        crs="EPSG:32636",
        scale=30,
        dependency_hash="dependency",
    )

    assert manifest_contract == {
        "product_id": "jrc_historical_water_occurrence",
        "expected_bands": ["occurrence"],
        "dtype": "uint8",
        "scientific_valid_values": None,
        "scientific_min": 0.0,
        "scientific_max": 100.0,
        "inclusive_min": True,
        "inclusive_max": True,
        "nodata": 255,
        "crs": "EPSG:32636",
        "scale": 30,
        "dependency_hash": "dependency",
        "source_class": "STATIC_REFERENCE",
    }
    assert occurrence.transport_contract_version == 3
    assert occurrence.require_provider_nodata_metadata is True
    assert envelope.require_provider_nodata_metadata is True


def test_jrc_transport_image_encodes_masked_pixels_as_255():
    calls = []

    class Image:
        def rename(self, names):
            calls.append(("rename", names))
            return self

        def unmask(self, value):
            calls.append(("unmask", value))
            return self

        def toUint8(self):
            calls.append(("toUint8",))
            return self

    image = Image()
    ee = SimpleNamespace(Image=lambda value: value)
    result = processor._prepare_transport_image(
        ee,
        image,
        processor.RASTER_TRANSFER_SPECS["jrc_historical_water_occurrence"],
    )
    assert result is image
    assert calls == [("unmask", 255.0), ("toUint8",), ("rename", ["occurrence"])]


def test_jrc_small_raster_routes_to_drive_for_provider_nodata_metadata(tmp_path, monkeypatch):
    lake = load_lakes()[0]
    seen = {}

    def fail_sync(*args, **kwargs):
        raise AssertionError("JRC zero-valid transport used synchronous retrieval")

    def fake_drive(*args, **kwargs):
        seen.update(kwargs)
        return {"status": "VALIDATED", "local_sha256": "test"}

    monkeypatch.setattr(processor, "_download_geotiff", fail_sync)
    monkeypatch.setattr(processor, "transfer_large_raster_via_drive", fake_drive)
    monkeypatch.setattr(processor, "_prepare_transport_image", lambda ee, image, contract: image)
    result = processor._transfer_raster(
        lake,
        SimpleNamespace(),
        object(),
        region=object(),
        output=tmp_path / "occurrence.tif",
        scale=30,
        layer_id="jrc_historical_water_occurrence",
        dependency_hash="j" * 64,
    )

    assert result["status"] == "VALIDATED"
    assert seen["plan"].method == "drive_export"
    assert seen["config"]["nodata"] == 255
    assert seen["contract"].source_class == "STATIC_REFERENCE"


@pytest.mark.parametrize("invalid_value", [-1.0, 101.0])
def test_jrc_occurrence_rejects_values_outside_inclusive_range(tmp_path, invalid_value):
    lake = load_lakes()[0]
    source = tmp_path / f"jrc-invalid-{invalid_value}.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float32",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, 30, 30),
        nodata=-9999,
    ) as dataset:
        dataset.write(np.array([[0.0, 100.0], [50.0, invalid_value]], dtype="float32"), 1)
        dataset.set_band_description(1, "occurrence")
    with pytest.raises(ValueError, match="outside"):
        raster_contract(
            source,
            expected_crs="EPSG:32636",
            expected_scale=30,
            expected_bands=("occurrence",),
            boundary_path=lake.geometry.provisional_path,
            allow_nonfinite=False,
            valid_range=(0.0, 100.0),
        )


def test_safe_provider_rebuilds_governed_copy_without_export(tmp_path):
    lake = load_lakes()[0]
    source = _binary_provider(tmp_path / "provider.tif", independent_mask=True)
    output = tmp_path / "governed.tif"
    manifest = TransferManifest(tmp_path / "transfer.json", dependency_hash="hash", layer_id="water")
    result = processor._reuse_provider_raster(
        source,
        output,
        lake=lake,
        contract=processor.RASTER_TRANSFER_SPECS["sentinel2_water_mndwi"],
        manifest=manifest,
        scale=20,
        crs="EPSG:32636",
        nodata=255,
    )
    assert result["status"] == "VALIDATED"
    assert result["transfer_resume_status"] == "REUSED_EXISTING_PROVIDER_NO_EXPORT"


def test_ambiguous_provider_is_rejected_before_governed_copy(tmp_path):
    lake = load_lakes()[0]
    source = _binary_provider(tmp_path / "provider.tif", independent_mask=False)
    output = tmp_path / "governed.tif"
    manifest = TransferManifest(tmp_path / "transfer.json", dependency_hash="hash", layer_id="water")
    result = processor._reuse_provider_raster(
        source,
        output,
        lake=lake,
        contract=processor.RASTER_TRANSFER_SPECS["sentinel2_water_mndwi"],
        manifest=manifest,
        scale=20,
        crs="EPSG:32636",
        nodata=255,
    )
    assert result is None
    assert manifest.data["status"] == "INVALID_PROVIDER_REEXPORT_REQUIRED"
    assert manifest.data["invalid_reason"] == "AMBIGUOUS_VALID_ZERO_NODATA_COLLISION"
    assert not output.exists()


def test_missing_float_band_description_is_added_only_to_governed_copy(tmp_path):
    lake = load_lakes()[0]
    source = tmp_path / "ndci-provider.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float64",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, 20, 20),
        nodata=-9999,
    ) as dataset:
        dataset.write(np.array([[0.1, 0.2], [-0.1, 0.3]], dtype="float64"), 1)
    raw_checksum = processor._sha256_file(source)
    output = tmp_path / "ndci-governed.tif"
    normalize_raster_to_cog(source, output, nodata=-9999, expected_bands=("ndci",))
    report = raster_contract(
        output,
        expected_crs="EPSG:32636",
        expected_scale=20,
        expected_bands=("ndci",),
        boundary_path=lake.geometry.provisional_path,
        allow_nonfinite=False,
        expected_dtypes=("float64",),
        expected_nodata=-9999,
        valid_range=(-1.0, 1.0),
    )
    assert processor._sha256_file(source) == raw_checksum
    assert report["bands"] == ["ndci"]


def test_sentinel2_single_band_contract_inventory_and_true_colour_unchanged():
    expected = {
        "sentinel2_water_mndwi": ("water",),
        "sentinel2_ndci_proxy": ("ndci",),
        "sentinel2_fai_proxy": ("fai",),
        "sentinel2_turbidity_proxy": ("turbidity_proxy",),
        "sentinel2_aquatic_vegetation_candidate": ("vegetation_candidate",),
    }
    assert {key: processor.RASTER_TRANSFER_SPECS[key].expected_bands for key in expected} == expected
    true_colour = processor.RASTER_TRANSFER_SPECS["sentinel2_true_colour"]
    assert true_colour.expected_bands == ("blue", "green", "red")
    assert true_colour.embedded_nodata is None


def test_all_binary_products_share_the_uint8_zero_one_255_contract():
    binary_layers = {
        "sentinel1_water_ascending": "water",
        "sentinel1_water_descending": "water",
        "sentinel2_water_mndwi": "water",
        "sentinel2_aquatic_vegetation_candidate": "vegetation_candidate",
        "landsat_water_extent": "water",
        "jrc_historical_water_envelope": "historical_water_envelope",
    }
    for layer_id, expected_band in binary_layers.items():
        contract = processor.RASTER_TRANSFER_SPECS[layer_id]
        assert contract.is_binary_uint8 is True
        assert contract.expected_bands == (expected_band,)
        assert contract.valid_values == (0.0, 1.0)
        assert contract.embedded_nodata == BINARY_UINT8_NODATA
        assert contract.transport_contract_version == BINARY_UINT8_TRANSPORT_CONTRACT_VERSION
        assert contract.require_provider_nodata_metadata is True


def test_sentinel2_continuous_and_true_colour_contracts_keep_their_scientific_types():
    for layer_id in (
        "sentinel2_mndwi",
        "sentinel2_awei",
        "sentinel2_ndci_proxy",
        "sentinel2_fai_proxy",
        "sentinel2_turbidity_proxy",
    ):
        contract = processor.RASTER_TRANSFER_SPECS[layer_id]
        assert contract.is_binary_uint8 is False
        assert contract.band_dtypes == ("float64",)
        assert contract.embedded_nodata == -9999.0
    assert processor.RASTER_TRANSFER_SPECS["sentinel2_mndwi"].valid_range == (-1.0, 1.0)
    assert processor.RASTER_TRANSFER_SPECS["sentinel2_ndci_proxy"].valid_range == (-1.0, 1.0)
    true_colour = processor.RASTER_TRANSFER_SPECS["sentinel2_true_colour"]
    assert true_colour.band_dtypes == ("float64", "float64", "float64")
    assert true_colour.embedded_nodata is None


@pytest.mark.parametrize(
    ("layer_id", "scale"),
    [
        ("sentinel1_water_ascending", 20),
        ("sentinel2_water_mndwi", 20),
        ("sentinel2_aquatic_vegetation_candidate", 20),
    ],
)
def test_small_binary_products_force_versioned_drive_transport(tmp_path, monkeypatch, layer_id, scale):
    lake = load_lakes()[0]
    seen = {}

    def fail_sync(*args, **kwargs):
        raise AssertionError("binary scientific raster used synchronous retrieval")

    def fake_drive(*args, **kwargs):
        seen.update(kwargs)
        return {"status": "VALIDATED", "local_sha256": "test"}

    monkeypatch.setattr(processor, "_download_geotiff", fail_sync)
    monkeypatch.setattr(processor, "transfer_large_raster_via_drive", fake_drive)
    monkeypatch.setattr(processor, "_prepare_transport_image", lambda ee, image, contract: image)
    output = tmp_path / f"{layer_id}.tif"
    result = processor._transfer_raster(
        lake,
        SimpleNamespace(),
        object(),
        region=object(),
        output=output,
        scale=scale,
        layer_id=layer_id,
        dependency_hash="b" * 64,
    )

    assert result["status"] == "VALIDATED"
    assert seen["plan"].method == "drive_export"
    assert seen["provider_output"].name.endswith(".transport-v3.tif")
    assert seen["config"]["nodata"] == 255
    manifest = json.loads(output.with_suffix(".transfer.json").read_text())
    assert manifest["product_contract"]["product_id"] == layer_id
    assert manifest["product_contract"]["scientific_valid_values"] == [0.0, 1.0]
    assert manifest["product_contract"]["dependency_hash"] == "b" * 64


def test_binary_transport_image_encodes_255_after_scientific_masking():
    calls = []

    class Image:
        def rename(self, names):
            calls.append(("rename", names))
            return self

        def unmask(self, value):
            calls.append(("unmask", value))
            return self

        def toUint8(self):
            calls.append(("toUint8",))
            return self

    image = Image()
    ee = SimpleNamespace(Image=lambda value: value)
    result = processor._prepare_transport_image(
        ee,
        image,
        processor.RASTER_TRANSFER_SPECS["sentinel2_water_mndwi"],
    )
    assert result is image
    assert calls == [("unmask", 255.0), ("toUint8",), ("rename", ["water"])]


def test_continuous_transport_encodes_minus_9999_without_uint8_conversion():
    calls = []

    class Image:
        def rename(self, names):
            calls.append(("rename", names))
            return self

        def unmask(self, value):
            calls.append(("unmask", value))
            return self

        def toUint8(self):
            raise AssertionError("continuous raster was converted to uint8")

    image = Image()
    ee = SimpleNamespace(Image=lambda value: value)
    result = processor._prepare_transport_image(
        ee,
        image,
        processor.RASTER_TRANSFER_SPECS["sentinel2_mndwi"],
    )
    assert result is image
    assert calls == [("unmask", -9999.0), ("rename", ["mndwi"])]


def test_true_colour_transport_keeps_three_band_continuous_contract():
    calls = []

    class Image:
        def rename(self, names):
            calls.append(("rename", names))
            return self

        def unmask(self, value):
            raise AssertionError("true-colour transport contract unexpectedly changed")

        def toUint8(self):
            raise AssertionError("true-colour raster was converted to uint8")

    image = Image()
    ee = SimpleNamespace(Image=lambda value: value)
    result = processor._prepare_transport_image(
        ee,
        image,
        processor.RASTER_TRANSFER_SPECS["sentinel2_true_colour"],
    )
    assert result is image
    assert calls == [("rename", ["blue", "green", "red"])]


def test_transfer_manifest_preserves_completed_task_for_download_retry(tmp_path):
    path = tmp_path / "transfer.json"
    first = TransferManifest(path, dependency_hash="hash", layer_id="layer")
    first.update(
        "FAILED",
        earth_engine_task_id="task-1",
        earth_engine_task_state="COMPLETED",
        error="Drive unavailable",
    )
    resumed = TransferManifest(path, dependency_hash="hash", layer_id="layer")
    assert resumed.data["earth_engine_task_id"] == "task-1"
    assert resumed.data["earth_engine_task_state"] == "COMPLETED"


def test_transfer_config_enables_bounded_drive_chunk_retries():
    assert transfer_config({}, scale=30)["drive_chunk_retry_count"] == 3
    assert transfer_config({"drive_chunk_retry_count": 5}, scale=30)["drive_chunk_retry_count"] == 5
    with pytest.raises(ValueError, match="retry count"):
        transfer_config({"drive_chunk_retry_count": -1}, scale=30)


def test_transfer_configuration_does_not_change_scientific_thresholds():
    lake = load_lakes()[0]
    assert lake.quality_thresholds["sentinel2_water_method"]["mndwi_min"] == 0.0
    assert lake.quality_thresholds["vegetation_classification"]["ndvi_candidate_min"] == 0.20
    assert lake.update["earth_engine_transfer"]["synchronous_download_max_bytes"] == 33_554_432
