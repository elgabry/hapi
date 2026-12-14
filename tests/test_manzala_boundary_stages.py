"""Deterministic tests for staged Manzala boundary generation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from core.analytics.lakes.boundary_staged import (
    BoundaryRunPaths,
    StageManifest,
    _accept_local_raster,
    _canonical_hash,
    _completed_export_status,
    _export_image,
    _normalize_boundary_raster,
    _raster_contract,
    _run_download,
    _run_drive_download,
    _run_fused_export,
    _select_generation_stages,
    _write_boundary_outputs,
    boundary_run_paths,
    generation_input_hash,
    poll_export_task,
    polygonize_boundary_raster,
    resolve_drive_download_config,
    resolve_export_config,
)
from core.lakes.config import load_lakes


def _staging_raster(path: Path, seed: tuple[float, float], *, scale: float = 30) -> Path:
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True).transform(*seed)
    transform = from_origin(x - 3_000, y + 3_000, scale, scale)
    candidate = np.zeros((200, 200), dtype="float32")
    candidate[35:145, 35:120] = 1
    candidate[80:92, 75:87] = 0  # preserved internal non-water hole
    candidate[75:80, 125:130] = 1  # sub-threshold disconnected component inside restore buffer
    uncertainty = np.zeros_like(candidate)
    uncertainty[30:150, 30:135] = 1
    vote_fraction = np.where(candidate > 0, 0.75, 0.0).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=200,
        height=200,
        count=3,
        dtype="float32",
        crs="EPSG:32636",
        transform=transform,
        nodata=-9999,
        compress="DEFLATE",
    ) as dataset:
        dataset.write(candidate, 1)
        dataset.write(uncertainty, 2)
        dataset.write(vote_fraction, 3)
        dataset.set_band_description(1, "candidate")
        dataset.set_band_description(2, "boundary_uncertainty")
        dataset.set_band_description(3, "source_vote_fraction")
    return path


def _paths(tmp_path: Path) -> BoundaryRunPaths:
    return BoundaryRunPaths(
        run_dir=tmp_path / "run",
        manifest=tmp_path / "run" / "manifest.json",
        staging_raster=tmp_path / "run" / "fused.tif",
        boundary=tmp_path / "pilot" / "boundary.pilot.gpkg",
        metadata=tmp_path / "pilot" / "boundary.pilot.metadata.json",
        uncertainty=tmp_path / "pilot" / "uncertainty.pilot.tif",
        qc_dir=tmp_path / "pilot" / "qc",
    )


def test_stage_manifest_creation_and_completed_stage_resume(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = StageManifest(path, run_kind="pilot", input_hash="same")
    assert path.exists()
    assert manifest.stage("composites")["status"] == "PENDING"
    manifest.set_stage("composites", "EXPORTED", input_hash="same", task_id="task-1")

    resumed = StageManifest(path, run_kind="pilot", input_hash="same")
    assert resumed.stage("composites")["status"] == "EXPORTED"
    assert resumed.stage("composites")["task_id"] == "task-1"


def test_failed_stage_can_transition_to_retry(tmp_path):
    manifest = StageManifest(tmp_path / "manifest.json", run_kind="full", input_hash="same")
    manifest.set_stage("fused-raster", "FAILED", error="provider failure")
    resumed = StageManifest(manifest.path, run_kind="full", input_hash="same")
    resumed.set_stage("fused-raster", "RUNNING", task_id="retry-task")
    assert resumed.stage("fused-raster")["status"] == "RUNNING"
    assert resumed.stage("fused-raster")["task_id"] == "retry-task"


def test_changed_dependency_hash_invalidates_completed_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = StageManifest(path, run_kind="full", input_hash="old")
    manifest.set_stage("composites", "EXPORTED")
    changed = StageManifest(path, run_kind="full", input_hash="new")
    assert changed.data["input_hash"] == "new"
    assert changed.stage("composites")["status"] == "PENDING"
    assert (tmp_path / "manifest.superseded-old.json").exists()


def test_generation_dependency_hash_is_deterministic_and_parameter_sensitive():
    lake = load_lakes()[0]
    assert generation_input_hash(lake, pilot=False) == generation_input_hash(lake, pilot=False)
    changed_parameters = {**lake.geometry.generation_parameters, "export_tile_scale": 8}
    changed = replace(lake, geometry=replace(lake.geometry, generation_parameters=changed_parameters))
    assert generation_input_hash(lake, pilot=False) != generation_input_hash(changed, pilot=False)


def test_drive_delivery_configuration_does_not_change_scientific_generation_hash():
    lake = load_lakes()[0]
    changed_delivery = {
        **lake.geometry.boundary_generation,
        "drive_download": {
            **lake.geometry.boundary_generation["drive_download"],
            "folder_id": "stable-folder-id",
            "poll_interval_seconds": 2,
        },
        "visual_qc_reference_exports": {
            **lake.geometry.boundary_generation["visual_qc_reference_exports"],
            "drive_folder": "Different_Delivery_Folder",
        },
    }
    changed = replace(lake, geometry=replace(lake.geometry, boundary_generation=changed_delivery))
    assert generation_input_hash(lake, pilot=False) == generation_input_hash(changed, pilot=False)


def test_drive_is_default_and_destination_requirements_are_explicit():
    lake = load_lakes()[0]
    drive = resolve_export_config(lake)
    assert drive["destination"] == "drive"
    assert drive["drive_folder"] == "INWO_Manzala"

    no_asset_root = replace(
        lake,
        geometry=replace(
            lake.geometry,
            boundary_generation={"export": {"destination": "earth_engine_asset"}},
        ),
    )
    with pytest.raises(ValueError, match="explicit verified writable asset root"):
        resolve_export_config(no_asset_root)

    no_bucket = replace(
        lake,
        geometry=replace(
            lake.geometry,
            boundary_generation={"export": {"destination": "cloud_storage"}},
        ),
    )
    with pytest.raises(ValueError, match="requires cloud_storage_bucket"):
        resolve_export_config(no_bucket)
    with pytest.raises(ValueError, match="unsupported"):
        resolve_export_config(lake, destination="invalid")


def test_drive_export_uses_to_drive_records_task_and_never_accesses_assets():
    calls = []

    class Task:
        id = "drive-task-123"

        @staticmethod
        def start():
            calls.append("start")

        @staticmethod
        def status():
            return {"state": "COMPLETED"}

    class ExportImage:
        @staticmethod
        def toDrive(**kwargs):
            calls.append(("toDrive", kwargs))
            return Task()

        @staticmethod
        def toAsset(**kwargs):
            raise AssertionError(f"unexpected asset export: {kwargs}")

        @staticmethod
        def toCloudStorage(**kwargs):
            raise AssertionError(f"unexpected Cloud Storage export: {kwargs}")

    class AssetTrap:
        def __getattr__(self, name):
            raise AssertionError(f"unexpected Earth Engine asset API call: {name}")

    fake_ee = type(
        "FakeEE",
        (),
        {
            "Image": staticmethod(lambda image: image),
            "batch": type("Batch", (), {"Export": type("Export", (), {"image": ExportImage})}),
            "data": AssetTrap(),
        },
    )()
    started = []
    task_id, status = _export_image(
        fake_ee,
        image="fused-image",
        description="manzala-test",
        file_name_prefix="manzala-test-prefix",
        export_config={"destination": "drive", "drive_folder": "INWO_Manzala", "nodata": -9999},
        region="aoi",
        region_checksum="region-hash",
        scale=30,
        crs="EPSG:32636",
        tile_scale=4,
        timeout_seconds=1,
        poll_interval_seconds=0,
        on_started=started.append,
    )
    assert task_id == "drive-task-123"
    assert status["state"] == "COMPLETED"
    assert started == ["drive-task-123"]
    drive_call = next(value for value in calls if isinstance(value, tuple) and value[0] == "toDrive")
    assert drive_call[1]["folder"] == "INWO_Manzala"
    assert drive_call[1]["fileNamePrefix"] == "manzala-test-prefix"
    assert drive_call[1]["formatOptions"] == {"cloudOptimized": True, "noData": -9999.0}


def test_completed_drive_export_waits_for_local_file(tmp_path):
    lake = load_lakes()[0]
    manifest = StageManifest(tmp_path / "manifest.json", run_kind="pilot", input_hash="drive")
    manifest.set_stage(
        "fused-raster",
        "AWAITING_LOCAL_FILE",
        task_id="drive-task",
        task_state="COMPLETED",
        expected_filename="manzala-pilot.tif",
    )
    paths = _paths(tmp_path)
    export_config = {
        **resolve_export_config(lake),
        "local_input_dir": str(tmp_path / "inputs"),
        "drive_local_sync_path": None,
    }
    assert _completed_export_status("drive") == "AWAITING_LOCAL_FILE"
    assert _run_download(None, lake, manifest, paths, export_config=export_config, input_raster=None) is None
    assert manifest.stage("download")["status"] == "AWAITING_LOCAL_FILE"
    assert manifest.stage("download")["expected_filename"] == "manzala-pilot.tif"
    _staging_raster(tmp_path / "inputs" / "manzala-pilot.tif", lake.geometry.seed_point)
    accepted = _run_download(None, lake, manifest, paths, export_config=export_config, input_raster=None)
    assert accepted == paths.staging_raster
    assert manifest.stage("fused-raster")["status"] == "EXPORT_COMPLETED"


def test_local_handoff_accepts_valid_raster_and_rejects_checksum_or_grid_change(tmp_path):
    lake = load_lakes()[0]
    paths = _paths(tmp_path)
    source = _staging_raster(tmp_path / "inputs" / "fused.tif", lake.geometry.seed_point)
    manifest = StageManifest(paths.manifest, run_kind="pilot", input_hash="handoff")
    export_config = resolve_export_config(lake)

    accepted = _accept_local_raster(source, paths.staging_raster, lake, manifest, export_config)
    assert accepted.exists()
    assert manifest.stage("download")["status"] == "DOWNLOADED"
    assert manifest.stage("download")["source_checksum"]
    assert manifest.stage("download")["normalized_staging_checksum"]
    assert manifest.stage("download")["normalization_method"] == "NONFINITE_TO_DECLARED_NODATA"
    assert manifest.stage("download")["grid"]["valid_pixel_count"] > 0
    assert (paths.manifest.parent / "manifest.superseded-local-normalization-v1.json").exists()

    with rasterio.open(source, "r+") as dataset:
        values = dataset.read(1)
        values[0, 0] = 1
        dataset.write(values, 1)
    with pytest.raises(ValueError, match="checksum differs"):
        _accept_local_raster(source, paths.staging_raster, lake, manifest, export_config)

    wrong_grid = _staging_raster(tmp_path / "inputs" / "wrong-grid.tif", lake.geometry.seed_point, scale=60)
    fresh = StageManifest(tmp_path / "fresh.json", run_kind="pilot", input_hash="grid")
    with pytest.raises(ValueError, match="resolution mismatch"):
        _accept_local_raster(wrong_grid, tmp_path / "wrong-output.tif", lake, fresh, export_config)


def test_nonfinite_values_are_normalized_to_nodata_without_changing_valid_zero(tmp_path):
    lake = load_lakes()[0]
    export_config = resolve_export_config(lake)
    source = _staging_raster(tmp_path / "source.tif", lake.geometry.seed_point)
    with rasterio.open(source, "r+") as dataset:
        arrays = dataset.read()
        arrays[:, 0, 0] = np.nan
        arrays[:, 0, 1] = np.inf
        arrays[:, 0, 2] = -np.inf
        dataset.write(arrays)
    output = tmp_path / "normalized.tif"

    source_contract, normalized_contract = _normalize_boundary_raster(source, output, lake, export_config)

    assert set(source_contract["nan_count_per_band"].values()) == {1}
    assert set(source_contract["positive_infinity_count_per_band"].values()) == {1}
    assert set(source_contract["negative_infinity_count_per_band"].values()) == {1}
    assert set(normalized_contract["declared_nodata_count_per_band"].values()) == {3}
    assert set(normalized_contract["nan_count_per_band"].values()) == {0}
    assert set(normalized_contract["positive_infinity_count_per_band"].values()) == {0}
    assert set(normalized_contract["negative_infinity_count_per_band"].values()) == {0}
    assert normalized_contract["candidate_value_counts"]["0"] > 0
    assert normalized_contract["dataset_mask_consistent"] is True
    with rasterio.open(output) as dataset:
        arrays = dataset.read()
        assert np.all(arrays[:, 0, :3] == -9999)
        assert np.all(dataset.dataset_mask()[0, :3] == 0)
    _, vector_report = polygonize_boundary_raster(
        output,
        seed_lon_lat=lake.geometry.seed_point,
        bridge_radius_m=60,
        restore_buffer_m=450,
        minimum_component_area_km2=0.25,
    )
    assert vector_report["nodata_excluded"] is True
    assert vector_report["polygonized_band"] == "candidate"
    assert vector_report["candidate_one_pixel_count"] == normalized_contract["candidate_one_pixel_count"]


def test_raster_contract_rejects_candidate_class_and_missing_class_one(tmp_path):
    lake = load_lakes()[0]
    export_config = resolve_export_config(lake)
    unexpected = _staging_raster(tmp_path / "unexpected.tif", lake.geometry.seed_point)
    with rasterio.open(unexpected, "r+") as dataset:
        candidate = dataset.read(1)
        candidate[0, 0] = 2
        dataset.write(candidate, 1)
    with pytest.raises(ValueError, match="unexpected classes"):
        _raster_contract(unexpected, lake, export_config)

    empty = _staging_raster(tmp_path / "empty.tif", lake.geometry.seed_point)
    with rasterio.open(empty, "r+") as dataset:
        dataset.write(np.zeros((dataset.height, dataset.width), dtype="float32"), 1)
    with pytest.raises(ValueError, match="no class-1"):
        _raster_contract(empty, lake, export_config)
    with pytest.raises(ValueError, match="no class-1"):
        polygonize_boundary_raster(
            empty,
            seed_lon_lat=lake.geometry.seed_point,
            bridge_radius_m=60,
            restore_buffer_m=450,
            minimum_component_area_km2=0.25,
        )


@pytest.mark.parametrize(
    ("band", "value", "message"),
    [(2, 1.1, "uncertainty"), (3, 1.1, "vote"), (3, 0.33, "unexpected fractions")],
)
def test_raster_contract_rejects_out_of_range_scientific_values(tmp_path, band, value, message):
    lake = load_lakes()[0]
    export_config = resolve_export_config(lake)
    source = _staging_raster(tmp_path / f"bad-{band}.tif", lake.geometry.seed_point)
    with rasterio.open(source, "r+") as dataset:
        values = dataset.read(band)
        values[0, 0] = value
        dataset.write(values, band)
    with pytest.raises(ValueError, match=message):
        _raster_contract(source, lake, export_config)


def test_raster_contract_rejects_inconsistent_band_valid_masks(tmp_path):
    lake = load_lakes()[0]
    source = _staging_raster(tmp_path / "mask-mismatch.tif", lake.geometry.seed_point)
    with rasterio.open(source, "r+") as dataset:
        candidate = dataset.read(1)
        candidate[0, 0] = np.nan
        dataset.write(candidate, 1)
    with pytest.raises(ValueError, match="common valid-data mask"):
        _raster_contract(source, lake, resolve_export_config(lake), allow_nonfinite=True)


def test_local_resume_with_input_raster_never_selects_earth_engine_stages(tmp_path):
    paths = _paths(tmp_path)
    manifest = StageManifest(paths.manifest, run_kind="pilot", input_hash="resume")
    manifest.set_stage("composites", "VALIDATED")
    manifest.set_stage("fused-raster", "EXPORT_COMPLETED", task_id="completed-drive-task")

    selected = _select_generation_stages(
        resume=True,
        requested_stage="all",
        input_raster=(tmp_path / "input.tif").resolve(),
        manifest=manifest,
        paths=paths,
    )

    assert selected == ("download", "vectorize", "qc")
    assert "composites" not in selected
    assert "fused-raster" not in selected


def test_auto_download_resume_continues_through_local_qc_without_earth_engine_export(tmp_path):
    paths = _paths(tmp_path)
    manifest = StageManifest(paths.manifest, run_kind="pilot", input_hash="resume")
    manifest.set_stage("composites", "VALIDATED")
    manifest.set_stage(
        "fused-raster",
        "AWAITING_LOCAL_FILE",
        task_id="completed-drive-task",
        task_state="COMPLETED",
        expected_filename="export.tif",
        file_name_prefix="export",
    )
    selected = _select_generation_stages(
        resume=True,
        requested_stage="all",
        input_raster=None,
        manifest=manifest,
        paths=paths,
        auto_download=True,
    )
    assert selected == ("drive-download", "download", "vectorize", "qc")
    assert "composites" not in selected
    assert "fused-raster" not in selected


def test_completed_drive_export_downloads_then_enters_existing_normalization_path(tmp_path, monkeypatch):
    from core.integrations import google_drive
    from core.integrations.google_drive import DriveFile

    lake = load_lakes()[0]
    paths = _paths(tmp_path)
    manifest = StageManifest(paths.manifest, run_kind="pilot", input_hash="auto")
    manifest.set_stage(
        "fused-raster",
        "AWAITING_LOCAL_FILE",
        task_id="completed-drive-task",
        task_state="COMPLETED",
        started_at="2026-08-05T10:00:00Z",
        expected_filename="export.tif",
        file_name_prefix="export",
    )
    source = _staging_raster(tmp_path / "provider.tif", lake.geometry.seed_point)
    provider_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    drive_file = DriveFile(
        file_id="drive-file",
        name="export.tif",
        mime_type="image/tiff",
        size=source.stat().st_size,
        md5_checksum=None,
        sha256_checksum=None,
        created_time="2026-08-05T10:30:00Z",
        modified_time="2026-08-05T10:30:00Z",
        can_download=True,
        parents=("folder",),
    )
    monkeypatch.setattr(google_drive, "get_drive_client", lambda **kwargs: object())
    monkeypatch.setattr(
        google_drive,
        "find_folder_by_name",
        lambda *args, **kwargs: {"id": "folder", "name": "INWO_Manzala"},
    )
    monkeypatch.setattr(google_drive, "wait_for_drive_file", lambda *args, **kwargs: [drive_file])

    def download(*args, **kwargs):
        destination = args[2]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        kwargs["validator"](destination)
        return {
            "status": "VALIDATED",
            "drive_files": [
                {
                    "file_id": "drive-file",
                    "name": "export.tif",
                    "size": source.stat().st_size,
                    "md5_checksum": None,
                }
            ],
            "local_sha256": provider_sha,
            "download_completed_at": "2026-08-05T11:00:00Z",
        }

    monkeypatch.setattr(google_drive, "download_drive_export", download)
    export_config = resolve_export_config(lake)
    drive_config = resolve_drive_download_config(
        lake,
        export_config,
        enabled=True,
        download_directory=tmp_path / "automatic-inputs",
    )
    downloaded = _run_drive_download(
        lake,
        manifest,
        paths,
        export_config=export_config,
        drive_config=drive_config,
        pilot=True,
        redownload=False,
    )
    assert downloaded.is_file()
    assert manifest.stage("drive-download")["status"] == "VALIDATED"
    assert manifest.stage("drive-download")["drive_file_ids"] == ["drive-file"]
    normalized = _run_download(
        None,
        lake,
        manifest,
        paths,
        export_config=export_config,
        input_raster=downloaded.resolve(),
    )
    assert normalized == paths.staging_raster
    assert manifest.stage("download")["status"] == "DOWNLOADED"


def test_drive_path_does_not_construct_or_query_default_project_asset_root():
    source = (Path(__file__).resolve().parents[1] / "core/analytics/lakes/boundary_staged.py").read_text(
        encoding="utf-8"
    )
    assert 'f"projects/{project}/assets' not in source
    assert "getAssetRoots" not in source
    assert "listAssets" not in source


def test_completed_fused_drive_export_is_reused_after_download_failure_without_resubmission(tmp_path):
    lake = load_lakes()[0]
    manifest = StageManifest(tmp_path / "manifest.json", run_kind="pilot", input_hash="root")
    references = {
        sensor: [{"item_id": f"{sensor}_pilot", "start": "2021-10-01", "end": "2022-01-01"}]
        for sensor in ("sentinel1", "sentinel2", "landsat")
    }
    manifest.set_stage("composites", "VALIDATED", references=references)
    export_config = resolve_export_config(lake)
    item_hash = _canonical_hash(
        {"root": manifest.data["input_hash"], "composites": references, "export": export_config}
    )
    manifest.set_stage(
        "fused-raster",
        "EXPORT_COMPLETED",
        input_hash=item_hash,
        task_id="completed-task",
        task_state="COMPLETED",
    )

    class EarthEngineTrap:
        def __getattr__(self, name):
            raise AssertionError(f"completed Drive export unexpectedly evaluated Earth Engine: {name}")

    result = _run_fused_export(
        EarthEngineTrap(),
        lake,
        manifest,
        pilot=True,
        export_config=export_config,
        asset_dir=None,
        aoi="not-evaluated",
    )
    assert result["task_id"] == "completed-task"
    assert result["task_state"] == "COMPLETED"


def test_export_task_failure_is_surfaced():
    with pytest.raises(RuntimeError, match="Earth Engine export FAILED"):
        poll_export_task(
            lambda: {"state": "FAILED", "error_message": "quota"},
            timeout_seconds=10,
            poll_interval_seconds=1,
        )


def test_export_task_timeout_is_surfaced():
    elapsed = [0.0]

    def clock():
        return elapsed[0]

    def sleeper(seconds):
        elapsed[0] += seconds

    with pytest.raises(TimeoutError, match="timed out"):
        poll_export_task(
            lambda: {"state": "RUNNING"},
            timeout_seconds=2,
            poll_interval_seconds=1,
            clock=clock,
            sleeper=sleeper,
        )


def test_local_polygonization_filters_small_components_repairs_geometry_and_calculates_area(tmp_path):
    lake = load_lakes()[0]
    raster = _staging_raster(tmp_path / "fused.tif", lake.geometry.seed_point)
    geometry, report = polygonize_boundary_raster(
        raster,
        seed_lon_lat=lake.geometry.seed_point,
        bridge_radius_m=60,
        restore_buffer_m=450,
        minimum_component_area_km2=0.25,
    )
    assert geometry.geom_type in {"Polygon", "MultiPolygon"}
    assert geometry.is_valid and not geometry.is_empty
    assert report["component_count"] == 1
    assert report["area_km2"] > 1
    assert report["raster_crs"] == "EPSG:32636"
    assert report["raster_resolution_m"] == 30


def test_pilot_writes_gpkg_uncertainty_and_metadata_without_touching_database_or_final_outputs(tmp_path):
    lake = load_lakes()[0]
    paths = _paths(tmp_path)
    _staging_raster(paths.staging_raster, lake.geometry.seed_point)
    manifest = StageManifest(paths.manifest, run_kind="pilot", input_hash="pilot-hash")
    for sensor in ("sentinel1", "sentinel2", "landsat"):
        manifest.set_item("composites", f"{sensor}_pilot", "EXPORTED", scene_count=2)
    manifest.set_stage("fused-raster", "EXPORTED", asset_id="projects/test/assets/fused")
    database = tmp_path / "production.sqlite"
    database.write_bytes(b"unchanged production database sentinel")
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    final_boundary_path = lake.geometry.provisional_path
    final_boundary_checksum_before = (
        hashlib.sha256(final_boundary_path.read_bytes()).hexdigest() if final_boundary_path.exists() else None
    )

    result = _write_boundary_outputs(lake, paths, manifest, pilot=True)
    repeated = _write_boundary_outputs(lake, paths, manifest, pilot=True)

    assert paths.boundary.exists()
    assert paths.uncertainty.exists()
    assert paths.metadata.exists()
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    assert metadata["geometry_status"] == "PILOT_GENERATED_NOT_FOR_REGISTRATION"
    assert metadata["visual_qc_status"] == "PENDING"
    assert metadata["approval_status"] == "PILOT_NOT_FOR_REGISTRATION"
    assert metadata["geometry_checksum"]
    assert metadata["area_km2"] == pytest.approx(result["metrics"]["area_km2"])
    assert repeated["metadata"]["area_consistency"]["geometry_equals"] is True
    assert repeated["metadata"]["area_consistency"]["absolute_difference_km2"] == pytest.approx(0, abs=1e-9)
    assert repeated["metadata"]["vector_file_validation"]["feature_count"] > 0
    assert repeated["metadata"]["vectorization_metrics"]["polygon_count_before_dissolve"] > 0
    with rasterio.open(paths.uncertainty) as dataset:
        assert dataset.driver == "GTiff"
        assert dataset.crs is not None
        assert dataset.count == 1
        assert dataset.nodata == 255
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    if final_boundary_checksum_before is None:
        assert not final_boundary_path.exists()
    else:
        assert hashlib.sha256(final_boundary_path.read_bytes()).hexdigest() == final_boundary_checksum_before


def test_pilot_paths_are_isolated_from_final_boundary_outputs():
    lake = load_lakes()[0]
    pilot = boundary_run_paths(lake, pilot=True)
    full = boundary_run_paths(lake, pilot=False)
    assert pilot.boundary != full.boundary
    assert pilot.metadata != full.metadata
    assert pilot.uncertainty != full.uncertainty
    assert ".pilot." in pilot.boundary.name


def test_production_path_has_no_synchronous_complex_geometry_fetch_or_server_vectorization():
    root = Path(__file__).resolve().parents[1]
    source = "\n".join(
        (root / path).read_text(encoding="utf-8")
        for path in (
            "core/analytics/lakes/boundary.py",
            "core/analytics/lakes/boundary_staged.py",
        )
    )
    assert "reduceToVectors" not in source
    assert "boundary_geometry\"].getInfo" not in source
    assert source.count(".getInfo()") == 1
    assert "collection.size().getInfo()" in source  # small scalar scene-count discovery only
