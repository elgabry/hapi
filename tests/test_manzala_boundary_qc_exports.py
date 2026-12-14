from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from core.analytics.lakes import boundary_qc_exports
from core.analytics.lakes.boundary_qc import REFERENCE_FILES, ReviewPaths
from core.analytics.lakes.boundary_qc_exports import _reference_specs, _reference_validator
from core.analytics.lakes.boundary_staged import _canonical_hash
from core.integrations.google_drive import DriveFile
from core.lakes.config import load_lakes


def _reference_raster(path: Path, *, bands: list[str], scale: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.ones((len(bands), 4, 4), dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=len(bands),
        dtype="float32",
        crs="EPSG:32636",
        transform=from_origin(400000, 3460000, scale, scale),
        nodata=-9999,
    ) as dataset:
        dataset.write(values)
        for index, band in enumerate(bands, 1):
            dataset.set_band_description(index, band)
    return path


def test_reference_specs_are_explicit_and_do_not_change_boundary_inputs():
    lake = load_lakes()[0]
    config = lake.geometry.boundary_generation["visual_qc_reference_exports"]
    specs = _reference_specs(config)
    assert set(specs) == set(REFERENCE_FILES)
    assert specs["sentinel2"]["collection"] == "COPERNICUS/S2_SR_HARMONIZED"
    assert specs["sentinel1"]["bands"] == ["VV"]
    assert specs["jrc"]["bands"] == ["occurrence"]
    assert specs["landsat"]["period"] == ["2017-01-01", "2018-01-01"]


def test_reference_raster_validation_checks_crs_scale_bands_pixels_and_overlap(tmp_path):
    lake = load_lakes()[0]
    path = _reference_raster(tmp_path / "sentinel2.tif", bands=["red", "green", "blue"], scale=10)
    report = _reference_validator(
        path,
        lake,
        expected_crs="EPSG:32636",
        expected_scale=10,
        bands=["red", "green", "blue"],
    )
    assert report["valid_pixel_count"] == 16
    assert report["bands"] == ["red", "green", "blue"]


def test_download_only_reuses_completed_reference_tasks_and_validates_all_files(tmp_path, monkeypatch):
    lake = load_lakes()[0]
    config = lake.geometry.boundary_generation["visual_qc_reference_exports"]
    specs = _reference_specs(config)
    full = tmp_path / "full"
    reference_dir = full / "qc_reference_rasters"
    paths = ReviewPaths(
        root=tmp_path,
        boundary=lake.geometry.provisional_path,
        metadata=lake.geometry.provisional_metadata_path,
        uncertainty=lake.geometry.provisional_uncertainty_path,
        fused=tmp_path / "fused.tif",
        manifest=tmp_path / "manifest.json",
        pilot_boundary=tmp_path / "pilot.gpkg",
        qc_dir=tmp_path / "qc",
        figure_dir=tmp_path / "qc" / "figures",
        reference_dir=reference_dir,
        qgis_dir=tmp_path / "qgis",
    )
    monkeypatch.setattr(boundary_qc_exports, "review_paths", lambda _lake: paths)
    geometry_checksum = json.loads(
        lake.geometry.provisional_metadata_path.read_text(encoding="utf-8")
    )["geometry_checksum"]
    manifest = {
        "schema_version": 1,
        "lake_id": "manzala",
        "purpose": "BOUNDARY_VISUAL_QC_REFERENCE_ONLY",
        "items": {},
    }
    for key, spec in specs.items():
        scale = int(config["scale_m"][key])
        dependency_hash = _canonical_hash(
            {
                "purpose": "BOUNDARY_VISUAL_QC_REFERENCE_ONLY",
                "boundary_checksum": geometry_checksum,
                "key": key,
                "spec": spec,
                "scale": scale,
                "crs": config["crs"],
            }
        )
        prefix = f"manzala_boundary_qc_{key}_{dependency_hash[:12]}"
        manifest["items"][key] = {
            "status": "EXPORT_COMPLETED",
            "dependency_hash": dependency_hash,
            "file_name_prefix": prefix,
            "expected_filename": f"{prefix}.tif",
            "destination_path": str(reference_dir / REFERENCE_FILES[key]),
            "specification": spec,
            "scale": scale,
            "crs": config["crs"],
            "task_id": f"task-{key}",
            "task_state": "COMPLETED",
            "export_started_at": "2026-08-05T10:00:00Z",
        }
    manifest_path = full / "qc_reference_exports_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(boundary_qc_exports, "get_drive_client", lambda **kwargs: object())
    monkeypatch.setattr(
        boundary_qc_exports,
        "find_folder_by_name",
        lambda *args, **kwargs: {"id": "qc-folder", "name": "INWO_Manzala_QC"},
    )

    def wait(*args, **kwargs):
        name = kwargs["expected_filename"]
        return [
            DriveFile(
                file_id=f"file-{name}",
                name=name,
                mime_type="image/tiff",
                size=1,
                md5_checksum=None,
                sha256_checksum=None,
                created_time="2026-08-05T11:00:00Z",
                modified_time="2026-08-05T11:00:00Z",
                can_download=True,
                parents=("qc-folder",),
            )
        ]

    monkeypatch.setattr(boundary_qc_exports, "wait_for_drive_file", wait)

    def download(service, files, destination, **kwargs):
        key = next(key for key, filename in REFERENCE_FILES.items() if filename == destination.name)
        spec = specs[key]
        _reference_raster(destination, bands=spec["bands"], scale=int(config["scale_m"][key]))
        validation = kwargs["validator"](destination)
        sha = hashlib.sha256(destination.read_bytes()).hexdigest()
        return {
            "status": "VALIDATED",
            "drive_files": [
                {"file_id": files[0].file_id, "name": files[0].name, "size": destination.stat().st_size}
            ],
            "local_path": str(destination),
            "local_sha256": sha,
            "validation_status": validation,
        }

    monkeypatch.setattr(boundary_qc_exports, "download_drive_export", download)
    report = boundary_qc_exports.export_boundary_qc_references(
        lake,
        auto_download=True,
        download_only=True,
        download_directory=reference_dir,
        poll_interval_seconds=0.01,
        appearance_timeout_seconds=1,
    )
    assert report["status"] == "QC_REFERENCE_RASTERS_DOWNLOADED"
    assert report["folder_id"] == "qc-folder"
    assert report["download_directory"] == str(reference_dir)
    assert len(report["items"]) == 7
    assert all((reference_dir / filename).is_file() for filename in REFERENCE_FILES.values())
