"""Focused checks for the non-approving Manzala boundary review package."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from core.analytics.lakes.boundary import record_visual_qc, validate_materialized_boundary
from core.analytics.lakes.boundary_qc import (
    EXPECTED_GEOMETRY_CHECKSUM,
    ReviewPaths,
    _normalize_reference_raster,
    _plot_reference_if_available,
    _reference_observation_labels,
    _review_template,
    compare_pilot_and_full,
    raster_evidence_statistics,
    review_paths,
)
from core.lakes.config import load_lakes


def _paths(tmp_path: Path) -> ReviewPaths:
    return ReviewPaths(
        root=tmp_path,
        boundary=tmp_path / "full.gpkg",
        metadata=tmp_path / "metadata.json",
        uncertainty=tmp_path / "uncertainty.tif",
        fused=tmp_path / "fused.tif",
        manifest=tmp_path / "manifest.json",
        pilot_boundary=tmp_path / "pilot.gpkg",
        qc_dir=tmp_path / "qc",
        figure_dir=tmp_path / "qc" / "figures",
        reference_dir=tmp_path / "references",
        qgis_dir=tmp_path / "qgis",
    )


def test_review_template_is_checksum_pinned_and_never_approved(tmp_path):
    paths = _paths(tmp_path)
    paths.qc_dir.mkdir(parents=True)

    template = json.loads(_review_template(paths).read_text(encoding="utf-8"))

    assert template["geometry_checksum"] == EXPECTED_GEOMETRY_CHECKSUM
    assert template["reviewer"] is None
    assert template["review_date"] is None
    assert template["decision"] == "PENDING"
    assert template["accepted_for_whole_lake_mvp"] is False
    assert template["requires_regeneration"] is False


def test_pilot_full_comparison_reports_overlap_and_difference(tmp_path):
    paths = _paths(tmp_path)
    gpd.GeoDataFrame([{"id": "pilot"}], geometry=[box(0, 0, 1000, 1000)], crs="EPSG:32636").to_file(
        paths.pilot_boundary, driver="GPKG"
    )
    gpd.GeoDataFrame([{"id": "full"}], geometry=[box(500, 0, 1500, 1000)], crs="EPSG:32636").to_file(
        paths.boundary, driver="GPKG"
    )

    metrics, geometries = compare_pilot_and_full(paths)

    assert metrics["pilot_area_km2"] == pytest.approx(1)
    assert metrics["full_area_km2"] == pytest.approx(1)
    assert metrics["intersection_area_km2"] == pytest.approx(0.5)
    assert metrics["union_area_km2"] == pytest.approx(1.5)
    assert metrics["jaccard_similarity"] == pytest.approx(1 / 3)
    assert metrics["pilot_only_area_km2"] == pytest.approx(0.5)
    assert metrics["full_only_area_km2"] == pytest.approx(0.5)
    assert set(geometries) == {"common", "pilot_only", "full_only"}


def test_missing_reference_panel_is_explicit_and_not_simulated(tmp_path):
    output = tmp_path / "missing.png"

    status = _plot_reference_if_available(
        tmp_path / "missing-reference.tif",
        box(390000, 3440000, 420000, 3470000),
        title="Missing scientific reference",
        source="TEST_REFERENCE",
        period="DATE_REQUIRED",
        output=output,
    )

    assert status == "REFERENCE_RASTER_REQUIRED"
    assert output.is_file() and output.stat().st_size > 0


def test_generated_full_raster_remains_normalized_and_scientifically_valid():
    lake = next(item for item in load_lakes() if item.lake_id == "manzala")
    paths = review_paths(lake)
    if not paths.fused.exists():
        pytest.skip("generated full fused-evidence raster is not present")

    report = raster_evidence_statistics(lake, paths)

    assert report["common_valid_mask"] is True
    assert report["bands"]["candidate"]["unique_values"] == [0.0, 1.0]
    assert report["bands"]["candidate"]["nan_count"] == 0
    assert report["bands"]["candidate"]["positive_infinity_count"] == 0
    assert report["bands"]["boundary_uncertainty"]["minimum"] >= 0
    assert report["bands"]["boundary_uncertainty"]["maximum"] <= 1
    assert report["bands"]["source_vote_fraction"]["minimum"] >= 0
    assert report["bands"]["source_vote_fraction"]["maximum"] <= 1


def test_materialized_boundary_is_pinned_to_the_approved_checksum():
    lake = next(item for item in load_lakes() if item.lake_id == "manzala")
    if not lake.geometry.provisional_path.is_file():
        pytest.skip("generated provisional boundary is not present")
    changed = replace(
        lake,
        geometry=replace(lake.geometry, approved_geometry_checksum="unexpected-checksum"),
    )

    report = validate_materialized_boundary(changed)

    assert report["status"] == "VALIDATION_PENDING"
    assert report["checks"]["approved_checksum_matches"] is False


def test_review_paths_uses_explicit_reference_directory(tmp_path):
    lake = next(item for item in load_lakes() if item.lake_id == "manzala")

    paths = review_paths(lake, reference_directory=tmp_path / "downloaded-references")

    assert paths.reference_dir == tmp_path / "downloaded-references"


def test_reference_labels_use_manifest_scene_dates_and_published_baselines(tmp_path):
    paths = _paths(tmp_path)
    manifest = {
        "items": {
            "sentinel2": {"source_metadata": {"source_metadata": {"system:time_start": 1763596800000}}},
            "jrc": {"source_metadata": {"source_metadata": {"period": "1984-2021"}}},
        }
    }
    manifest_path = paths.qgis_dir.parent / "qc_reference_exports_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    labels = _reference_observation_labels(paths)

    assert labels["sentinel2"] == "Source scene 2025-11-20"
    assert labels["jrc"] == "Published baseline 1984-2021"


def test_reference_normalization_preserves_raw_source_and_converts_nonfinite_values(tmp_path):
    source = tmp_path / "raw.tif"
    output = tmp_path / "normalized.tif"
    values = np.array([[[0, 1], [np.nan, np.inf]]], dtype="float32")
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float32",
        crs="EPSG:32636",
        transform=from_origin(400000, 3470000, 30, 30),
        nodata=-9999,
    ) as dataset:
        dataset.write(values)
        dataset.set_band_description(1, "occurrence")
    original = source.read_bytes()

    report = _normalize_reference_raster(source, output)

    assert source.read_bytes() == original
    assert report["source_nan_count"] == 1
    assert report["source_infinity_count"] == 1
    assert report["normalized_nodata_count"] == 2
    with rasterio.open(output) as dataset:
        normalized = dataset.read(1)
        assert normalized.tolist() == [[0.0, 1.0], [-9999.0, -9999.0]]
        assert dataset.tags()["normalization_method"] == "NONFINITE_TO_DECLARED_NODATA"


def test_reference_normalization_uses_common_valid_mask_across_rgb_bands(tmp_path):
    source = tmp_path / "raw-rgb.tif"
    output = tmp_path / "normalized-rgb.tif"
    values = np.ones((3, 1, 2), dtype="float32")
    values[1, 0, 1] = np.nan
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=1,
        count=3,
        dtype="float32",
        crs="EPSG:32636",
        transform=from_origin(400000, 3470000, 10, 10),
        nodata=-9999,
    ) as dataset:
        dataset.write(values)
        for index, description in enumerate(("red", "green", "blue"), 1):
            dataset.set_band_description(index, description)

    report = _normalize_reference_raster(source, output)

    assert report["source_inconsistent_mask_pixel_count"] == 1
    with rasterio.open(output) as dataset:
        normalized = dataset.read()
        assert np.all(normalized[:, 0, 0] == 1)
        assert np.all(normalized[:, 0, 1] == -9999)


def test_reference_normalization_uses_dtype_safe_nodata_when_source_has_none(tmp_path):
    source = tmp_path / "raw-int8.tif"
    output = tmp_path / "normalized-int8.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=1,
        count=1,
        dtype="int8",
        crs="EPSG:32636",
        transform=from_origin(400000, 3470000, 30, 30),
    ) as dataset:
        dataset.write(np.array([[[0, 100]]], dtype="int8"))
        dataset.set_band_description(1, "occurrence")

    _normalize_reference_raster(source, output)

    with rasterio.open(output) as dataset:
        assert dataset.nodata == -128
        assert dataset.read(1).tolist() == [[0, 100]]


def test_approved_figure_review_is_checksum_scoped_and_recorded_atomically(tmp_path):
    lake = next(item for item in load_lakes() if item.lake_id == "manzala")
    review_path = review_paths(lake).qc_dir / "reviewed_qc.2026-08-06.mohamed_nabil_elgabry.json"
    report_path = review_paths(lake).qc_dir / "manzala_boundary_qc_validation_report.json"
    if not review_path.is_file() or not report_path.is_file():
        pytest.skip("materialized human-review package is not present")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(lake.geometry.provisional_metadata_path.read_bytes())
    test_lake = replace(lake, geometry=replace(lake.geometry, provisional_metadata_path=metadata_path))
    review = json.loads(review_path.read_text(encoding="utf-8"))

    recorded = record_visual_qc(test_lake, review)

    assert recorded["visual_qc"]["status"] == "PASSED"
    assert recorded["visual_qc"]["decision"] == "APPROVED_WITH_LIMITATIONS"
    assert recorded["approval_status"] == "PROVISIONAL_APPROVED_FOR_WHOLE_LAKE_MVP"
    assert validate_materialized_boundary(test_lake)["status"] == "READY"

    review["geometry_checksum"] = "changed"
    with pytest.raises(ValueError, match="checksum"):
        record_visual_qc(test_lake, review)
