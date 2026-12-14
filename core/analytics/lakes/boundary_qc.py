"""Human-review package for the generated Lake Manzala provisional boundary.

This module never changes the boundary, records visual approval, or publishes
lake products. Missing visual-reference rasters remain explicit review gaps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from core.analytics.lakes.boundary_staged import BOUNDARY_BANDS, _polygon_parts, _raster_contract
from core.lakes.models import LakeDefinition

EXPECTED_GEOMETRY_CHECKSUM = "305d077daaf20d5f1c8418c926ab14aeb04be6c3d1a402af5599073aaeb5b701"
EXPECTED_AREA_KM2 = 715.2342756473157
BOUNDARY_VERSION = "manzala_provisional_monitoring_boundary_v1"
DISCLOSURE = (
    "Provisional satellite-derived monitoring boundary — not an official legal, administrative, "
    "or final ecological boundary."
)
REFERENCE_FILES = {
    "sentinel2": "sentinel2_true_color.tif",
    "sentinel1": "sentinel1_backscatter.tif",
    "jrc": "jrc_occurrence.tif",
    "landsat": "landsat_historical.tif",
    "wet_season": "wet_season_reference.tif",
    "dry_season": "dry_season_reference.tif",
    "recent": "recent_high_resolution.tif",
}


@dataclass(frozen=True)
class ReviewPaths:
    root: Path
    boundary: Path
    metadata: Path
    uncertainty: Path
    fused: Path
    manifest: Path
    pilot_boundary: Path
    qc_dir: Path
    figure_dir: Path
    reference_dir: Path
    qgis_dir: Path


def review_paths(lake: LakeDefinition, *, reference_directory: Path | None = None) -> ReviewPaths:
    root = Path(__file__).resolve().parents[3]
    full = root / "outputs" / "lakes" / lake.lake_id / "boundary_generation" / "full"
    qc_dir = root / "outputs" / "lakes" / lake.lake_id / "boundary_qc"
    reference_dir = reference_directory or full / "qc_reference_rasters"
    if not reference_dir.is_absolute():
        reference_dir = root / reference_dir
    return ReviewPaths(
        root=root,
        boundary=lake.geometry.provisional_path,
        metadata=lake.geometry.provisional_metadata_path,
        uncertainty=lake.geometry.provisional_uncertainty_path,
        fused=full / "staging" / "fused_boundary_evidence.tif",
        manifest=full / "manifest.json",
        pilot_boundary=(
            root
            / "outputs"
            / "lakes"
            / lake.lake_id
            / "boundary_generation"
            / "pilot"
            / "artifacts"
            / "manzala_provisional_monitoring_boundary_v1.pilot.gpkg"
        ),
        qc_dir=qc_dir,
        figure_dir=qc_dir / "figures",
        reference_dir=reference_dir,
        qgis_dir=full / "qgis_review",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_sha256(geometry: Any) -> str:
    return hashlib.sha256(geometry.normalize().wkb).hexdigest()


def _normalize_reference_raster(source: Path, output: Path) -> dict[str, Any]:
    """Create an atomic local QC copy with non-finite cells represented by nodata."""
    import numpy as np
    import rasterio

    source_checksum = file_sha256(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    partial.unlink(missing_ok=True)
    source_nan = source_infinity = source_nodata = normalized_nodata = 0
    inconsistent_mask_pixels = 0
    try:
        with rasterio.open(source) as dataset:
            dtype = np.dtype(dataset.dtypes[0])
            if dataset.nodata is not None:
                nodata = dataset.nodata
            elif np.issubdtype(dtype, np.integer):
                nodata = np.iinfo(dtype).min
            else:
                nodata = -9999.0
            original_source_nodata = dataset.nodata
            profile = dataset.profile.copy()
            profile.update(driver="GTiff", nodata=nodata, compress="DEFLATE", BIGTIFF="IF_SAFER")
            if not profile.get("tiled"):
                profile.pop("blockxsize", None)
                profile.pop("blockysize", None)
            descriptions = tuple(dataset.descriptions)
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(partial, "w", **profile) as target:
                for _, window in dataset.block_windows(1):
                    arrays = dataset.read(window=window)
                    finite = np.isfinite(arrays)
                    valid = finite.copy()
                    if dataset.nodata is not None:
                        valid &= arrays != dataset.nodata
                    common_valid = np.all(valid, axis=0)
                    inconsistent_mask_pixels += int(np.any(valid != valid[0], axis=0).sum())
                    source_nan += int(np.isnan(arrays).sum())
                    source_infinity += int(np.isinf(arrays).sum())
                    if dataset.nodata is not None:
                        source_nodata += int((arrays == dataset.nodata).sum())
                    normalized = np.where(common_valid[np.newaxis, ...], arrays, nodata).astype(
                        arrays.dtype, copy=False
                    )
                    normalized_nodata += int((normalized == nodata).sum())
                    target.write(normalized, window=window)
                    target.write_mask(common_valid.astype("uint8") * 255, window=window)
                for index, description in enumerate(descriptions, 1):
                    target.set_band_description(index, description)
                target.update_tags(
                    normalization_method="NONFINITE_TO_DECLARED_NODATA",
                    normalization_version="1",
                    source_sha256=source_checksum,
                )
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)

    normalized_nan = normalized_infinity = valid_pixels = 0
    with rasterio.open(output) as dataset:
        for _, window in dataset.block_windows(1):
            arrays = dataset.read(window=window)
            normalized_nan += int(np.isnan(arrays).sum())
            normalized_infinity += int(np.isinf(arrays).sum())
            valid = np.all(np.isfinite(arrays) & (arrays != dataset.nodata), axis=0)
            valid_pixels += int(valid.sum())
        if normalized_nan or normalized_infinity:
            raise ValueError(f"normalized QC reference retains non-finite values: {output}")
        return {
            "source_path": str(source),
            "source_sha256": source_checksum,
            "normalized_path": str(output),
            "normalized_sha256": file_sha256(output),
            "source_nodata": original_source_nodata,
            "source_nan_count": source_nan,
            "source_infinity_count": source_infinity,
            "source_declared_nodata_count": source_nodata,
            "source_inconsistent_mask_pixel_count": inconsistent_mask_pixels,
            "normalized_nodata_count": normalized_nodata,
            "normalized_nan_count": normalized_nan,
            "normalized_infinity_count": normalized_infinity,
            "valid_pixel_count": valid_pixels,
            "normalization_method": "NONFINITE_TO_DECLARED_NODATA",
            "normalization_version": "1",
        }


def _reference_value_counts(path: Path) -> dict[str, Any]:
    import numpy as np
    import rasterio

    nan_count = infinity_count = nodata_count = valid_pixel_count = 0
    with rasterio.open(path) as dataset:
        for _, window in dataset.block_windows(1):
            arrays = dataset.read(window=window)
            finite = np.isfinite(arrays)
            nan_count += int(np.isnan(arrays).sum())
            infinity_count += int(np.isinf(arrays).sum())
            valid = finite
            if dataset.nodata is not None:
                nodata_count += int((arrays == dataset.nodata).sum())
                valid &= arrays != dataset.nodata
            valid_pixel_count += int(np.all(valid, axis=0).sum())
        return {
            "nodata": dataset.nodata,
            "nan_count": nan_count,
            "infinity_count": infinity_count,
            "declared_nodata_count": nodata_count,
            "valid_pixel_count": valid_pixel_count,
        }


def _prepare_reference_rasters(source_directory: Path, paths: ReviewPaths) -> dict[str, Any]:
    """Normalize available raw Drive references without modifying their source copies."""
    source_directory = source_directory.resolve()
    paths.reference_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for key, filename in REFERENCE_FILES.items():
        source = source_directory / filename
        if not source.is_file():
            continue
        output = paths.reference_dir / filename
        existing_source = None
        if output.is_file():
            import rasterio

            with rasterio.open(output) as dataset:
                existing_source = dataset.tags().get("source_sha256")
        source_checksum = file_sha256(source)
        if existing_source == source_checksum:
            report[key] = {
                "status": "SKIPPED_EXISTING_NORMALIZED",
                "source_path": str(source),
                "source_sha256": source_checksum,
                "source_counts": _reference_value_counts(source),
                "normalized_path": str(output),
                "normalized_sha256": file_sha256(output),
                "normalized_counts": _reference_value_counts(output),
            }
            continue
        report[key] = {"status": "NORMALIZED", **_normalize_reference_raster(source, output)}
    manifest = paths.reference_dir / "normalization_manifest.json"
    manifest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"manifest": str(manifest), "items": report}


def _reference_observation_labels(paths: ReviewPaths) -> dict[str, str]:
    """Read exact source dates/baselines from the non-scientific QC export manifest."""
    manifest_path = paths.qgis_dir.parent / "qc_reference_exports_manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels: dict[str, str] = {}
    for key, item in (manifest.get("items") or {}).items():
        source = (item.get("source_metadata") or {}).get("source_metadata") or {}
        timestamp = source.get("system:time_start")
        if timestamp is not None:
            observation_date = datetime.fromtimestamp(float(timestamp) / 1000, tz=UTC).date().isoformat()
            labels[key] = f"Source scene {observation_date}"
            continue
        published_period = source.get("period")
        if published_period:
            labels[key] = f"Published baseline {published_period}"
            continue
        period = (item.get("specification") or {}).get("period") or []
        if len(period) == 2:
            labels[key] = f"Composite query period {period[0]} through {period[1]}"
    return labels


def _union(frame: Any) -> Any:
    from shapely.ops import unary_union

    return unary_union(frame.geometry.tolist())


def validate_generated_artifacts(lake: LakeDefinition, paths: ReviewPaths) -> dict[str, Any]:
    import geopandas as gpd

    required = {
        "boundary": paths.boundary,
        "metadata": paths.metadata,
        "uncertainty": paths.uncertainty,
        "fused_boundary_evidence": paths.fused,
        "full_manifest": paths.manifest,
        "pilot_boundary": paths.pilot_boundary,
        "component_statistics": paths.qc_dir / "manzala_boundary_components.csv",
        "qc_metrics": paths.qc_dir / "manzala_boundary_qc_metrics.csv",
        "qc_summary": paths.qc_dir / "manzala_boundary_qc_summary.md",
        "review_template": paths.qc_dir / "reviewed_qc.template.json",
    }
    missing = [name for name, path in required.items() if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise ValueError(f"generated boundary artifacts are missing or empty: {missing}")
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    if metadata.get("geometry_status") != "GENERATED":
        raise ValueError(f"unexpected geometry status: {metadata.get('geometry_status')}")
    if metadata.get("visual_qc_status") != "PENDING":
        raise ValueError("visual QC status changed before human review")
    if metadata.get("approval_status") != "PROVISIONAL_PENDING_REVIEW":
        raise ValueError("boundary approval status changed before human review")
    if [metadata.get("baseline_start"), metadata.get("baseline_end")] != ["2017-01-01", "2025-12-31"]:
        raise ValueError("full boundary metadata baseline is incorrect")

    frame = gpd.read_file(paths.boundary)
    if frame.empty or frame.geometry.isna().any() or frame.geometry.is_empty.any():
        raise ValueError("full boundary contains a missing or empty geometry")
    if not frame.geometry.is_valid.all():
        raise ValueError("full boundary contains invalid geometry")
    geometry = _union(frame)
    if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError(f"unexpected full boundary geometry type: {geometry.geom_type}")
    checksum = geometry_sha256(geometry)
    if checksum != EXPECTED_GEOMETRY_CHECKSUM or checksum != metadata.get("geometry_checksum"):
        raise ValueError(f"generated geometry checksum changed: {checksum}")
    area_km2 = float(frame.to_crs("EPSG:32636").geometry.area.sum() / 1_000_000)
    if not math.isfinite(area_km2) or not math.isclose(area_km2, EXPECTED_AREA_KM2, abs_tol=1e-6):
        raise ValueError(f"generated boundary area changed: {area_km2}")

    projected = frame.to_crs("EPSG:32636")
    projected_geometry = _union(projected)
    parts = _polygon_parts(projected_geometry)
    zero_area = sum(part.area <= 0 for part in parts)
    if zero_area:
        raise ValueError("generated boundary contains zero-area components")
    hole_count = sum(len(part.interiors) for part in parts)
    from shapely.geometry import Polygon

    hole_area_km2 = sum(Polygon(ring).area for part in parts for ring in part.interiors) / 1_000_000
    main = max(parts, key=lambda item: item.area)
    distances = [float(part.distance(main)) for part in parts if part is not main]
    return {
        "files": {
            name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}
            for name, path in required.items()
        },
        "geometry": {
            "feature_count": int(len(frame)),
            "geometry_type": geometry.geom_type,
            "crs": frame.crs.to_string() if frame.crs else None,
            "nonempty": not geometry.is_empty,
            "valid": bool(geometry.is_valid),
            "null_geometry_count": int(frame.geometry.isna().sum()),
            "empty_geometry_count": int(frame.geometry.is_empty.sum()),
            "self_intersections_or_invalid_rings": 0,
            "component_count": len(parts),
            "zero_area_component_count": zero_area,
            "internal_hole_count": hole_count,
            "internal_hole_area_km2": hole_area_km2,
            "area_km2": area_km2,
            "bounds_wgs84": list(geometry.bounds),
            "geometry_checksum": checksum,
            "detached_component_distance_to_main_m": distances,
            "sea_suez_damietta_screening": "REQUIRES_HUMAN_REFERENCE_IMAGERY_REVIEW",
        },
        "metadata": metadata,
    }


def raster_evidence_statistics(lake: LakeDefinition, paths: ReviewPaths) -> dict[str, Any]:
    import numpy as np
    import rasterio

    export_config = dict(lake.geometry.boundary_generation["export"])
    contract = _raster_contract(
        paths.fused,
        lake,
        export_config,
        allow_nonfinite=False,
        require_dataset_mask=True,
    )
    band_stats: dict[str, Any] = {}
    masks = []
    with rasterio.open(paths.fused) as dataset:
        for index, name in enumerate(BOUNDARY_BANDS, 1):
            array = dataset.read(index)
            valid = np.isfinite(array)
            if dataset.nodata is not None:
                valid &= array != dataset.nodata
            masks.append(valid)
            values = array[valid]
            unique = np.unique(values)
            band_stats[name] = {
                "width": dataset.width,
                "height": dataset.height,
                "crs": dataset.crs.to_string(),
                "resolution": list(dataset.res),
                "dtype": dataset.dtypes[index - 1],
                "nodata": dataset.nodata,
                "valid_finite_pixel_count": int(valid.sum()),
                "nodata_pixel_count": int((array == dataset.nodata).sum()),
                "nan_count": int(np.isnan(array).sum()),
                "positive_infinity_count": int(np.isposinf(array).sum()),
                "negative_infinity_count": int(np.isneginf(array).sum()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "percentiles": {
                    str(percentile): float(np.percentile(values, percentile))
                    for percentile in (1, 5, 25, 50, 75, 95, 99)
                },
                "unique_values": [float(value) for value in unique] if len(unique) <= 32 else None,
            }
        common_masks = all(np.array_equal(masks[0], mask) for mask in masks[1:])
    if not common_masks:
        raise ValueError("full fused-evidence bands do not share the same valid mask")
    return {"contract": contract, "bands": band_stats, "common_valid_mask": common_masks}


def compare_pilot_and_full(paths: ReviewPaths) -> tuple[dict[str, Any], dict[str, Any]]:
    import geopandas as gpd
    import numpy as np
    from shapely.geometry import Point

    pilot = _union(gpd.read_file(paths.pilot_boundary).to_crs("EPSG:32636"))
    full = _union(gpd.read_file(paths.boundary).to_crs("EPSG:32636"))
    common = pilot.intersection(full)
    pilot_only = pilot.difference(full)
    full_only = full.difference(pilot)
    union = pilot.union(full)
    symmetric = pilot.symmetric_difference(full)

    def boundary_vertices(geometry: Any, maximum: int = 5000) -> list[Point]:
        coordinates = []
        for part in _polygon_parts(geometry):
            coordinates.extend(part.exterior.coords)
        if len(coordinates) > maximum:
            indexes = np.linspace(0, len(coordinates) - 1, maximum, dtype=int)
            coordinates = [coordinates[index] for index in indexes]
        return [Point(coordinate) for coordinate in coordinates]

    distances = [point.distance(full.boundary) for point in boundary_vertices(pilot)]
    distances.extend(point.distance(pilot.boundary) for point in boundary_vertices(full))
    distance_array = np.asarray(distances)
    pilot_area = pilot.area / 1_000_000
    full_area = full.area / 1_000_000
    metrics = {
        "pilot_area_km2": pilot_area,
        "full_area_km2": full_area,
        "absolute_area_difference_km2": abs(full_area - pilot_area),
        "relative_difference_from_pilot_percent": abs(full_area - pilot_area) / pilot_area * 100,
        "intersection_area_km2": common.area / 1_000_000,
        "union_area_km2": union.area / 1_000_000,
        "symmetric_difference_area_km2": symmetric.area / 1_000_000,
        "jaccard_similarity": common.area / union.area,
        "pilot_only_area_km2": pilot_only.area / 1_000_000,
        "full_only_area_km2": full_only.area / 1_000_000,
        "centroid_displacement_m": pilot.centroid.distance(full.centroid),
        "boundary_hausdorff_distance_m": pilot.boundary.hausdorff_distance(full.boundary),
        "boundary_distance_m": {
            "minimum": float(distance_array.min()),
            "median": float(np.percentile(distance_array, 50)),
            "p90": float(np.percentile(distance_array, 90)),
            "p95": float(np.percentile(distance_array, 95)),
            "maximum": float(distance_array.max()),
            "sample_count": int(len(distance_array)),
        },
        "interpretation_guardrail": (
            "The pilot covered a limited period and is not a registration candidate; the area difference must not "
            "be interpreted automatically as ecological expansion."
        ),
    }
    return metrics, {"common": common, "pilot_only": pilot_only, "full_only": full_only}


def component_review(
    lake: LakeDefinition, paths: ReviewPaths
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], Any]:
    """Recreate configured local filtering solely to expose retained/excluded review evidence."""
    import geopandas as gpd
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from rasterio.features import shapes
    from scipy.ndimage import binary_erosion
    from shapely import make_valid
    from shapely.geometry import Point, Polygon, shape
    from shapely.ops import unary_union

    params = lake.geometry.generation_parameters
    with rasterio.open(paths.fused) as dataset:
        values = dataset.read(1)
        valid = np.isfinite(values) & (values != dataset.nodata)
        candidate = valid & (values == 1)
        affine = dataset.transform
        raster_crs = dataset.crs
        resolution = max(abs(affine.a), abs(affine.e))
    radius = max(1, int(math.ceil(float(params["bridge_break_radius_m"]) / resolution)))
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    core = binary_erosion(candidate, structure=(xx * xx + yy * yy) <= radius * radius, border_value=0)

    def polygons(mask: Any) -> list[Any]:
        return [
            part
            for geometry, value in shapes(mask.astype("uint8"), mask=mask, transform=affine)
            if int(value) == 1
            for part in _polygon_parts(make_valid(shape(geometry)))
        ]

    core_parts = polygons(core)
    seed_xy = Transformer.from_crs("EPSG:4326", raster_crs, always_xy=True).transform(*lake.geometry.seed_point)
    seeded = [part for part in core_parts if part.intersects(Point(*seed_xy))]
    if not seeded:
        raise ValueError("configured seed does not intersect the component-review morphology core")
    domain = max(seeded, key=lambda item: item.area).buffer(float(params["shoreline_restore_buffer_m"]))
    raw = polygons(candidate)
    clipped = [
        part
        for candidate_part in raw
        for part in _polygon_parts(make_valid(candidate_part.intersection(domain)))
        if not part.is_empty and part.area > 0
    ]
    minimum_area = float(params["minimum_component_area_km2"]) * 1_000_000
    retained = [part for part in clipped if part.area >= minimum_area]
    excluded = [part for part in clipped if part.area < minimum_area]
    dissolved = make_valid(unary_union(retained))
    final = _union(gpd.read_file(paths.boundary).to_crs(raster_crs))
    if dissolved.symmetric_difference(final).area / 1_000_000 > 1e-9:
        raise ValueError("QC component reconstruction does not equal the generated boundary")

    main = max(retained, key=lambda item: item.area)
    to_wgs84 = Transformer.from_crs(raster_crs, "EPSG:4326", always_xy=True)

    def rows(parts: list[Any], *, retained_flag: bool) -> list[dict[str, Any]]:
        ordered = sorted(parts, key=lambda item: item.area, reverse=True)
        result = []
        for index, part in enumerate(ordered, 1):
            lon, lat = to_wgs84.transform(part.centroid.x, part.centroid.y)
            distance = 0.0 if part.equals(main) else part.distance(main)
            result.append(
                {
                    "component_id": index,
                    "area_km2": part.area / 1_000_000,
                    "centroid_lon": lon,
                    "centroid_lat": lat,
                    "relationship_to_main_lake": "MAIN_COMPONENT" if part.equals(main) else "DISCONNECTED",
                    "distance_to_main_m": distance,
                    "hole_count": len(part.interiors),
                    "hole_area_km2": sum(Polygon(ring).area for ring in part.interiors) / 1_000_000,
                    "review_flag": "STANDARD" if part.equals(main) else "HUMAN_REVIEW_REQUIRED",
                    "retained": retained_flag,
                }
            )
        return result

    retained_rows = rows(retained, retained_flag=True)
    excluded_rows = rows(excluded[:], retained_flag=False)[:25]
    summary = {
        "raw_polygon_count": len(raw),
        "polygons_before_filtering": len(clipped),
        "polygons_after_minimum_area_filtering": len(retained),
        "excluded_component_count": len(excluded),
        "excluded_component_area_km2": sum(part.area for part in excluded) / 1_000_000,
        "polygons_after_dissolve": len(_polygon_parts(dissolved)),
        "final_feature_count": 1,
        "internal_hole_count": sum(len(part.interiors) for part in _polygon_parts(dissolved)),
        "total_hole_area_km2": sum(Polygon(ring).area for part in _polygon_parts(dissolved) for ring in part.interiors)
        / 1_000_000,
        "smallest_retained_component_km2": min(part.area for part in retained) / 1_000_000,
        "largest_retained_component_km2": max(part.area for part in retained) / 1_000_000,
    }
    return (
        summary,
        {"retained": retained_rows, "largest_excluded": excluded_rows},
        {
            "retained": retained,
            "excluded": excluded,
            "crs": str(raster_crs),
        },
    )


def _figure_setup(title: str, source: str, period: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(12, 8), constrained_layout=False)
    figure.subplots_adjust(bottom=0.18, top=0.9)
    axis.set_title(title, fontsize=14, fontweight="bold")
    figure.text(
        0.01,
        0.07,
        f"Source: {source} | Observation/baseline: {period} | Boundary: {BOUNDARY_VERSION} | "
        "Status: GENERATED / PENDING HUMAN QC | Scale: 30 m evidence grid",
        fontsize=8,
    )
    figure.text(0.01, 0.025, DISCLOSURE, fontsize=8, color="#8b1e1e", fontweight="bold")
    axis.grid(True, alpha=0.25)
    axis.set_xlabel("Easting (m), EPSG:32636")
    axis.set_ylabel("Northing (m), EPSG:32636")
    return figure, axis


def _map_decorations(axis: Any, bounds: tuple[float, float, float, float], *, scale_km: int = 10) -> None:
    minx, miny, maxx, maxy = bounds
    x = minx + (maxx - minx) * 0.06
    y = miny + (maxy - miny) * 0.07
    axis.plot([x, x + scale_km * 1000], [y, y], color="black", linewidth=3)
    axis.text(x + scale_km * 500, y + (maxy - miny) * 0.018, f"{scale_km} km", ha="center", fontsize=8)
    axis.annotate(
        "N",
        xy=(maxx - (maxx - minx) * 0.06, maxy - (maxy - miny) * 0.05),
        xytext=(maxx - (maxx - minx) * 0.06, maxy - (maxy - miny) * 0.16),
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.5},
        ha="center",
        fontsize=10,
        fontweight="bold",
    )


def _raster_data(paths: ReviewPaths, band: int) -> tuple[Any, tuple[float, float, float, float]]:
    import numpy as np
    import rasterio

    with rasterio.open(paths.fused) as dataset:
        array = dataset.read(band)
        valid = np.isfinite(array) & (array != dataset.nodata)
        masked = np.ma.masked_where(~valid, array)
        image_extent = (dataset.bounds.left, dataset.bounds.right, dataset.bounds.bottom, dataset.bounds.top)
    return masked, image_extent


def _plot_boundary(axis: Any, full_projected: Any, *, color: str = "#ff2d2d", linewidth: float = 1.2) -> None:
    import geopandas as gpd

    gpd.GeoSeries([full_projected], crs="EPSG:32636").boundary.plot(ax=axis, color=color, linewidth=linewidth)


def _save_figure(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(figure)


def _plot_evidence(
    paths: ReviewPaths,
    full_projected: Any,
    *,
    band: int,
    title: str,
    source: str,
    period: str,
    output: Path,
    cmap: str,
    bounds: tuple[float, float, float, float] | None = None,
) -> None:
    from matplotlib.lines import Line2D

    array, raster_extent = _raster_data(paths, band)
    figure, axis = _figure_setup(title, source, period)
    image = axis.imshow(array, extent=raster_extent, origin="upper", cmap=cmap, interpolation="nearest")
    _plot_boundary(axis, full_projected)
    display_bounds = bounds or (raster_extent[0], raster_extent[2], raster_extent[1], raster_extent[3])
    axis.set_xlim(display_bounds[0], display_bounds[2])
    axis.set_ylim(display_bounds[1], display_bounds[3])
    _map_decorations(axis, display_bounds)
    figure.colorbar(image, ax=axis, shrink=0.75, label=BOUNDARY_BANDS[band - 1])
    axis.legend(handles=[Line2D([0], [0], color="#ff2d2d", label="Full provisional boundary")])
    _save_figure(figure, output)


def _plot_missing_reference(
    full_projected: Any,
    *,
    title: str,
    source: str,
    period: str,
    output: Path,
) -> None:
    from matplotlib.lines import Line2D

    figure, axis = _figure_setup(title, source, period)
    _plot_boundary(axis, full_projected)
    bounds = full_projected.bounds
    padding = 2500
    display = (bounds[0] - padding, bounds[1] - padding, bounds[2] + padding, bounds[3] + padding)
    axis.set_xlim(display[0], display[2])
    axis.set_ylim(display[1], display[3])
    _map_decorations(axis, display)
    axis.text(
        0.5,
        0.5,
        "REFERENCE RASTER NOT LOCALLY AVAILABLE\n"
        "No imagery has been simulated.\n"
        "Supply the georeferenced source raster before review.",
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=13,
        color="#8b1e1e",
        bbox={"facecolor": "white", "edgecolor": "#8b1e1e", "alpha": 0.95, "pad": 12},
    )
    axis.legend(handles=[Line2D([0], [0], color="#ff2d2d", label="Full provisional boundary")])
    _save_figure(figure, output)


def _plot_reference_if_available(
    reference: Path,
    full_projected: Any,
    *,
    title: str,
    source: str,
    period: str,
    output: Path,
) -> str:
    if not reference.is_file():
        _plot_missing_reference(full_projected, title=title, source=source, period=period, output=output)
        return "REFERENCE_RASTER_REQUIRED"
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.plot import plotting_extent

    with rasterio.open(reference) as dataset:
        data = dataset.read()
        extent = plotting_extent(dataset)
        reference_crs = dataset.crs
        nodata = dataset.nodata
    figure, axis = _figure_setup(title, source, period)
    if data.shape[0] >= 3:
        rgb = np.moveaxis(data[:3], 0, -1).astype("float32")
        finite = np.isfinite(rgb)
        if nodata is not None:
            finite &= rgb != nodata
        valid_values = rgb[finite]
        low, high = np.percentile(valid_values, (2, 98)) if valid_values.size else (0, 1)
        rgb = np.clip((rgb - low) / max(high - low, 1e-9), 0, 1)
        rgb[~np.all(finite, axis=2)] = 1
        axis.imshow(rgb, extent=extent, origin="upper")
    else:
        array = data[0]
        valid = np.isfinite(array) & ((array != nodata) if nodata is not None else True)
        axis.imshow(np.ma.masked_where(~valid, array), extent=extent, origin="upper", cmap="gray")
    overlay = gpd.GeoSeries([full_projected], crs="EPSG:32636").to_crs(reference_crs)
    overlay.boundary.plot(ax=axis, color="#ff2d2d", linewidth=1.2)
    bounds = tuple(overlay.total_bounds)
    _map_decorations(axis, bounds)
    _save_figure(figure, output)
    return "GENERATED_FROM_REFERENCE_RASTER"


def _write_difference_layer(path: Path, comparison_geometries: dict[str, Any]) -> None:
    import geopandas as gpd

    path.unlink(missing_ok=True)
    for index, (name, geometry) in enumerate(comparison_geometries.items()):
        frame = gpd.GeoDataFrame([{"class": name}], geometry=[geometry], crs="EPSG:32636")
        frame.to_file(path, layer=name, driver="GPKG", mode="w" if index == 0 else "a")


def _write_single_band(source: Path, output: Path, band: int, description: str) -> None:
    import numpy as np
    import rasterio

    with rasterio.open(source) as dataset:
        array = dataset.read(band)
        profile = dataset.profile.copy()
        profile.update(driver="GTiff", count=1, dtype=dataset.dtypes[band - 1], compress="DEFLATE")
        profile.pop("blockxsize", None) if not profile.get("tiled") else None
        profile.pop("blockysize", None) if not profile.get("tiled") else None
        mask = np.isfinite(array) & (array != dataset.nodata)
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output, "w", **profile) as target:
            target.write(array, 1)
            target.write_mask(mask.astype("uint8") * 255)
            target.set_band_description(1, description)


def _portable_symlink(source: Path, destination: Path) -> None:
    destination.unlink(missing_ok=True)
    destination.symlink_to(os.path.relpath(source, destination.parent))


def _write_qgis_package(
    paths: ReviewPaths,
    comparison_geometries: dict[str, Any],
    reference_status: dict[str, str],
) -> dict[str, str]:
    paths.qgis_dir.mkdir(parents=True, exist_ok=True)
    _portable_symlink(paths.boundary, paths.qgis_dir / "full_provisional_boundary.gpkg")
    _portable_symlink(paths.pilot_boundary, paths.qgis_dir / "pilot_boundary_not_for_registration.gpkg")
    _portable_symlink(paths.fused, paths.qgis_dir / "fused_boundary_evidence.tif")
    _write_single_band(paths.fused, paths.qgis_dir / "candidate.tif", 1, "candidate")
    _write_single_band(paths.fused, paths.qgis_dir / "boundary_uncertainty.tif", 2, "boundary_uncertainty")
    _write_single_band(paths.fused, paths.qgis_dir / "source_vote_fraction.tif", 3, "source_vote_fraction")
    difference = paths.qgis_dir / "pilot_full_difference.gpkg"
    _write_difference_layer(difference, comparison_geometries)
    reference_rasters: dict[str, str] = {}
    for key, filename in REFERENCE_FILES.items():
        if reference_status.get(key) != "GENERATED_FROM_REFERENCE_RASTER":
            continue
        source = paths.reference_dir / filename
        destination = paths.qgis_dir / filename
        _portable_symlink(source, destination)
        reference_rasters[key] = str(destination)
    (paths.qgis_dir / "reference_raster_status.json").write_text(
        json.dumps(reference_status, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (paths.qgis_dir / "candidate.qml").write_text(
        "<!DOCTYPE qgis><qgis version=\"3\"><pipe>"
        "<rasterrenderer type=\"paletted\" band=\"1\" opacity=\"1\"/>"
        "</pipe></qgis>\n",
        encoding="utf-8",
    )
    (paths.qgis_dir / "README.md").write_text(
        "# Lake Manzala boundary QGIS review\n\n"
        "Open the full and pilot GeoPackages, the three evidence rasters, and `pilot_full_difference.gpkg`. "
        "Raster band zero is valid; nodata is -9999. The boundary is provisional and pending human QC.\n\n"
        "External reference imagery is not bundled unless listed as generated in `reference_raster_status.json`. "
        "Validated reference rasters are linked here without duplicating the source files. "
        "Use only georeferenced, date-attributed Sentinel-1, Sentinel-2, Landsat, and JRC inputs.\n",
        encoding="utf-8",
    )
    return {
        "directory": str(paths.qgis_dir),
        "difference_layer": str(difference),
        "candidate_raster": str(paths.qgis_dir / "candidate.tif"),
        "uncertainty_raster": str(paths.qgis_dir / "boundary_uncertainty.tif"),
        "vote_fraction_raster": str(paths.qgis_dir / "source_vote_fraction.tif"),
        "reference_rasters": reference_rasters,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _review_template(paths: ReviewPaths) -> Path:
    path = paths.qc_dir / "reviewed_qc.template.json"
    path.write_text(
        json.dumps(
            {
                "boundary_version": BOUNDARY_VERSION,
                "geometry_checksum": EXPECTED_GEOMETRY_CHECKSUM,
                "reviewer": None,
                "review_date": None,
                "decision": "PENDING",
                "accepted_for_whole_lake_mvp": False,
                "requires_regeneration": False,
                "issues": [],
                "comments": None,
                "reviewed_figures": [],
                "review_scope": "PROVISIONAL_WHOLE_LAKE_MONITORING_ONLY",
                "not_approved_for": [
                    "official legal boundary",
                    "official lake area",
                    "administrative decisions",
                    "final ecological zoning",
                    "causal analysis",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _scientific_checklist(paths: ReviewPaths) -> Path:
    path = paths.qc_dir / "manzala_boundary_scientific_review_checklist.md"
    path.write_text(
        """# Lake Manzala provisional-boundary scientific review checklist

Record each item as PASS, ISSUE, or NOT ASSESSABLE and cite the reviewed figure.

## A. Northern margin
- [ ] Open Mediterranean water is not included.
- [ ] Lake–sea connections are represented consistently with monitoring purpose.
- [ ] Outlet/inlet channels are not extended beyond the provisional monitoring purpose.

## B. Eastern margin
- [ ] No Suez Canal water is included.
- [ ] Unrelated ponds or aquaculture areas are excluded.
- [ ] Narrow lake connections supported by evidence are preserved.

## C. Western margin
- [ ] The edge agrees with long-term water evidence.
- [ ] Disconnected drainage/aquaculture areas are not included incorrectly.

## D. Southern margin
- [ ] Drain-entry water bodies are not included unintentionally.
- [ ] Marsh/wetland inclusion is consistent.
- [ ] Temporary inundation or reclaimed areas do not dominate the envelope.

## E. Internal structure
- [ ] Major islands are preserved.
- [ ] Artificial divisions are treated consistently.
- [ ] Internal non-water areas remain holes where appropriate.
- [ ] Narrow bridges are not morphology artifacts.

## F. Uncertainty
- [ ] High uncertainty is concentrated at explainable dynamic margins.
- [ ] No unexplained central high-uncertainty region exists.
- [ ] Source disagreements are scientifically explainable.
""",
        encoding="utf-8",
    )
    return path


def _database_state(database: Path) -> dict[str, Any]:
    with sqlite3.connect(database) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'lake%' ORDER BY name"
            )
        ]
        counts = {table: int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]) for table in tables}
        return {
            "checksum": file_sha256(database),
            "integrity_check": connection.execute("PRAGMA integrity_check").fetchone()[0],
            "quick_check": connection.execute("PRAGMA quick_check").fetchone()[0],
            "foreign_key_violations": len(connection.execute("PRAGMA foreign_key_check").fetchall()),
            "lake_table_counts": counts,
        }


def build_human_review_package(
    lake: LakeDefinition,
    *,
    reference_directory: Path | None = None,
) -> dict[str, Any]:
    import geopandas as gpd
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from pyproj import Transformer
    from shapely.geometry import box
    from shapely.ops import transform

    paths = review_paths(lake)
    reference_source = reference_directory
    if reference_source is None:
        reference_source = paths.root / "data" / "lakes" / lake.lake_id / "boundary_generation" / "reference_rasters"
    if not reference_source.is_absolute():
        reference_source = paths.root / reference_source
    reference_normalization = (
        _prepare_reference_rasters(reference_source, paths) if reference_source.is_dir() else None
    )
    reference_labels = _reference_observation_labels(paths)
    database = paths.root / "data" / "inwo_observatory.sqlite"
    database_before = _database_state(database)
    artifacts = validate_generated_artifacts(lake, paths)
    raster = raster_evidence_statistics(lake, paths)
    comparison, comparison_geometries = compare_pilot_and_full(paths)
    components, component_rows, component_geometries = component_review(lake, paths)
    full_projected = _union(gpd.read_file(paths.boundary).to_crs("EPSG:32636"))
    pilot_projected = _union(gpd.read_file(paths.pilot_boundary).to_crs("EPSG:32636"))
    paths.figure_dir.mkdir(parents=True, exist_ok=True)
    paths.reference_dir.mkdir(parents=True, exist_ok=True)

    figures: list[dict[str, Any]] = []

    def record(number: int, filename: str, title: str, source: str, status: str) -> Path:
        output = paths.figure_dir / f"{number:02d}_{filename}.png"
        figures.append({"number": number, "title": title, "source": source, "path": str(output), "status": status})
        return output

    # 1: acquisition AOI
    title = "Full acquisition AOI and provisional monitoring boundary"
    output = record(1, "full_acquisition_aoi", title, "Configured QUERY_AOI_ONLY", "GENERATED_FROM_CONFIG")
    figure, axis = _figure_setup(title, "Configured QUERY_AOI_ONLY", "Current configuration")
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)
    aoi = transform(transformer.transform, box(*lake.geometry.query_aoi_bbox)).buffer(lake.geometry.query_aoi_buffer_m)
    gpd.GeoSeries([aoi], crs="EPSG:32636").boundary.plot(ax=axis, color="#315efb", linewidth=1.5)
    _plot_boundary(axis, full_projected)
    bounds = aoi.bounds
    axis.set_xlim(bounds[0], bounds[2])
    axis.set_ylim(bounds[1], bounds[3])
    _map_decorations(axis, bounds)
    axis.legend(
        handles=[
            Line2D([0], [0], color="#315efb", label="Acquisition AOI — query only"),
            Line2D([0], [0], color="#ff2d2d", label="Full provisional boundary"),
        ]
    )
    _save_figure(figure, output)

    references = [
        (
            2,
            "sentinel2_true_colour",
            "Boundary over Sentinel-2 true colour",
            "sentinel2",
            "COPERNICUS/S2_SR_HARMONIZED",
            "Recent valid scene",
        ),
        (3, "sentinel1", "Boundary over Sentinel-1", "sentinel1", "COPERNICUS/S1_GRD", "Recent valid scene"),
        (
            4,
            "jrc_occurrence",
            "Boundary over JRC Global Surface Water occurrence",
            "jrc",
            "JRC/GSW1_4/GlobalSurfaceWater",
            "Published long-term occurrence",
        ),
        (
            5,
            "landsat_historical",
            "Boundary over Landsat historical imagery",
            "landsat",
            "Landsat Collection 2 Level 2",
            "Historical reference date required",
        ),
    ]
    reference_status: dict[str, str] = {}
    for number, filename, title, key, source, period in references:
        period = reference_labels.get(key, period)
        output = paths.figure_dir / f"{number:02d}_{filename}.png"
        status = _plot_reference_if_available(
            paths.reference_dir / REFERENCE_FILES[key],
            full_projected,
            title=title,
            source=source,
            period=period,
            output=output,
        )
        reference_status[key] = status
        figures.append({"number": number, "title": title, "source": source, "path": str(output), "status": status})

    _plot_evidence(
        paths,
        full_projected,
        band=2,
        title="Boundary uncertainty map",
        source="Full fused boundary evidence: boundary_uncertainty",
        period="2017-01-01 to 2025-12-31",
        output=record(
            6,
            "boundary_uncertainty",
            "Boundary uncertainty map",
            "Fused evidence band 2",
            "GENERATED_FROM_LOCAL_ARTIFACT",
        ),
        cmap="magma",
    )
    _plot_evidence(
        paths,
        full_projected,
        band=3,
        title="Source vote-fraction map",
        source="Full fused boundary evidence: source_vote_fraction",
        period="2017-01-01 to 2025-12-31",
        output=record(
            7,
            "source_vote_fraction",
            "Source vote-fraction map",
            "Fused evidence band 3",
            "GENERATED_FROM_LOCAL_ARTIFACT",
        ),
        cmap="viridis",
    )
    _plot_evidence(
        paths,
        full_projected,
        band=1,
        title="Candidate mask",
        source="Full fused boundary evidence: candidate",
        period="2017-01-01 to 2025-12-31",
        output=record(8, "candidate_mask", "Candidate mask", "Fused evidence band 1", "GENERATED_FROM_LOCAL_ARTIFACT"),
        cmap="Blues",
    )

    minx, miny, maxx, maxy = full_projected.bounds
    width, height = maxx - minx, maxy - miny
    details = [
        (
            9,
            "western_detail",
            "Western Lake Manzala detail",
            (minx - 1500, miny - 1500, minx + width * 0.43, maxy + 1500),
        ),
        (
            10,
            "central_detail",
            "Central Lake Manzala detail",
            (minx + width * 0.27, miny - 1500, minx + width * 0.74, maxy + 1500),
        ),
        (
            11,
            "eastern_detail",
            "Eastern Lake Manzala detail",
            (minx + width * 0.58, miny - 1500, maxx + 1500, maxy + 1500),
        ),
        (
            12,
            "northern_margin",
            "Northern Mediterranean connection margin",
            (minx - 1500, miny + height * 0.62, maxx + 1500, maxy + 1500),
        ),
        (
            13,
            "southern_margin",
            "Southern and southeastern margin",
            (minx + width * 0.2, miny - 1500, maxx + 1500, miny + height * 0.48),
        ),
        (
            14,
            "aquaculture_screening",
            "Potential external aquaculture confusion — screening view",
            (minx - 1500, miny - 1500, maxx + 1500, maxy + 1500),
        ),
    ]
    for number, filename, title, bounds in details:
        _plot_evidence(
            paths,
            full_projected,
            band=3,
            title=title,
            source="Full source-vote evidence; no aquaculture class asserted",
            period="2017-01-01 to 2025-12-31",
            output=record(number, filename, title, "Fused evidence band 3", "GENERATED_FROM_LOCAL_ARTIFACT"),
            cmap="viridis",
            bounds=bounds,
        )

    # 15: disconnected retained components
    title = "Disconnected retained-component map"
    output = record(
        15,
        "disconnected_components",
        title,
        "Locally reconstructed configured component filter",
        "GENERATED_FROM_LOCAL_ARTIFACT",
    )
    figure, axis = _figure_setup(title, "Configured local component filter", "2017-01-01 to 2025-12-31")
    retained_series = gpd.GeoSeries(component_geometries["retained"], crs=component_geometries["crs"])
    retained_series.plot(ax=axis, color="#2ca25f", alpha=0.75)
    for component_id, geometry in enumerate(retained_series, 1):
        axis.text(geometry.centroid.x, geometry.centroid.y, str(component_id), fontsize=8, fontweight="bold")
    _plot_boundary(axis, full_projected)
    bounds = full_projected.bounds
    axis.set_xlim(bounds[0] - 1500, bounds[2] + 1500)
    axis.set_ylim(bounds[1] - 1500, bounds[3] + 1500)
    _map_decorations(axis, (bounds[0] - 1500, bounds[1] - 1500, bounds[2] + 1500, bounds[3] + 1500))
    _save_figure(figure, output)

    # 16: included/excluded components
    title = "Included versus excluded component map"
    output = record(
        16, "included_excluded_components", title, "Configured minimum-area filter", "GENERATED_FROM_LOCAL_ARTIFACT"
    )
    figure, axis = _figure_setup(title, "Configured minimum-area filter", "2017-01-01 to 2025-12-31")
    gpd.GeoSeries(component_geometries["excluded"], crs=component_geometries["crs"]).plot(
        ax=axis, color="#f39c12", alpha=0.65
    )
    gpd.GeoSeries(component_geometries["retained"], crs=component_geometries["crs"]).plot(
        ax=axis, color="#2ca25f", alpha=0.65
    )
    _plot_boundary(axis, full_projected)
    bounds = full_projected.bounds
    axis.set_xlim(bounds[0] - 1500, bounds[2] + 1500)
    axis.set_ylim(bounds[1] - 1500, bounds[3] + 1500)
    _map_decorations(axis, (bounds[0] - 1500, bounds[1] - 1500, bounds[2] + 1500, bounds[3] + 1500))
    axis.legend(handles=[Patch(color="#2ca25f", label="Retained"), Patch(color="#f39c12", label="Excluded")])
    _save_figure(figure, output)

    seasonal_references = [
        (
            17,
            "wet_season",
            "Wet-season comparison",
            "wet_season",
            "Sentinel reference imagery",
            "Wet-period date required",
        ),
        (
            18,
            "dry_season",
            "Dry-season comparison",
            "dry_season",
            "Sentinel reference imagery",
            "Dry-period date required",
        ),
    ]
    for number, filename, title, key, source, period in seasonal_references:
        period = reference_labels.get(key, period)
        output = paths.figure_dir / f"{number:02d}_{filename}.png"
        status = _plot_reference_if_available(
            paths.reference_dir / REFERENCE_FILES[key],
            full_projected,
            title=title,
            source=source,
            period=period,
            output=output,
        )
        reference_status[key] = status
        figures.append({"number": number, "title": title, "source": source, "path": str(output), "status": status})

    # 19: pilot/full differences
    title = "Pilot boundary versus full-baseline boundary"
    output = record(
        19,
        "pilot_full_difference",
        title,
        "Generated pilot and full boundary GeoPackages",
        "GENERATED_FROM_LOCAL_ARTIFACT",
    )
    figure, axis = _figure_setup(
        title, "Generated pilot/full boundary geometries", "Pilot 2021-10 to 2021-12; full 2017-2025"
    )
    colors = {"common": "#7b68ee", "pilot_only": "#f39c12", "full_only": "#2ca25f"}
    for name, geometry in comparison_geometries.items():
        gpd.GeoSeries([geometry], crs="EPSG:32636").plot(ax=axis, color=colors[name], alpha=0.7)
    _plot_boundary(axis, full_projected)
    gpd.GeoSeries([pilot_projected], crs="EPSG:32636").boundary.plot(ax=axis, color="#111111", linewidth=0.8)
    bounds = full_projected.union(pilot_projected).bounds
    _map_decorations(axis, bounds)
    axis.legend(handles=[Patch(color=colors[name], label=name.replace("_", " ").title()) for name in colors])
    _save_figure(figure, output)

    number, filename, title, key, source, period = (
        20,
        "recent_high_resolution",
        "Final boundary over recent high-resolution valid imagery",
        "recent",
        "Recent georeferenced valid imagery",
        "Observation date required",
    )
    period = reference_labels.get(key, period)
    output = paths.figure_dir / f"{number:02d}_{filename}.png"
    status = _plot_reference_if_available(
        paths.reference_dir / REFERENCE_FILES[key],
        full_projected,
        title=title,
        source=source,
        period=period,
        output=output,
    )
    reference_status[key] = status
    figures.append({"number": number, "title": title, "source": source, "path": str(output), "status": status})

    figures.sort(key=lambda item: item["number"])
    difference_layer = paths.qc_dir / "manzala_pilot_full_difference.gpkg"
    _write_difference_layer(difference_layer, comparison_geometries)
    _write_csv(paths.qc_dir / "manzala_retained_components_review.csv", component_rows["retained"])
    _write_csv(paths.qc_dir / "manzala_largest_excluded_components_review.csv", component_rows["largest_excluded"])
    (paths.qc_dir / "manzala_pilot_full_comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (paths.qc_dir / "manzala_full_raster_statistics.json").write_text(
        json.dumps(raster, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    template = _review_template(paths)
    checklist = _scientific_checklist(paths)
    qgis = _write_qgis_package(paths, comparison_geometries, reference_status)

    missing_references = [
        key for key, status_value in reference_status.items() if status_value != "GENERATED_FROM_REFERENCE_RASTER"
    ]
    index_path = paths.qc_dir / "manzala_boundary_human_review_index.md"
    inventory_lines = "\n".join(f"{item['number']}. `{Path(item['path']).name}` — {item['status']}" for item in figures)
    disconnected_retained_count = max(components["polygons_after_dissolve"] - 1, 0)
    index_path.write_text(
        f"""# Lake Manzala boundary human-review index

## Boundary summary
- Area: {EXPECTED_AREA_KM2:.12f} km² (provisional monitoring-domain area; not official lake area)
- Baseline: 2017-01-01 through 2025-12-31
- Geometry checksum: `{EXPECTED_GEOMETRY_CHECKSUM}`
- Boundary: `{paths.boundary}`
- Evidence raster: `{paths.fused}`
- QGIS package: `{paths.qgis_dir}`

## Recommended review order
1. Confirm artifact/checksum and raster statistics.
2. Review AOI and source overlays (figures 1–5).
3. Review evidence, margins, and components (figures 6–16).
4. Review seasonal references and pilot/full differences (figures 17–20).
5. Complete every item in `{checklist.name}`.
6. Copy `{template.name}` to a new reviewed JSON, then fill reviewer/date/decision manually.

## Figure inventory
{inventory_lines}

## Known uncertainties and open questions
- Missing local reference rasters: {", ".join(missing_references) if missing_references else "none"}.
- {disconnected_retained_count} retained non-main components require explicit review.
- Mediterranean, Suez Canal, Damietta, aquaculture, and dynamic-margin exclusion require imagery review.
- The pilot/full area difference is methodological-period context, not evidence of ecological expansion.

## Approval limitations
Approval, if granted, is only for provisional whole-lake INWO monitoring. It is not approval for an official legal
boundary, official lake area, administrative decisions, final ecological zoning, or causal analysis.
""",
        encoding="utf-8",
    )
    database_after = _database_state(database)
    if database_after != database_before:
        raise RuntimeError("production database changed while preparing boundary visual QC")
    safety_path = paths.qc_dir / "manzala_boundary_qc_database_safety.json"
    safety_path.write_text(json.dumps(database_after, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = {
        "status": "BOUNDARY_GENERATED_AWAITING_HUMAN_QC",
        "artifacts": artifacts,
        "raster_validation": raster,
        "pilot_full_comparison": comparison,
        "component_review": components,
        "figures": figures,
        "missing_reference_rasters": missing_references,
        "reference_normalization": reference_normalization,
        "review_template": str(template),
        "scientific_checklist": str(checklist),
        "human_review_index": str(index_path),
        "qgis_review": qgis,
        "database_safety": database_after,
    }
    report_path = paths.qc_dir / "manzala_boundary_qc_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = paths.qc_dir / "manzala_boundary_qc_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "status": "PENDING_HUMAN_REVIEW",
                "boundary_checksum": EXPECTED_GEOMETRY_CHECKSUM,
                "reference_evidence_complete": not missing_references,
                "missing_reference_rasters": missing_references,
                "figures": figures,
                "review_template": str(template),
                "human_review_index": str(index_path),
                "qgis_review_directory": str(paths.qgis_dir),
                "validation_report": str(report_path),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return report
