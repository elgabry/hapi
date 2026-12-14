#!/usr/bin/env python3
"""Build the governed GERD connected-pool candidate and human QC package."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize, shapes
from shapely.geometry import box, shape

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.gerd_boundary import (  # noqa: E402
    build_connected_boundary_candidate,
    build_observed_connected_candidate,
)
from core.analytics.gerd_discovery import observational_uncertainty_classes  # noqa: E402
from scripts.build_gerd_analytical_boundary_candidate import (  # noqa: E402
    geometry_checksum,
    sha256_file,
)

DEFAULT_OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd/boundary_qc"


def _read_aligned(path: Path, reference) -> np.ndarray:
    with rasterio.open(path) as source:
        if source.count != 1:
            raise ValueError(f"{path}: expected one band")
        if (
            source.crs != reference.crs
            or source.transform != reference.transform
            or source.width != reference.width
            or source.height != reference.height
        ):
            raise ValueError(f"{path}: raster grid is not aligned with the DEM")
        return source.read(1, masked=True).astype("float64").filled(np.nan)


def _polygonize(mask: np.ndarray, transform, crs) -> gpd.GeoDataFrame:
    geometries = [
        shape(geometry)
        for geometry, value in shapes(mask.astype("uint8"), mask=mask, transform=transform)
        if value == 1
    ]
    if not geometries:
        return gpd.GeoDataFrame({"geometry": []}, crs=crs)
    return gpd.GeoDataFrame({"component_id": range(1, len(geometries) + 1)}, geometry=geometries, crs=crs)


def _write_mask(path: Path, mask: np.ndarray, reference, description: str, nodata: int = 255) -> None:
    profile = reference.profile.copy()
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(driver="GTiff", count=1, dtype="uint8", nodata=nodata, compress="DEFLATE")
    values = np.where(mask, 1, 0).astype("uint8")
    with rasterio.open(path, "w", **profile) as target:
        target.write(values, 1)
        target.set_band_description(1, description)
        target.write_mask(np.full(mask.shape, 255, dtype="uint8"))


def _write_classes(path: Path, values: np.ndarray, reference, description: str) -> None:
    profile = reference.profile.copy()
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="DEFLATE")
    with rasterio.open(path, "w", **profile) as target:
        target.write(values.astype("uint8"), 1)
        target.set_band_description(1, description)
        target.write_mask(np.full(values.shape, 255, dtype="uint8"))


def _figure(path: Path, raster: np.ndarray, extent, title: str, candidate, crs) -> None:
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(raster, extent=extent, origin="upper", cmap="viridis")
    candidate.to_crs(crs).boundary.plot(ax=axis, color="red", linewidth=1)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, shrink=0.75)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _focused_figure(path: Path, raster: np.ndarray, full_extent, view_bounds, title: str, candidate, crs) -> None:
    figure, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(raster, extent=full_extent, origin="upper", cmap="viridis")
    candidate.to_crs(crs).boundary.plot(ax=axis, color="red", linewidth=1)
    axis.set_xlim(view_bounds[0], view_bounds[2])
    axis.set_ylim(view_bounds[1], view_bounds[3])
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def build_package(args) -> dict:
    args.output_directory.mkdir(parents=True, exist_ok=True)
    figures = args.output_directory / "figures"
    figures.mkdir(exist_ok=True)
    with rasterio.open(args.dem) as dem_source:
        if dem_source.crs is None:
            raise ValueError("DEM CRS is missing")
        dem = dem_source.read(1, masked=True).filled(np.nan)
        inputs = {
            "sentinel1": _read_aligned(args.sentinel1, dem_source),
            "sentinel2": _read_aligned(args.sentinel2, dem_source),
            "landsat": _read_aligned(args.landsat, dem_source),
            "jrc": _read_aligned(args.jrc, dem_source),
        }
        if Path(args.observed_envelope).suffix.lower() in {".tif", ".tiff"}:
            observed_mask = _read_aligned(args.observed_envelope, dem_source) == 1
            observed_components = _polygonize(observed_mask, dem_source.transform, dem_source.crs)
            observed_vector = gpd.GeoDataFrame(
                geometry=[observed_components.geometry.union_all()], crs=dem_source.crs
            )
        else:
            observed_vector = gpd.read_file(args.observed_envelope).to_crs(dem_source.crs)
            observed_mask = rasterize(
                [(geometry, 1) for geometry in observed_vector.geometry],
                out_shape=dem.shape,
                transform=dem_source.transform,
                fill=0,
                dtype="uint8",
            ).astype(bool)
        cut_line = gpd.read_file(args.dam_cut_line).to_crs(dem_source.crs)
        if cut_line.empty:
            raise ValueError("dam cut line is empty")
        cut_geometry = cut_line.geometry.union_all().buffer(args.dam_barrier_width_m / 2)
        barrier = rasterize(
            [(cut_geometry, 1)],
            out_shape=dem.shape,
            transform=dem_source.transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        transformer = Transformer.from_crs("EPSG:4326", dem_source.crs, always_xy=True)
        seed_x, seed_y = transformer.transform(*args.upstream_seed_lonlat)
        seed_row, seed_column = dem_source.index(seed_x, seed_y)
        pixel_size = max(abs(dem_source.res[0]), abs(dem_source.res[1]))
        if args.mode == "DESIGN_LEVEL_TERRAIN_CONDITIONED":
            if not args.dem_datum_compatible:
                raise ValueError("DEM_CONDITIONED_BOUNDARY_DEFERRED_DATUM_PENDING")
            result = build_connected_boundary_candidate(
                dem_m=dem,
                sentinel1_frequency=inputs["sentinel1"],
                sentinel2_frequency=inputs["sentinel2"],
                landsat_frequency=inputs["landsat"],
                jrc_occurrence=inputs["jrc"],
                observed_envelope=observed_mask,
                dam_barrier=barrier,
                upstream_seed=(seed_row, seed_column),
                evidence_support_buffer_pixels=round(args.evidence_support_buffer_m / pixel_size),
                uncertainty_width_pixels=max(1, round(args.uncertainty_width_m / pixel_size)),
            )
            method_version = "gerd-design-level-terrain-conditioned-v1"
        else:
            result = build_observed_connected_candidate(
                sentinel1_frequency=inputs["sentinel1"],
                sentinel2_frequency=inputs["sentinel2"],
                landsat_frequency=inputs["landsat"],
                jrc_occurrence=inputs["jrc"],
                observed_envelope=observed_mask,
                dam_barrier=barrier,
                upstream_seed=(seed_row, seed_column),
                uncertainty_width_pixels=max(1, round(args.uncertainty_width_m / pixel_size)),
            )
            method_version = "gerd-observed-connected-envelope-v1"
        candidate_components = _polygonize(result.candidate, dem_source.transform, dem_source.crs)
        candidate_geometry = candidate_components.geometry.union_all()
        boundary_version = getattr(args, "boundary_version", "GERD_ANALYTICAL_BOUNDARY_V1_CANDIDATE")
        candidate = gpd.GeoDataFrame(
            [
                {
                    "boundary_version": boundary_version,
                    "method_version": method_version,
                    "candidate_mode": args.mode,
                    "approval_state": "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW",
                    "valid_from": None,
                    "geometry": candidate_geometry,
                }
            ],
            crs=dem_source.crs,
        ).to_crs("EPSG:4326")
        checksum = geometry_checksum(candidate.geometry.iloc[0])
        area_km2 = float(
            gpd.GeoSeries([candidate_geometry], crs=dem_source.crs).to_crs("EPSG:32636").area.iloc[0] / 1e6
        )
        perimeter_km = float(
            gpd.GeoSeries([candidate_geometry], crs=dem_source.crs).to_crs("EPSG:32636").length.iloc[0] / 1e3
        )
        gpkg = args.output_directory / f"{boundary_version}.gpkg"
        candidate.to_file(gpkg, layer="candidate", driver="GPKG")
        observed_vector.to_crs("EPSG:4326").to_file(gpkg, layer="maximum_observed_envelope", driver="GPKG", mode="a")
        if args.mode == "DESIGN_LEVEL_TERRAIN_CONDITIONED":
            _polygonize(result.connected_terrain, dem_source.transform, dem_source.crs).to_crs("EPSG:4326").to_file(
                gpkg, layer="connected_640m_terrain", driver="GPKG", mode="a"
            )
        _polygonize(result.uncertainty, dem_source.transform, dem_source.crs).to_crs("EPSG:4326").to_file(
            gpkg, layer="uncertainty_belt", driver="GPKG", mode="a"
        )
        excluded = _polygonize(result.excluded_disconnected, dem_source.transform, dem_source.crs)
        if not excluded.empty:
            excluded.to_crs("EPSG:4326").to_file(gpkg, layer="excluded_disconnected", driver="GPKG", mode="a")
        cut_line.to_crs("EPSG:4326").to_file(gpkg, layer="dam_cut_line", driver="GPKG", mode="a")
        query = gpd.GeoDataFrame(geometry=[box(34.8, 10.3, 35.4, 11.25)], crs="EPSG:4326")
        query.to_file(gpkg, layer="current_query_aoi", driver="GPKG", mode="a")
        for name, mask in (
            ("candidate", result.candidate),
            ("uncertainty_belt", result.uncertainty),
            ("excluded_disconnected", result.excluded_disconnected),
        ):
            _write_mask(args.output_directory / f"{name}.tif", mask, dem_source, name)
        valid_count_arrays = []
        for attribute in ("sentinel1_valid_count", "sentinel2_valid_count", "landsat_valid_count"):
            path = getattr(args, attribute, None)
            if path is not None and Path(path).exists():
                valid_count_arrays.append(_read_aligned(Path(path), dem_source))
        dem_height_error = None
        if getattr(args, "dem_height_error", None) is not None and Path(args.dem_height_error).exists():
            dem_height_error = _read_aligned(Path(args.dem_height_error), dem_source)
        uncertainty = observational_uncertainty_classes(
            candidate=result.candidate,
            frequencies=(inputs["sentinel1"], inputs["sentinel2"], inputs["landsat"]),
            valid_counts=valid_count_arrays,
            jrc_occurrence=inputs["jrc"],
            dem_height_error=dem_height_error,
        )
        uncertainty_path = args.output_directory / "observational_boundary_uncertainty.tif"
        _write_classes(uncertainty_path, uncertainty.classes, dem_source, "observational_uncertainty_class")
        if args.mode == "DESIGN_LEVEL_TERRAIN_CONDITIONED":
            _write_mask(
                args.output_directory / "connected_640m_terrain.tif",
                result.connected_terrain,
                dem_source,
                "connected_640m_terrain",
            )
        extent = (dem_source.bounds.left, dem_source.bounds.right, dem_source.bounds.bottom, dem_source.bounds.top)
        _figure(
            figures / "01_query_aoi.png",
            np.zeros(result.candidate.shape, dtype="uint8"),
            extent,
            "GERD query AOI and candidate context",
            candidate,
            dem_source.crs,
        )
        _figure(
            figures / "02_observed_water_envelope.png",
            observed_mask,
            extent,
            "Maximum observed water envelope",
            candidate,
            dem_source.crs,
        )
        _figure(
            figures / "03_sentinel1_frequency.png",
            inputs["sentinel1"],
            extent,
            "Sentinel-1 multi-temporal water frequency",
            candidate,
            dem_source.crs,
        )
        _figure(
            figures / "04_sentinel2_frequency.png",
            inputs["sentinel2"],
            extent,
            "Sentinel-2 cloud/shadow-masked water frequency",
            candidate,
            dem_source.crs,
        )
        _figure(
            figures / "05_landsat_frequency.png",
            inputs["landsat"],
            extent,
            "Landsat QA-masked water frequency",
            candidate,
            dem_source.crs,
        )
        _figure(
            figures / "06_jrc_occurrence.png",
            inputs["jrc"],
            extent,
            "JRC historical water occurrence",
            candidate,
            dem_source.crs,
        )
        _figure(
            figures / "07_dem_and_elevation_uncertainty.png",
            dem,
            extent,
            "Copernicus DEM and candidate context",
            candidate,
            dem_source.crs,
        )
        _figure(
            figures / "08_dam_cut_line_detail.png",
            barrier,
            extent,
            "Dam cut-line detail",
            candidate,
            dem_source.crs,
        )
        seed_display = np.zeros(result.candidate.shape, dtype="uint8")
        seed_display[seed_row, seed_column] = 1
        _figure(
            figures / "09_upstream_seed_connectivity.png",
            seed_display,
            extent,
            "Upstream seed and connected candidate",
            candidate,
            dem_source.crs,
        )
        for number, values, title in (
            (10, result.candidate, "Candidate versus query AOI"),
            (
                11,
                observed_mask.astype("uint8") + result.candidate.astype("uint8"),
                "Candidate versus observed envelope",
            ),
            (12, result.candidate, "Candidate versus 1,874 km² design-area context"),
            (13, result.excluded_disconnected, "Excluded disconnected components"),
            (14, barrier, "Downstream exclusion"),
            (15, result.uncertainty, "High-uncertainty margins"),
            (16, result.candidate, "Full GERD analytical-boundary candidate overview"),
            (17, uncertainty.classes, "Observational boundary uncertainty classes"),
            (18, result.candidate, "Candidate versus 1,475.0577 km2 observed context"),
            (19, result.candidate, "Candidate versus 1,874 km2 design context"),
            (20, result.candidate, "Boundary variant full review overview"),
        ):
            _figure(
                figures / f"{number:02d}_{title.lower().replace(' ', '_').replace(',', '')}.png",
                values,
                extent,
                title,
                candidate,
                dem_source.crs,
            )

        cut_metric = cut_line.geometry.union_all()
        cut_bounds = cut_metric.buffer(max(1500.0, args.dam_barrier_width_m * 10)).bounds
        for name, title in (
            ("21_dam_full_area.png", "GERD dam full-area candidate"),
            ("22_dam_western_abutment.png", "GERD western abutment candidate"),
            ("23_dam_eastern_abutment.png", "GERD eastern abutment candidate"),
            ("24_dam_outlet_channel.png", "GERD outlet and channel candidate"),
            ("25_dam_upstream_downstream_connectivity.png", "GERD upstream/downstream connectivity"),
        ):
            _focused_figure(
                figures / name,
                barrier,
                extent,
                cut_bounds,
                title,
                candidate,
                dem_source.crs,
            )

        excluded_components = _polygonize(result.excluded_disconnected, dem_source.transform, dem_source.crs)
        excluded_rows = []
        if not excluded_components.empty:
            areas = excluded_components.to_crs("EPSG:32636").geometry.area / 1e6
            excluded_rows = [
                {"component_id": int(index + 1), "area_km2": float(area), "exclusion_reason": "DISCONNECTED"}
                for index, area in enumerate(areas)
            ]

    excluded_path = args.output_directory / "excluded_component_table.csv"
    with excluded_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["component_id", "area_km2", "exclusion_reason"])
        writer.writeheader()
        writer.writerows(excluded_rows)

    component_path = args.output_directory / "component_table.csv"
    with component_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["component_id", "pixel_count", "selected"])
        writer.writeheader()
        for index, size in enumerate(result.component_sizes_pixels, 1):
            writer.writerow(
                {"component_id": index, "pixel_count": size, "selected": index == result.selected_component}
            )
    dahiti_maximum_area_km2 = None
    dahiti_status = "DAHITI_AREA_VALIDATION_PENDING"
    if getattr(args, "dahiti_area", None) is not None and Path(args.dahiti_area).exists():
        dahiti_area_frame = pd.read_csv(args.dahiti_area)
        dahiti_area_column = next(
            (name for name in ("surface_area_km2", "area_km2", "water_area_km2") if name in dahiti_area_frame),
            None,
        )
        if dahiti_area_column is None:
            raise ValueError("DAHITI surface-area evidence has no governed area_km2 field")
        dahiti_area_values = pd.to_numeric(dahiti_area_frame[dahiti_area_column], errors="coerce").dropna()
        if dahiti_area_values.empty:
            raise ValueError("DAHITI surface-area evidence contains no finite values")
        dahiti_maximum_area_km2 = float(dahiti_area_values.max())
        dahiti_status = "DAHITI_AREA_AVAILABLE_FOR_VALIDATION_ONLY"
    area_path = args.output_directory / "area_comparison_table.csv"
    with area_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["quantity", "area_km2", "interpretation"])
        writer.writeheader()
        writer.writerow(
            {"quantity": "candidate", "area_km2": area_km2, "interpretation": "connected multi-source candidate"}
        )
        writer.writerow(
            {
                "quantity": "official_design_full_supply",
                "area_km2": 1874.0,
                "interpretation": "design comparison; not fitting target",
            }
        )
        writer.writerow(
            {
                "quantity": "observed_envelope",
                "area_km2": float(observed_vector.to_crs("EPSG:32636").geometry.union_all().area / 1e6),
                "interpretation": "governed historical mask union",
            }
        )
        writer.writerow(
            {
                "quantity": "dahiti_reported_surface_area_maximum",
                "area_km2": dahiti_maximum_area_km2,
                "interpretation": (
                    "provider reference comparison; not a geometry fitting target"
                    if dahiti_maximum_area_km2 is not None
                    else "DAHITI_AREA_VALIDATION_PENDING"
                ),
            }
        )
    review = {
        "boundary_version": boundary_version,
        "geometry_checksum": checksum,
        "reviewer": None,
        "review_date": None,
        "decision": "PENDING",
        "approved_for_imagery_area": False,
        "specific_checks": {
            key: "PENDING"
            for key in (
                "downstream_exclusion",
                "disconnected_lowland_exclusion",
                "unrelated_tributary_exclusion",
                "dam_closure",
                "full_supply_area_comparison",
                "dahiti_maximum_area_comparison",
                "recent_imagery",
                "historical_imagery",
                "uncertainty_belt",
                "upstream_terminal_margins",
            )
        },
    }
    review_path = args.output_directory / "reviewed_gerd_boundary_qc.template.json"
    review_path.write_text(json.dumps(review, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    source_paths = {
        "dem": args.dem,
        "sentinel1": args.sentinel1,
        "sentinel2": args.sentinel2,
        "landsat": args.landsat,
        "jrc": args.jrc,
        "observed_envelope": args.observed_envelope,
        "dam_cut_line": args.dam_cut_line,
    }
    if getattr(args, "dahiti_area", None) is not None and Path(args.dahiti_area).exists():
        source_paths["dahiti_area"] = args.dahiti_area
    sources = {
        name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
        for name, path in source_paths.items()
    }
    manifest = {
        "status": "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "boundary_version": boundary_version,
        "method_version": method_version,
        "candidate_mode": args.mode,
        "geometry_checksum": checksum,
        "area_km2": area_km2,
        "perimeter_km": perimeter_km,
        "design_full_supply_area_km2": 1874.0,
        "area_difference_km2": area_km2 - 1874.0,
        "maximum_pool_assumption_m": 640.0 if args.mode == "DESIGN_LEVEL_TERRAIN_CONDITIONED" else None,
        "design_level_threshold_applied": args.mode == "DESIGN_LEVEL_TERRAIN_CONDITIONED",
        "source_datasets": sources,
        "source_periods": json.loads(args.source_periods_json),
        "uncertainty_belt_method": uncertainty.method_version,
        "observational_uncertainty": {
            "status": "OBSERVATIONAL_BOUNDARY_UNCERTAINTY_CANDIDATE",
            "path": str(uncertainty_path.resolve()),
            "sha256": sha256_file(uncertainty_path),
            "class_values": {"low": 1, "medium": 2, "high": 3},
            "area_km2_by_class": {
                "low": uncertainty.low_pixels * pixel_size * pixel_size / 1e6,
                "medium": uncertainty.medium_pixels * pixel_size * pixel_size / 1e6,
                "high": uncertainty.high_pixels * pixel_size * pixel_size / 1e6,
            },
            "inputs": [
                "cross-sensor frequency disagreement",
                "valid-observation counts when available",
                "JRC occurrence disagreement",
                "DEM height error when available",
                "boundary-edge proximity",
            ],
            "scope": "OBSERVATIONAL_ONLY_NOT_DESIGN_LEVEL_UNCERTAINTY",
        },
        "dahiti_area_status": dahiti_status,
        "valid_from": None,
        "approval_state": "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "review_template": str(review_path.resolve()),
    }
    input_manifest_path = args.output_directory / "input_checksum_manifest.json"
    input_manifest_path.write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    human_index = args.output_directory / "gerd_boundary_human_review_index.md"
    human_index.write_text(
        "# GERD analytical-boundary candidate review\n\n"
        f"Status: `{manifest['status']}`\n\n"
        f"Mode: `{args.mode}`\n\n"
        "Review all numbered figures, the component tables, input checksums, QGIS package, "
        "and the JSON decision template. This package does not approve the boundary.\n",
        encoding="utf-8",
    )
    qgis = args.output_directory / "qgis_review"
    qgis.mkdir(exist_ok=True)
    shutil.copy2(gpkg, qgis / gpkg.name)
    qgis_rasters = qgis / "rasters"
    qgis_rasters.mkdir(exist_ok=True)
    for name, source_path in {
        "dem": args.dem,
        "sentinel1_frequency": args.sentinel1,
        "sentinel2_frequency": args.sentinel2,
        "landsat_frequency": args.landsat,
        "jrc_occurrence": args.jrc,
    }.items():
        destination = qgis_rasters / f"{name}.tif"
        if not destination.exists():
            try:
                os.link(source_path, destination)
            except OSError:
                shutil.copy2(source_path, destination)
    (qgis / "GERD_BOUNDARY_REVIEW.qgs").write_text(
        "<qgis projectname=\"GERD Boundary V2 scientific review\" version=\"3.34\"></qgis>\n",
        encoding="utf-8",
    )
    manifest.update(
        {
            "input_checksum_manifest": str(input_manifest_path.resolve()),
            "human_review_index": str(human_index.resolve()),
            "qgis_review_package": str(qgis.resolve()),
            "excluded_component_table": str(excluded_path.resolve()),
        }
    )
    manifest_path = args.output_directory / "boundary_qc_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**manifest, "boundary_path": str(gpkg.resolve()), "manifest_path": str(manifest_path.resolve())}


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dem",
        "sentinel1",
        "sentinel2",
        "landsat",
        "jrc",
        "observed-envelope",
        "dam-cut-line",
    ):
        value.add_argument(f"--{name}", type=Path, required=True)
    value.add_argument("--dahiti-area", type=Path)
    value.add_argument("--dem-height-error", type=Path)
    value.add_argument("--sentinel1-valid-count", type=Path)
    value.add_argument("--sentinel2-valid-count", type=Path)
    value.add_argument("--landsat-valid-count", type=Path)
    value.add_argument("--boundary-version", default="GERD_ANALYTICAL_BOUNDARY_V1_CANDIDATE")
    value.add_argument("--upstream-seed-lonlat", type=lambda text: tuple(map(float, text.split(","))), required=True)
    value.add_argument(
        "--mode",
        choices=("OBSERVED_CONNECTED_ENVELOPE", "DESIGN_LEVEL_TERRAIN_CONDITIONED"),
        default="OBSERVED_CONNECTED_ENVELOPE",
    )
    value.add_argument("--dem-datum-compatible", action="store_true")
    value.add_argument("--dam-barrier-width-m", type=float, default=90.0)
    value.add_argument("--evidence-support-buffer-m", type=float, default=900.0)
    value.add_argument("--uncertainty-width-m", type=float, default=150.0)
    value.add_argument("--source-periods-json", default="{}")
    value.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    return value


def main() -> int:
    args = parser().parse_args()
    result = build_package(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
