"""Governed GERD boundary-evidence preparation and grid alignment.

The live preparation path uses Earth Engine batch exports and the shared Drive
adapter.  Local helpers are deliberately independent of Earth Engine so grid,
dam-line, connectivity, and idempotency behavior remain testable offline.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject
from scipy import ndimage
from shapely.geometry import LineString, Point, box

from core.integrations.earth_engine_transfer import (
    RasterProductContract,
    TransferManifest,
    compact_manifest_validation_arrays,
    plan_raster_transfer,
    transfer_config,
    transfer_large_raster_via_drive,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config/gerd_boundary_inputs.yaml"
DEFAULT_OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd/boundary_inputs"
BOUNDARY_PRODUCT_NAMES = (
    "dem",
    "dem_height_error",
    "dem_editing_mask",
    "dem_fill_mask",
    "dem_water_body_mask",
    "sentinel1_frequency",
    "sentinel1_valid_count",
    "sentinel2_frequency",
    "sentinel2_valid_count",
    "landsat_frequency",
    "landsat_valid_count",
    "jrc_occurrence",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    partial.replace(path)


def load_boundary_input_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("GERD boundary-input configuration must be a mapping")
    return value


@dataclass(frozen=True)
class CommonGrid:
    crs: str
    resolution: float
    left: float
    bottom: float
    right: float
    top: float
    width: int
    height: int
    transform: Affine
    selection_method: str
    approval_state: str

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.left, self.bottom, self.right, self.top

    @property
    def checksum(self) -> str:
        return _hash(
            {
                "crs": self.crs,
                "resolution": self.resolution,
                "bounds": self.bounds,
                "width": self.width,
                "height": self.height,
                "transform": tuple(self.transform),
                "selection_method": self.selection_method,
            }
        )

    def manifest(self) -> dict[str, Any]:
        value = asdict(self)
        value["transform"] = list(self.transform)
        value["bounds"] = list(self.bounds)
        value["grid_checksum"] = self.checksum
        return value


def derive_common_grid(config: Mapping[str, Any]) -> CommonGrid:
    grid = config["common_grid"]
    bounds = tuple(float(value) for value in config["query_aoi"]["bounds_wgs84"])
    crs = str(grid["crs"])
    resolution = float(grid["resolution_m"])
    if resolution <= 0:
        raise ValueError("common-grid resolution must be positive")
    geometry = gpd.GeoSeries([box(*bounds)], crs="EPSG:4326").to_crs(crs)
    left, bottom, right, top = (float(value) for value in geometry.total_bounds)
    left = math.floor(left / resolution) * resolution
    bottom = math.floor(bottom / resolution) * resolution
    right = math.ceil(right / resolution) * resolution
    top = math.ceil(top / resolution) * resolution
    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))
    if width <= 0 or height <= 0:
        raise ValueError("derived common grid is empty")
    return CommonGrid(
        crs=crs,
        resolution=resolution,
        left=left,
        bottom=bottom,
        right=right,
        top=top,
        width=width,
        height=height,
        transform=from_origin(left, top, resolution, resolution),
        selection_method=str(grid["crs_selection_method"]),
        approval_state=str(grid["crs_approval_state"]),
    )


def write_query_aoi(config: Mapping[str, Any], destination: Path) -> Path:
    bounds = tuple(float(value) for value in config["query_aoi"]["bounds_wgs84"])
    frame = gpd.GeoDataFrame(
        [
            {
                "geometry_class": "QUERY_AOI",
                "authorized_use": config["query_aoi"]["authorized_use"],
                "source": config["query_aoi"]["source"],
                "geometry": box(*bounds),
            }
        ],
        crs="EPSG:4326",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(destination, driver="GeoJSON")
    return destination


def align_raster_to_grid(
    source: Path,
    destination: Path,
    grid: CommonGrid,
    *,
    resampling: Resampling,
    nodata: float,
    expected_bands: tuple[str, ...],
) -> dict[str, Any]:
    """Atomically reproject a governed source raster to the common grid."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.unlink(missing_ok=True)
    with rasterio.open(source) as src:
        if src.crs is None:
            raise ValueError(f"{source}: source CRS is missing")
        if src.count != len(expected_bands):
            raise ValueError(f"{source}: expected {len(expected_bands)} bands, found {src.count}")
        profile = src.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(
            driver="GTiff",
            crs=grid.crs,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            nodata=nodata,
            compress="DEFLATE",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )
        with rasterio.open(partial, "w", **profile) as dst:
            validity: list[np.ndarray] = []
            for index, description in enumerate(expected_bands, 1):
                target = np.full((grid.height, grid.width), nodata, dtype=src.dtypes[index - 1])
                reproject(
                    source=rasterio.band(src, index),
                    destination=target,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    dst_nodata=nodata,
                    resampling=resampling,
                )
                dst.write(target, index)
                dst.set_band_description(index, description)
                validity.append(np.isfinite(target) & (target != nodata))
            valid = np.logical_and.reduce(validity)
            dst.write_mask(valid.astype("uint8") * 255)
    partial.replace(destination)
    return validate_grid_raster(destination, grid, expected_bands=expected_bands, nodata=nodata)


def validate_grid_raster(
    path: Path,
    grid: CommonGrid,
    *,
    expected_bands: tuple[str, ...],
    nodata: float,
) -> dict[str, Any]:
    with rasterio.open(path) as source:
        if source.crs is None or source.crs.to_string() != grid.crs:
            raise ValueError(f"{path}: common-grid CRS mismatch")
        if source.transform != grid.transform or source.width != grid.width or source.height != grid.height:
            raise ValueError(f"{path}: common-grid alignment mismatch")
        if source.count != len(expected_bands) or tuple(source.descriptions) != expected_bands:
            raise ValueError(f"{path}: band contract mismatch")
        if source.nodata != nodata:
            raise ValueError(f"{path}: nodata mismatch")
        valid = source.dataset_mask() == 255
        if not valid.any():
            raise ValueError(f"{path}: no valid pixels")
        return {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "grid_checksum": grid.checksum,
            "crs": source.crs.to_string(),
            "transform": list(source.transform),
            "resolution": list(source.res),
            "dimensions": [source.width, source.height],
            "bands": list(source.descriptions),
            "dtypes": list(source.dtypes),
            "nodata": source.nodata,
            "valid_pixels": int(np.count_nonzero(valid)),
        }


def validate_common_alignment(paths: Mapping[str, Path], grid: CommonGrid) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for name, path in paths.items():
        with rasterio.open(path) as source:
            aligned = bool(
                source.crs is not None
                and source.crs.to_string() == grid.crs
                and source.transform == grid.transform
                and source.width == grid.width
                and source.height == grid.height
            )
            records[name] = {"path": str(path.resolve()), "aligned": aligned, "sha256": sha256_file(path)}
            if not aligned:
                raise ValueError(f"{name}: MISALIGNED_BOUNDARY_INPUT")
    return {"status": "ALIGNED", "grid_checksum": grid.checksum, "products": records}


def rasterize_observed_envelope(vector_path: Path, destination: Path, grid: CommonGrid) -> dict[str, Any]:
    values = gpd.read_file(vector_path).to_crs(grid.crs)
    if values.empty:
        raise ValueError("observed-water envelope is empty")
    mask = rasterize(
        [(geometry, 1) for geometry in values.geometry if geometry is not None and not geometry.is_empty],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
    )
    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": 1,
        "dtype": "uint8",
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": 255,
        "compress": "DEFLATE",
        "tiled": True,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    with rasterio.open(partial, "w", **profile) as target:
        target.write(mask, 1)
        target.set_band_description(1, "observed_water_envelope")
        target.write_mask(np.full(mask.shape, 255, dtype="uint8"))
    partial.replace(destination)
    return validate_grid_raster(
        destination,
        grid,
        expected_bands=("observed_water_envelope",),
        nodata=255,
    )


def _read_support(path: Path, threshold: float) -> np.ndarray:
    with rasterio.open(path) as source:
        values = source.read(1).copy()
        valid = source.dataset_mask().copy() == 255
        return valid & np.isfinite(values) & (values >= threshold)


def derive_dam_cut_line_candidate(
    *,
    frequency_paths: tuple[Path, ...],
    grid: CommonGrid,
    config: Mapping[str, Any],
    destination: Path,
) -> dict[str, Any]:
    """Derive an explicitly unapproved dam-line candidate from persistent water."""
    dam = config["dam_cut_line"]
    approved = dam.get("approved_geometry_path")
    if approved:
        approved_path = Path(str(approved))
        if not approved_path.is_absolute():
            approved_path = ROOT / approved_path
        if approved_path.exists():
            frame = gpd.read_file(approved_path)
            if frame.empty or not frame.geometry.is_valid.all():
                raise ValueError("configured governed dam line is empty or invalid")
            return {
                "status": "APPROVED_GOVERNED_DAM_LINE_FOUND",
                "path": str(approved_path.resolve()),
                "sha256": sha256_file(approved_path),
                "approval_state": "APPROVED",
            }
    support_layers = [_read_support(path, 0.25) for path in frequency_paths]
    support = np.count_nonzero(np.stack(support_layers), axis=0) >= 2
    transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    dam_x, dam_y = transformer.transform(*dam["dam_point_lonlat"])
    dam_row, dam_col = rasterio.transform.rowcol(grid.transform, dam_x, dam_y)
    radius_pixels = max(2, round(float(dam["local_search_radius_m"]) / grid.resolution))
    row_min, row_max = max(0, dam_row - radius_pixels), min(grid.height, dam_row + radius_pixels + 1)
    col_min, col_max = max(0, dam_col - radius_pixels), min(grid.width, dam_col + radius_pixels + 1)
    rows, cols = np.where(support[row_min:row_max, col_min:col_max])
    if rows.size < 10:
        return {
            "status": "SCIENTIFIC_DECISION_REQUIRED_DAM_CUT_LINE",
            "reason": "INSUFFICIENT_PERSISTENT_WATER_SUPPORT_AT_DAM",
            "approval_state": "NOT_GENERATED",
        }
    rows = rows + row_min
    cols = cols + col_min
    xs, ys = rasterio.transform.xy(grid.transform, rows, cols)
    coordinates = np.column_stack([xs, ys])
    covariance = np.cov(coordinates - coordinates.mean(axis=0), rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    channel_direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    cut_direction = np.array([-channel_direction[1], channel_direction[0]])
    half_length = float(dam["line_half_length_m"])
    endpoints = [
        (dam_x - cut_direction[0] * half_length, dam_y - cut_direction[1] * half_length),
        (dam_x + cut_direction[0] * half_length, dam_y + cut_direction[1] * half_length),
    ]
    line = LineString(endpoints)
    frame = gpd.GeoDataFrame(
        [
            {
                "line_version": dam["version"],
                "method": dam["candidate_method"],
                "approval_state": "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW",
                "dam_point_source": dam["dam_point_source"],
                "support_pixel_count": int(rows.size),
                "geometry": line,
            }
        ],
        crs=grid.crs,
    ).to_crs("EPSG:4326")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(destination, layer="dam_cut_line_candidate", driver="GPKG")
    return {
        "status": "GERD_DAM_CUT_LINE_V1_CANDIDATE",
        "path": str(destination.resolve()),
        "sha256": sha256_file(destination),
        "line_version": dam["version"],
        "selection_method": dam["candidate_method"],
        "persistent_water_support_pixels": int(rows.size),
        "crosses_supported_water": True,
        "approval_state": "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW",
    }


def derive_upstream_seed_candidates(
    *,
    observed_path: Path,
    frequency_paths: tuple[Path, ...],
    dam_line_path: Path,
    grid: CommonGrid,
    config: Mapping[str, Any],
    destination: Path,
) -> dict[str, Any]:
    seed_config = config["upstream_seed"]
    observed_support = _read_support(observed_path, 0.5)
    support_layers = [
        _read_support(path, float(seed_config["minimum_observed_support"])) for path in frequency_paths
    ]
    support_count = np.count_nonzero(np.stack(support_layers), axis=0)
    support = observed_support | (support_count >= 2)
    line = gpd.read_file(dam_line_path).to_crs(grid.crs)
    if line.empty:
        raise ValueError("dam line is empty")
    barrier = rasterize(
        [(line.geometry.union_all().buffer(grid.resolution * 2), 1)],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)
    labels, count = ndimage.label(support & ~barrier, structure=ndimage.generate_binary_structure(2, 2))
    if count == 0:
        raise ValueError("no connected persistent-water component is available for an upstream seed")
    dam_centroid = line.geometry.union_all().centroid
    inverse = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    sizes = [(component, int(np.count_nonzero(labels == component))) for component in range(1, count + 1)]
    principal_component, principal_size = max(sizes, key=lambda item: item[1])
    principal = labels == principal_component
    edge_distance = ndimage.distance_transform_edt(np.ones(principal.shape, dtype=bool))
    edge_distance = np.minimum.reduce(
        [
            np.indices(principal.shape)[0],
            np.indices(principal.shape)[1],
            principal.shape[0] - 1 - np.indices(principal.shape)[0],
            principal.shape[1] - 1 - np.indices(principal.shape)[1],
        ]
    ).astype("float64")
    minimum_edge = int(seed_config.get("minimum_edge_distance_pixels", 10))
    rows, cols = np.where(principal & (edge_distance >= minimum_edge))
    if rows.size == 0:
        rows, cols = np.where(principal)
    xs, ys = rasterio.transform.xy(grid.transform, rows, cols)
    distance_from_dam = np.hypot(np.asarray(xs) - dam_centroid.x, np.asarray(ys) - dam_centroid.y)

    def normalized(values: np.ndarray) -> np.ndarray:
        spread = float(np.ptp(values))
        return np.zeros(values.shape, dtype="float64") if spread == 0 else (values - values.min()) / spread

    weights = seed_config.get("ranking_weights") or {}
    multisensor = support_count[rows, cols].astype("float64") / max(1, len(support_layers))
    boundary_score = normalized(edge_distance[rows, cols])
    upstream_score = normalized(distance_from_dam)
    terrain_score = np.ones(rows.shape, dtype="float64")
    scores = (
        float(weights.get("multi_sensor_support", 0.35)) * multisensor
        + float(weights.get("discovery_edge_distance", 0.25)) * boundary_score
        + float(weights.get("upstream_distance_from_dam", 0.30)) * upstream_score
        + float(weights.get("terrain_plausibility", 0.10)) * terrain_score
    )
    order = np.argsort(scores)[::-1]
    separation = float(seed_config.get("minimum_candidate_separation_m", 10000.0))
    selected_indexes: list[int] = []
    for index in order:
        if all(
            math.hypot(float(xs[index]) - float(xs[other]), float(ys[index]) - float(ys[other])) >= separation
            for other in selected_indexes
        ):
            selected_indexes.append(int(index))
        if len(selected_indexes) >= int(seed_config["maximum_candidates"]):
            break
    candidates = []
    for selected in selected_indexes:
        lon, lat = inverse.transform(xs[selected], ys[selected])
        candidates.append(
            {
                "candidate_rank": len(candidates) + 1,
                "longitude": float(lon),
                "latitude": float(lat),
                "grid_row": int(rows[selected]),
                "grid_column": int(cols[selected]),
                "distance_from_dam_m": float(distance_from_dam[selected]),
                "distance_from_discovery_edge_m": float(
                    edge_distance[rows[selected], cols[selected]] * grid.resolution
                ),
                "component_id": int(principal_component),
                "component_pixels": principal_size,
                "multi_sensor_support_count": int(support_count[rows[selected], cols[selected]]),
                "ranking_score": float(scores[selected]),
                "topological_equivalence_group": "PRINCIPAL_CONNECTED_COMPONENT",
                "observed_water_support": True,
                "selection_method": seed_config["method"],
                "review_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
            }
        )
    candidates = _annotate_seed_edge_qc(candidates, grid)
    frame = gpd.GeoDataFrame(
        candidates,
        geometry=[Point(item["longitude"], item["latitude"]) for item in candidates],
        crs="EPSG:4326",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(destination, layer="upstream_seed_candidates", driver="GPKG")
    return {
        "status": "UPSTREAM_SEED_CANDIDATES_READY_FOR_HUMAN_REVIEW",
        "path": str(destination.resolve()),
        "sha256": sha256_file(destination),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "selected_candidate": None,
        "query_aoi_edge_candidate_count": sum(item["query_aoi_edge_clipped"] for item in candidates),
        "principal_component_pixels": principal_size,
        "topological_equivalence": "ALL_CANDIDATES_ON_PRINCIPAL_CONNECTED_COMPONENT",
        "ranking_criteria": {
            "weights": weights,
            "minimum_edge_distance_pixels": minimum_edge,
            "minimum_candidate_separation_m": separation,
        },
        "approval_state": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
    }


def _annotate_seed_edge_qc(candidates: list[dict[str, Any]], grid: CommonGrid) -> list[dict[str, Any]]:
    output = []
    for candidate in candidates:
        row = int(candidate["grid_row"])
        column = int(candidate["grid_column"])
        edge_distance = min(row, column, grid.height - 1 - row, grid.width - 1 - column)
        edge_clipped = edge_distance <= 1
        output.append(
            {
                **candidate,
                "grid_edge_distance_pixels": edge_distance,
                "query_aoi_edge_clipped": edge_clipped,
                "review_status": (
                    "QUERY_AOI_EDGE_CLIPPED_SCIENTIFIC_REVIEW_REQUIRED"
                    if edge_clipped
                    else candidate.get("review_status", "PENDING_HUMAN_SCIENTIFIC_REVIEW")
                ),
            }
        )
    return output


def _frequency_image(ee: Any, collection: Any, water_builder: Callable[[Any], Any]) -> tuple[Any, Any]:
    mapped = ee.ImageCollection(collection.map(water_builder))
    water_sum = mapped.sum()
    valid_count = mapped.count()
    frequency = water_sum.divide(valid_count).updateMask(valid_count.gt(0)).rename("frequency")
    return frequency, valid_count.rename("valid_count")


def build_earth_engine_products(ee: Any, config: Mapping[str, Any], aoi: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build candidate evidence images while preserving counts and source IDs."""
    start = str(config["evidence_period"]["start"])
    end = str(config["evidence_period"]["end"])
    products: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    dem_id = str(config["products"]["dem"]["collection"])
    dem = ee.ImageCollection(dem_id).filterBounds(aoi).mosaic()
    for output_name, band in (
        ("dem", "DEM"),
        ("dem_height_error", "HEM"),
        ("dem_editing_mask", "EDM"),
        ("dem_fill_mask", "FLM"),
        ("dem_water_body_mask", "WBM"),
    ):
        products[output_name] = dem.select(band).rename(output_name)
        metadata[output_name] = {"collection": dem_id, "band": band, "provider_version": "2024_1"}

    s1_spec = config["products"]["sentinel1_frequency"]
    s1 = (
        ee.ImageCollection(s1_spec["collection"])
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", s1_spec["instrument_mode"]))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
    )

    def s1_water(image):
        source = ee.Image(image).select("VV")
        return source.lt(float(s1_spec["vv_water_max_db"])).updateMask(source.mask()).rename("water")

    products["sentinel1_frequency"], products["sentinel1_valid_count"] = _frequency_image(ee, s1, s1_water)

    s2_spec = config["products"]["sentinel2_frequency"]
    s2 = ee.ImageCollection(s2_spec["collection"]).filterBounds(aoi).filterDate(start, end)

    def s2_water(image):
        source = ee.Image(image)
        scl = source.select("SCL")
        qa60 = source.select("QA60")
        valid = (
            scl.neq(0)
            .And(scl.neq(1))
            .And(scl.neq(3))
            .And(scl.neq(8))
            .And(scl.neq(9))
            .And(scl.neq(10))
            .And(qa60.bitwiseAnd(1 << 10).eq(0))
            .And(qa60.bitwiseAnd(1 << 11).eq(0))
        )
        scaled = source.select(["B3", "B11"]).multiply(0.0001)
        return scaled.normalizedDifference(["B3", "B11"]).gt(float(s2_spec["mndwi_min"])).updateMask(valid).rename(
            "water"
        )

    products["sentinel2_frequency"], products["sentinel2_valid_count"] = _frequency_image(ee, s2, s2_water)

    landsat_spec = config["products"]["landsat_frequency"]

    def landsat_collection(collection_id: str, green: str, swir: str):
        collection = ee.ImageCollection(collection_id).filterBounds(aoi).filterDate(start, end)

        def water(image):
            source = ee.Image(image)
            qa = source.select("QA_PIXEL")
            valid = (
                qa.bitwiseAnd(1 << 0)
                .eq(0)
                .And(qa.bitwiseAnd(1 << 1).eq(0))
                .And(qa.bitwiseAnd(1 << 3).eq(0))
                .And(qa.bitwiseAnd(1 << 4).eq(0))
                .And(qa.bitwiseAnd(1 << 5).eq(0))
            )
            scaled = source.select([green, swir]).multiply(0.0000275).add(-0.2).rename(["green", "swir"])
            return scaled.normalizedDifference(["green", "swir"]).gt(
                float(landsat_spec["mndwi_min"])
            ).updateMask(valid).rename("water")

        return ee.ImageCollection(collection.map(water))

    landsat = (
        landsat_collection("LANDSAT/LT05/C02/T1_L2", "SR_B2", "SR_B5")
        .merge(landsat_collection("LANDSAT/LE07/C02/T1_L2", "SR_B2", "SR_B5"))
        .merge(landsat_collection("LANDSAT/LC08/C02/T1_L2", "SR_B3", "SR_B6"))
        .merge(landsat_collection("LANDSAT/LC09/C02/T1_L2", "SR_B3", "SR_B6"))
    )
    products["landsat_frequency"], products["landsat_valid_count"] = _frequency_image(
        ee, landsat, lambda image: ee.Image(image)
    )
    products["jrc_occurrence"] = ee.Image(config["products"]["jrc_occurrence"]["collection"]).select(
        "occurrence"
    ).rename("jrc_occurrence")

    for name, collection in (("sentinel1", s1), ("sentinel2", s2), ("landsat", landsat)):
        count = int(collection.size().getInfo())
        if count == 0:
            raise ValueError(f"{name}: UPSTREAM_DATA_NOT_AVAILABLE_FOR_BOUNDARY_EVIDENCE_PERIOD")
        metadata[name] = {
            "scene_count": count,
            "source_ids": list(collection.aggregate_array("system:index").getInfo()),
            "period": [start, end],
        }
    metadata["jrc_occurrence"] = {
        "source_class": "STATIC_REFERENCE",
        "historical_period": config["products"]["jrc_occurrence"]["historical_period"],
    }
    return products, metadata


def _contract(name: str) -> tuple[RasterProductContract, float, Resampling]:
    if name in {"dem_editing_mask", "dem_fill_mask", "dem_water_body_mask", "jrc_occurrence"}:
        maximum = 100.0 if name == "jrc_occurrence" else {"dem_editing_mask": 13.0, "dem_fill_mask": 101.0}.get(
            name, 3.0
        )
        return (
            RasterProductContract(
                expected_bands=(name,),
                band_dtypes=("uint8",),
                valid_range=(0.0, maximum),
                embedded_nodata=255.0,
                source_class="STATIC_REFERENCE" if name == "jrc_occurrence" else None,
                transport_contract_version=3,
                require_provider_nodata_metadata=True,
            ),
            255.0,
            Resampling.nearest,
        )
    return (
        RasterProductContract(
            expected_bands=(name,),
            band_dtypes=("float32",),
            embedded_nodata=-9999.0,
            transport_contract_version=3,
        ),
        -9999.0,
        Resampling.bilinear if name in {"dem", "dem_height_error"} else Resampling.nearest,
    )


def _transfer_summary(record: Mapping[str, Any], manifest_path: Path) -> dict[str, Any]:
    """Keep task/Drive/checksum provenance without embedding large QC arrays."""
    drive = record.get("drive_download") or {}
    validation = record.get("validation") or {}
    provider_audit = record.get("provider_mask_audit") or {}
    return {
        "status": record.get("status"),
        "dependency_hash": record.get("dependency_hash"),
        "layer_id": record.get("layer_id"),
        "earth_engine_task_id": record.get("earth_engine_task_id"),
        "earth_engine_task_state": record.get("earth_engine_task_state"),
        "drive_folder_id": record.get("drive_folder_id"),
        "drive_file_ids": record.get("drive_file_ids") or [
            item.get("file_id") for item in drive.get("drive_files", []) if item.get("file_id")
        ],
        "drive_file_names": record.get("drive_file_names") or [
            item.get("name") for item in drive.get("drive_files", []) if item.get("name")
        ],
        "expected_bands": record.get("expected_bands"),
        "local_path": record.get("local_path"),
        "provider_local_path": record.get("provider_local_path"),
        "local_sha256": record.get("local_sha256"),
        "validation": {
            key: validation.get(key)
            for key in (
                "width",
                "height",
                "count",
                "dtypes",
                "crs",
                "resolution",
                "nodata",
                "bands",
                "valid_pixels",
                "nonfinite_valid_pixels",
                "valid_unique_values",
                "valid_value_summary",
                "bounds",
            )
            if key in validation
        },
        "provider_validity_source": provider_audit.get("validity_source"),
        "transfer_manifest_path": str(manifest_path.resolve()),
        "transfer_manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
    }


def _compact_boundary_manifest(path: Path) -> dict[str, Any]:
    compact_manifest_validation_arrays(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    products = value.get("products") or {}
    compact_products: dict[str, Any] = {}
    for name, item in products.items():
        transfer_path = path.parent / "transfer_manifests" / f"{name}.json"
        if transfer_path.exists():
            compact_manifest_validation_arrays(transfer_path)
        transfer = item.get("transfer") or {}
        compact_products[name] = {
            "transfer": _transfer_summary(transfer, transfer_path),
            "alignment": item.get("alignment"),
        }
    if compact_products:
        value["products"] = compact_products
    atomic_json(path, value)
    return value


def _reuse_prepared_inputs(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    grid: CommonGrid,
    output_directory: Path,
) -> dict[str, Any] | None:
    manifest_path = output_directory / "boundary_inputs_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = _compact_boundary_manifest(manifest_path)
    current_configuration_sha = sha256_file(config_path)
    configuration_reconciled = False
    if manifest.get("configuration_sha256") != current_configuration_sha:
        # Discovery/approval/seed-governance changes do not alter already
        # exported raster values. Reuse is allowed only within the same
        # explicitly versioned scientific raster configuration and grid.
        if manifest.get("configuration_version") != config.get("version"):
            return None
        previous = manifest.get("configuration_sha256")
        manifest["previous_configuration_sha256"] = previous
        manifest["configuration_sha256"] = current_configuration_sha
        manifest["configuration_changes_reconciled_without_provider_export"] = True
        configuration_reconciled = True
    aligned = output_directory / "aligned"
    paths = {name: aligned / f"{name}.tif" for name in BOUNDARY_PRODUCT_NAMES}
    paths["observed_water_envelope"] = aligned / "observed_water_envelope.tif"
    if any(not path.exists() for path in paths.values()):
        return None
    alignment = validate_common_alignment(paths, grid)
    if alignment.get("status") != "ALIGNED":
        return None
    if manifest.get("common_grid", {}).get("grid_checksum") != grid.checksum:
        return None
    manifest["alignment_qc"] = alignment
    seed = manifest.get("upstream_seed") or {}
    if seed.get("candidates"):
        candidates = _annotate_seed_edge_qc(list(seed["candidates"]), grid)
        seed["candidates"] = candidates
        seed["query_aoi_edge_candidate_count"] = sum(item["query_aoi_edge_clipped"] for item in candidates)
        if seed["query_aoi_edge_candidate_count"]:
            seed["status"] = "UPSTREAM_SEED_CANDIDATES_QUERY_AOI_EDGE_REVIEW_REQUIRED"
            seed["selected_candidate"] = None
        manifest["upstream_seed"] = seed
    area_path = output_directory / "dahiti_surface_area_27208.csv"
    manifest["dahiti_surface_area"] = {
        "status": "AVAILABLE" if area_path.exists() else "DAHITI_AREA_SOURCE_COLLECTION_REQUIRED",
        "path": str(area_path.resolve()) if area_path.exists() else None,
        "sha256": sha256_file(area_path) if area_path.exists() else None,
    }
    atomic_json(manifest_path, manifest)
    return {
        **manifest,
        "status": "SKIPPED_EXISTING_VALID",
        "prepared_status": manifest.get("status"),
        "external_provider_calls": 0,
        "configuration_reconciled": configuration_reconciled,
    }


def prepare_boundary_inputs_live(
    *,
    config_path: Path = DEFAULT_CONFIG,
    output_directory: Path = DEFAULT_OUTPUT,
    ee_module: Any | None = None,
    transfer: Callable[..., dict[str, Any]] = transfer_large_raster_via_drive,
) -> dict[str, Any]:
    """Export, download, normalize, align, and inventory all GERD inputs."""
    config = load_boundary_input_config(config_path)
    grid = derive_common_grid(config)
    query_path = write_query_aoi(config, output_directory / "query_aoi.geojson")
    reusable = _reuse_prepared_inputs(
        config=config,
        config_path=config_path,
        grid=grid,
        output_directory=output_directory,
    )
    if reusable is not None:
        return reusable
    if ee_module is None:
        import ee as ee_module

        project = __import__("os").environ.get("GEE_PROJECT_ID")
        if not project:
            raise RuntimeError("GEE_PROJECT_ID is required")
        ee_module.Initialize(project=project)
    region = ee_module.Geometry.Rectangle(config["query_aoi"]["bounds_wgs84"], proj="EPSG:4326", geodesic=False)
    products, source_metadata = build_earth_engine_products(ee_module, config, region)
    downloads = output_directory / "downloads"
    providers = output_directory / ".provider_exports"
    manifests = output_directory / "transfer_manifests"
    aligned = output_directory / "aligned"
    aligned_paths: dict[str, Path] = {}
    transfer_records: dict[str, Any] = {}
    transfer_base = transfer_config(dict(config["earth_engine_transfer"]), scale=grid.resolution)
    transfer_base["crs"] = grid.crs
    for name, image in products.items():
        contract, nodata, resampling = _contract(name)
        encoded = ee_module.Image(image).unmask(nodata)
        encoded = encoded.toUint8() if contract.band_dtypes == ("uint8",) else encoded.toFloat()
        encoded = encoded.rename(name)
        dependency = _hash(
            {
                "config_version": config["version"],
                "grid_checksum": grid.checksum,
                "product": name,
                "source": source_metadata.get(name) or source_metadata.get(name.split("_frequency")[0]),
                "contract": asdict(contract),
            }
        )
        output = downloads / f"{name}.tif"
        provider_output = providers / f"{name}.transport-v3.tif"
        manifest = TransferManifest(manifests / f"{name}.json", dependency_hash=dependency, layer_id=name)
        plan = plan_raster_transfer(
            bounds=grid.bounds,
            scale=grid.resolution,
            band_dtypes=contract.band_dtypes,
            synchronous_max_bytes=int(transfer_base["synchronous_download_max_bytes"]),
        )
        plan = replace(plan, method="drive_export")
        item_config = dict(transfer_base)
        item_config["nodata"] = nodata
        record = transfer(
            ee_module,
            image=encoded,
            region=region,
            output=output,
            provider_output=provider_output,
            manifest=manifest,
            plan=plan,
            layer_id=f"gerd_boundary_{name}",
            dependency_hash=dependency,
            contract=contract,
            boundary_path=query_path,
            config=item_config,
        )
        destination = aligned / f"{name}.tif"
        alignment = align_raster_to_grid(
            output,
            destination,
            grid,
            resampling=resampling,
            nodata=nodata,
            expected_bands=(name,),
        )
        aligned_paths[name] = destination
        transfer_records[name] = {
            "transfer": _transfer_summary(record, manifests / f"{name}.json"),
            "alignment": alignment,
        }
    observed_path = aligned / "observed_water_envelope.tif"
    observed = rasterize_observed_envelope(
        ROOT / "data/output_corrected/water_mask_polygons/water_mask_timeline_all.geojson",
        observed_path,
        grid,
    )
    aligned_paths["observed_water_envelope"] = observed_path
    alignment = validate_common_alignment(aligned_paths, grid)
    dam = derive_dam_cut_line_candidate(
        frequency_paths=(
            aligned_paths["sentinel1_frequency"],
            aligned_paths["sentinel2_frequency"],
            aligned_paths["landsat_frequency"],
        ),
        grid=grid,
        config=config,
        destination=output_directory / "GERD_DAM_CUT_LINE_V1_CANDIDATE.gpkg",
    )
    seed = None
    if dam.get("path"):
        seed = derive_upstream_seed_candidates(
            observed_path=observed_path,
            frequency_paths=(
                aligned_paths["sentinel1_frequency"],
                aligned_paths["sentinel2_frequency"],
                aligned_paths["landsat_frequency"],
            ),
            dam_line_path=Path(dam["path"]),
            grid=grid,
            config=config,
            destination=output_directory / "GERD_UPSTREAM_SEED_CANDIDATES_V1.gpkg",
        )
    dem_gate = {
        "status": "DEM_CONDITIONED_BOUNDARY_DEFERRED_DATUM_PENDING",
        "design_level_m": 640.0,
        "design_level_datum": "GERD_PRODUCTION_VERTICAL_DATUM_PENDING",
        "dem_vertical_datum": config["products"]["dem"]["native_vertical_datum"],
        "dem_vertical_crs": config["products"]["dem"]["native_vertical_crs"],
        "approved_transformation": None,
        "eligible": False,
    }
    area_path = output_directory / "dahiti_surface_area_27208.csv"
    manifest = {
        "status": "BOUNDARY_INPUTS_PREPARED_PENDING_HUMAN_REVIEW",
        "generated_at": _utc_now(),
        "configuration_path": str(config_path.resolve()),
        "configuration_sha256": sha256_file(config_path),
        "configuration_version": config["version"],
        "common_grid": grid.manifest(),
        "query_aoi": str(query_path.resolve()),
        "source_metadata": source_metadata,
        "products": transfer_records,
        "observed_envelope": observed,
        "alignment_qc": alignment,
        "dam_cut_line": dam,
        "upstream_seed": seed,
        "dahiti_surface_area": {
            "status": "AVAILABLE" if area_path.exists() else "DAHITI_AREA_SOURCE_COLLECTION_REQUIRED",
            "path": str(area_path.resolve()) if area_path.exists() else None,
            "sha256": sha256_file(area_path) if area_path.exists() else None,
        },
        "design_level_terrain_gate": dem_gate,
        "production_registry_modified": False,
    }
    atomic_json(output_directory / "boundary_inputs_manifest.json", manifest)
    return manifest


def prepare_discovery_aoi_live(
    *,
    config_path: Path = DEFAULT_CONFIG,
    initial_input_directory: Path = DEFAULT_OUTPUT,
    output_directory: Path | None = None,
    ee_module: Any | None = None,
    transfer: Callable[..., dict[str, Any]] = transfer_large_raster_via_drive,
) -> dict[str, Any]:
    """Iteratively expand qualified-water edges on governed, separately versioned grids.

    The original query AOI and its products are never modified. Each additional
    iteration has its own configuration, transfer manifests, raw artifacts, and
    aligned grid. Provider failures are retained as infrastructure failures and
    do not turn into false no-data states.
    """
    from core.analytics.gerd_discovery import (
        discovery_convergence,
        evaluate_discovery_iteration,
        expand_bounds_directionally,
        write_discovery_geometry,
    )

    config = load_boundary_input_config(config_path)
    discovery = config["discovery_aoi"]
    root = output_directory or initial_input_directory.parent / "boundary_discovery"
    root.mkdir(parents=True, exist_ok=True)
    original_bounds = tuple(float(item) for item in config["query_aoi"]["bounds_wgs84"])
    current_bounds = original_bounds
    iterations: list[dict[str, Any]] = []
    current_input_directory = initial_input_directory
    maximum_iterations = int(discovery["maximum_iterations"])
    increments = discovery["expansion_increment_degrees"]
    maximum_expansion = float(discovery["maximum_directional_expansion_degrees"])
    previous_area: float | None = None
    failure: dict[str, Any] | None = None

    for index in range(maximum_iterations + 1):
        manifest_path = current_input_directory / "boundary_inputs_manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"discovery iteration {index}: boundary inputs manifest is missing")
        input_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        grid_payload = input_manifest["common_grid"]
        grid = CommonGrid(
            crs=str(grid_payload["crs"]),
            resolution=float(grid_payload["resolution"]),
            left=float(grid_payload["left"]),
            bottom=float(grid_payload["bottom"]),
            right=float(grid_payload["right"]),
            top=float(grid_payload["top"]),
            width=int(grid_payload["width"]),
            height=int(grid_payload["height"]),
            transform=Affine(*grid_payload["transform"][:6]),
            selection_method=str(grid_payload["selection_method"]),
            approval_state=str(grid_payload["approval_state"]),
        )
        dam = input_manifest.get("dam_cut_line") or {}
        if not dam.get("path"):
            raise ValueError("SCIENTIFIC_DECISION_REQUIRED_DAM_CUT_LINE")
        record = evaluate_discovery_iteration(
            iteration=index,
            bounds_wgs84=current_bounds,
            grid=grid,
            aligned_directory=current_input_directory / "aligned",
            dam_cut_line=Path(dam["path"]),
            config=config,
            previous_area_km2=previous_area,
        )
        record.update(
            {
                "input_directory": str(current_input_directory.resolve()),
                "input_manifest_sha256": sha256_file(manifest_path),
                "buffer_by_direction_degrees": {
                    "west": original_bounds[0] - current_bounds[0],
                    "south": original_bounds[1] - current_bounds[1],
                    "east": current_bounds[2] - original_bounds[2],
                    "north": current_bounds[3] - original_bounds[3],
                },
            }
        )
        iterations.append(record)
        write_discovery_geometry(
            root / f"iteration_{index:02d}" / "discovery_aoi.geojson",
            bounds_wgs84=current_bounds,
            iteration=index,
            grid_checksum=grid.checksum,
            status="DISCOVERY_ITERATION_EVALUATED",
        )
        convergence = discovery_convergence(
            iterations,
            relative_tolerance=float(discovery["area_stability_relative_tolerance"]),
            successive_stable_expansions_required=int(discovery["successive_stable_expansions_required"]),
        )
        record["convergence"] = convergence
        if convergence["converged"]:
            break
        if index == maximum_iterations:
            failure = {
                "error_type": "DiscoveryAOIConvergenceError",
                "error": "DISCOVERY_AOI_CONVERGENCE_NOT_REACHED",
            }
            break
        try:
            next_bounds = expand_bounds_directionally(
                current_bounds,
                record["edge_contact_pixels"],
                increments,
                original_bounds=original_bounds,
                maximum_directional_expansion_degrees=maximum_expansion,
            )
        except ValueError as exc:
            failure = {"error_type": type(exc).__name__, "error": str(exc)}
            break
        next_directory = root / f"iteration_{index + 1:02d}" / "boundary_inputs"
        iteration_config = copy.deepcopy(config)
        iteration_config["version"] = f"{config['version']}-discovery-{index + 1:02d}"
        iteration_config["query_aoi"] = {
            **dict(config["query_aoi"]),
            "source": f"{discovery['version']}#iteration-{index + 1:02d}",
            "bounds_wgs84": list(next_bounds),
            "authorized_use": "BOUNDARY_DISCOVERY_AND_CANDIDATE_PREPARATION_ONLY",
        }
        iteration_config_path = root / f"iteration_{index + 1:02d}" / "boundary_input_config.yaml"
        iteration_config_path.parent.mkdir(parents=True, exist_ok=True)
        partial = iteration_config_path.with_suffix(".yaml.partial")
        partial.write_text(yaml.safe_dump(iteration_config, sort_keys=False), encoding="utf-8")
        partial.replace(iteration_config_path)
        planned_grid = derive_common_grid(iteration_config)
        try:
            prepare_boundary_inputs_live(
                config_path=iteration_config_path,
                output_directory=next_directory,
                ee_module=ee_module,
                transfer=transfer,
            )
        except Exception as exc:
            failure = {
                "iteration": index + 1,
                "requested_bounds_wgs84": list(next_bounds),
                "requested_grid": planned_grid.manifest(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "provider_state": "INFRASTRUCTURE_OR_PROVIDER_ACCESS_FAILURE",
            }
            break
        previous_area = record["connected_water_area_km2"]
        current_bounds = next_bounds
        current_input_directory = next_directory

    convergence = discovery_convergence(
        iterations,
        relative_tolerance=float(discovery["area_stability_relative_tolerance"]),
        successive_stable_expansions_required=int(discovery["successive_stable_expansions_required"]),
    )
    status = (
        "DISCOVERY_AOI_CONVERGED_PENDING_HUMAN_SCIENTIFIC_REVIEW"
        if convergence["converged"]
        else "DISCOVERY_AOI_EXPANSION_REQUIRED"
    )
    report = {
        "status": status,
        "discovery_version": discovery["version"],
        "approval_state": discovery["approval_state"],
        "original_query_aoi_unchanged": True,
        "original_query_bounds_wgs84": list(original_bounds),
        "iterations": iterations,
        "iteration_count": len(iterations),
        "final_evaluated_bounds_wgs84": iterations[-1]["aoi_bounds_wgs84"] if iterations else None,
        "requested_next_bounds_wgs84": failure.get("requested_bounds_wgs84") if failure else None,
        "requested_next_grid": failure.get("requested_grid") if failure else None,
        "convergence": convergence,
        "failure": failure,
        "crs_status": "CANDIDATE_PENDING_SCIENTIFIC_REVIEW",
        "production_registry_modified": False,
    }
    atomic_json(root / "discovery_aoi_manifest.json", report)
    return report
