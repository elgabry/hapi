"""Governed discovery-AOI convergence and GERD boundary-candidate helpers.

The discovery AOI is intentionally separate from the source-catalog query AOI.
All functions in this module are deterministic and provider-independent so the
scientific gates can be exercised without live Earth Engine access.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import box

from core.analytics.gerd_boundary_inputs import CommonGrid


EDGE_NAMES = ("north", "south", "east", "west")


def _hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    partial.replace(path)


def qualified_water_mask(
    *,
    sentinel1: np.ndarray,
    sentinel2: np.ndarray,
    landsat: np.ndarray,
    jrc: np.ndarray,
    observed: np.ndarray,
    frequency_threshold: float,
    jrc_threshold: float,
    minimum_votes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return multi-source votes and qualified water without inventing coverage."""
    shape = observed.shape
    arrays = (sentinel1, sentinel2, landsat, jrc)
    if observed.ndim != 2 or any(np.asarray(item).shape != shape for item in arrays):
        raise ValueError("discovery evidence grids are not aligned")
    votes = (
        (np.isfinite(sentinel1) & (sentinel1 >= frequency_threshold)).astype("uint8")
        + (np.isfinite(sentinel2) & (sentinel2 >= frequency_threshold)).astype("uint8")
        + (np.isfinite(landsat) & (landsat >= frequency_threshold)).astype("uint8")
        + (np.isfinite(jrc) & (jrc >= jrc_threshold)).astype("uint8")
        + np.asarray(observed, dtype=bool).astype("uint8")
    )
    return votes, (votes >= minimum_votes) | np.asarray(observed, dtype=bool)


def edge_contact_counts(mask: np.ndarray, *, edge_width_pixels: int = 2) -> dict[str, int]:
    if mask.ndim != 2:
        raise ValueError("edge-contact input must be two-dimensional")
    width = max(1, int(edge_width_pixels))
    width = min(width, max(1, min(mask.shape) // 2))
    return {
        "north": int(np.count_nonzero(mask[:width, :])),
        "south": int(np.count_nonzero(mask[-width:, :])),
        "east": int(np.count_nonzero(mask[:, -width:])),
        "west": int(np.count_nonzero(mask[:, :width])),
    }


def expand_bounds_directionally(
    bounds: Sequence[float],
    contacts: Mapping[str, int],
    increments: Mapping[str, float],
    *,
    original_bounds: Sequence[float] | None = None,
    maximum_directional_expansion_degrees: float | None = None,
) -> tuple[float, float, float, float]:
    """Expand only contacted edges and enforce the configured safety envelope."""
    west, south, east, north = (float(item) for item in bounds)
    original = tuple(float(item) for item in (original_bounds or bounds))
    maximum = None if maximum_directional_expansion_degrees is None else float(
        maximum_directional_expansion_degrees
    )

    def limited(value: float, target: float, *, lower: bool, origin: float) -> float:
        if maximum is None:
            return target
        boundary = origin - maximum if lower else origin + maximum
        return max(target, boundary) if lower else min(target, boundary)

    if contacts.get("west", 0):
        west = limited(west, west - float(increments["west"]), lower=True, origin=original[0])
    if contacts.get("south", 0):
        south = limited(south, south - float(increments["south"]), lower=True, origin=original[1])
    if contacts.get("east", 0):
        east = limited(east, east + float(increments["east"]), lower=False, origin=original[2])
    if contacts.get("north", 0):
        north = limited(north, north + float(increments["north"]), lower=False, origin=original[3])
    expanded = (west, south, east, north)
    if expanded == tuple(float(item) for item in bounds) and any(contacts.values()):
        raise ValueError("DISCOVERY_AOI_CONVERGENCE_NOT_REACHED")
    return expanded


def discovery_convergence(
    iterations: Sequence[Mapping[str, Any]],
    *,
    relative_tolerance: float,
    successive_stable_expansions_required: int,
) -> dict[str, Any]:
    """Require no edge contact and stable area across successive expansions."""
    if not iterations:
        return {"converged": False, "reason": "NO_DISCOVERY_ITERATIONS"}
    current = iterations[-1]
    contacts = current.get("edge_contact_pixels") or {}
    no_contact = not any(int(contacts.get(edge, 0)) for edge in EDGE_NAMES)
    required = max(1, int(successive_stable_expansions_required))
    changes = [item.get("area_change_relative") for item in iterations[1:]]
    finite_changes = [float(item) for item in changes if item is not None and math.isfinite(float(item))]
    stable = len(finite_changes) >= required and all(
        item <= float(relative_tolerance) for item in finite_changes[-required:]
    )
    return {
        "converged": bool(no_contact and stable),
        "no_edge_contact": no_contact,
        "successive_stable_expansions": sum(
            item <= float(relative_tolerance) for item in reversed(finite_changes)
        )
        if finite_changes
        else 0,
        "required_successive_stable_expansions": required,
        "relative_tolerance": float(relative_tolerance),
        "reason": (
            "NO_EDGE_CONTACT_AND_AREA_STABLE"
            if no_contact and stable
            else "QUALIFIED_WATER_TOUCHES_DISCOVERY_AOI"
            if not no_contact
            else "AREA_STABILITY_NOT_YET_PROVEN"
        ),
    }


def read_aligned_evidence(aligned_directory: Path) -> dict[str, np.ndarray]:
    names = {
        "sentinel1": "sentinel1_frequency.tif",
        "sentinel2": "sentinel2_frequency.tif",
        "landsat": "landsat_frequency.tif",
        "jrc": "jrc_occurrence.tif",
        "observed": "observed_water_envelope.tif",
    }
    output: dict[str, np.ndarray] = {}
    for name, filename in names.items():
        with rasterio.open(aligned_directory / filename) as source:
            values = source.read(1).astype("float64")
            valid = source.dataset_mask() == 255
            values[~valid] = np.nan
            output[name] = values
    return output


def principal_connected_component(mask: np.ndarray, dam_barrier: np.ndarray | None = None) -> np.ndarray:
    eligible = np.asarray(mask, dtype=bool).copy()
    if dam_barrier is not None:
        if dam_barrier.shape != eligible.shape:
            raise ValueError("dam barrier is not aligned with discovery evidence")
        eligible &= ~np.asarray(dam_barrier, dtype=bool)
    labels, count = ndimage.label(eligible, structure=ndimage.generate_binary_structure(2, 2))
    if count == 0:
        raise ValueError("no qualified connected water exists in discovery AOI")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def rasterized_dam_barrier(path: Path, grid: CommonGrid, *, width_m: float = 120.0) -> np.ndarray:
    line = gpd.read_file(path).to_crs(grid.crs)
    if line.empty or not line.geometry.notna().all() or not line.geometry.is_valid.all():
        raise ValueError("dam cut-line candidate is empty or invalid")
    return rasterize(
        [(line.geometry.union_all().buffer(width_m / 2), 1)],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)


def evaluate_discovery_iteration(
    *,
    iteration: int,
    bounds_wgs84: Sequence[float],
    grid: CommonGrid,
    aligned_directory: Path,
    dam_cut_line: Path,
    config: Mapping[str, Any],
    previous_area_km2: float | None,
) -> dict[str, Any]:
    evidence = read_aligned_evidence(aligned_directory)
    observed_mode = config["boundary_modes"]["observed_connected_envelope"]
    votes, qualified = qualified_water_mask(
        **evidence,
        frequency_threshold=float(observed_mode["frequency_threshold"]),
        jrc_threshold=float(observed_mode["jrc_occurrence_threshold"]),
        minimum_votes=int(config["discovery_aoi"]["minimum_evidence_votes"]),
    )
    barrier = rasterized_dam_barrier(dam_cut_line, grid)
    principal = principal_connected_component(qualified, barrier)
    contacts = edge_contact_counts(
        principal,
        edge_width_pixels=int(config["discovery_aoi"]["edge_width_pixels"]),
    )
    area_km2 = float(np.count_nonzero(principal) * grid.resolution * grid.resolution / 1_000_000)
    change = None
    if previous_area_km2 not in (None, 0):
        change = abs(area_km2 - float(previous_area_km2)) / float(previous_area_km2)
    return {
        "iteration": int(iteration),
        "aoi_bounds_wgs84": [float(item) for item in bounds_wgs84],
        "grid": grid.manifest(),
        "grid_checksum": grid.checksum,
        "connected_water_area_km2": area_km2,
        "edge_contact_pixels": contacts,
        "area_change_relative": change,
        "qualified_water_pixels": int(np.count_nonzero(qualified)),
        "principal_component_pixels": int(np.count_nonzero(principal)),
        "multi_sensor_vote_range": [int(np.nanmin(votes)), int(np.nanmax(votes))],
        "source_coverage": {
            name: int(np.count_nonzero(np.isfinite(values))) for name, values in evidence.items()
        },
    }


def write_discovery_geometry(
    destination: Path,
    *,
    bounds_wgs84: Sequence[float],
    iteration: int,
    grid_checksum: str | None,
    status: str,
) -> Path:
    frame = gpd.GeoDataFrame(
        [
            {
                "discovery_version": "GERD_BOUNDARY_DISCOVERY_AOI_V2_CANDIDATE",
                "iteration": int(iteration),
                "approval_state": "CANDIDATE_PENDING_HUMAN_SCIENTIFIC_REVIEW",
                "status": status,
                "grid_checksum": grid_checksum,
                "geometry": box(*(float(item) for item in bounds_wgs84)),
            }
        ],
        crs="EPSG:4326",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(destination, driver="GeoJSON")
    return destination


@dataclass(frozen=True)
class UncertaintyResult:
    classes: np.ndarray
    low_pixels: int
    medium_pixels: int
    high_pixels: int
    method_version: str = "gerd-observational-boundary-uncertainty-v1"


def observational_uncertainty_classes(
    *,
    candidate: np.ndarray,
    frequencies: Sequence[np.ndarray],
    valid_counts: Sequence[np.ndarray] = (),
    jrc_occurrence: np.ndarray | None = None,
    dem_height_error: np.ndarray | None = None,
    edge_distance_pixels: int = 4,
) -> UncertaintyResult:
    """Create review classes from disagreement and evidence weakness, not design elevation."""
    mask = np.asarray(candidate, dtype=bool)
    if not frequencies or any(np.asarray(item).shape != mask.shape for item in frequencies):
        raise ValueError("uncertainty frequencies must be aligned with the candidate")
    stack = np.stack([np.asarray(item, dtype="float64") for item in frequencies])
    finite = np.isfinite(stack)
    support_count = np.count_nonzero(finite, axis=0)
    safe = np.where(finite, stack, 0.0)
    mean = np.divide(safe.sum(axis=0), support_count, out=np.zeros(mask.shape), where=support_count > 0)
    spread = np.nanmax(np.where(finite, stack, np.nan), axis=0) - np.nanmin(
        np.where(finite, stack, np.nan), axis=0
    )
    boundary = ndimage.binary_dilation(mask) ^ ndimage.binary_erosion(mask)
    boundary_zone = ndimage.binary_dilation(boundary, iterations=max(1, int(edge_distance_pixels)))
    weak_count = np.zeros(mask.shape, dtype=bool)
    if valid_counts:
        count_stack = np.stack([np.asarray(item, dtype="float64") for item in valid_counts])
        positive = count_stack[count_stack > 0]
        if positive.size:
            weak_count = np.nanmin(count_stack, axis=0) < float(np.nanpercentile(positive, 10))
    jrc_disagreement = np.zeros(mask.shape, dtype=bool)
    if jrc_occurrence is not None:
        jrc_values = np.asarray(jrc_occurrence, dtype="float64")
        jrc_disagreement = np.isfinite(jrc_values) & (
            ((mean >= 0.5) & (jrc_values < 10)) | ((mean < 0.5) & (jrc_values >= 50))
        )
    high_dem_error = np.zeros(mask.shape, dtype=bool)
    if dem_height_error is not None:
        hem = np.asarray(dem_height_error, dtype="float64")
        finite_hem = hem[np.isfinite(hem)]
        if finite_hem.size:
            high_dem_error = hem > float(np.nanpercentile(finite_hem, 90))
    high = boundary_zone & ((spread >= 0.50) | weak_count | jrc_disagreement | high_dem_error)
    medium = boundary_zone & ~high
    low = mask & ~boundary_zone
    classes = np.zeros(mask.shape, dtype="uint8")
    classes[low] = 1
    classes[medium] = 2
    classes[high] = 3
    return UncertaintyResult(
        classes=classes,
        low_pixels=int(np.count_nonzero(classes == 1)),
        medium_pixels=int(np.count_nonzero(classes == 2)),
        high_pixels=int(np.count_nonzero(classes == 3)),
    )
