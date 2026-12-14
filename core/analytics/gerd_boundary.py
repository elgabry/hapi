"""Connected, multi-source GERD analytical-boundary candidate mechanics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class ConnectedBoundaryResult:
    candidate: np.ndarray
    connected_terrain: np.ndarray
    observed_envelope: np.ndarray
    uncertainty: np.ndarray
    excluded_disconnected: np.ndarray
    evidence_votes: np.ndarray
    component_sizes_pixels: tuple[int, ...]
    selected_component: int


def _select_seeded_component(
    eligible: np.ndarray,
    upstream_seed: tuple[int, int],
    *,
    seed_search_radius_pixels: int,
) -> tuple[np.ndarray, np.ndarray, int, tuple[int, ...]]:
    labels, component_count = ndimage.label(
        eligible, structure=ndimage.generate_binary_structure(2, 2)
    )
    if component_count == 0:
        raise ValueError("no connected candidate survives the governed controls")
    row, column = upstream_seed
    shape = eligible.shape
    if not (0 <= row < shape[0] and 0 <= column < shape[1]):
        raise ValueError("upstream seed falls outside the raster grid")
    selected = int(labels[row, column])
    if selected == 0:
        row_min = max(0, row - seed_search_radius_pixels)
        row_max = min(shape[0], row + seed_search_radius_pixels + 1)
        col_min = max(0, column - seed_search_radius_pixels)
        col_max = min(shape[1], column + seed_search_radius_pixels + 1)
        neighborhood = labels[row_min:row_max, col_min:col_max]
        candidates = neighborhood[neighborhood > 0]
        if candidates.size == 0:
            raise ValueError("upstream seed is not connected to eligible reservoir evidence")
        component_ids, counts = np.unique(candidates, return_counts=True)
        selected = int(component_ids[np.argmax(counts)])
    component_sizes = tuple(
        int(np.count_nonzero(labels == component_id))
        for component_id in range(1, component_count + 1)
    )
    return labels == selected, labels, selected, component_sizes


def build_observed_connected_candidate(
    *,
    sentinel1_frequency: np.ndarray,
    sentinel2_frequency: np.ndarray,
    landsat_frequency: np.ndarray,
    jrc_occurrence: np.ndarray,
    observed_envelope: np.ndarray,
    dam_barrier: np.ndarray,
    upstream_seed: tuple[int, int],
    frequency_threshold: float = 0.25,
    jrc_occurrence_threshold: float = 10.0,
    minimum_evidence_votes: int = 2,
    uncertainty_width_pixels: int = 3,
    seed_search_radius_pixels: int = 30,
) -> ConnectedBoundaryResult:
    """Build a connected observed-water candidate without applying a DEM threshold."""
    observed = np.asarray(observed_envelope).astype(bool)
    if observed.ndim != 2:
        raise ValueError("observed envelope must be a two-dimensional grid")
    shape = observed.shape
    s1 = _validate_grid("Sentinel-1", sentinel1_frequency, shape)
    s2 = _validate_grid("Sentinel-2", sentinel2_frequency, shape)
    landsat = _validate_grid("Landsat", landsat_frequency, shape)
    jrc = _validate_grid("JRC", jrc_occurrence, shape)
    barrier = _validate_grid("dam barrier", dam_barrier, shape).astype(bool)
    if not barrier.any():
        raise ValueError("dam barrier is empty; downstream exclusion cannot be proven")
    if not observed.any():
        raise ValueError("observed water envelope is empty")
    votes = (
        (np.asarray(s1) >= frequency_threshold).astype("uint8")
        + (np.asarray(s2) >= frequency_threshold).astype("uint8")
        + (np.asarray(landsat) >= frequency_threshold).astype("uint8")
        + (np.asarray(jrc) >= jrc_occurrence_threshold).astype("uint8")
        + observed.astype("uint8")
    )
    eligible = ((votes >= minimum_evidence_votes) | observed) & ~barrier
    candidate, labels, selected, component_sizes = _select_seeded_component(
        eligible,
        upstream_seed,
        seed_search_radius_pixels=seed_search_radius_pixels,
    )
    disconnected = eligible & ~candidate
    margin = ndimage.binary_dilation(candidate, iterations=uncertainty_width_pixels) ^ ndimage.binary_erosion(
        candidate, iterations=uncertainty_width_pixels, border_value=0
    )
    uncertainty = margin | (candidate & (votes < 3))
    return ConnectedBoundaryResult(
        candidate=candidate,
        connected_terrain=np.zeros(shape, dtype=bool),
        observed_envelope=observed,
        uncertainty=uncertainty,
        excluded_disconnected=disconnected,
        evidence_votes=votes,
        component_sizes_pixels=component_sizes,
        selected_component=selected,
    )


def _validate_grid(name: str, values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match DEM {shape}")
    return array


def build_connected_boundary_candidate(
    *,
    dem_m: np.ndarray,
    sentinel1_frequency: np.ndarray,
    sentinel2_frequency: np.ndarray,
    landsat_frequency: np.ndarray,
    jrc_occurrence: np.ndarray,
    observed_envelope: np.ndarray,
    dam_barrier: np.ndarray,
    upstream_seed: tuple[int, int],
    full_supply_level_m: float = 640.0,
    frequency_threshold: float = 0.25,
    jrc_occurrence_threshold: float = 10.0,
    minimum_evidence_votes: int = 2,
    evidence_support_buffer_pixels: int = 30,
    uncertainty_width_pixels: int = 3,
    seed_search_radius_pixels: int = 30,
) -> ConnectedBoundaryResult:
    """Select only terrain connected to the upstream pool behind a dam barrier.

    The DEM threshold is necessary but never sufficient: a pixel must also be
    supported by multi-source/observed water evidence (with a documented
    spatial support buffer) and belong to the component connected to the
    upstream seed after applying the dam cut line.
    """
    dem = np.asarray(dem_m, dtype="float64")
    if dem.ndim != 2:
        raise ValueError("DEM must be a two-dimensional grid")
    shape = dem.shape
    s1 = _validate_grid("Sentinel-1", sentinel1_frequency, shape)
    s2 = _validate_grid("Sentinel-2", sentinel2_frequency, shape)
    landsat = _validate_grid("Landsat", landsat_frequency, shape)
    jrc = _validate_grid("JRC", jrc_occurrence, shape)
    observed = _validate_grid("observed envelope", observed_envelope, shape).astype(bool)
    barrier = _validate_grid("dam barrier", dam_barrier, shape).astype(bool)
    if not barrier.any():
        raise ValueError("dam barrier is empty; downstream exclusion cannot be proven")
    if not observed.any():
        raise ValueError("observed water envelope is empty")

    finite = np.isfinite(dem)
    votes = (
        (np.asarray(s1) >= frequency_threshold).astype("uint8")
        + (np.asarray(s2) >= frequency_threshold).astype("uint8")
        + (np.asarray(landsat) >= frequency_threshold).astype("uint8")
        + (np.asarray(jrc) >= jrc_occurrence_threshold).astype("uint8")
        + observed.astype("uint8")
    )
    supported = (votes >= minimum_evidence_votes) | observed
    if evidence_support_buffer_pixels < 0:
        raise ValueError("evidence support buffer cannot be negative")
    if evidence_support_buffer_pixels:
        supported = ndimage.binary_dilation(
            supported,
            structure=ndimage.generate_binary_structure(2, 2),
            iterations=evidence_support_buffer_pixels,
        )
    terrain = finite & (dem <= full_supply_level_m) & supported & ~barrier
    candidate, labels, selected, component_sizes = _select_seeded_component(
        terrain,
        upstream_seed,
        seed_search_radius_pixels=seed_search_radius_pixels,
    )
    disconnected = terrain & ~candidate
    margin = ndimage.binary_dilation(candidate, iterations=uncertainty_width_pixels) ^ ndimage.binary_erosion(
        candidate, iterations=uncertainty_width_pixels, border_value=0
    )
    uncertainty = margin | (candidate & (votes < 3))
    return ConnectedBoundaryResult(
        candidate=candidate,
        connected_terrain=terrain,
        observed_envelope=observed,
        uncertainty=uncertainty,
        excluded_disconnected=disconnected,
        evidence_votes=votes,
        component_sizes_pixels=component_sizes,
        selected_component=selected,
    )
