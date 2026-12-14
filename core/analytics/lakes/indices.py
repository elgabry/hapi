"""Sensor-agnostic lake spectral indices with explicit no-data handling.

These functions calculate dimensionless proxies only. They do not convert
indices to chlorophyll, suspended sediment, salinity, or any laboratory unit.
Classification thresholds are deliberately caller-supplied because Manzala
thresholds have not yet been scientifically approved.
"""
from __future__ import annotations

import math
from collections.abc import Iterable


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    if not (math.isfinite(numerator) and math.isfinite(denominator)) or denominator == 0:
        return None
    return numerator / denominator


def ndci(red_edge: float | None, red: float | None) -> float | None:
    """Normalized Difference Chlorophyll Index proxy, not chlorophyll concentration."""
    if red_edge is None or red is None:
        return None
    return _ratio(red_edge - red, red_edge + red)


def mndwi(green: float | None, swir1: float | None) -> float | None:
    """Modified Normalized Difference Water Index."""
    if green is None or swir1 is None:
        return None
    return _ratio(green - swir1, green + swir1)


def ndvi(nir: float | None, red: float | None) -> float | None:
    """Normalized Difference Vegetation Index."""
    if nir is None or red is None:
        return None
    return _ratio(nir - red, nir + red)


def awei_nsh(
    green: float | None,
    swir1: float | None,
    nir: float | None,
    swir2: float | None,
) -> float | None:
    """Automated Water Extraction Index for non-shadow-dominated settings."""
    values = (green, swir1, nir, swir2)
    if any(value is None or not math.isfinite(value) for value in values):
        return None
    return 4.0 * (green - swir1) - (0.25 * nir + 2.75 * swir2)


def fai(
    red: float | None,
    nir: float | None,
    swir1: float | None,
    *,
    red_wavelength_nm: float = 665.0,
    nir_wavelength_nm: float = 842.0,
    swir1_wavelength_nm: float = 1610.0,
) -> float | None:
    """Floating Algae Index proxy using an interpolated red-to-SWIR baseline."""
    values = (red, nir, swir1, red_wavelength_nm, nir_wavelength_nm, swir1_wavelength_nm)
    if any(value is None or not math.isfinite(value) for value in values):
        return None
    wavelength_span = swir1_wavelength_nm - red_wavelength_nm
    if wavelength_span == 0:
        return None
    baseline = red + (swir1 - red) * (nir_wavelength_nm - red_wavelength_nm) / wavelength_span
    return nir - baseline


def classify_above(value: float | None, *, threshold: float | None) -> bool | None:
    """Apply an explicitly approved caller threshold; no implicit default exists."""
    if value is None:
        return None
    if threshold is None:
        raise ValueError("classification threshold is SCIENTIFIC_DECISION_REQUIRED")
    return value > threshold


def water_mask_area_km2(
    water_mask: Iterable[bool | None],
    *,
    pixel_area_m2: float | Iterable[float],
    valid_mask: Iterable[bool] | None = None,
) -> dict[str, float | int | None]:
    """Calculate mapped water area and valid coverage without filling missing pixels."""
    water = list(water_mask)
    valid = list(valid_mask) if valid_mask is not None else [value is not None for value in water]
    if len(valid) != len(water):
        raise ValueError("valid_mask and water_mask lengths differ")
    areas = (
        [float(pixel_area_m2)] * len(water)
        if isinstance(pixel_area_m2, (int, float))
        else [float(value) for value in pixel_area_m2]
    )
    if len(areas) != len(water) or any(value <= 0 or not math.isfinite(value) for value in areas):
        raise ValueError("pixel areas must be finite, positive, and match the mask")
    eligible = [index for index, is_valid in enumerate(valid) if is_valid and water[index] is not None]
    total_area = sum(areas)
    valid_area = sum(areas[index] for index in eligible)
    water_area = sum(areas[index] for index in eligible if water[index] is True)
    return {
        "water_area_km2": water_area / 1_000_000.0 if eligible else None,
        "valid_fraction": valid_area / total_area if total_area else None,
        "valid_pixel_count": len(eligible),
        "water_pixel_count": sum(water[index] is True for index in eligible),
    }

