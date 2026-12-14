"""Pure, testable analytics for coastal-lake monitoring."""

from core.analytics.lakes.comparisons import build_monthly_comparisons, build_seasonal_matrix
from core.analytics.lakes.indices import awei_nsh, fai, mndwi, ndci, ndvi, water_mask_area_km2

__all__ = [
    "awei_nsh",
    "build_monthly_comparisons",
    "build_seasonal_matrix",
    "fai",
    "mndwi",
    "ndci",
    "ndvi",
    "water_mask_area_km2",
]

