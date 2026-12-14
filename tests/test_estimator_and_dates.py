"""Estimator behavior, uncertainty propagation, and date-window tests."""

import numpy as np
import pytest

from src.analysis.corrected_water_level import (
    CorrectedWaterLevelEstimator, build_calibrated_storage_curve,
)
from src.utils.dates import month_window


@pytest.fixture(scope="module")
def curve():
    return build_calibrated_storage_curve()


def test_pre_filling_returns_none(curve):
    est = CorrectedWaterLevelEstimator(curve)
    result = est.estimate_water_level(300.0, 2019, 6)
    assert result["method"] == "pre_filling_zero"
    assert result["water_level_m"] is None


def test_baseline_binding(curve):
    calibrated = CorrectedWaterLevelEstimator(curve, subtract_river_baseline=False)
    dem_style = CorrectedWaterLevelEstimator(curve, subtract_river_baseline=True)
    r_cal = calibrated.estimate_water_level(1300.0, 2023, 9)
    r_dem = dem_style.estimate_water_level(1300.0, 2023, 9)
    assert r_cal["river_baseline_km2"] == 0.0 and not r_cal["baseline_applied"]
    assert r_dem["river_baseline_km2"] > 0 and r_dem["baseline_applied"]
    assert r_dem["water_level_m"] < r_cal["water_level_m"]


def test_datum_offset_is_instance_state(curve):
    a = CorrectedWaterLevelEstimator(curve, datum_offset_m=0.0)
    b = CorrectedWaterLevelEstimator(curve, datum_offset_m=-2.0)
    la = a.estimate_water_level(1000.0, 2023, 9)["water_level_m"]
    lb = b.estimate_water_level(1000.0, 2023, 9)["water_level_m"]
    assert abs((la - lb) - 2.0) < 1e-9
    assert a.datum_offset_m == 0.0  # H4: no class-level leakage


def test_saturation_flag(curve):
    est = CorrectedWaterLevelEstimator(curve)
    huge = float(np.max(curve.areas)) * 1.5
    result = est.estimate_water_level(huge, 2025, 9)
    assert result["curve_extrapolated"] is True
    assert result["method"] == "hypsometric_inversion_saturated"


def test_uncertainty_propagation(curve):
    est = CorrectedWaterLevelEstimator(curve)
    with_sigma = est.estimate_water_level(1300.0, 2023, 9, area_sigma_km2=50.0)
    sigma = with_sigma["level_uncertainty_m"]
    assert sigma is not None and sigma > 0
    if curve.curve_sigma_m:
        assert sigma >= curve.curve_sigma_m  # quadrature can only add
    assert with_sigma["storage_uncertainty_km3"] > 0

    no_info = est.estimate_water_level(1300.0, 2023, 9)
    if curve.curve_sigma_m is None:
        assert no_info["level_uncertainty_m"] is None  # never fabricated


def test_month_window_end_exclusive():
    """Regression for audit C4: window must reach the next month's 1st."""
    assert month_window(2024, 9) == ("2024-09-01", "2024-10-01")
    assert month_window(2024, 12) == ("2024-12-01", "2025-01-01")
    assert month_window(2024, 2) == ("2024-02-01", "2024-03-01")  # leap-proof
