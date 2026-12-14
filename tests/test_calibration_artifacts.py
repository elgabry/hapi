"""Scientific regression tests for calibration artifacts (audit E3)."""

import glob
import os
import re

import numpy as np
import pytest

from src.analysis.corrected_water_level import (
    CalibrationError, build_calibrated_storage_curve,
    latest_calibration_version,
)

VERSIONS = sorted(
    m.group(1) for f in glob.glob("calibration/hypsometry_v*.csv")
    if (m := re.match(r"hypsometry_(v\d+)\.csv$", os.path.basename(f)))
)


@pytest.mark.parametrize("version", VERSIONS)
def test_artifact_monotonic_and_clean(version):
    curve = build_calibrated_storage_curve(version)
    assert np.all(np.diff(curve.elevations) > 0), "elevations must increase"
    assert np.all(np.diff(curve.areas) > 0), "areas must strictly increase"
    assert np.all(np.diff(curve.volumes) >= 0), "storage must not decrease"
    assert np.all(curve.volumes >= 0), "no negative storage"
    for arr in (curve.elevations, curve.areas, curve.volumes):
        assert not np.any(np.isnan(arr)), "no NaNs in artifact"


def test_active_curve_fsl_volume_matches_design():
    """74 km³ at FSL within 0.5% (v2+ volume legs are design-anchored)."""
    curve = build_calibrated_storage_curve()  # latest
    fsl_volume = curve.get_volume_from_elevation(640.0)
    assert abs(fsl_volume - 74.0) / 74.0 <= 0.005, (
        f"FSL volume {fsl_volume:.2f} km³ deviates >0.5% from design 74 km³")


def test_active_curve_inversion_roundtrip():
    """elevation -> area -> elevation within one grid step."""
    curve = build_calibrated_storage_curve()
    for h in np.arange(520.0, 641.0, 5.0):
        area = curve.get_area_from_elevation(h)
        h_back = curve.get_elevation_from_area(area)
        assert abs(h_back - h) <= 1.0, f"roundtrip at {h}m gave {h_back:.2f}m"


def test_active_curve_has_uncertainty():
    """v2+ artifacts must carry the curve-intrinsic sigma (audit E9)."""
    version = latest_calibration_version()
    if version == "v1":
        pytest.skip("legacy v1 has no sigma")
    curve = build_calibrated_storage_curve(version)
    assert curve.curve_sigma_m and 0 < curve.curve_sigma_m < 20


def test_loader_rejects_malformed_artifact(tmp_path):
    bad = tmp_path / "hypsometry_v9.csv"
    bad.write_text("elevation_m,area_detected_km2,volume_km3\n"
                   "500,100,0\n510,90,1\n520,120,2\n530,130,3\n")
    with pytest.raises(CalibrationError):
        build_calibrated_storage_curve("v9", calibration_dir=str(tmp_path))

    missing = tmp_path / "hypsometry_v8.csv"
    missing.write_text("elevation_m,area_km2\n500,100\n")
    with pytest.raises(CalibrationError):
        build_calibrated_storage_curve("v8", calibration_dir=str(tmp_path))

    with pytest.raises(CalibrationError):
        build_calibrated_storage_curve("v7", calibration_dir=str(tmp_path))


def test_benchmarks_artifact():
    import pandas as pd
    bm = pd.read_csv("calibration/benchmarks.csv")
    assert len(bm) >= 12
    assert {"date", "level_m", "tolerance_m"}.issubset(bm.columns)
    assert (bm["tolerance_m"] > 0).all()
    assert bm["level_m"].between(500, 645).all()


def test_calibration_performance_regression():
    """
    Lock in the v3-level performance on its own QC-passed pairs: the active
    curve must invert the pipeline's detected areas to within RMSE <= 7 m,
    |bias| <= 2 m of the merged altimetry consensus.
    """
    import pandas as pd
    version = latest_calibration_version()
    pairs_path = f"calibration/hypsometry_{version}_pairs.csv"
    if not os.path.exists(pairs_path):
        pytest.skip(f"no pairs file for {version}")
    pairs = pd.read_csv(pairs_path)
    ok = pairs[pairs["qc_flag"].isin(["ok", "single_sensor"])]
    curve = build_calibrated_storage_curve(version)
    pred = np.array([curve.get_elevation_from_area(a) for a in ok["raw_area_km2"]])
    err = pred - ok["level_consensus_m"].values
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    assert rmse <= 7.0, f"calibration regression: RMSE {rmse:.2f} m > 7 m"
    assert abs(bias) <= 2.0, f"calibration regression: bias {bias:+.2f} m > 2 m"
