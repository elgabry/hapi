"""Altimetry merge tests on the real DAHITI record."""

import numpy as np
import pandas as pd
import pytest

from src.altimetry import load_dahiti_csv
from src.altimetry.merge import (
    estimate_offset, hampel_reject, merge_series, monthly_consensus,
)

DAHITI_CSV = "data/dahiti_gerd_water_levels.csv"


@pytest.fixture(scope="module")
def dahiti():
    return load_dahiti_csv(DAHITI_CSV)


def test_offset_recovery(dahiti):
    """A constant datum shift must be recovered by the robust estimator."""
    shifted = dahiti.copy()
    shifted["level_m"] = shifted["level_m"] - 1.23
    offset, n = estimate_offset(shifted, dahiti)
    assert n >= 50
    assert abs(offset - 1.23) < 0.01


def test_hampel_keeps_filling_peaks(dahiti):
    """
    Real filling-peak observations must survive outlier rejection.
    Values are read from the record itself (DAHITI reprocessing may shift
    them); the invariant is that these DATES survive.
    """
    kept = hampel_reject(dahiti)
    for date in ["2023-10-04", "2020-08-26"]:
        assert (dahiti["date"] == pd.Timestamp(date)).any(), \
            f"expected {date} in the DAHITI record"
        assert (kept["date"] == pd.Timestamp(date)).any(), \
            f"Hampel wrongly rejected the real peak on {date}"


def test_hampel_rejects_gross_outlier(dahiti):
    corrupted = pd.concat([dahiti, pd.DataFrame([{
        "date": pd.Timestamp("2024-03-15"), "level_m": 500.0,
        "uncertainty_m": np.nan, "source": "DAHITI", "datum": "DAHITI",
    }])], ignore_index=True).sort_values("date").reset_index(drop=True)
    kept = hampel_reject(corrupted)
    # The injected 500 m point must be gone...
    assert not (kept["level_m"] == 500.0).any(), "gross outlier must be rejected"
    # ...and its presence must not cause extra rejections of real points
    kept_clean = hampel_reject(dahiti)
    assert len(kept) == len(kept_clean)


def test_monthly_consensus_structure(dahiti):
    consensus = monthly_consensus(dahiti.assign(offset_applied_m=0.0))
    assert {"date", "level_m", "sigma_m", "n_obs", "n_sources"}.issubset(
        consensus.columns)
    assert (consensus["sigma_m"] > 0).all()
    assert (consensus["n_sources"] == 1).all()
    # Monthly means must stay inside the observed level range
    assert consensus["level_m"].between(
        dahiti["level_m"].min(), dahiti["level_m"].max()).all()


def test_merge_requires_reference(dahiti):
    with pytest.raises(ValueError):
        merge_series({"G-REALM": dahiti}, reference_name="DAHITI")


def test_rate_envelope_april_2023_regression():
    """
    The persistent DAHITI outlier 2023-04-25 (581.4 m — a physically
    impossible 0.31 m/day sustained fall, contradicted by both imaging
    sensors and ICESat-2) must be rejected by the physical rate envelope,
    while the real fast-filling points around it survive:
    2022-07-29 -> 2022-08 rose at ~1 m/day during the third filling.
    """
    from src.altimetry import load_all_available
    from src.altimetry.merge import harmonize_to_reference

    sources = load_all_available(".")
    if "ICESat-2" not in sources:
        pytest.skip("ICESat-2 extract not present")
    pooled, _ = harmonize_to_reference(sources)
    kept = hampel_reject(pooled)
    assert not (kept["date"] == pd.Timestamp("2023-04-25")).any(), \
        "April 2023 DAHITI outlier must be rejected"
    for date in ["2023-03-15", "2023-07-15", "2022-07-02", "2022-07-29"]:
        assert (kept["date"] == pd.Timestamp(date)).any(), \
            f"real point {date} wrongly rejected"
