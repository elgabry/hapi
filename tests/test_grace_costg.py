"""COST-G second-lineage adapter -- network-free unit tests."""
import numpy as np

from core.ingestion import grace_costg as CG


def test_identity_second_lineage_never_primary():
    assert CG.PRODUCT_ID == "costg_gravis_rl02_l3_tws"
    assert CG.BASELINE_PERIOD == "2002-04..2020-03"      # FROM THE FILE summary
    assert "never a drop-in" in CG.__doc__ or "never the primary" in CG.__doc__


def test_region_mask_and_weighted_mean_small_grid():
    lat = np.array([10.5, 11.5])
    lon = np.array([34.5, 35.5])
    geom = {"type": "Polygon",
            "coordinates": [[[34.0, 10.0], [36.0, 10.0], [36.0, 11.0],
                             [34.0, 11.0], [34.0, 10.0]]]}
    mask = CG.region_mask(lat, lon, geom)
    assert mask.tolist() == [[True, True], [False, False]]   # only the 10.5N row

    class Rec:                                     # minimal CostgRecord stand-in
        months = ["2026-01"]
        tws = np.ma.masked_invalid(np.array([[[10.0, 20.0], [99.0, np.nan]]]))
        std = np.ma.masked_invalid(np.array([[[1.0, 2.0], [9.0, np.nan]]]))
    Rec.lat, Rec.lon = lat, lon
    rows = CG.regional_series(Rec, {"r": mask})
    [row] = rows
    assert abs(row["twsa_cm"] - 15.0) < 1e-9       # equal cos-lat weights in-row
    assert abs(row["uncertainty_cm"] - 1.5) < 1e-9
    assert row["coverage"] == 1.0
    assert row["baseline_period"] == CG.BASELINE_PERIOD


def test_absent_month_yields_no_row():
    lat = np.array([10.5]); lon = np.array([34.5])
    mask = np.array([[True]])

    class Rec:
        months = ["2026-01"]
        tws = np.ma.masked_invalid(np.array([[[np.nan]]]))
        std = np.ma.masked_invalid(np.array([[[np.nan]]]))
    Rec.lat, Rec.lon = lat, lon
    assert CG.regional_series(Rec, {"r": mask}) == []
