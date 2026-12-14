"""TAMSAT + SMAP adapters -- network-free unit tests."""
import numpy as np

from core.ingestion import smap_sm as SM
from core.ingestion import tamsat as T
from core.ingestion.climate import ClimateRegion


def test_tamsat_identity_and_no_infill_rule():
    assert T.DATASET_ID == "tamsat_precip_monthly"
    assert T.SOURCE_CLASS == "SATELLITE_RETRIEVAL"
    assert "rfe_filled" in T.__doc__ and "NOT ingested" in T.__doc__


def test_tamsat_month_url():
    assert T.month_url("2026-09").endswith("/2026/09/rfe2026_09.v3.1.nc")
    assert T.month_filename("1983-01") == "rfe1983_01.v3.1.nc"


def test_tamsat_region_mean_weighted_and_coverage():
    lat = np.array([10.0, 11.0])
    lon = np.array([35.0, 36.0])
    rfe = np.ma.masked_invalid(np.array([[100.0, 200.0], [300.0, np.nan]]))
    mask = np.array([[True, True], [True, True]])
    value, cov = T.region_month(rfe, lat, mask)
    w10, w11 = np.cos(np.radians(10)), np.cos(np.radians(11))
    expect = (100*w10 + 200*w10 + 300*w11) / (2*w10 + w11)
    assert abs(value - expect) < 1e-9
    assert abs(cov - 0.75) < 1e-9
    assert T.region_month(rfe, lat, np.zeros((2, 2), bool)) is None


def test_tamsat_masks_rectangle():
    lat = np.array([10.25, 10.75, 11.25])
    lon = np.array([34.25, 34.75])
    reg = ClimateRegion(region_id="r", kind="reservoir", name="r",
                        geometry={"type": "Polygon", "coordinates":
                                  [[[34.0, 10.0], [35.0, 10.0], [35.0, 11.0],
                                    [34.0, 11.0], [34.0, 10.0]]]})
    m = T.region_masks(lat, lon, [reg])["r"]
    assert m.tolist() == [[True, True], [True, True], [False, False]]


def test_smap_identity_is_assimilated_model():
    assert SM.DATASET_ID == "smap_l4_sm_monthly"
    assert SM.SOURCE_CLASS == "ASSIMILATED_MODEL"
    assert "never an observation" in SM.__doc__.lower()
    assert SM.BANDS == ("sm_surface", "sm_rootzone")
