"""ICESat-2 ATL13 adapter -- network-free unit tests."""
import numpy as np

from core.ingestion import atl13 as A


def test_parse_granule_name_both_products():
    ql = A.parse_granule_name("ATL13QL_20261102104310_07733301_007_01.h5")
    assert ql == {"product": "ATL13QL",
                  "observation_date": "2026-11-02T10:43:10",
                  "provider_version": "ATL13QL_v007"}
    fin = A.parse_granule_name("ATL13_20261102104310_07733301_007_01.h5")
    assert fin["product"] == "ATL13"
    # SAME observation instant -> the governed version chain supersedes QL
    assert fin["observation_date"] == ql["observation_date"]
    assert fin["provider_version"] != ql["provider_version"]


def test_mask_verified_assets_exclude_gerd_and_jnr():
    assert "GERD" not in A.ATL13_ASSETS            # pool absent from the mask
    assert "JULIUS_NYERERE" not in A.ATL13_ASSETS
    assert "MEROWE" not in A.ATL13_ASSETS          # refid conflates pool + river stage
    assert set(A.ATL13_ASSETS) == {"VICTORIA", "NASSER_NUBIA", "TANA"}


def test_to_record_mapping():
    meta = A.parse_granule_name("ATL13QL_20261102104310_07733301_007_01.h5")
    rec = A.to_record("VICTORIA", meta,
                      {"median_m": 1136.234, "n": 120, "std_m": 0.05,
                       "err_mean_m": 0.08, "refid": 16})
    assert rec.station_id == "victoria_alti_icesat2_atl13"
    assert rec.level_m == 1136.234 and rec.uncertainty_m == 0.08
    assert rec.provider == "ICESat-2"
    assert rec.provider_record_id == "ATL13QL:2026-11-02T10:43:10@VICTORIA"


def test_quality_gates_documented():
    assert A.STDEV_MAX_M == 0.5 and A.MIN_POINTS == 5
    assert "fusion_role='validation'" in A.__doc__
    assert "SUPERSEDES" in A.__doc__


def test_canonical_refids_pin_main_pool():
    # every mask-verified asset has a committed main-pool refid; excludes GERD/JNR
    assert set(A.ATL13_REFID) == set(A.ATL13_ASSETS)
    assert A.ATL13_REFID["NASSER_NUBIA"] == 2210000152    # not the Toshka spillway lakes
