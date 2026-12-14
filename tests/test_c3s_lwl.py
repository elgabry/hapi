"""C3S Lake Water Level CDR adapter -- network-free unit tests."""
from core.ingestion import c3s_lwl as C3


def test_parse_filename():
    meta = C3.parse_filename(
        "C3S_LWL_N-AFRICA_NASSER_HYLA0000152_22.80N_032.57E_altimetry_5.0_"
        "19920927_20241227_R20250228.nc")
    assert meta == {"lake": "NASSER", "station": "HYLA0000152",
                    "lat": 22.80, "lon": 32.57, "product_version": "5.0",
                    "release": "20250228", "span": ("19920927", "20241227")}
    south = C3.parse_filename(
        "C3S_LWL_S-AFRICA_VICTORIA_HYLA0000016_01.00S_033.00E_altimetry_5.0_"
        "19920928_20241229_R20250228.nc")
    assert south["lat"] == -1.00 and south["lon"] == 33.00


def test_lake_to_asset_covers_known_cdr_lakes_only():
    assert set(C3.LAKE_TO_ASSET) == {"NASSER", "ROSEIRES", "TANA", "VICTORIA"}
    assert C3.LAKE_TO_ASSET["NASSER"][0] == "NASSER_NUBIA"


def test_to_records_governed_mapping():
    meta = {"station": "HYLA0000152", "product_version": "5.0",
            "release": "20250228"}
    [rec] = C3.to_records("NASSER_NUBIA", meta,
                          [("1992-09-27T00:00:00", 178.52, 0.08)])
    assert rec.station_id == "nasser_nubia_alti_c3s_hyla0000152"
    assert rec.provider == "C3S"
    assert rec.provider_version == "5.0_R20250228"
    assert rec.level_m == 178.52 and rec.uncertainty_m == 0.08


def test_validation_role_documented():
    assert "fusion_role='validation'" in C3.__doc__
    assert "never mixed" in C3.__doc__.lower() or "DIFFERENT frame" in C3.__doc__
