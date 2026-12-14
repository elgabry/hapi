"""CLMS LSWT dekadal adapter -- network-free unit tests (dekad math, decode,
quality gating, coverage flags)."""
from datetime import date

import numpy as np

from core.ingestion import wst_clms_lswt as LW


def test_dekad_start_for():
    assert LW.dekad_start_for(date(2026, 10, 1)) == date(2026, 10, 1)
    assert LW.dekad_start_for(date(2026, 10, 10)) == date(2026, 10, 1)
    assert LW.dekad_start_for(date(2026, 10, 11)) == date(2026, 10, 11)
    assert LW.dekad_start_for(date(2026, 10, 31)) == date(2026, 10, 21)


def test_dekad_starts_window_spans_months():
    out = LW.dekad_starts(date(2026, 10, 5), date(2026, 11, 12))
    assert out == [date(2026, 10, 1), date(2026, 10, 11), date(2026, 10, 21),
                   date(2026, 11, 1), date(2026, 11, 11)]


def test_parse_lswt_name():
    meta = LW.parse_lswt_name("c_gls_LSWT_202610210000_GLOBE_SLSTRAB_v1.2.1_nc")
    assert meta == {"dekad_start": "2026-10-21", "sensor": "SLSTRAB",
                    "version": "v1.2.1"}
    assert LW.parse_lswt_name("c_gls_LSWT_202610210000_GLOBE_SLSTRAB_v1.2.1_cog") is None


def test_aggregate_quality_gate_and_degc():
    # 2x3 window: two best, one acceptable, one low-quality, one bad, one off-mask
    k = 273.15
    lswt = np.ma.masked_invalid(np.array(
        [[k + 25.0, k + 26.0, k + 24.0],
         [k + 30.0, k + 40.0, np.nan]]))
    quality = np.array([[5, 5, 4], [3, 1, 0]], dtype=np.int8)
    unc = np.ma.masked_invalid(np.full(lswt.shape, 0.25))
    s = LW.aggregate_lswt(lswt, quality, unc)
    assert s.n_lake == 5 and s.n_valid == 3            # q>=4 only
    assert abs(s.wst_mean_c - 25.0) < 1e-9             # (25+26+24)/3, degC
    assert s.uncertainty_c == 0.25
    assert s.flags == "DEKADAL_COMPOSITE,LSWT_OK"


def test_aggregate_off_mask_returns_none_and_zero_valid_is_a_gap():
    lswt = np.ma.masked_all((2, 2))
    assert LW.aggregate_lswt(lswt, np.zeros((2, 2), dtype=np.int8), None) is None
    s = LW.aggregate_lswt(lswt, np.array([[1, 2], [3, 0]], dtype=np.int8), None)
    assert s is not None and s.n_valid == 0 and s.n_lake == 3


def test_low_coverage_flag_with_large_sample_escape():
    def stats(n_valid, n_lake):
        return LW.DekadStats(25.0, 25.0, 0.5, None, n_valid, n_lake)
    assert LW.FLAG_LOW in stats(2, 100).flags              # too few pixels
    assert LW.FLAG_LOW in stats(40, 1000).flags            # 4% and small sample
    assert LW.FLAG_OK in stats(900, 50000).flags           # 1.8% BUT >500 km2 sampled
    assert LW.FLAG_OK in stats(300, 1000).flags            # 30% fraction


def test_bbox_window_descending_lat():
    lat = np.linspace(90, -90, 21600)
    lon = np.linspace(-180, 180, 43200)
    si, sj = LW.bbox_window(lat, lon, (30.5, 20.5, 33.3, 24.3))   # Nasser
    assert lat[si.start] >= 24.3 >= lat[si.start + 1] - 1e-6 or lat[si.start] >= 24.2
    assert lat[si.stop - 1] <= 20.6
    assert lon[sj.start] <= 30.6 and lon[sj.stop - 1] >= 33.2
