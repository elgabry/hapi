"""CLMS Lake Water Quality adapter -- network-free unit tests (per-variable
flag gating, key parsing, tile selection)."""
import numpy as np

from core.ingestion import lwq_clms as LQ


def test_parse_key():
    k = ("cgls_lwq300_2024_nrt/x021/y010/2026/09/01/"
         "c_gls_LWQ300_202609010000_GLOBE_OLCI_V2.1.1_x021y010_chla_mean.tif")
    meta = LQ.parse_key(k)
    assert meta == {"dekad_start": "2026-09-01", "version": "V2.1.1",
                    "tile": "x021/y010"}


def test_per_variable_fatal_bits():
    # chla gate must reject chla_invalid(256) + contamination(1024/2048) but
    # tolerate the OR-composited cloud(4)/land(8) bits (mean used clear days).
    v, u, fatal = LQ.VARIABLES["chla"]
    assert v == "chla_mean" and fatal == 256 | 1024 | 2048
    assert LQ.VARIABLES["turbidity"][2] == 128 | 1024 | 2048
    assert LQ.VARIABLES["tsm"][2] == 512 | 1024 | 2048
    assert LQ.VARIABLES["floating_cyanobacteria"][2] == 0   # the bit IS the signal


def test_aggregate_tolerates_composite_bits_rejects_variable_invalid():
    values = np.array([10.0, 12.0, 14.0, 99.0, 50.0], dtype=np.float32)
    nodata = 9.96921e36
    #       cloud  cloud+land  clean  chla_invalid  cyano-contaminated
    flags = np.array([4, 12, 0, 256 + 4, 1024], dtype=np.float32)
    s = LQ.aggregate_variable(values, nodata, flags, LQ.QUALITY_NODATA,
                              None, None, "mg.m-3",
                              fatal_bits=LQ.VARIABLES["chla"][2])
    assert s.n_lake == 5 and s.n_valid == 3
    assert abs(s.value_mean - 12.0) < 1e-6          # 10,12,14 kept
    assert s.unit == "mg.m-3"


def test_aggregate_off_mask_none_and_low_coverage_flag():
    flags = np.full(4, LQ.QUALITY_NODATA, dtype=np.float32)
    assert LQ.aggregate_variable(np.zeros(4, np.float32), None, flags,
                                 LQ.QUALITY_NODATA, None, None, "1") is None
    s = LQ.VarStats(1.0, 1.0, 0.0, None, 2, 100, "1")
    assert LQ.FLAG_LOW in s.flags
    big = LQ.VarStats(1.0, 1.0, 0.0, None, 600, 50000, "1")
    assert LQ.FLAG_OK in big.flags                   # large-sample escape


def test_tiles_for_bbox_intersection():
    idx = {"x021/y010": [29.85, 17.85, 39.81, 25.38],
           "x024/y007": [58.70, -5.28, 68.65, 2.26]}
    assert LQ.tiles_for_bbox(idx, (30.5, 20.5, 33.3, 24.3)) == ["x021/y010"]
    assert LQ.tiles_for_bbox(idx, (0, 0, 1, 1)) == []


# --- ARCHIVE turbidity backfill (older Calimnos processor, distinct product) --- #

def test_archive_collection_resolver():
    assert LQ.archive_collection_for("2016-01-01") == LQ.ARCHIVE_COLLECTION_OLCI
    assert LQ.archive_collection_for("2024-12-21") == LQ.ARCHIVE_COLLECTION_OLCI
    assert LQ.archive_collection_for("2008-08-01") == LQ.ARCHIVE_COLLECTION_MERIS
    assert LQ.archive_collection_for("2013-06-01") is None   # Envisat->S3 gap, no data
    assert LQ.archive_collection_for("2015-12-21") is None   # still the gap
    assert LQ.archive_collection_for("2025-11-01") is None   # NRT era, other product
    assert LQ.ARCHIVE_DATASET_ID != LQ.DATASET_ID            # never conflated


def test_archive_sensor_resolver_and_meris_regex():
    assert LQ.archive_sensor_for("2008-08-01") == LQ.ARCHIVE_SENSOR_MERIS
    assert LQ.archive_sensor_for("2018-08-01") == LQ.ARCHIVE_SENSOR
    assert LQ.ARCHIVE_SENSOR_MERIS != LQ.ARCHIVE_SENSOR
    # the name regex must match BOTH sensor tags (same CDR, different instrument)
    meris = ("cgls_lwq300_2002_2012/x015/y008/2008/08/01/"
             "c_gls_LWQ300_200808010000_GLOBE_MERIS_V1.3.0_x015y008_turbidity_mean.tif")
    olci = ("cgls_lwq300_2016_2024/x015/y008/2018/08/01/"
            "c_gls_LWQ300_201808010000_GLOBE_OLCI_V1.3.0_x015y008_turbidity_mean.tif")
    assert LQ.parse_key(meris)["version"] == "V1.3.0"
    assert LQ.parse_key(olci)["tile"] == "x015/y008"


def test_aggregate_archive_turbidity_num_obs_mask_and_sigma():
    # num_obs>0 is the observed-lake mask; turbidity nodata = no retrieval;
    # uncertainty is the mean within-composite sigma over valid pixels.
    nd = 9.96921e36
    turb = np.array([0.6, 2.0, nd, 10.0, 5.0], dtype=np.float32)  # 4 valid retrievals
    sigma = np.array([0.1, 0.2, nd, 0.4, 0.3], dtype=np.float32)
    numobs = np.array([5, 4, 3, 2, 0], dtype=np.float32)         # last pixel unobserved
    s = LQ.aggregate_archive_turbidity(turb, nd, sigma, nd, numobs, 0.0)
    assert s.n_lake == 4                 # num_obs>0 (the 0 pixel excluded)
    assert s.n_valid == 3                # of those, 3 have a finite non-nodata turbidity
    assert abs(s.value_mean - (0.6 + 2.0 + 10.0) / 3) < 1e-5
    assert abs(s.uncertainty_mean - (0.1 + 0.2 + 0.4) / 3) < 1e-5


def test_aggregate_archive_turbidity_none_when_unobserved_and_low_coverage():
    nd = 9.96921e36
    # no observed lake pixels in the window -> None (asset off this tile/dekad)
    assert LQ.aggregate_archive_turbidity(
        np.full(4, nd, np.float32), nd, None, None,
        np.zeros(4, np.float32), 0.0) is None
    # sparse valid pixels relative to the observed lake -> LWQ_LOW_COVERAGE
    turb = np.array([1.0, nd, nd, nd, nd], dtype=np.float32)
    numobs = np.full(5, 5, dtype=np.float32)
    s = LQ.aggregate_archive_turbidity(turb, nd, None, None, numobs, 0.0)
    assert s.n_valid == 1 and s.n_lake == 5 and LQ.FLAG_LOW in s.flags
