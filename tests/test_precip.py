"""CHIRPS + IMERG precipitation ingestion tests (INWO-M2-PRECIP-001).

GEE-free by default. Covers, on small LABELLED in-memory fixtures (never the
production fetch path):
  - unit-conversion correctness against HAND-COMPUTED values (CHIRPS daily mm/day
    SUMMED -> mm/month identity; IMERG mm/hr -> mm/month via hours_in_month,
    month-length aware) -- no silent unit errors;
  - the precip variable specs convert region-reduced raw values correctly, are
    labelled SATELLITE_RETRIEVAL, unit mm/month, and record a SUM (flux) reducer;
  - CHIRPS is PRIMARY / IMERG is COMPARISON, kept as DISTINCT dataset_ids /
    versions / providers (never conflated);
  - region aggregation on a labelled grid+mask reuses the shared masked_reduce
    (NaN = ABSENT, coverage reported, raises-not-zero);
  - CSV round-trip reproduces rows on a NO-NETWORK rebuild, with source_class=
    'SATELLITE_RETRIEVAL' + unit on every row, product identity preserved, IMERG
    randomError uncertainty preserved (and NULL stays NULL), absence kept;
  - no fabricated months (missing stays missing);
  - datasets.yaml registers both as SATELLITE_RETRIEVAL with the right providers.

Live-GEE smoke tests are gated to SKIP when `ee` is unavailable / not initialised.
"""
import importlib.util
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.ingestion import chirps as CH
from core.ingestion import climate as C
from core.ingestion import climate_store as CS
from core.ingestion import imerg as IM

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "core" / "db" / "schema.sql"


class _InfoValue:
    def __init__(self, value):
        self.value = value

    def getInfo(self):
        return self.value


class _ImergTestImage:
    def __init__(self, bands):
        self.bands = bands

    def bandNames(self):
        return _InfoValue(self.bands)

    def set(self, name, value):
        return self


class _ImergTestCollection:
    def __init__(self, count, bands=()):
        self.count = count
        self.bands = list(bands)
        self.first_calls = 0
        self.select_calls = 0

    def sort(self, *args):
        return self

    def filterDate(self, *args):
        return self

    def size(self):
        return _InfoValue(self.count)

    def first(self):
        self.first_calls += 1
        return _ImergTestImage(self.bands)

    def select(self, *args):
        self.select_calls += 1
        return self

    def map(self, function):
        function(_ImergTestImage(self.bands))
        return self

    def aggregate_array(self, name):
        return _InfoValue([self.bands] * self.count)


def _imerg_provider_with_collection(collection):
    ee = SimpleNamespace(
        Geometry=lambda geometry, geodesic=False: geometry,
        Image=lambda image: image,
        ImageCollection=lambda collection_id: collection,
    )
    return IM.ImergProvider(_ee=ee)


# ===========================================================================
# 1. Unit conversions vs hand-computed values (no silent unit errors).
# ===========================================================================
def test_hours_in_month_leap_aware():
    assert C.hours_in_month("2020-07") == 31 * 24        # 744
    assert C.hours_in_month("2021-02") == 28 * 24        # 672
    assert C.hours_in_month("2020-02") == 29 * 24        # 696 (leap)


def test_imerg_mm_per_hour_to_mm_month_hand_computed():
    # 0.32741176 mm/hr over July (744 h) = 243.594 mm/month (matches GEE probe).
    v = C.mm_per_hour_to_mm_month(0.32741176247726383, "2020-07")
    assert v == pytest.approx(0.32741176247726383 * 744.0)
    assert v == pytest.approx(243.594, abs=1e-2)
    # month-length matters: 1 mm/hr over Feb-2021 (672 h) = 672 mm; Feb-2020 = 696
    assert C.mm_per_hour_to_mm_month(1.0, "2021-02") == pytest.approx(672.0)
    assert C.mm_per_hour_to_mm_month(1.0, "2020-02") == pytest.approx(696.0)
    # exactly 0 -> 0 (no fabrication)
    assert C.mm_per_hour_to_mm_month(0.0, "2020-07") == 0.0


def test_imerg_empty_month_returns_absence_without_first_or_select():
    collection = _ImergTestCollection(0)
    provider = _imerg_provider_with_collection(collection)
    region = C.ClimateRegion(
        region_id="lake:manzala",
        kind="coastal_lagoon_provisional_monitoring_boundary",
        name="Lake Manzala",
        geometry={"type": "Point", "coordinates": [32.0, 31.2]},
    )

    assert provider.reduce_region_months(region, start="2026-07", end="2026-07") == []
    assert collection.first_calls == 0
    assert collection.select_calls == 0


def test_imerg_missing_precipitation_band_reports_source_schema_change():
    collection = _ImergTestCollection(1, bands=("randomError",))
    provider = _imerg_provider_with_collection(collection)
    region = C.ClimateRegion(
        region_id="lake:manzala",
        kind="coastal_lagoon_provisional_monitoring_boundary",
        name="Lake Manzala",
        geometry={"type": "Point", "coordinates": [32.0, 31.2]},
    )

    with pytest.raises(IM.ImergSourceSchemaChangedError) as error:
        provider.reduce_region_months(region, start="2026-07", end="2026-07")
    assert error.value.actual_bands == ["randomError"]
    assert collection.select_calls == 0


def test_imerg_nonempty_collection_validates_precipitation_on_every_image():
    assert IM.validate_imerg_source_bands([
        ["precipitation", "randomError"],
        ["precipitation", "randomError"],
    ]) is True
    assert IM.validate_imerg_source_bands([["precipitation"]]) is False
    with pytest.raises(IM.ImergSourceSchemaChangedError):
        IM.validate_imerg_source_bands([
            ["precipitation", "randomError"],
            ["randomError"],
        ])


def test_chirps_mm_per_day_sum_to_mm_month_identity():
    # CHIRPS per-cell monthly total is ALREADY a mm/month depth (daily mm summed
    # in GEE); the conversion is a documented identity.
    assert C.mm_per_day_sum_to_mm_month(228.82848) == pytest.approx(228.82848)
    assert C.mm_per_day_sum_to_mm_month(0.0) == 0.0


# ===========================================================================
# 2. Precip variable specs: correct conversions + labelling + SUM reducer.
# ===========================================================================
def test_chirps_variable_spec():
    spec = CH.PRECIPITATION
    assert spec.name == "precipitation"
    assert spec.unit == "mm/month"
    assert spec.reducer == "sum"            # precip SUMMED in time (flux), not mean
    assert spec.is_flux is True
    assert spec.raw_bands == ("precipitation",)
    # applies the mm/day-sum -> mm/month identity
    assert spec.apply([228.82848], "2020-07") == pytest.approx(228.82848)


def test_imerg_variable_spec():
    spec = IM.PRECIPITATION
    assert spec.name == "precipitation"
    assert spec.unit == "mm/month"
    assert spec.reducer == "sum"
    assert spec.is_flux is True
    assert spec.raw_bands == ("precipitation",)
    # applies mm/hr -> mm/month (month-length aware)
    assert spec.apply([0.32741176247726383], "2020-07") == pytest.approx(243.594, abs=1e-2)
    # the SAME raw rate in Feb yields a smaller monthly total (fewer hours)
    assert spec.apply([1.0], "2021-02") == pytest.approx(672.0)


def test_both_products_are_satellite_retrieval_never_gauge_or_groundwater():
    for mod in (CH, IM):
        assert mod.SOURCE_CLASS == "SATELLITE_RETRIEVAL"
        assert mod.SOURCE_CLASS not in ("OBSERVATION", "GROUNDWATER", "IN_SITU")
    # notes document the retrieval nature honestly (blends stations / gauge-adjusted)
    assert "SATELLITE_RETRIEVAL" in CH.PRECIPITATION.note
    assert "SATELLITE_RETRIEVAL" in IM.PRECIPITATION.note


def test_chirps_primary_imerg_comparison_distinct_products():
    # DISTINCT dataset_ids, versions, providers, collections -> never conflated.
    assert CH.DATASET_ID != IM.DATASET_ID
    assert CH.DATASET_VERSION != IM.DATASET_VERSION
    assert CH.PROVIDER != IM.PROVIDER
    assert CH.COLLECTION_ID != IM.COLLECTION_ID
    # roles are explicit in the module docstrings
    assert "PRIMARY" in CH.__doc__
    assert "COMPARISON" in IM.__doc__
    # CHIRPS note says primary, IMERG note says comparison
    assert "PRIMARY" in CH.PRECIPITATION.note
    assert "COMPARISON" in IM.PRECIPITATION.note


def test_variable_apply_arity_guard():
    with pytest.raises(ValueError):
        CH.PRECIPITATION.apply([1.0, 2.0], "2020-07")   # only 1 raw band


# ===========================================================================
# 3. Region aggregation: per-cell total then area-weighted spatial MEAN.
# ===========================================================================
def test_precip_spatial_mean_of_per_cell_totals_not_a_spatial_sum():
    # Per-cell monthly TOTALS (mm/month) over a 2x2 grid; the region aggregate is
    # the area-weighted spatial MEAN (a basin-mean DEPTH), NOT a spatial sum.
    totals = np.array([[100.0, 120.0], [140.0, 160.0]])
    w = np.ones((2, 2))
    mask = np.ones((2, 2), dtype=bool)
    val, cov = C.masked_reduce(totals, w, mask, "mean")
    assert val == pytest.approx((100 + 120 + 140 + 160) / 4.0)   # 130 mm/month depth
    assert cov == pytest.approx(1.0)
    # a spatial SUM (520) would be wrong for a depth -> confirm we did not use it
    assert val != pytest.approx(520.0)


def test_precip_region_nan_is_absent_and_reduces_coverage():
    totals = np.array([100.0, np.nan, 140.0, 160.0])
    w = np.ones(4)
    mask = np.ones(4, dtype=bool)
    val, cov = C.masked_reduce(totals, w, mask, "mean")
    assert val == pytest.approx((100 + 140 + 160) / 3.0)   # NaN excluded, not 0
    assert cov == pytest.approx(3.0 / 4.0)


def test_precip_region_no_valid_pixel_raises_never_zero():
    with pytest.raises(ValueError):
        C.masked_reduce(np.array([np.nan, np.nan]), np.ones(2),
                        np.array([1, 1], dtype=bool), "mean")


# ===========================================================================
# 4. CHIRPS prelim/final + IMERG final.
# ===========================================================================
def test_chirps_revision_state_prelim_trailing_then_final():
    last = "2026-05"
    assert CH.revision_state_for_month("2026-05", last) == "preliminary"
    assert CH.revision_state_for_month("2026-04", last) == "preliminary"
    assert CH.revision_state_for_month("2026-03", last) == "final"
    assert CH.revision_state_for_month("2000-01", last) == "final"


# ===========================================================================
# 5. CSV round-trip: no-network rebuild reproduces rows (both products).
# ===========================================================================
def _fixture_db():
    """In-memory DB from the tracked schema + both precip registry rows."""
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(":memory:")
    for s in (s.strip() for s in ddl.split(";")):
        if s.upper().startswith("CREATE TABLE"):
            conn.execute(s + ";")
    for did, prov in (("chirps_precip_monthly", "UCSB-CHG"),
                      ("imerg_precip_monthly", "NASA GPM")):
        conn.execute(
            "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
            "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
            "storage_kind) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (did, "P", prov, "precipitation", "mm/month", "SATELLITE_RETRIEVAL",
             "sat", "monthly", 0, 0, "tabular"))
    return conn


def _chirps_month(**kw):
    return C.ClimateMonth(
        dataset_id=CH.DATASET_ID, dataset_version=CH.DATASET_VERSION,
        provider=CH.PROVIDER, source_class=CH.SOURCE_CLASS,
        variable="precipitation", unit="mm/month", **kw)


def _imerg_month(**kw):
    return C.ClimateMonth(
        dataset_id=IM.DATASET_ID, dataset_version=IM.DATASET_VERSION,
        provider=IM.PROVIDER, source_class=IM.SOURCE_CLASS,
        variable="precipitation", unit="mm/month", **kw)


def test_chirps_csv_roundtrip_no_network(tmp_path):
    months = [
        _chirps_month(region_id="nile_basin", region_kind="basin", month="2020-07",
                      value=228.828, coverage=1.0, uncertainty=None, revision_state="final"),
        _chirps_month(region_id="GERD", region_kind="reservoir", month="2020-07",
                      value=195.4, coverage=1.0, uncertainty=None, revision_state="final"),
        _chirps_month(region_id="GERD", region_kind="reservoir", month="2026-05",
                      value=12.0, coverage=1.0, uncertainty=None, revision_state="preliminary"),
    ]
    CS.write_climate_csvs(tmp_path, CH.DATASET_ID,
                          series_rows=[CS.series_row(m) for m in months], gap_rows=[])
    conn = _fixture_db()
    counts = CS.reingest_climate_csv(conn, tmp_path, CH.DATASET_ID,
                                     git_commit="c", processing_version="p",
                                     spatial_support="chirps_0p05deg")
    assert counts["climate_monthly"] == 3
    tot, sat = conn.execute(
        "SELECT COUNT(*), SUM(source_class='SATELLITE_RETRIEVAL') "
        "FROM climate_monthly WHERE dataset_id=?", (CH.DATASET_ID,)).fetchone()
    assert tot == sat == 3
    # product identity carried on every row
    ids = {r[0] for r in conn.execute(
        "SELECT dataset_version FROM climate_monthly WHERE dataset_id=?",
        (CH.DATASET_ID,)).fetchall()}
    assert ids == {CH.DATASET_VERSION}
    # units + NULL uncertainty preserved
    assert conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE unit='mm/month'").fetchone()[0] == 3
    assert conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE uncertainty IS NULL").fetchone()[0] == 3
    # preliminary survives
    assert conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE revision_state='preliminary'"
    ).fetchone()[0] == 1


def test_imerg_csv_roundtrip_preserves_randomError_uncertainty(tmp_path):
    months = [
        _imerg_month(region_id="nile_basin", region_kind="basin", month="2020-07",
                     value=243.594, coverage=1.0, uncertainty=45.15, revision_state="final"),
        # a month with no error band -> NULL uncertainty stays NULL
        _imerg_month(region_id="GERD", region_kind="reservoir", month="2020-08",
                     value=180.0, coverage=1.0, uncertainty=None, revision_state="final"),
    ]
    CS.write_climate_csvs(tmp_path, IM.DATASET_ID,
                          series_rows=[CS.series_row(m) for m in months], gap_rows=[])
    conn = _fixture_db()
    counts = CS.reingest_climate_csv(conn, tmp_path, IM.DATASET_ID,
                                     git_commit="c", processing_version="p",
                                     spatial_support="imerg_0p1deg")
    assert counts["climate_monthly"] == 2
    # the published randomError uncertainty is preserved (not fabricated, not zeroed)
    u = conn.execute(
        "SELECT uncertainty FROM climate_monthly WHERE dataset_id=? AND month='2020-07'",
        (IM.DATASET_ID,)).fetchone()[0]
    assert u == pytest.approx(45.15)
    # the absent-error month stays NULL (never 0)
    u2 = conn.execute(
        "SELECT uncertainty FROM climate_monthly WHERE dataset_id=? AND month='2020-08'",
        (IM.DATASET_ID,)).fetchone()[0]
    assert u2 is None
    # all SATELLITE_RETRIEVAL, all final
    assert conn.execute(
        "SELECT COUNT(*) FROM climate_monthly WHERE dataset_id=? AND source_class="
        "'SATELLITE_RETRIEVAL' AND revision_state='final'", (IM.DATASET_ID,)
    ).fetchone()[0] == 2


def test_chirps_and_imerg_stay_distinct_datasets_in_db(tmp_path):
    ch = [_chirps_month(region_id="nile_basin", region_kind="basin", month="2020-07",
                        value=228.828, coverage=1.0, uncertainty=None, revision_state="final")]
    im = [_imerg_month(region_id="nile_basin", region_kind="basin", month="2020-07",
                       value=243.594, coverage=1.0, uncertainty=44.0, revision_state="final")]
    CS.write_climate_csvs(tmp_path, CH.DATASET_ID,
                          series_rows=[CS.series_row(m) for m in ch], gap_rows=[])
    CS.write_climate_csvs(tmp_path, IM.DATASET_ID,
                          series_rows=[CS.series_row(m) for m in im], gap_rows=[])
    conn = _fixture_db()
    CS.reingest_climate_csv(conn, tmp_path, CH.DATASET_ID, git_commit="c",
                            processing_version="p", spatial_support="chirps_0p05deg")
    CS.reingest_climate_csv(conn, tmp_path, IM.DATASET_ID, git_commit="c",
                            processing_version="p", spatial_support="imerg_0p1deg")
    # SAME region-month, but TWO distinct rows (distinct dataset_id) -> not conflated
    rows = conn.execute(
        "SELECT dataset_id, value FROM climate_monthly WHERE region_id='nile_basin' "
        "AND variable='precipitation' AND month='2020-07' ORDER BY dataset_id").fetchall()
    assert len(rows) == 2
    by_id = dict(rows)
    assert by_id[CH.DATASET_ID] == pytest.approx(228.828)
    assert by_id[IM.DATASET_ID] == pytest.approx(243.594)
    assert by_id[CH.DATASET_ID] != by_id[IM.DATASET_ID]


def test_no_fabricated_months(tmp_path):
    # Only 2020-07 written for CHIRPS basin; 2020-08 must NOT appear.
    m = [_chirps_month(region_id="nile_basin", region_kind="basin", month="2020-07",
                       value=228.828, coverage=1.0, uncertainty=None, revision_state="final")]
    CS.write_climate_csvs(tmp_path, CH.DATASET_ID,
                          series_rows=[CS.series_row(x) for x in m], gap_rows=[])
    conn = _fixture_db()
    CS.reingest_climate_csv(conn, tmp_path, CH.DATASET_ID, git_commit="c",
                            processing_version="p", spatial_support="chirps_0p05deg")
    present = [r[0] for r in conn.execute(
        "SELECT month FROM climate_monthly WHERE dataset_id=? AND region_id='nile_basin'",
        (CH.DATASET_ID,)).fetchall()]
    assert present == ["2020-07"]


# ===========================================================================
# 6. datasets.yaml registration.
# ===========================================================================
def test_datasets_yaml_registers_both_precip_products():
    import yaml
    cfg = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())["datasets"]
    ch = cfg["chirps_precip_monthly"]
    im = cfg["imerg_precip_monthly"]
    assert ch["source_class"] == "SATELLITE_RETRIEVAL" and ch["provider"] == "UCSB-CHG"
    assert im["source_class"] == "SATELLITE_RETRIEVAL" and im["provider"] == "NASA GPM"
    assert ch["unit"] == "mm/month" and im["unit"] == "mm/month"
    # CHIRPS primary / IMERG comparison documented in the notes
    assert "PRIMARY" in ch["notes"] and "COMPARISON" in im["notes"]


# ===========================================================================
# 7. Live-GEE smoke (SKIP when ee unavailable) -- verify endpoints FROM COLLECTION.
# ===========================================================================
@pytest.mark.skipif(importlib.util.find_spec("ee") is None,
                    reason="earthengine-api not installed")
def test_live_chirps_endpoint_and_one_region_month():
    try:
        p = CH.ChirpsProvider()
        first, last, n = p.endpoint_bounds()
    except Exception as e:
        pytest.skip(f"GEE unavailable/uninitialised: {type(e).__name__}: {e}")
    assert first <= "1981-02" and last >= "2024-01" and n > 10000
    regions = C.load_climate_regions(
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson", ROOT / "reservoirs.yaml")
    gerd = next(r for r in regions if r.region_id == "GERD")
    rows = p.reduce_region_months(gerd, start="2020-07", end="2020-07", last_month=last)
    assert len(rows) == 1
    r = rows[0]
    assert r.unit == "mm/month" and r.source_class == "SATELLITE_RETRIEVAL"
    assert 50.0 < r.value < 500.0     # sane Blue-Nile July rainfall depth


@pytest.mark.skipif(importlib.util.find_spec("ee") is None,
                    reason="earthengine-api not installed")
def test_live_imerg_endpoint_and_one_region_month():
    try:
        p = IM.ImergProvider()
        first, last, n = p.endpoint_bounds()
    except Exception as e:
        pytest.skip(f"GEE unavailable/uninitialised: {type(e).__name__}: {e}")
    assert first <= "1998-02" and last >= "2024-01" and n > 200
    regions = C.load_climate_regions(
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson", ROOT / "reservoirs.yaml")
    gerd = next(r for r in regions if r.region_id == "GERD")
    rows = p.reduce_region_months(gerd, start="2020-07", end="2020-07", last_month=last)
    assert len(rows) == 1
    r = rows[0]
    assert r.unit == "mm/month" and r.source_class == "SATELLITE_RETRIEVAL"
    assert 50.0 < r.value < 500.0
    assert r.revision_state == "final"      # monthly V07 is Final
    assert r.uncertainty is not None and r.uncertainty > 0   # randomError propagated


# --------------------------------------------------------------------------- #
# CHIRPS v3 migration lineage (core/ingestion/chirps3.py)
# --------------------------------------------------------------------------- #
def test_chirps3_is_a_distinct_lineage_from_v2():
    from core.ingestion import chirps3 as CH3
    # DISTINCT dataset_id, version, collection, provider string -> the two
    # series can never be mixed into one record (v3 is systematically wetter).
    assert CH3.DATASET_ID != CH.DATASET_ID
    assert CH3.DATASET_VERSION != CH.DATASET_VERSION
    assert CH3.COLLECTION_ID != CH.COLLECTION_ID
    assert CH3.COLLECTION_ID == "UCSB-CHC/CHIRPS/V3/DAILY_RNL"
    assert CH3.PROVIDER == "UCSB-CHC" and CH.PROVIDER == "UCSB-CHG"
    # migration role + never-mix rule documented in the module docstring
    assert "MIGRATION" in CH3.__doc__
    assert "NEVER mixed" in CH3.__doc__


def test_chirps3_provider_identity_and_inherited_reducer():
    from core.ingestion import chirps3 as CH3
    p = CH3.Chirps3Provider()
    assert p.dataset_id == "chirps3_precip_monthly"
    assert p.dataset_version == "CHIRPS_DAILY_V3P0_RNL"
    assert p.collection_id == CH3.COLLECTION_ID
    assert p.source_class == "SATELLITE_RETRIEVAL"
    # the reducer/variable spec is INHERITED UNCHANGED from v2 (same physics):
    assert p.variables == CH.VARIABLES
    assert CH3.PRECIPITATION is CH.PRECIPITATION
    assert type(p).reduce_region_months is CH.ChirpsProvider.reduce_region_months


# --------------------------------------------------------------------------- #
# IMERG V07 Final record freeze (provider end-of-production, roadmap P0-2)
# --------------------------------------------------------------------------- #
def test_imerg_v07_record_end_is_documented_and_well_formed():
    # the frozen end is a real month key and matches the verified collection end
    assert IM.V07_FINAL_RECORD_END == "2025-09"
    # the freeze and the successor plan are documented where readers look
    assert "FROZEN" in IM.__doc__
    assert "V08" in IM.__doc__
    # V08 is a NEW lineage: no candidate collection may equal the V07 one
    assert IM.COLLECTION_ID not in IM.V08_CANDIDATE_COLLECTIONS
    assert all(c.startswith("NASA/GPM_L3/") for c in IM.V08_CANDIDATE_COLLECTIONS)
