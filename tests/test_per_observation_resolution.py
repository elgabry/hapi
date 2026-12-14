"""Per-observation (sub-monthly) resolution layer — API contract tests.

Phase 1 of docs/design/PER_OBSERVATION_RESOLUTION_PLAN.md:
  * /reservoir/{id}/quantity?resolution=observations serves per-PASS altimetry
    level/volume (real acquisition dates, no monthly averaging) when a curve +
    assimilation altimetry exist; the default stays the monthly roll-up.
  * /reservoir/{id}/wst serves the already-stored per-overpass thermal record
    and its monthly roll-up.

All against isolated fixture databases + registries -- never the production DB.
No synthetic data is introduced: fixtures are small labelled rows.
"""
from __future__ import annotations

import sqlite3

import pytest
import yaml
from fastapi import FastAPI, HTTPException
from starlette.testclient import TestClient

import core.api.quantity as quantity
import core.api.wst as wst


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _quantity_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE reservoir_kinematics(
          asset_id TEXT NOT NULL, timestamp TEXT NOT NULL,
          fused_elevation_masl REAL NOT NULL, calculated_volume_km3 REAL NOT NULL,
          percent_filled REAL NOT NULL, net_flow_cms REAL, elevation_provenance TEXT NOT NULL,
          PRIMARY KEY(asset_id,timestamp));
        CREATE TABLE altimetry_readings(
          station_id TEXT, reservoir_id TEXT, date TEXT, level_m REAL,
          uncertainty_m REAL, source TEXT, PRIMARY KEY(station_id,date));
        CREATE TABLE insitu_stations(
          id TEXT PRIMARY KEY, reservoir_id TEXT, vertical_ref TEXT,
          status TEXT, fusion_role TEXT, datum_offset_m REAL);
        CREATE TABLE hypsometry_curve(
          reservoir_id TEXT, version TEXT, level_m REAL, volume_km3 REAL);
        CREATE TABLE water_quality(
          reservoir_id TEXT, date TEXT, n_scenes INTEGER, water_km2 REAL,
          source TEXT, PRIMARY KEY(reservoir_id,date));
        """
    )
    # GERD: an assimilation station (speaks for pool level) + a context river VS
    # (must be EXCLUDED from the per-pass overlay).
    conn.executemany(
        "INSERT INTO insitu_stations(id,reservoir_id,vertical_ref,status,"
        "fusion_role) VALUES(?,?,?,?,?)",
        [
            ("GERD_pool", "GERD", "geoid", "verified", "assimilation"),
            ("GERD_river", "GERD", "geoid", "verified", "context"),
            # NOCURVE has altimetry but no fitted curve -> observations unavailable.
            ("NOCURVE_pool", "NOCURVE", "geoid", "verified", "assimilation"),
        ],
    )
    # A fitted curve for GERD only.
    conn.executemany(
        "INSERT INTO hypsometry_curve VALUES('GERD','v_test',?,?)",
        [(600.0, 10.0), (620.0, 30.0), (640.0, 74.0)],
    )
    # Monthly kinematics (the roll-up / latest state) for both reservoirs.
    km, alt, wq = [], [], []
    for res, base in (("GERD", 610.0), ("NOCURVE", 610.0)):
        for i, (year, month) in enumerate([(2023, 2), (2023, 3), (2023, 4)]):
            level = base + i * 5.0
            km.append((res, f"{year:04d}-{month:02d}-01T00:00:00", level,
                       float(10 + i * 10), float(20 + i * 10), None, "ALTIMETRY"))
            wq.append((res, f"{year:04d}-{month:02d}-01", 5, 1400.0 + i, "Sentinel-2"))
    # GERD per-pass altimetry: TWO passes within 2023-03 (sub-monthly!) plus
    # Feb and April passes, via the ASSIMILATION station...
    for d, lvl in [("2023-02-07", 609.0), ("2023-03-05", 616.0),
                   ("2023-03-21", 618.0), ("2023-04-02", 620.0)]:
        alt.append(("GERD_pool", "GERD", f"{d}T11:00:00", lvl, 0.1, "DAHITI"))
    # ...and a CONTEXT-station reading that must NOT appear in the overlay.
    alt.append(("GERD_river", "GERD", "2023-03-15T11:00:00", 480.0, 0.1, "DAHITI"))
    # NOCURVE has assimilation altimetry but no curve.
    alt.append(("NOCURVE_pool", "NOCURVE", "2023-03-10T11:00:00", 611.0, 0.1, "DAHITI"))
    conn.executemany("INSERT INTO reservoir_kinematics VALUES(?,?,?,?,?,?,?)", km)
    conn.executemany("INSERT INTO altimetry_readings VALUES(?,?,?,?,?,?)", alt)
    conn.executemany("INSERT INTO water_quality VALUES(?,?,?,?,?)", wq)
    conn.commit()
    conn.close()


def _quantity_registry(path):
    path.write_text(yaml.safe_dump({"reservoirs": {
        "GERD": {"display_name": "GERD", "river": "Blue Nile", "status": "complete",
                 "hypsometry": {"fsl_m": 640.0, "dead_m": 600.0,
                                "gross_capacity_km3": 74.0, "dead_storage_km3": 10.0,
                                "curve_version": "v_test"}},
        "NOCURVE": {"display_name": "No curve", "river": "Blue Nile", "status": "complete",
                    "hypsometry": {"fsl_m": 640.0, "dead_m": 600.0,
                                   "gross_capacity_km3": 74.0, "curve_version": None}},
    }}))


@pytest.fixture
def quantity_api(tmp_path, monkeypatch):
    db, reg = tmp_path / "q.sqlite", tmp_path / "reservoirs.yaml"
    _quantity_db(db)
    _quantity_registry(reg)
    monkeypatch.setattr(quantity, "DB_PATH", db)
    monkeypatch.setattr(quantity, "YAML_PATH", reg)
    return quantity


def _wst_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE wst_observation(
          reservoir_id TEXT, sensor TEXT, product_id TEXT, product_version TEXT,
          acquisition_time TEXT, month TEXT, overpass TEXT, valid_water_fraction REAL,
          cloud_fraction REAL, quality_flags TEXT, spatial_aggregation_method TEXT,
          wst_mean_c REAL, wst_median_c REAL, wst_std_c REAL,
          observation_uncertainty_c REAL, n_valid_pixels INTEGER, unit TEXT,
          source_class TEXT, provider TEXT, scene_id TEXT, lineage_id INTEGER);
        CREATE TABLE wst_monthly(
          reservoir_id TEXT, product_id TEXT, product_version TEXT, month TEXT,
          n_observations INTEGER, wst_mean_of_means_c REAL, wst_min_c REAL,
          wst_max_c REAL, coverage REAL, unit TEXT, source_class TEXT,
          provider TEXT, lineage_id INTEGER);
        """
    )
    rows = [
        # clean day scene
        ("GERD", "LANDSAT_9_TIRS", "landsat_c2_l2_st", "C02", "2024-07-05T07:50:00Z",
         "2024-07", "day", 0.72, 0.1, "WST_OK", "mean", 27.5, 27.4, 0.3, None, 900,
         "degC", "SATELLITE_RETRIEVAL", "USGS", "S1", 1),
        # cloudy/shore low-coverage day scene (must be excluded by default)
        ("GERD", "LANDSAT_9_TIRS", "landsat_c2_l2_st", "C02", "2024-07-21T07:50:00Z",
         "2024-07", "day", 0.02, 0.97, "WST_LOW_COVERAGE", "mean", 41.0, 41.0, 0.5, None, 20,
         "degC", "SATELLITE_RETRIEVAL", "USGS", "S2", 1),
        # clean night scene from the S3 product (overpass filter target)
        ("GERD", "Sentinel-3A SLSTR", "s3_slstr_l2_lst", "v1", "2024-07-10T20:10:00Z",
         "2024-07", "night", 0.80, 0.05, "WST_OK", "mean", 25.0, 25.0, 0.2, 0.4, 500,
         "degC", "SATELLITE_RETRIEVAL", "CDSE", "S3", 2),
    ]
    conn.executemany(
        "INSERT INTO wst_observation VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.execute(
        "INSERT INTO wst_monthly VALUES('GERD','landsat_c2_l2_st','C02','2024-07',1,"
        "27.5,27.5,27.5,0.72,'degC','SATELLITE_RETRIEVAL','USGS',1)")
    conn.commit()
    conn.close()


@pytest.fixture
def wst_api(tmp_path, monkeypatch):
    db, reg = tmp_path / "wst.sqlite", tmp_path / "reservoirs.yaml"
    _wst_db(db)
    reg.write_text(yaml.safe_dump({"reservoirs": {
        "GERD": {"display_name": "GERD"}, "TANA": {"display_name": "Tana"}}}))
    monkeypatch.setattr(wst, "DB_PATH", db)
    monkeypatch.setattr(wst, "RESERVOIRS_PATH", reg)
    return wst


# --------------------------------------------------------------------------- #
# Quantity: per-pass altimetry overlay
# --------------------------------------------------------------------------- #
def test_quantity_default_is_monthly_and_backward_compatible(quantity_api):
    r = quantity_api.reservoir_quantity("GERD")
    assert r.resolution == "monthly"
    assert r.observations_available is True          # a curve + assimilation altimetry exist
    assert [p.date for p in r.series] == ["2023-02-01", "2023-03-01", "2023-04-01"]


def test_quantity_observations_are_sub_monthly_real_dates(quantity_api):
    r = quantity_api.reservoir_quantity("GERD", resolution="observations")
    assert r.resolution == "observations"
    dates = [p.date for p in r.series]
    # Two distinct passes inside 2023-03 that the monthly roll-up collapses to one.
    assert "2023-03-05T11:00:00" in dates and "2023-03-21T11:00:00" in dates
    assert len(r.series) == 4 > r.n - 1              # more points than the 3 monthly rows...
    assert len(r.series) > 3


def test_quantity_observations_exclude_context_station(quantity_api):
    r = quantity_api.reservoir_quantity("GERD", resolution="observations")
    # The context river VS reading (level 480) must never enter the pool overlay.
    assert all(p.level_m > 500 for p in r.series)
    assert "2023-03-15T11:00:00" not in [p.date for p in r.series]


def test_quantity_percent_filled_clamped_and_volume_on_curve(quantity_api):
    r = quantity_api.reservoir_quantity("GERD", resolution="observations")
    for p in r.series:
        assert 0.0 <= p.percent_filled <= 100.0
        assert p.area_km2 is None                    # no per-pass area source yet
    # level 620 is a curve knot -> volume exactly 30.0 km3.
    on_knot = [p for p in r.series if abs(p.level_m - 620.0) < 1e-6]
    assert on_knot and abs(on_knot[0].volume_km3 - 30.0) < 1e-6


def test_quantity_observations_unavailable_without_curve_falls_back(quantity_api):
    r = quantity_api.reservoir_quantity("NOCURVE", resolution="observations")
    assert r.observations_available is False
    # Graceful: with no overlay we still serve the monthly series.
    assert r.resolution == "monthly"
    assert [p.date for p in r.series] == ["2023-02-01", "2023-03-01", "2023-04-01"]


def test_quantity_invalid_resolution_is_422(quantity_api):
    app = FastAPI()
    app.include_router(quantity_api.router)
    client = TestClient(app)
    assert client.get("/api/v1/reservoir/GERD/quantity?resolution=daily").status_code == 422
    assert client.get("/api/v1/reservoir/GERD/quantity?resolution=observations").status_code == 200


# --------------------------------------------------------------------------- #
# WST endpoint
# --------------------------------------------------------------------------- #
def test_wst_monthly_default(wst_api):
    r = wst_api.reservoir_wst("GERD")
    assert r.resolution == "monthly"
    assert r.product == "landsat_c2_l2_st"
    assert r.observations_available is True
    assert r.n == 1 and r.series[0].date == "2024-07-01"
    assert r.series[0].wst_c == 27.5


def test_wst_observations_exclude_low_coverage_by_default(wst_api):
    r = wst_api.reservoir_wst("GERD", resolution="observations")
    assert r.resolution == "observations"
    flags = [p.quality_flags for p in r.series]
    assert "WST_LOW_COVERAGE" not in flags            # shore-contaminated scene dropped
    assert all(p.low_coverage is False for p in r.series)


def test_wst_include_low_coverage_opt_in(wst_api):
    default = wst_api.reservoir_wst("GERD", resolution="observations")
    withlow = wst_api.reservoir_wst("GERD", resolution="observations", include_low_coverage=True)
    assert len(withlow.series) == len(default.series) + 1
    assert any(p.low_coverage for p in withlow.series)


def test_wst_product_and_overpass_filter(wst_api):
    r = wst_api.reservoir_wst("GERD", resolution="observations",
                              product="s3_slstr_l2_lst", overpass="night")
    assert r.n == 1 and r.series[0].overpass == "night"
    assert r.series[0].uncertainty_c == 0.4
    assert "s3_slstr_l2_lst" in r.products_available


def test_wst_products_available_listed(wst_api):
    r = wst_api.reservoir_wst("GERD")
    assert set(r.products_available) == {"landsat_c2_l2_st", "s3_slstr_l2_lst"}


def test_wst_reservoir_without_wst(wst_api):
    r = wst_api.reservoir_wst("TANA")
    assert r.observations_available is False and r.n == 0


def test_wst_unknown_reservoir_404(wst_api):
    with pytest.raises(HTTPException) as e:
        wst_api.reservoir_wst("NOPE")
    assert e.value.status_code == 404
