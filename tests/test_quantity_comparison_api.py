"""Focused API-layer tests for the reservoir comparison/seasonal contracts.

The route functions are exercised against an isolated SQLite database and YAML
registry. This avoids touching the production observatory database.
"""
import sqlite3

import pytest
import yaml
from fastapi import HTTPException

import core.api.quantity as quantity


def _fixture_database(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE reservoir_kinematics(
          asset_id TEXT NOT NULL, timestamp TEXT NOT NULL,
          fused_elevation_masl REAL NOT NULL, calculated_volume_km3 REAL NOT NULL,
          percent_filled REAL NOT NULL, net_flow_cms REAL,
          estimated_inflow_cms REAL, estimated_outflow_cms REAL,
          elevation_provenance TEXT NOT NULL,
          PRIMARY KEY(asset_id,timestamp)
        );
        CREATE TABLE altimetry_readings(
          station_id TEXT, reservoir_id TEXT, date TEXT, level_m REAL,
          uncertainty_m REAL, source TEXT, PRIMARY KEY(station_id,date)
        );
        CREATE TABLE insitu_stations(
          id TEXT PRIMARY KEY, reservoir_id TEXT, vertical_ref TEXT,
          status TEXT, fusion_role TEXT, datum_offset_m REAL
        );
        CREATE TABLE water_quality(
          reservoir_id TEXT, date TEXT, n_scenes INTEGER, water_km2 REAL,
          source TEXT, PRIMARY KEY(reservoir_id,date)
        );
        """
    )
    for reservoir in ("ROSEIRES", "GERD"):
        connection.execute(
            "INSERT INTO insitu_stations(id,reservoir_id,vertical_ref,status,"
            "fusion_role) VALUES(?,?,?,?,?)",
            (f"{reservoir}_station", reservoir, "geoid", "verified", "assimilation"),
        )
    rows = []
    altimetry = []
    for year in range(2021, 2027):
        for month in (6, 7):
            value = float(year - 2020) + month / 100
            for reservoir in ("ROSEIRES", "GERD"):
                rows.append(
                    (
                        reservoir,
                        f"{year:04d}-{month:02d}-01T00:00:00",
                        480.0 + value,
                        value,
                        50.0 + value,
                        None,
                        None,
                        None,
                        "ALTIMETRY",
                    )
                )
                altimetry.append(
                    (
                        f"{reservoir}_station",
                        reservoir,
                        f"{year:04d}-{month:02d}-15T00:00:00",
                        480.0 + value,
                        0.1,
                        "DAHITI",
                    )
                )
    connection.executemany("INSERT INTO reservoir_kinematics VALUES(?,?,?,?,?,?,?,?,?)", rows)
    connection.executemany("INSERT INTO altimetry_readings VALUES(?,?,?,?,?,?)", altimetry)
    connection.commit()
    connection.close()


def _fixture_yaml(path):
    path.write_text(
        yaml.safe_dump(
            {
                "quantity_comparisons": {
                    "minimum_valid_years_for_five_year_average": 3,
                    "default_seasonal_year_count": 6,
                },
                "reservoirs": {
                    "ROSEIRES": {
                        "display_name": "Roseires",
                        "river": "Blue Nile",
                        "status": "complete",
                        "hypsometry": {
                            "fsl_m": 490.0,
                            "dead_m": 467.0,
                            "gross_capacity_km3": 7.4,
                            "curve_version": "test_curve",
                        },
                    },
                    "GERD": {
                        "display_name": "GERD",
                        "river": "Blue Nile",
                        "status": "complete",
                        "hypsometry": {
                            "fsl_m": 640.0,
                            "dead_m": 590.0,
                            "gross_capacity_km3": 74.0,
                            "curve_version": "test_curve",
                        },
                        "comparison_reference": {
                            "method": "same_month_since_reference_date",
                            "reference_event": "completion_of_fourth_and_final_filling",
                            "event_date": "2023-09-10",
                            "reference_start_date": "2023-10-01",
                            "reference_interpretation": "post_filling_operational_baseline",
                            "reference_label": {
                                "en": "Average for the same month since completion of the fourth and final filling",
                                "ar": "متوسط الشهر نفسه منذ اكتمال الملء الرابع والأخير",
                            },
                            "minimum_reference_observations": 2,
                        },
                    },
                    "EMPTY": {
                        "display_name": "No data reservoir",
                        "status": "scaffolded",
                        "hypsometry": {
                            "fsl_m": None,
                            "dead_m": None,
                            "gross_capacity_km3": None,
                            "curve_version": None,
                        },
                    },
                },
            },
            sort_keys=False,
            allow_unicode=True,
        )
    )


@pytest.fixture
def isolated_quantity_api(tmp_path, monkeypatch):
    database = tmp_path / "quantity.sqlite"
    registry = tmp_path / "reservoirs.yaml"
    _fixture_database(database)
    _fixture_yaml(registry)
    monkeypatch.setattr(quantity, "DB_PATH", database)
    monkeypatch.setattr(quantity, "YAML_PATH", registry)
    return quantity


def test_valid_and_invalid_reservoir(isolated_quantity_api):
    response = isolated_quantity_api.reservoir_quantity_comparisons("ROSEIRES", metric="storage")
    assert response.reservoir_id == "ROSEIRES"
    with pytest.raises(HTTPException) as error:
        isolated_quantity_api.reservoir_quantity_comparisons("UNKNOWN", metric="storage")
    assert error.value.status_code == 404


def test_storage_and_level_units_and_percentage_policy(isolated_quantity_api):
    storage = isolated_quantity_api.reservoir_quantity_comparisons("ROSEIRES", metric="storage")
    level = isolated_quantity_api.reservoir_quantity_comparisons("ROSEIRES", metric="level")
    assert storage.unit == "km3"
    assert storage.comparisons.previous_month.percentage_change is not None
    assert level.unit == "m"
    assert level.comparisons.previous_month.percentage_change is None
    assert level.comparisons.previous_month.percentage_status == "PERCENTAGE_NOT_APPLICABLE"


def test_latest_default_and_explicit_requested_month(isolated_quantity_api):
    latest = isolated_quantity_api.reservoir_quantity_comparisons("ROSEIRES", metric="storage")
    requested = isolated_quantity_api.reservoir_quantity_comparisons(
        "ROSEIRES",
        metric="storage",
        year=2025,
        month=7,
    )
    assert (latest.current.year, latest.current.month) == (2026, 7)
    assert (requested.current.year, requested.current.month) == (2025, 7)


def test_gerd_method_metadata_and_contributing_years(isolated_quantity_api):
    response = isolated_quantity_api.reservoir_quantity_comparisons("GERD", metric="storage")
    reference = response.comparisons.same_month_reference_average
    assert reference.reference_method == "same_month_since_reference_date"
    assert reference.reference_event == "completion_of_fourth_and_final_filling"
    assert reference.event_date == "2023-09-10"
    assert reference.reference_start_date == "2023-10-01"
    assert reference.reference_interpretation == "post_filling_operational_baseline"
    assert reference.current_year_excluded is True
    assert reference.minimum_reference_observations == 2
    assert reference.contributing_years == [2024, 2025]
    assert reference.observation_count == 2
    assert 2026 not in reference.contributing_years


def test_comparison_no_data_response_is_structured(isolated_quantity_api):
    response = isolated_quantity_api.reservoir_quantity_comparisons("EMPTY", metric="storage")
    assert response.current.value is None
    assert response.current.status == "CURRENT_VALUE_UNAVAILABLE"
    assert response.comparisons.previous_month.reference_value is None


def test_seasonal_contract_preserves_months_nulls_order_and_datum(isolated_quantity_api):
    response = isolated_quantity_api.reservoir_quantity_seasonal(
        "ROSEIRES",
        metric="level",
        from_year=2025,
        to_year=2026,
    )
    assert [month.month for month in response.months] == list(range(1, 13))
    assert [series.year for series in response.series] == [2026, 2025]
    assert response.series[0].is_latest_year is True
    assert response.series[0].values[5] is not None
    assert response.series[0].values[6] is not None
    assert response.series[0].values[0] is None
    assert response.level_datum == "geoid"
    assert response.datum_status == "CONSISTENT"


def test_seasonal_no_data_response(isolated_quantity_api):
    response = isolated_quantity_api.reservoir_quantity_seasonal("EMPTY", metric="storage")
    assert response.series == []
    assert response.available_years == []
    assert response.quality_status == "NO_DATA"


def test_selected_month_level_history_returns_every_available_year(isolated_quantity_api):
    response = isolated_quantity_api.reservoir_quantity_month_history("ROSEIRES", month=7)

    assert response.month == 7
    assert response.month_label == "July"
    assert response.month_label_ar == "يوليو"
    assert response.available_years == [2021, 2022, 2023, 2024, 2025, 2026]
    assert [point.year for point in response.points] == response.available_years
    assert all(point.value is not None for point in response.points)
    assert response.observed_year_count == 6
    assert response.level_datum == "geoid"
    assert response.datum_status == "CONSISTENT"


def test_selected_month_level_history_preserves_missing_year_gap(isolated_quantity_api):
    connection = sqlite3.connect(isolated_quantity_api.DB_PATH)
    connection.execute(
        "DELETE FROM reservoir_kinematics WHERE asset_id='ROSEIRES' AND substr(timestamp,1,7)='2023-07'"
    )
    connection.commit()
    connection.close()

    response = isolated_quantity_api.reservoir_quantity_month_history("ROSEIRES", month=7)
    point = next(item for item in response.points if item.year == 2023)

    assert point.value is None
    assert point.status == "NO_DATA"
    assert response.missing_years == [2023]
    assert response.observed_year_count == 5
