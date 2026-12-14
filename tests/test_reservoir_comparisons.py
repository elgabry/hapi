"""Pure analytics tests for exact-calendar reservoir comparisons."""

import pytest

from core.analytics.reservoir_comparisons import (
    AVAILABLE,
    CURRENT_VALUE_UNAVAILABLE,
    INSUFFICIENT_REFERENCE_HISTORY,
    PARTIAL_REFERENCE_PERIOD,
    PERCENTAGE_NOT_APPLICABLE,
    QUALITY_REJECTED,
    REFERENCE_VALUE_UNAVAILABLE,
    SCIENTIFIC_DECISION_REQUIRED,
    ZERO_REFERENCE,
    MonthlyObservation,
    build_reservoir_comparison_summary,
    build_seasonal_year_matrix,
    month_bounds,
)


def _obs(
    year,
    month,
    value,
    *,
    metric="storage",
    quality="VALID",
    reservoir="ROSEIRES",
    datum="geoid",
):
    start, end = month_bounds(year, month)
    return MonthlyObservation(
        reservoir_id=reservoir,
        metric=metric,
        value=value,
        year=year,
        month=month,
        time_start=start,
        time_end=end,
        observation_date=start.isoformat(),
        quality_status=quality,
        source="TEST_OBSERVATION",
        level_datum=datum if metric == "level" else None,
    )


def _summary(observations, *, metric="storage", year=None, month=None, reference=None, minimum=3):
    return build_reservoir_comparison_summary(
        observations,
        reservoir_id=observations[0].reservoir_id if observations else "ROSEIRES",
        metric_name=metric,
        year=year,
        month=month,
        comparison_reference=reference,
        minimum_valid_years_for_five_year_average=minimum,
    )


def test_previous_month_comparison_uses_immediately_preceding_calendar_month():
    result = _summary([_obs(2026, 6, 5.0), _obs(2026, 7, 4.5)])
    item = result["comparisons"]["previous_month"]
    assert item["reference_period"] == "2026-06"
    assert item["absolute_change"] == pytest.approx(-0.5)


def test_january_previous_month_is_december_of_previous_year():
    result = _summary([_obs(2025, 12, 5.0), _obs(2026, 1, 5.5)])
    item = result["comparisons"]["previous_month"]
    assert item["reference_period"] == "2025-12"
    assert item["absolute_change"] == pytest.approx(0.5)


def test_same_month_previous_year_is_exact_not_nearest():
    result = _summary([_obs(2025, 7, 6.0), _obs(2026, 7, 5.0)])
    item = result["comparisons"]["same_month_last_year"]
    assert item["reference_period"] == "2025-07"
    assert item["absolute_change"] == pytest.approx(-1.0)


def test_complete_five_year_reference_excludes_current_year():
    observations = [_obs(year, 7, value) for year, value in zip(range(2021, 2027), range(1, 7))]
    item = _summary(observations)["comparisons"]["same_month_reference_average"]
    assert item["status"] == AVAILABLE
    assert item["reference_value"] == pytest.approx(3.0)
    assert item["contributing_years"] == [2021, 2022, 2023, 2024, 2025]
    assert 2026 not in item["contributing_years"]


def test_partial_five_year_reference_reports_counts_and_missing_years():
    observations = [_obs(year, 7, value) for year, value in [(2021, 1.0), (2023, 3.0), (2025, 5.0), (2026, 6.0)]]
    item = _summary(observations)["comparisons"]["same_month_reference_average"]
    assert item["status"] == PARTIAL_REFERENCE_PERIOD
    assert item["observation_count"] == 3
    assert item["expected_observation_count"] == 5
    assert item["missing_years"] == [2022, 2024]


def test_insufficient_reference_history_returns_no_average():
    observations = [_obs(2024, 7, 4.0), _obs(2025, 7, 5.0), _obs(2026, 7, 6.0)]
    item = _summary(observations)["comparisons"]["same_month_reference_average"]
    assert item["status"] == INSUFFICIENT_REFERENCE_HISTORY
    assert item["reference_value"] is None
    assert item["observation_count"] == 2


def test_explicit_missing_current_month_is_not_substituted():
    result = _summary([_obs(2026, 6, 5.0)], year=2026, month=7)
    assert result["current"]["status"] == CURRENT_VALUE_UNAVAILABLE
    assert all(
        item["status"] == CURRENT_VALUE_UNAVAILABLE
        for item in result["comparisons"].values()
    )


def test_missing_same_month_previous_year_is_explicit():
    result = _summary([_obs(2026, 7, 6.0)])
    item = result["comparisons"]["same_month_last_year"]
    assert item["status"] == REFERENCE_VALUE_UNAVAILABLE
    assert item["reference_value"] is None


def test_zero_reference_keeps_absolute_change_but_suppresses_percentage():
    result = _summary([_obs(2026, 6, 0.0), _obs(2026, 7, 2.0)])
    item = result["comparisons"]["previous_month"]
    assert item["status"] == AVAILABLE
    assert item["absolute_change"] == 2.0
    assert item["percentage_change"] is None
    assert item["percentage_status"] == ZERO_REFERENCE


def test_percentage_is_not_applicable_to_water_level():
    observations = [
        _obs(2026, 6, 620.0, metric="level"),
        _obs(2026, 7, 621.0, metric="level"),
    ]
    item = _summary(observations, metric="level")["comparisons"]["previous_month"]
    assert item["absolute_change"] == 1.0
    assert item["percentage_change"] is None
    assert item["percentage_status"] == PERCENTAGE_NOT_APPLICABLE


def test_gerd_reference_begins_at_configured_date():
    reference = {
        "method": "same_month_since_reference_date",
        "reference_start_date": "2023-07-01",
        "minimum_reference_observations": 2,
    }
    observations = [_obs(year, 7, float(year), reservoir="GERD") for year in range(2022, 2027)]
    item = _summary(observations, reference=reference)["comparisons"]["same_month_reference_average"]
    assert item["contributing_years"] == [2023, 2024, 2025]
    assert item["reference_start_date"] == "2023-07-01"


def test_gerd_excludes_pre_reference_month_period_and_current_year():
    reference = {
        "method": "same_month_since_reference_date",
        "reference_start_date": "2023-07-15",
        "minimum_reference_observations": 2,
    }
    observations = [_obs(year, 7, float(year), reservoir="GERD") for year in range(2022, 2027)]
    item = _summary(observations, reference=reference)["comparisons"]["same_month_reference_average"]
    assert item["contributing_years"] == [2024, 2025]
    assert 2023 not in item["contributing_years"]
    assert 2026 not in item["contributing_years"]


def test_gerd_insufficient_reference_history_is_fail_closed():
    reference = {
        "method": "same_month_since_reference_date",
        "reference_start_date": "2025-01-01",
        "minimum_reference_observations": 2,
    }
    observations = [_obs(2025, 7, 5.0, reservoir="GERD"), _obs(2026, 7, 6.0, reservoir="GERD")]
    item = _summary(observations, reference=reference)["comparisons"]["same_month_reference_average"]
    assert item["status"] == INSUFFICIENT_REFERENCE_HISTORY
    assert item["reference_value"] is None


def test_gerd_missing_approved_date_requires_scientific_decision_without_fallback():
    reference = {
        "method": "same_month_since_reference_date",
        "reference_start_date": None,
        "minimum_reference_observations": 2,
    }
    observations = [_obs(year, 7, float(year), reservoir="GERD") for year in range(2021, 2027)]
    item = _summary(observations, reference=reference)["comparisons"]["same_month_reference_average"]
    assert item["configuration_status"] == SCIENTIFIC_DECISION_REQUIRED
    assert item["reference_method"] == "same_month_since_reference_date"
    assert item["reference_value"] is None


def test_gerd_approved_event_and_effective_dates_are_returned_and_seasonal_data_starts_in_october():
    reference = {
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
    }
    observations = [
        _obs(year, month, float(year * 100 + month), reservoir="GERD")
        for year in range(2023, 2027)
        for month in range(1, 13)
    ]
    summary = build_reservoir_comparison_summary(
        observations,
        reservoir_id="GERD",
        metric_name="storage",
        year=2026,
        month=10,
        comparison_reference=reference,
    )
    average = summary["comparisons"]["same_month_reference_average"]
    assert average["reference_event"] == "completion_of_fourth_and_final_filling"
    assert average["event_date"] == "2023-09-10"
    assert average["reference_start_date"] == "2023-10-01"
    assert average["reference_interpretation"] == "post_filling_operational_baseline"
    assert average["current_year_excluded"] is True
    assert average["minimum_reference_observations"] == 2
    assert average["contributing_years"] == [2023, 2024, 2025]

    seasonal = build_seasonal_year_matrix(
        observations,
        reservoir_id="GERD",
        metric_name="storage",
        comparison_reference=reference,
    )
    series_2023 = next(series for series in seasonal["series"] if series["year"] == 2023)
    assert series_2023["values"][:9] == [None] * 9
    assert series_2023["values"][9:] == [202310.0, 202311.0, 202312.0]
    assert seasonal["event_date"] == "2023-09-10"
    assert seasonal["available_years"][0] == 2023


def test_quality_rejected_reference_is_excluded_and_reported():
    observations = [
        _obs(2021, 7, 1.0),
        _obs(2022, 7, 2.0, quality="REJECTED"),
        _obs(2023, 7, 3.0),
        _obs(2024, 7, 4.0),
        _obs(2025, 7, 5.0),
        _obs(2026, 7, 6.0),
    ]
    item = _summary(observations)["comparisons"]["same_month_reference_average"]
    assert item["status"] == PARTIAL_REFERENCE_PERIOD
    assert item["quality_rejected_years"] == [2022]
    assert 2022 not in item["contributing_years"]


def test_explicit_quality_rejected_current_is_not_used():
    result = _summary([_obs(2026, 7, 6.0, quality="REJECTED")], year=2026, month=7)
    assert result["current"]["status"] == QUALITY_REJECTED
    assert result["current"]["quality_status"] == QUALITY_REJECTED


def test_seasonal_matrix_preserves_missing_months_without_interpolation():
    matrix = build_seasonal_year_matrix(
        [_obs(2026, 1, 1.0), _obs(2026, 3, 3.0)],
        reservoir_id="ROSEIRES",
        metric_name="storage",
        from_year=2026,
        to_year=2026,
    )
    series = matrix["series"][0]
    assert len(series["values"]) == 12
    assert series["values"][:3] == [1.0, None, 3.0]
    assert series["points"][1]["status"] == "NO_DATA"
    assert all(value is None for value in series["values"][3:])


def test_seasonal_level_matrix_rejects_incompatible_datums():
    matrix = build_seasonal_year_matrix(
        [
            _obs(2025, 7, 620.0, metric="level", datum="geoid"),
            _obs(2026, 7, 621.0, metric="level", datum="local_survey"),
        ],
        reservoir_id="ROSEIRES",
        metric_name="level",
    )
    assert matrix["quality_status"] == "INCOMPATIBLE_LEVEL_DATUM"
    assert matrix["datum_status"] == "INCOMPATIBLE_LEVEL_DATUM"
    assert matrix["series"] == []


def test_units_and_contributing_missing_years_are_preserved():
    observations = [_obs(year, 7, float(year)) for year in (2021, 2023, 2024, 2025, 2026)]
    result = _summary(observations)
    item = result["comparisons"]["same_month_reference_average"]
    assert result["unit"] == "km3"
    assert result["absolute_change_unit"] == "km3"
    assert item["contributing_years"] == [2021, 2023, 2024, 2025]
    assert item["missing_years"] == [2022]
