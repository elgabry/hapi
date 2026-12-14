"""Transparent monthly reservoir comparisons and seasonal matrices.

The functions in this module operate only on persisted monthly observations.
They never interpolate, forward/back fill, zero-fill, or project missing values.
Database access belongs in the API/repository layer; the calculations here are
pure so reference rules and no-data behavior can be regression tested directly.
"""
from __future__ import annotations

import calendar
import math
from dataclasses import dataclass, field
from datetime import date
from statistics import fmean
from typing import Iterable, Mapping, Sequence

AVAILABLE = "AVAILABLE"
CURRENT_VALUE_UNAVAILABLE = "CURRENT_VALUE_UNAVAILABLE"
REFERENCE_VALUE_UNAVAILABLE = "REFERENCE_VALUE_UNAVAILABLE"
INSUFFICIENT_REFERENCE_HISTORY = "INSUFFICIENT_REFERENCE_HISTORY"
QUALITY_REJECTED = "QUALITY_REJECTED"
PERCENTAGE_NOT_APPLICABLE = "PERCENTAGE_NOT_APPLICABLE"
ZERO_REFERENCE = "ZERO_REFERENCE"
PARTIAL_REFERENCE_PERIOD = "PARTIAL_REFERENCE_PERIOD"
SCIENTIFIC_DECISION_REQUIRED = "SCIENTIFIC_DECISION_REQUIRED"
INCOMPATIBLE_LEVEL_DATUM = "INCOMPATIBLE_LEVEL_DATUM"
NO_DATA = "NO_DATA"
FUTURE_MONTH = "FUTURE_MONTH"

PROCESSING_METHOD = "reservoir_monthly_comparison_v1"
SEASONAL_PROCESSING_METHOD = "reservoir_seasonal_year_matrix_v1"
MONTH_HISTORY_PROCESSING_METHOD = "reservoir_same_month_history_v1"
DEFAULT_VALID_QUALITY_STATUSES = frozenset({"VALID"})


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    unit: str
    supports_percentage: bool
    absolute_change_unit: str


METRICS: dict[str, MetricDefinition] = {
    "storage": MetricDefinition("storage", "km3", True, "km3"),
    "level": MetricDefinition("level", "m", False, "m"),
    "percent_filled": MetricDefinition("percent_filled", "percent", True, "percentage_points"),
    "surface_area": MetricDefinition("surface_area", "km2", True, "km2"),
}


@dataclass(frozen=True)
class MonthlyObservation:
    """One real monthly value and its provenance/quality handles."""

    reservoir_id: str
    metric: str
    value: float | None
    year: int
    month: int
    time_start: date
    time_end: date
    observation_date: str | None = None
    quality_status: str = "VALID"
    source: str | None = None
    uncertainty: float | None = None
    quality_flags: tuple[str, ...] = field(default_factory=tuple)
    level_datum: str | None = None

    @property
    def period(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


def month_bounds(year: int, month: int) -> tuple[date, date]:
    """Return inclusive month start and exclusive next-month start."""
    if not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12")
    start = date(year, month, 1)
    if month == 12:
        return start, date(year + 1, 1, 1)
    return start, date(year, month + 1, 1)


def previous_calendar_month(year: int, month: int) -> tuple[int, int]:
    """Calendar predecessor, including the January -> December year boundary."""
    if month == 1:
        return year - 1, 12
    return year, month - 1


def calculate_absolute_change(current_value: float | None, reference_value: float | None) -> float | None:
    if current_value is None or reference_value is None:
        return None
    return current_value - reference_value


def calculate_percentage_change(
    current_value: float | None,
    reference_value: float | None,
    *,
    supported: bool,
) -> tuple[float | None, str]:
    """Return the relative change and an explicit percentage-specific status."""
    if not supported:
        return None, PERCENTAGE_NOT_APPLICABLE
    if current_value is None or reference_value is None:
        return None, REFERENCE_VALUE_UNAVAILABLE
    if reference_value == 0:
        return None, ZERO_REFERENCE
    return 100.0 * (current_value - reference_value) / reference_value, AVAILABLE


def _finite_value(observation: MonthlyObservation) -> bool:
    return observation.value is not None and math.isfinite(observation.value)


def _passes_quality(observation: MonthlyObservation, valid_statuses: frozenset[str]) -> bool:
    return observation.quality_status in valid_statuses and _finite_value(observation)


def _month_candidates(
    observations: Sequence[MonthlyObservation],
    year: int,
    month: int,
) -> list[MonthlyObservation]:
    return sorted(
        (item for item in observations if item.year == year and item.month == month),
        key=lambda item: (item.time_start, item.observation_date or ""),
    )


def get_latest_valid_monthly_value(
    observations: Sequence[MonthlyObservation],
    *,
    year: int | None = None,
    month: int | None = None,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> tuple[MonthlyObservation | None, str]:
    """Select the latest quality-approved value, optionally for one exact month."""
    if (year is None) != (month is None):
        raise ValueError("year and month must be provided together")
    candidates = (
        _month_candidates(observations, year, month)
        if year is not None and month is not None
        else sorted(observations, key=lambda item: (item.year, item.month, item.time_start))
    )
    valid = [item for item in candidates if _passes_quality(item, valid_quality_statuses)]
    if valid:
        return valid[-1], AVAILABLE
    if candidates:
        return None, QUALITY_REJECTED
    return None, CURRENT_VALUE_UNAVAILABLE


def _get_reference_value(
    observations: Sequence[MonthlyObservation],
    year: int,
    month: int,
    valid_quality_statuses: frozenset[str],
) -> tuple[MonthlyObservation | None, str]:
    candidates = _month_candidates(observations, year, month)
    valid = [item for item in candidates if _passes_quality(item, valid_quality_statuses)]
    if valid:
        return valid[-1], AVAILABLE
    if candidates:
        return None, QUALITY_REJECTED
    return None, REFERENCE_VALUE_UNAVAILABLE


def _current_payload(
    current: MonthlyObservation | None,
    status: str,
    *,
    requested_year: int | None,
    requested_month: int | None,
) -> dict:
    if current is None:
        start = None
        end = None
        if requested_year is not None and requested_month is not None:
            month_start, month_end = month_bounds(requested_year, requested_month)
            start, end = month_start.isoformat(), month_end.isoformat()
        return {
            "value": None,
            "year": requested_year,
            "month": requested_month,
            "time_start": start,
            "time_end": end,
            "observation_date": None,
            "quality_status": QUALITY_REJECTED if status == QUALITY_REJECTED else None,
            "source": None,
            "uncertainty": None,
            "status": status,
        }
    return {
        "value": current.value,
        "year": current.year,
        "month": current.month,
        "time_start": current.time_start.isoformat(),
        "time_end": current.time_end.isoformat(),
        "observation_date": current.observation_date,
        "quality_status": current.quality_status,
        "source": current.source,
        "uncertainty": current.uncertainty,
        "status": AVAILABLE,
    }


def _unavailable_comparison(status: str, *, method: str, expected_count: int | None = None) -> dict:
    return {
        "reference_value": None,
        "absolute_change": None,
        "percentage_change": None,
        "percentage_status": status,
        "reference_period": None,
        "reference_method": method,
        "contributing_years": [],
        "missing_years": [],
        "quality_rejected_years": [],
        "observation_count": 0,
        "expected_observation_count": expected_count,
        "status": status,
    }


def _single_reference_comparison(
    current: MonthlyObservation,
    reference: MonthlyObservation | None,
    reference_status: str,
    metric: MetricDefinition,
    *,
    method: str,
    reference_period: str,
) -> dict:
    if reference is None:
        result = _unavailable_comparison(reference_status, method=method, expected_count=1)
        result["reference_period"] = reference_period
        if reference_status == QUALITY_REJECTED:
            result["quality_rejected_years"] = [int(reference_period[:4])]
        return result
    percentage, percentage_status = calculate_percentage_change(
        current.value,
        reference.value,
        supported=metric.supports_percentage,
    )
    return {
        "reference_value": reference.value,
        "absolute_change": calculate_absolute_change(current.value, reference.value),
        "percentage_change": percentage,
        "percentage_status": percentage_status,
        "reference_period": reference.period,
        "reference_method": method,
        "contributing_years": [reference.year],
        "missing_years": [],
        "quality_rejected_years": [],
        "observation_count": 1,
        "expected_observation_count": 1,
        "status": AVAILABLE,
    }


def get_previous_month_reference(
    observations: Sequence[MonthlyObservation],
    current: MonthlyObservation,
    metric: MetricDefinition,
    *,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> dict:
    year, month = previous_calendar_month(current.year, current.month)
    reference, status = _get_reference_value(observations, year, month, valid_quality_statuses)
    return _single_reference_comparison(
        current,
        reference,
        status,
        metric,
        method="previous_calendar_month",
        reference_period=f"{year:04d}-{month:02d}",
    )


def get_same_month_previous_year_reference(
    observations: Sequence[MonthlyObservation],
    current: MonthlyObservation,
    metric: MetricDefinition,
    *,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> dict:
    year = current.year - 1
    reference, status = _get_reference_value(observations, year, current.month, valid_quality_statuses)
    return _single_reference_comparison(
        current,
        reference,
        status,
        metric,
        method="same_month_previous_year",
        reference_period=f"{year:04d}-{current.month:02d}",
    )


def _average_reference_result(
    current: MonthlyObservation,
    values: Sequence[MonthlyObservation],
    *,
    expected_years: Sequence[int],
    quality_rejected_years: Sequence[int],
    metric: MetricDefinition,
    method: str,
    minimum_count: int,
    reference_start_date: str | None = None,
    reference_label: Mapping[str, str] | None = None,
) -> dict:
    contributing_years = sorted(item.year for item in values)
    missing_years = sorted(set(expected_years) - set(contributing_years))
    count = len(values)
    result_status = AVAILABLE
    if count < minimum_count:
        result_status = INSUFFICIENT_REFERENCE_HISTORY
    elif count < len(expected_years):
        result_status = PARTIAL_REFERENCE_PERIOD

    reference_value = fmean(item.value for item in values if item.value is not None) if count >= minimum_count else None
    percentage, percentage_status = calculate_percentage_change(
        current.value,
        reference_value,
        supported=metric.supports_percentage,
    )
    return {
        "reference_value": reference_value,
        "absolute_change": calculate_absolute_change(current.value, reference_value),
        "percentage_change": percentage,
        "percentage_status": percentage_status,
        "reference_period": None,
        "reference_method": method,
        "reference_start_date": reference_start_date,
        "reference_label": dict(reference_label) if reference_label else None,
        "contributing_years": contributing_years,
        "missing_years": missing_years,
        "quality_rejected_years": sorted(set(quality_rejected_years)),
        "observation_count": count,
        "expected_observation_count": len(expected_years),
        "status": result_status,
    }


def get_same_month_reference_average(
    observations: Sequence[MonthlyObservation],
    current: MonthlyObservation,
    metric: MetricDefinition,
    *,
    minimum_valid_years: int = 3,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> dict:
    """Average the exact same calendar month in Y-1..Y-5, never current Y."""
    expected_years = list(range(current.year - 5, current.year))
    values: list[MonthlyObservation] = []
    quality_rejected_years: list[int] = []
    for year in expected_years:
        reference, status = _get_reference_value(observations, year, current.month, valid_quality_statuses)
        if reference is not None:
            values.append(reference)
        elif status == QUALITY_REJECTED:
            quality_rejected_years.append(year)
    return _average_reference_result(
        current,
        values,
        expected_years=expected_years,
        quality_rejected_years=quality_rejected_years,
        metric=metric,
        method="previous_five_years_same_month",
        minimum_count=minimum_valid_years,
        reference_label={
            "en": "Same calendar month during the previous five years",
            "ar": "الشهر التقويمي نفسه خلال الأعوام الخمسة السابقة",
        },
    )


def _parse_reference_date(value: object) -> date | None:
    if value in (None, "", "SCIENTIFIC_DECISION_REQUIRED"):
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _gerd_reference_metadata(reference_config: Mapping[str, object]) -> dict:
    """Return the approved event and analytical-baseline provenance."""
    return {
        "reference_event": reference_config.get("reference_event"),
        "event_date": reference_config.get("event_date"),
        "reference_start_date": reference_config.get("reference_start_date"),
        "reference_interpretation": reference_config.get("reference_interpretation"),
        "reference_label": reference_config.get("reference_label"),
        "reference_helper_text": reference_config.get("reference_helper_text"),
        "current_year_excluded": True,
        "minimum_reference_observations": int(
            reference_config.get("minimum_reference_observations", 2)
        ),
    }


def get_gerd_same_month_reference(
    observations: Sequence[MonthlyObservation],
    current: MonthlyObservation,
    metric: MetricDefinition,
    reference_config: Mapping[str, object],
    *,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> dict:
    """GERD same-month mean since the approved effective reference date.

    A missing date fails closed and never falls back to the ordinary five-year
    rule. A mid-month effective date excludes that month because the materialized
    monthly observation period starts before the approved effective point.
    """
    labels = reference_config.get("reference_label") or {
        "en": "Average since completion of filling",
        "ar": "المتوسط منذ اكتمال الملء",
    }
    reference_start = _parse_reference_date(reference_config.get("reference_start_date"))
    minimum_count = int(reference_config.get("minimum_reference_observations", 2))
    if reference_start is None:
        result = _unavailable_comparison(
            REFERENCE_VALUE_UNAVAILABLE,
            method="same_month_since_reference_date",
            expected_count=None,
        )
        result.update(_gerd_reference_metadata(reference_config))
        result["reference_start_date"] = None
        result["reference_label"] = dict(labels)
        result["configuration_status"] = SCIENTIFIC_DECISION_REQUIRED
        return result

    expected_years = [
        year
        for year in range(reference_start.year, current.year)
        if date(year, current.month, 1) >= reference_start
    ]
    values: list[MonthlyObservation] = []
    quality_rejected_years: list[int] = []
    for year in expected_years:
        reference, status = _get_reference_value(observations, year, current.month, valid_quality_statuses)
        if reference is not None and reference.time_start >= reference_start:
            values.append(reference)
        elif status == QUALITY_REJECTED:
            quality_rejected_years.append(year)

    result = _average_reference_result(
        current,
        values,
        expected_years=expected_years,
        quality_rejected_years=quality_rejected_years,
        metric=metric,
        method="same_month_since_reference_date",
        minimum_count=minimum_count,
        reference_start_date=reference_start.isoformat(),
        reference_label=labels,
    )
    result.update(_gerd_reference_metadata(reference_config))
    result["reference_start_date"] = reference_start.isoformat()
    result["reference_label"] = dict(labels)
    result["configuration_status"] = "CONFIGURED"
    return result


def build_reservoir_comparison_summary(
    observations: Sequence[MonthlyObservation],
    *,
    reservoir_id: str,
    metric_name: str,
    year: int | None = None,
    month: int | None = None,
    comparison_reference: Mapping[str, object] | None = None,
    minimum_valid_years_for_five_year_average: int = 3,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> dict:
    """Build all three reference comparisons for one selected current month."""
    if metric_name not in METRICS:
        raise ValueError(f"unsupported metric '{metric_name}'")
    if (year is None) != (month is None):
        raise ValueError("year and month must be provided together")
    metric = METRICS[metric_name]
    current, current_status = get_latest_valid_monthly_value(
        observations,
        year=year,
        month=month,
        valid_quality_statuses=valid_quality_statuses,
    )
    if current is None:
        unavailable_status = QUALITY_REJECTED if current_status == QUALITY_REJECTED else CURRENT_VALUE_UNAVAILABLE
        reference_method = (
            str(comparison_reference.get("method"))
            if comparison_reference
            else "previous_five_years_same_month"
        )
        average = _unavailable_comparison(
            unavailable_status,
            method=reference_method,
            expected_count=None if comparison_reference else 5,
        )
        if comparison_reference:
            average.update(_gerd_reference_metadata(comparison_reference))
            average["configuration_status"] = (
                SCIENTIFIC_DECISION_REQUIRED
                if not comparison_reference.get("reference_start_date")
                else "CONFIGURED"
            )
        return {
            "reservoir_id": reservoir_id,
            "metric": metric.name,
            "unit": metric.unit,
            "absolute_change_unit": metric.absolute_change_unit,
            "current": _current_payload(
                None,
                unavailable_status,
                requested_year=year,
                requested_month=month,
            ),
            "comparisons": {
                "previous_month": _unavailable_comparison(
                    unavailable_status,
                    method="previous_calendar_month",
                    expected_count=1,
                ),
                "same_month_last_year": _unavailable_comparison(
                    unavailable_status,
                    method="same_month_previous_year",
                    expected_count=1,
                ),
                "same_month_reference_average": average,
            },
            "source_class": "DERIVED",
            "processing_method": PROCESSING_METHOD,
            "quality_status": unavailable_status,
        }

    previous = get_previous_month_reference(
        observations,
        current,
        metric,
        valid_quality_statuses=valid_quality_statuses,
    )
    previous_year = get_same_month_previous_year_reference(
        observations,
        current,
        metric,
        valid_quality_statuses=valid_quality_statuses,
    )
    if comparison_reference and comparison_reference.get("method") == "same_month_since_reference_date":
        average = get_gerd_same_month_reference(
            observations,
            current,
            metric,
            comparison_reference,
            valid_quality_statuses=valid_quality_statuses,
        )
    else:
        average = get_same_month_reference_average(
            observations,
            current,
            metric,
            minimum_valid_years=minimum_valid_years_for_five_year_average,
            valid_quality_statuses=valid_quality_statuses,
        )
    return {
        "reservoir_id": reservoir_id,
        "metric": metric.name,
        "unit": metric.unit,
        "absolute_change_unit": metric.absolute_change_unit,
        "current": _current_payload(
            current,
            AVAILABLE,
            requested_year=current.year,
            requested_month=current.month,
        ),
        "comparisons": {
            "previous_month": previous,
            "same_month_last_year": previous_year,
            "same_month_reference_average": average,
        },
        "source_class": "DERIVED",
        "processing_method": PROCESSING_METHOD,
        "quality_status": current.quality_status,
    }


def _seasonal_point(
    observation: MonthlyObservation | None,
    *,
    year: int,
    month: int,
    latest_year: int,
    latest_month: int,
    rejected: bool,
) -> dict:
    if observation is not None:
        return {
            "month": month,
            "value": observation.value,
            "observation_date": observation.observation_date,
            "quality_status": observation.quality_status,
            "status": AVAILABLE,
            "source": observation.source,
            "uncertainty": observation.uncertainty,
            "quality_flags": list(observation.quality_flags),
        }
    if rejected:
        status = QUALITY_REJECTED
    elif year == latest_year and month > latest_month:
        status = FUTURE_MONTH
    else:
        status = NO_DATA
    return {
        "month": month,
        "value": None,
        "observation_date": None,
        "quality_status": None,
        "status": status,
        "source": None,
        "uncertainty": None,
        "quality_flags": [],
    }


def build_seasonal_year_matrix(
    observations: Sequence[MonthlyObservation],
    *,
    reservoir_id: str,
    metric_name: str,
    from_year: int | None = None,
    to_year: int | None = None,
    default_year_count: int = 6,
    comparison_reference: Mapping[str, object] | None = None,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> dict:
    """Return January..December values with explicit nulls and deterministic order."""
    if metric_name not in {"storage", "level"}:
        raise ValueError("seasonal metric must be 'storage' or 'level'")
    if from_year is not None and to_year is not None and from_year > to_year:
        raise ValueError("from_year must be less than or equal to to_year")
    metric = METRICS[metric_name]
    config_status = "STANDARD_REFERENCE"
    reference_start: date | None = None
    reference_metadata: dict = {}
    if comparison_reference and comparison_reference.get("method") == "same_month_since_reference_date":
        reference_start = _parse_reference_date(comparison_reference.get("reference_start_date"))
        config_status = "CONFIGURED" if reference_start else SCIENTIFIC_DECISION_REQUIRED
        reference_metadata = _gerd_reference_metadata(comparison_reference)

    seasonal_observations = [
        item
        for item in observations
        if reference_start is None or item.time_start >= reference_start
    ]
    valid = [
        item
        for item in seasonal_observations
        if _passes_quality(item, valid_quality_statuses)
    ]
    available_years = sorted({item.year for item in valid})
    months = [
        {
            "month": month,
            "label": calendar.month_abbr[month],
            "label_ar": (
                "يناير",
                "فبراير",
                "مارس",
                "أبريل",
                "مايو",
                "يونيو",
                "يوليو",
                "أغسطس",
                "سبتمبر",
                "أكتوبر",
                "نوفمبر",
                "ديسمبر",
            )[month - 1],
        }
        for month in range(1, 13)
    ]
    reference_start_date = reference_start.isoformat() if reference_start else None

    if not valid:
        result = {
            "reservoir_id": reservoir_id,
            "metric": metric.name,
            "unit": metric.unit,
            "months": months,
            "series": [],
            "available_years": [],
            "latest_year": None,
            "latest_available_date": None,
            "latest_quality_status": None,
            "quality_status": NO_DATA,
            "level_datum": None,
            "datum_status": "NOT_APPLICABLE" if metric_name != "level" else "UNAVAILABLE",
            "source_class": "DERIVED",
            "processing_method": SEASONAL_PROCESSING_METHOD,
            "reference_configuration_status": config_status,
            "reference_start_date": reference_start_date,
        }
        result.update(reference_metadata)
        return result

    latest = max(valid, key=lambda item: (item.year, item.month, item.time_start))
    latest_year, latest_month = latest.year, latest.month
    default_from = latest_year - default_year_count + 1
    if reference_start is not None:
        default_from = max(default_from, reference_start.year)
    selected_from = from_year if from_year is not None else default_from
    selected_to = to_year if to_year is not None else latest_year
    selected_years = list(range(selected_from, selected_to + 1))

    datums = (
        sorted(
            {
                datum
                for item in valid
                if item.level_datum
                for datum in item.level_datum.split("|")
                if datum
            }
        )
        if metric_name == "level"
        else []
    )
    if metric_name == "level" and len(datums) > 1:
        result = {
            "reservoir_id": reservoir_id,
            "metric": metric.name,
            "unit": metric.unit,
            "months": months,
            "series": [],
            "available_years": available_years,
            "latest_year": latest_year,
            "latest_available_date": latest.observation_date,
            "latest_quality_status": latest.quality_status,
            "quality_status": INCOMPATIBLE_LEVEL_DATUM,
            "level_datum": None,
            "datum_status": INCOMPATIBLE_LEVEL_DATUM,
            "source_class": "DERIVED",
            "processing_method": SEASONAL_PROCESSING_METHOD,
            "reference_configuration_status": config_status,
            "reference_start_date": reference_start_date,
        }
        result.update(reference_metadata)
        return result

    series = []
    for year in sorted(selected_years, reverse=True):
        points: list[dict] = []
        values: list[float | None] = []
        for month in range(1, 13):
            candidates = _month_candidates(seasonal_observations, year, month)
            month_valid = [item for item in candidates if _passes_quality(item, valid_quality_statuses)]
            observation = month_valid[-1] if month_valid else None
            point = _seasonal_point(
                observation,
                year=year,
                month=month,
                latest_year=latest_year,
                latest_month=latest_month,
                rejected=bool(candidates and not month_valid),
            )
            points.append(point)
            values.append(point["value"])
        observed_count = sum(value is not None for value in values)
        is_latest = year == latest_year
        is_partial = is_latest and observed_count < 12
        flags = []
        if is_partial:
            flags.append("PARTIAL_YEAR")
        if observed_count == 0:
            flags.append("NO_DATA_YEAR")
        series.append(
            {
                "year": year,
                "is_latest_year": is_latest,
                "is_partial_year": is_partial,
                "observed_month_count": observed_count,
                "values": values,
                "points": points,
                "quality_flags": flags,
            }
        )

    result = {
        "reservoir_id": reservoir_id,
        "metric": metric.name,
        "unit": metric.unit,
        "months": months,
        "series": series,  # newest first for legend/tabular consumers
        "available_years": available_years,
        "latest_year": latest_year,
        "latest_available_date": latest.observation_date,
        "latest_quality_status": latest.quality_status,
        "quality_status": AVAILABLE,
        "level_datum": datums[0] if datums else None,
        "datum_status": "CONSISTENT" if metric_name == "level" and datums else "NOT_APPLICABLE",
        "source_class": "DERIVED",
        "processing_method": SEASONAL_PROCESSING_METHOD,
        "reference_configuration_status": config_status,
        "reference_start_date": reference_start_date,
    }
    result.update(reference_metadata)
    return result


def build_same_month_history(
    observations: Sequence[MonthlyObservation],
    *,
    reservoir_id: str,
    month: int,
    valid_quality_statuses: frozenset[str] = DEFAULT_VALID_QUALITY_STATUSES,
) -> dict:
    """Return one selected calendar month's level across the complete record.

    Every year between the first and last persisted level observation is
    represented. Missing and quality-rejected years remain explicit nulls so a
    chart can break its line instead of implying interpolated observations.
    """
    if not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12")
    if any(item.metric != "level" for item in observations):
        raise ValueError("same-month history requires level observations")

    month_labels = (
        "يناير",
        "فبراير",
        "مارس",
        "أبريل",
        "مايو",
        "يونيو",
        "يوليو",
        "أغسطس",
        "سبتمبر",
        "أكتوبر",
        "نوفمبر",
        "ديسمبر",
    )
    base = {
        "reservoir_id": reservoir_id,
        "metric": "level",
        "unit": METRICS["level"].unit,
        "month": month,
        "month_label": calendar.month_name[month],
        "month_label_ar": month_labels[month - 1],
        "source_class": "DERIVED",
        "processing_method": MONTH_HISTORY_PROCESSING_METHOD,
    }
    if not observations:
        return {
            **base,
            "points": [],
            "available_years": [],
            "missing_years": [],
            "quality_rejected_years": [],
            "first_year": None,
            "last_year": None,
            "observed_year_count": 0,
            "latest_available_date": None,
            "quality_status": NO_DATA,
            "level_datum": None,
            "datum_status": "UNAVAILABLE",
        }

    datums = sorted(
        {
            datum
            for item in observations
            if item.level_datum
            for datum in item.level_datum.split("|")
            if datum
        }
    )
    first_year = min(item.year for item in observations)
    last_year = max(item.year for item in observations)
    points: list[dict] = []
    available_years: list[int] = []
    missing_years: list[int] = []
    rejected_years: list[int] = []

    for year in range(first_year, last_year + 1):
        candidates = _month_candidates(observations, year, month)
        valid = [item for item in candidates if _passes_quality(item, valid_quality_statuses)]
        observation = valid[-1] if valid else None
        if observation is not None:
            available_years.append(year)
            points.append(
                {
                    "year": year,
                    "month": month,
                    "value": observation.value,
                    "observation_date": observation.observation_date,
                    "quality_status": observation.quality_status,
                    "status": AVAILABLE,
                    "source": observation.source,
                    "uncertainty": observation.uncertainty,
                    "quality_flags": list(observation.quality_flags),
                }
            )
            continue

        status = QUALITY_REJECTED if candidates else NO_DATA
        (rejected_years if candidates else missing_years).append(year)
        points.append(
            {
                "year": year,
                "month": month,
                "value": None,
                "observation_date": None,
                "quality_status": None,
                "status": status,
                "source": None,
                "uncertainty": None,
                "quality_flags": [],
            }
        )

    valid_points = [point for point in points if point["value"] is not None]
    latest = valid_points[-1] if valid_points else None
    datum_status = "CONSISTENT" if len(datums) == 1 else "UNAVAILABLE" if not datums else INCOMPATIBLE_LEVEL_DATUM
    quality_status = AVAILABLE if latest is not None else NO_DATA
    if len(datums) > 1:
        quality_status = INCOMPATIBLE_LEVEL_DATUM

    return {
        **base,
        "points": points if len(datums) <= 1 else [],
        "available_years": available_years,
        "missing_years": missing_years,
        "quality_rejected_years": rejected_years,
        "first_year": first_year,
        "last_year": last_year,
        "observed_year_count": len(available_years),
        "latest_available_date": latest["observation_date"] if latest else None,
        "quality_status": quality_status,
        "level_datum": datums[0] if len(datums) == 1 else None,
        "datum_status": datum_status,
    }


def observations_from_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    reservoir_id: str,
    metric_name: str,
    level_datum: str | None = None,
) -> list[MonthlyObservation]:
    """Small adapter used by the API after its read-only SQL query."""
    observations: list[MonthlyObservation] = []
    for row in rows:
        year = int(row["year"])
        month = int(row["month"])
        start, end = month_bounds(year, month)
        flags = row.get("quality_flags") or ()
        if isinstance(flags, str):
            flags = tuple(flag for flag in flags.split(",") if flag)
        observations.append(
            MonthlyObservation(
                reservoir_id=reservoir_id,
                metric=metric_name,
                value=float(row["value"]) if row.get("value") is not None else None,
                year=year,
                month=month,
                time_start=start,
                time_end=end,
                observation_date=str(row.get("observation_date") or start.isoformat()),
                quality_status=str(row.get("quality_status") or "VALID"),
                source=str(row.get("source")) if row.get("source") else None,
                uncertainty=float(row["uncertainty"]) if row.get("uncertainty") is not None else None,
                quality_flags=tuple(flags),
                level_datum=level_datum,
            )
        )
    return observations
