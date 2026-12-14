"""Gap-preserving monthly comparisons and seasonal matrices for lake metrics."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from statistics import fmean
from typing import Any, Iterable


def _month(value: str) -> str:
    parsed = date.fromisoformat(str(value)[:10])
    return f"{parsed.year:04d}-{parsed.month:02d}"


def _shift_month(month: str, delta: int) -> str:
    year, number = map(int, month.split("-"))
    absolute = year * 12 + number - 1 + delta
    return f"{absolute // 12:04d}-{absolute % 12 + 1:02d}"


def _change(current: float, reference: float | None) -> dict[str, float | None]:
    if reference is None:
        return {"reference_value": None, "absolute_change": None, "percentage_change": None}
    return {
        "reference_value": reference,
        "absolute_change": current - reference,
        "percentage_change": None if reference == 0 else (current - reference) / abs(reference) * 100.0,
    }


def build_monthly_comparisons(
    observations: Iterable[dict[str, Any]],
    *,
    target_month: str | None = None,
    previous_year_count: int = 5,
    minimum_reference_years: int | None,
) -> dict[str, Any]:
    """Compare one real monthly value with exact calendar references."""
    if minimum_reference_years is None:
        return {
            "status": "SCIENTIFIC_DECISION_REQUIRED",
            "reason": "minimum_reference_years is not approved",
            "comparisons": {},
        }
    latest_by_month: dict[str, dict[str, Any]] = {}
    for item in observations:
        if item.get("value") is None:
            continue
        month = _month(str(item["observation_time"]))
        latest_by_month[month] = {**item, "month": month, "value": float(item["value"])}
    if not latest_by_month:
        return {"status": "NO_DATA", "comparisons": {}}
    current_month = target_month or max(latest_by_month)
    current = latest_by_month.get(current_month)
    if current is None:
        return {"status": "NO_DATA", "target_month": current_month, "comparisons": {}}
    year, number = map(int, current_month.split("-"))
    previous = latest_by_month.get(_shift_month(current_month, -1))
    previous_year = latest_by_month.get(f"{year - 1:04d}-{number:02d}")
    five_year_items = [
        latest_by_month[f"{reference_year:04d}-{number:02d}"]
        for reference_year in range(year - previous_year_count, year)
        if f"{reference_year:04d}-{number:02d}" in latest_by_month
    ]
    five_year_value = fmean(item["value"] for item in five_year_items) if five_year_items else None
    reference_status = (
        "AVAILABLE" if len(five_year_items) >= minimum_reference_years else "PARTIAL_REFERENCE_PERIOD"
    )
    return {
        "status": "AVAILABLE",
        "target_month": current_month,
        "current": current,
        "comparisons": {
            "previous_month": {
                "reference_period": _shift_month(current_month, -1),
                **_change(current["value"], previous["value"] if previous else None),
            },
            "same_month_last_year": {
                "reference_period": f"{year - 1:04d}-{number:02d}",
                **_change(current["value"], previous_year["value"] if previous_year else None),
            },
            "previous_five_same_months": {
                "reference_period": f"{year - previous_year_count:04d}–{year - 1:04d}",
                "status": reference_status,
                "observation_count": len(five_year_items),
                "expected_observation_count": previous_year_count,
                "contributing_years": [int(item["month"][:4]) for item in five_year_items],
                **_change(current["value"], five_year_value),
            },
        },
    }


def build_seasonal_matrix(observations: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return January–December values by year; absent months stay null."""
    by_year: dict[int, list[dict[str, Any]]] = defaultdict(lambda: [
        {"month": month, "value": None, "observation_time": None, "quality_state": "NO_DATA"}
        for month in range(1, 13)
    ])
    for item in observations:
        month = _month(str(item["observation_time"]))
        year, number = map(int, month.split("-"))
        if item.get("value") is not None:
            by_year[year][number - 1] = {
                "month": number,
                "value": float(item["value"]),
                "observation_time": item["observation_time"],
                "quality_state": item.get("quality_state") or "UNKNOWN",
            }
    years = sorted(by_year)
    return {
        "years": years,
        "series": [
            {
                "year": year,
                "is_latest_year": year == years[-1],
                "values": [point["value"] for point in by_year[year]],
                "points": by_year[year],
            }
            for year in years
        ],
    }
