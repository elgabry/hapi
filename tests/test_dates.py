"""Temporal contracts for closed-month and month-to-date processing."""

from datetime import date

import pytest

from src.utils.dates import (
    bound_month_range_to_current,
    month_observation_date,
    month_period_status,
    month_window,
)


TODAY = date(2026, 8, 15)


def test_current_month_is_allowed_without_clamping():
    assert bound_month_range_to_current(2026, 8, 2026, 8, today=TODAY) == (
        2026,
        8,
        2026,
        8,
        False,
    )


def test_future_end_is_clamped_to_current_month():
    assert bound_month_range_to_current(2026, 7, 2026, 12, today=TODAY) == (
        2026,
        7,
        2026,
        8,
        True,
    )


def test_future_start_is_rejected():
    with pytest.raises(ValueError, match="beyond the current month"):
        bound_month_range_to_current(2026, 9, 2026, 10, today=TODAY)


def test_current_month_uses_real_cutoff_and_preliminary_status():
    assert month_window(2026, 8, today=TODAY) == ("2026-08-01", "2026-08-16")
    assert month_observation_date(2026, 8, today=TODAY) == "2026-08-15"
    assert month_period_status(2026, 8, today=TODAY) == "PRELIMINARY"


def test_closed_month_keeps_midmonth_display_date_and_final_status():
    assert month_observation_date(2026, 7, today=TODAY) == "2026-07-15"
    assert month_period_status(2026, 7, today=TODAY) == "FINAL"
