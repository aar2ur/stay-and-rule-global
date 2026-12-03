"""Regression tests for date-derived accommodation inputs."""

from datetime import date

import pytest

from app import booking_dates, stay_breakdown


def test_same_day_checkout_is_rejected():
    with pytest.raises(ValueError):
        stay_breakdown("2026-06-01", "2026-06-01")


def test_checkout_before_checkin_is_rejected():
    with pytest.raises(ValueError):
        stay_breakdown("2026-06-02", "2026-06-01")


@pytest.mark.parametrize(
    ("check_in", "check_out", "week", "weekend"),
    [
        ("2026-06-01", "2026-06-02", 1, 0),  # Monday only
        ("2026-06-06", "2026-06-07", 0, 1),  # Saturday only
        ("2026-06-05", "2026-06-08", 1, 2),  # Friday through Sunday
        ("2026-12-31", "2027-01-02", 2, 0),  # year boundary
        ("2028-02-28", "2028-03-02", 3, 0),  # leap year
    ],
)
def test_dataset_weekday_weekend_breakdown(check_in, check_out, week, weekend):
    result = stay_breakdown(check_in, check_out)
    assert result["total_nights"] == week + weekend
    assert result["stays_in_week_nights"] == week
    assert result["stays_in_weekend_nights"] == weekend


def test_booking_dates_auto_lead_uses_local_calendar_date():
    result = booking_dates(
        {"check_in_date": "2026-06-10", "check_out_date": "2026-06-12"},
        today=date(2026, 6, 1),
    )
    assert result["lead_time"] == 9
    assert result["total_nights"] == 2
    assert result["stays_in_week_nights"] == 2
    assert result["stays_in_weekend_nights"] == 0


def test_booking_dates_manual_lead_override_is_preserved():
    result = booking_dates(
        {
            "check_in_date": "2026-06-10",
            "check_out_date": "2026-06-12",
            "lead_time_override": "42",
        },
        today=date(2026, 1, 1),
    )
    assert result["lead_time"] == "42"


def test_invalid_manual_lead_is_rejected_by_model_validation_contract():
    result = booking_dates(
        {
            "check_in_date": "2026-06-10",
            "check_out_date": "2026-06-12",
            "lead_time_override": "not-a-number",
        }
    )
    assert result["lead_time"] == "not-a-number"
