import math

import pytest

from ml.predict import (
    OutOfDistributionWarning,
    predict_adr,
    validate_model_input,
)


VALID_INPUT = {
    "hotel": "City Hotel",
    "lead_time": 30,
    "arrival_date_month": "July",
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 0,
    "stays_in_week_nights": 1,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
}


@pytest.mark.parametrize("country", ["Portugal", "Kyrgyzstan", "Turkey", "France", "Thailand"])
def test_prediction_supports_all_approved_countries(country):
    result = predict_adr(VALID_INPUT, country)
    assert result["country"] == country
    assert result["predicted_portugal_adr"] > 0
    assert result["adjusted_adr"] > 0
    assert math.isfinite(result["adjustment_factor"])


def test_portugal_factor_is_exactly_one():
    result = predict_adr(VALID_INPUT, "Portugal")
    assert result["adjustment_factor"] == 1.0
    assert result["adjusted_adr"] == result["predicted_portugal_adr"]


@pytest.mark.parametrize("country", ["Spain", "", None])
def test_invalid_country_is_rejected(country):
    with pytest.raises((ValueError, TypeError)):
        predict_adr(VALID_INPUT, country)


def test_missing_feature_is_rejected():
    incomplete = dict(VALID_INPUT)
    incomplete.pop("meal")
    with pytest.raises(ValueError, match="Missing required"):
        predict_adr(incomplete, "Portugal")


def test_unexpected_feature_is_rejected():
    invalid = {**VALID_INPUT, "adr": 100}
    with pytest.raises(ValueError, match="Unexpected"):
        validate_model_input(invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("adults", 0),
        ("lead_time", -1),
        ("arrival_date_day_of_month", 32),
        ("stays_in_week_nights", 0),
        ("hotel", "Unknown Hotel"),
    ],
)
def test_invalid_input_values_are_rejected(field, value):
    invalid = dict(VALID_INPUT)
    invalid[field] = value
    with pytest.raises((ValueError, TypeError)):
        predict_adr(invalid, "Portugal")


def test_extreme_valid_input_is_supported():
    extreme = {
        **VALID_INPUT,
        "lead_time": 3650,
        "arrival_date_day_of_month": 31,
        "stays_in_weekend_nights": 30,
        "stays_in_week_nights": 365,
        "adults": 10,
        "children": 10,
        "babies": 5,
    }
    result = predict_adr(extreme, "Thailand")
    assert result["predicted_portugal_adr"] > 0
    assert result["adjusted_adr"] > 0


@pytest.mark.parametrize(
    "month,day",
    [("April", 31), ("June", 31), ("February", 30)],
)
def test_impossible_calendar_dates_are_rejected(month, day):
    invalid = {**VALID_INPUT, "arrival_date_month": month, "arrival_date_day_of_month": day}
    with pytest.raises(ValueError, match="valid arrival days"):
        validate_model_input(invalid)


def test_february_29_is_allowed_without_a_year():
    valid = {**VALID_INPUT, "arrival_date_month": "February", "arrival_date_day_of_month": 29}
    assert validate_model_input(valid)["arrival_date_day_of_month"] == 29.0


@pytest.mark.parametrize("field,value", [("hotel", []), ("arrival_date_month", None), ("meal", float("nan"))])
def test_malformed_categorical_inputs_are_rejected_clearly(field, value):
    invalid = dict(VALID_INPUT)
    invalid[field] = value
    with pytest.raises(ValueError, match=field):
        validate_model_input(invalid)


@pytest.mark.parametrize("field,value", [("lead_time", float("nan")), ("adults", float("inf")), ("children", float("-inf"))])
def test_non_finite_numeric_inputs_are_rejected(field, value):
    invalid = dict(VALID_INPUT)
    invalid[field] = value
    with pytest.raises(ValueError, match=field):
        validate_model_input(invalid)


@pytest.mark.parametrize("field", ["adults", "stays_in_week_nights", "children"])
def test_fractional_count_inputs_are_rejected(field):
    invalid = dict(VALID_INPUT)
    invalid[field] = 1.5
    with pytest.raises(ValueError, match="integer-valued"):
        validate_model_input(invalid)


def test_out_of_distribution_values_warn_but_are_not_rejected():
    out_of_distribution = {
        **VALID_INPUT,
        "lead_time": 710,
        "adults": 5,
        "stays_in_week_nights": 51,
    }
    with pytest.warns(OutOfDistributionWarning) as captured:
        result = predict_adr(out_of_distribution, "Portugal")
    assert result["adjusted_adr"] > 0
    assert len(captured) == 3
