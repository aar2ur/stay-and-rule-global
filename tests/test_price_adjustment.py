"""Tests for the separate historical country price adjustment."""

import math
import sys

import pytest

from ml.price_adjustment import (
    COUNTRY_PRICE_INDICES,
    COUNTRY_CODES,
    ICP_CLASSIFICATION_CODE,
    ICP_CLASSIFICATION_NAME,
    ICP_INDICATOR_CODE,
    ICP_REFERENCE_YEAR,
    PORTUGAL,
    SUPPORTED_COUNTRIES,
    adjust_adr,
    adjustment_factor,
    get_country_price_index,
    validate_price_index,
)


EXPECTED_INDICES = {
    "Portugal": 93.9254471920877,
    "Kyrgyzstan": 50.2967154997316,
    "Turkey": 68.9403458837759,
    "France": 157.62034610219,
    "Thailand": 41.6242095069132,
}


def test_all_approved_countries_have_positive_finite_indices():
    assert set(SUPPORTED_COUNTRIES) == set(EXPECTED_INDICES)
    for country in SUPPORTED_COUNTRIES:
        index = get_country_price_index(country)
        assert math.isfinite(index)
        assert index > 0
        assert index == pytest.approx(EXPECTED_INDICES[country], rel=0, abs=1e-14)


def test_portugal_factor_is_exactly_one():
    assert adjustment_factor(PORTUGAL) == 1.0


@pytest.mark.parametrize("base_adr", [50.0, 100.0, 150.0, 200.0])
@pytest.mark.parametrize("country", SUPPORTED_COUNTRIES)
def test_adjustment_uses_full_precision_ratio(base_adr, country):
    expected = base_adr * EXPECTED_INDICES[country] / EXPECTED_INDICES[PORTUGAL]
    assert adjust_adr(base_adr, country) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("country", ["", "Unknown", None, 42])
def test_invalid_country_is_rejected(country):
    with pytest.raises((TypeError, ValueError)):
        adjustment_factor(country)


def test_country_name_is_trimmed_before_validation():
    assert adjustment_factor(" Portugal ") == 1.0


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -float("inf"), 0, -1])
def test_invalid_price_index_is_rejected(value):
    with pytest.raises((TypeError, ValueError)):
        validate_price_index(value)


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -float("inf"), 0, -1, True])
def test_invalid_base_adr_is_rejected(value):
    with pytest.raises((TypeError, ValueError)):
        adjust_adr(value, PORTUGAL)


def test_mapping_contains_only_verified_supported_countries():
    assert set(COUNTRY_PRICE_INDICES) == set(SUPPORTED_COUNTRIES)
    assert set(COUNTRY_CODES) == set(SUPPORTED_COUNTRIES)
    assert len(COUNTRY_CODES) == len(set(COUNTRY_CODES.values()))


def test_verified_icp_metadata_is_explicit():
    assert ICP_INDICATOR_CODE == "PX.WL"
    assert ICP_CLASSIFICATION_CODE == "1111000"
    assert ICP_CLASSIFICATION_NAME == "RESTAURANTS AND HOTELS"
    assert ICP_REFERENCE_YEAR == 2021


def test_adjustment_rejects_float_overflow():
    with pytest.raises(OverflowError):
        adjust_adr(sys.float_info.max, "France")


def test_adjustment_rejects_positive_float_underflow():
    smallest_positive = math.nextafter(0.0, 1.0)
    with pytest.raises(ValueError):
        adjust_adr(smallest_positive, "Thailand")
