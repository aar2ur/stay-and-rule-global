"""Historical country price-level adjustment for Portuguese ADR estimates.

This module is intentionally separate from the trained regression model. The
World Bank ICP indicator covers the broad "Restaurants and Hotels" category,
not hotel-specific ADR, so the output is an approximate historical economic
estimate rather than a live hotel price or an internationally validated model
prediction.

Source: World Bank ICP 2021 DataBank export, series PX.WL, classification
1111000 (Restaurants and Hotels), reference year 2021. The constants below
preserve the full precision present in the official export.
"""

from __future__ import annotations

import math
from numbers import Real


PORTUGAL = "Portugal"
ICP_INDICATOR_CODE = "PX.WL"
ICP_CLASSIFICATION_CODE = "1111000"
ICP_CLASSIFICATION_NAME = "RESTAURANTS AND HOTELS"
ICP_REFERENCE_YEAR = 2021
ICP_SOURCE_URL = (
    "https://databank.worldbank.org/AjaxDownload/FileDownloadHandler.ashx?"
    "filename=P_42166939-558d-4098-a387-333254e54cc5.zip&filetype=CSV&"
    "language=en&displayfile=P_Data_Extract_From_ICP_2021.zip"
)
SUPPORTED_COUNTRIES = (
    "Portugal",
    "Kyrgyzstan",
    "Turkey",
    "France",
    "Thailand",
)

COUNTRY_CODES: dict[str, str] = {
    "Portugal": "PRT",
    "Kyrgyzstan": "KGZ",
    "Turkey": "TUR",
    "France": "FRA",
    "Thailand": "THA",
}

# Full-precision values from the official World Bank ICP 2021 export.
COUNTRY_PRICE_INDICES: dict[str, float] = {
    "Portugal": 93.9254471920877,
    "Kyrgyzstan": 50.2967154997316,
    "Turkey": 68.9403458837759,
    "France": 157.62034610219,
    "Thailand": 41.6242095069132,
}


def validate_country(country: str) -> str:
    """Return a canonical supported country name or raise ``ValueError``."""

    if not isinstance(country, str) or not country.strip():
        raise ValueError("country must be a non-empty string")
    country = country.strip()
    if country not in COUNTRY_PRICE_INDICES:
        supported = ", ".join(SUPPORTED_COUNTRIES)
        raise ValueError(f"Unsupported country '{country}'. Supported: {supported}")
    return country


def validate_price_index(price_index: Real) -> float:
    """Validate and return a finite, strictly positive price-level index."""

    if isinstance(price_index, bool) or not isinstance(price_index, Real):
        raise TypeError("price_index must be a real number")
    value = float(price_index)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("price_index must be finite and strictly positive")
    return value


def validate_predicted_adr(predicted_portugal_adr: Real) -> float:
    """Validate a positive finite predicted Portuguese ADR."""

    if isinstance(predicted_portugal_adr, bool) or not isinstance(
        predicted_portugal_adr, Real
    ):
        raise TypeError("predicted_portugal_adr must be a real number")
    value = float(predicted_portugal_adr)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("predicted_portugal_adr must be finite and strictly positive")
    return value


def get_country_price_index(country: str) -> float:
    """Return the full-precision official index for a supported country."""

    canonical_country = validate_country(country)
    return validate_price_index(COUNTRY_PRICE_INDICES[canonical_country])


def validate_adjusted_adr(adjusted_adr: Real) -> float:
    """Validate the multiplication result against overflow and underflow.

    Overflow produces a non-finite value, while positive underflow can produce
    zero. Both outcomes are invalid for a paid-accommodation estimate.
    """

    if isinstance(adjusted_adr, bool) or not isinstance(adjusted_adr, Real):
        raise TypeError("adjusted_adr must be a real number")
    value = float(adjusted_adr)
    if not math.isfinite(value):
        raise OverflowError("adjusted_adr overflowed to a non-finite value")
    if value <= 0:
        raise ValueError("adjusted_adr underflowed or is not strictly positive")
    return value


def adjustment_factor(country: str) -> float:
    """Return the country adjustment factor relative to Portugal."""

    canonical_country = validate_country(country)
    if canonical_country == PORTUGAL:
        return 1.0
    portugal_index = get_country_price_index(PORTUGAL)
    country_index = get_country_price_index(canonical_country)
    return country_index / portugal_index


def adjust_adr(predicted_portugal_adr: Real, country: str) -> float:
    """Apply the historical country price-level adjustment to predicted ADR."""

    base_adr = validate_predicted_adr(predicted_portugal_adr)
    adjusted_adr = base_adr * adjustment_factor(country)
    return validate_adjusted_adr(adjusted_adr)
