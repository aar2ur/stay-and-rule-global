"""Inference API for the exported historical ADR pipeline."""

from __future__ import annotations

import math
import warnings
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

from ml.price_adjustment import adjust_adr, adjustment_factor, validate_country


MODEL_FILENAME = "stay_rule_global_xgboost.joblib"
MODEL_FEATURES = (
    "hotel",
    "lead_time",
    "arrival_date_month",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
)
ALLOWED_HOTELS = {"City Hotel", "Resort Hotel"}
ALLOWED_MONTHS = {
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
}
ALLOWED_MEALS = {"BB", "HB", "FB", "SC", "Undefined"}
MONTH_MAX_DAYS = {
    "January": 31,
    "February": 29,
    "March": 31,
    "April": 30,
    "May": 31,
    "June": 30,
    "July": 31,
    "August": 31,
    "September": 30,
    "October": 31,
    "November": 30,
    "December": 31,
}

# These ranges are calculated from the exact 87,013-row frozen training subset.
TRAINING_NUMERIC_RANGES = {
    "lead_time": (0.0, 709.0),
    "arrival_date_day_of_month": (1.0, 31.0),
    "stays_in_weekend_nights": (0.0, 19.0),
    "stays_in_week_nights": (0.0, 50.0),
    "adults": (0.0, 4.0),
    "children": (0.0, 10.0),
    "babies": (0.0, 10.0),
}


class OutOfDistributionWarning(UserWarning):
    """Warning for valid inputs outside the observed frozen training ranges."""


def _validate_nonnegative_number(value: Any, field: str, *, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field} must be a real number")
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or numeric_value < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    if integer and not numeric_value.is_integer():
        raise ValueError(f"{field} must be an integer-valued number")
    return numeric_value


def validate_model_input(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one complete prediction input record."""

    if not isinstance(values, Mapping):
        raise TypeError("model input must be a mapping")
    missing = [name for name in MODEL_FEATURES if name not in values]
    if missing:
        raise ValueError(f"Missing required model features: {', '.join(missing)}")
    unexpected = sorted(set(values) - set(MODEL_FEATURES))
    if unexpected:
        raise ValueError(f"Unexpected model features: {', '.join(unexpected)}")

    hotel = values["hotel"]
    month = values["arrival_date_month"]
    meal = values["meal"]
    if not isinstance(hotel, str) or hotel not in ALLOWED_HOTELS:
        raise ValueError(f"hotel must be one of {sorted(ALLOWED_HOTELS)}")
    if not isinstance(month, str) or month not in ALLOWED_MONTHS:
        raise ValueError("arrival_date_month must be a full English month name")
    if not isinstance(meal, str) or meal not in ALLOWED_MEALS:
        raise ValueError(f"meal must be one of {sorted(ALLOWED_MEALS)}")

    normalized = dict(values)
    normalized["lead_time"] = _validate_nonnegative_number(
        values["lead_time"], "lead_time", integer=True
    )
    normalized["arrival_date_day_of_month"] = _validate_nonnegative_number(
        values["arrival_date_day_of_month"], "arrival_date_day_of_month", integer=True
    )
    max_day = MONTH_MAX_DAYS[month]
    if not 1 <= normalized["arrival_date_day_of_month"] <= max_day:
        raise ValueError(
            f"{month} has valid arrival days from 1 to {max_day} when no year is provided"
        )
    for field in ("stays_in_weekend_nights", "stays_in_week_nights"):
        normalized[field] = _validate_nonnegative_number(values[field], field, integer=True)
    if normalized["stays_in_weekend_nights"] + normalized["stays_in_week_nights"] <= 0:
        raise ValueError("the stay must contain at least one night")
    for field in ("adults", "children", "babies"):
        normalized[field] = _validate_nonnegative_number(values[field], field, integer=True)
    if normalized["adults"] < 1:
        raise ValueError("adults must be at least 1")
    return normalized


def warn_if_out_of_distribution(values: Mapping[str, Any]) -> list[str]:
    """Warn about valid numeric values outside the frozen training ranges."""

    normalized = validate_model_input(values)
    warnings_emitted = []
    for field, (minimum, maximum) in TRAINING_NUMERIC_RANGES.items():
        value = normalized[field]
        if value < minimum or value > maximum:
            message = (
                f"{field}={value:g} is outside the frozen training range "
                f"[{minimum:g}, {maximum:g}]; prediction is extrapolative"
            )
            warnings.warn(message, OutOfDistributionWarning, stacklevel=2)
            warnings_emitted.append(message)
    return warnings_emitted


def load_model(model_path: str | Path | None = None):
    """Load the serialized pipeline from models/ unless a path is provided."""

    path = Path(model_path) if model_path else Path(__file__).resolve().parents[1] / "models" / MODEL_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python -m ml.export_model` first."
        )
    return joblib.load(path)


def predict_adr(
    values: Mapping[str, Any],
    country: str,
    *,
    model: Any | None = None,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return Portuguese ADR, country factor and adjusted ADR separately."""

    normalized = validate_model_input(values)
    warn_if_out_of_distribution(normalized)
    canonical_country = validate_country(country)
    fitted_model = model if model is not None else load_model(model_path)
    frame = pd.DataFrame([normalized], columns=MODEL_FEATURES)
    predicted_portugal_adr = float(fitted_model.predict(frame)[0])
    if not math.isfinite(predicted_portugal_adr) or predicted_portugal_adr <= 0:
        raise ValueError("model produced a non-positive or non-finite Portuguese ADR")
    factor = adjustment_factor(canonical_country)
    adjusted = adjust_adr(predicted_portugal_adr, canonical_country)
    return {
        "predicted_portugal_adr": predicted_portugal_adr,
        "country": canonical_country,
        "adjustment_factor": factor,
        "adjusted_adr": adjusted,
    }
