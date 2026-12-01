# ML Integration Guide for Sabyr

This guide explains how to integrate the frozen historical ADR estimator into Streamlit without duplicating preprocessing, validation or country-adjustment logic.

## Required package contents

- `models/stay_rule_global_xgboost.joblib`: fitted preprocessing-and-XGBoost pipeline.
- `models/stay_rule_global_xgboost.metadata.json`: configuration, feature ranges, metrics and limitations.
- `ml/predict.py`: validated inference API.
- `ml/price_adjustment.py`: separate World Bank ICP adjustment.
- `data/country_price_index.csv`: verified country index reference data.
- `reports/dataset_cards/hotel_booking_demand.md`: the existing Dataset Card.
- `reports/model_card.md`: frozen model documentation.
- `examples/ml_streamlit_integration.py`: minimal Streamlit integration example.
- `requirements-lock.txt`: reproducible ML environment for the exported artifact.

Raw datasets, `.venv`, Git history, credentials and training notebooks are excluded from the handoff archive.

## Existing Dataset Card

The existing Dataset Card is exactly `reports/dataset_cards/hotel_booking_demand.md`. Do not create a duplicate. It documents the Hotel Booking Demand source, target, limitations and bias risks.

## Windows environment setup

Run from the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip check
```

The exported metadata records Python 3.12.10 and the pinned package versions. Streamlit is not in the ML lock file; install it separately when UI development is approved:

```powershell
python -m pip install streamlit
```

## Exact imports and public API

Use the existing modules. Do not duplicate the `ColumnTransformer`, encoders, validation rules or ICP formula.

```python
from pathlib import Path
from numbers import Real
from typing import Any, Mapping

from ml.predict import (
    OutOfDistributionWarning,
    load_model,
    predict_adr,
    validate_model_input,
    warn_if_out_of_distribution,
)
from ml.price_adjustment import (
    SUPPORTED_COUNTRIES,
    adjust_adr,
    adjustment_factor,
    validate_country,
)
```

Actual signatures are:

```python
load_model(model_path: str | Path | None = None)
predict_adr(values: Mapping[str, Any], country: str, *, model: Any | None = None, model_path: str | Path | None = None) -> dict[str, Any]
validate_model_input(values: Mapping[str, Any]) -> dict[str, Any]
warn_if_out_of_distribution(values: Mapping[str, Any]) -> list[str]
adjust_adr(predicted_portugal_adr: Real, country: str) -> float
adjustment_factor(country: str) -> float
validate_country(country: str) -> str
```

`predict_adr` loads the default artifact from `models/` unless a cached `model` or explicit `model_path` is passed.

## Required input features and types

Pass exactly these ten pre-booking features. Do not include `adr`, `reservation_status`, `reservation_status_date`, `company`, `agent` or `country`.

| Feature | Type and validation |
|---|---|
| `hotel` | `str`: `City Hotel` or `Resort Hotel` |
| `lead_time` | Non-negative integer-valued number |
| `arrival_date_month` | Full English month name, January–December |
| `arrival_date_day_of_month` | Integer-valued 1–31; February allows 1–29 because no year is provided |
| `stays_in_weekend_nights` | Non-negative integer-valued number |
| `stays_in_week_nights` | Non-negative integer-valued number |
| `adults` | Non-negative integer-valued number; at least 1 |
| `children` | Non-negative integer-valued number; use 0 when appropriate |
| `babies` | Non-negative integer-valued number |
| `meal` | `BB`, `HB`, `FB`, `SC` or `Undefined` |

At least one total stay night is required. Missing or unexpected keys, malformed categorical values, booleans, NaN, infinity, negative values, fractional counts, impossible dates and zero-adult bookings are rejected.

## Complete prediction example

```python
from ml.predict import predict_adr

booking = {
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

result = predict_adr(booking, "Thailand")
print(result)
```

The returned structure contains `predicted_portugal_adr`, `country`, `adjustment_factor` and `adjusted_adr`. Numeric values in documentation examples are illustrative only. The actual output is historical EUR-equivalent ADR, not a live quote.

## Country adjustment

Supported countries are Portugal, Kyrgyzstan, Turkey, France and Thailand:

```python
from ml.price_adjustment import SUPPORTED_COUNTRIES, adjust_adr, adjustment_factor

base_adr = 100.0  # illustrative Portuguese ADR in EUR
country = "France"
factor = adjustment_factor(country)
adjusted_adr = adjust_adr(base_adr, country)
print(SUPPORTED_COUNTRIES, base_adr, factor, adjusted_adr)
```

Portugal has exactly factor `1.0`. ICP covers the broad `RESTAURANTS AND HOTELS` category, not hotel-specific ADR. Adjusted values are approximate historical economic estimates, not live prices or independently validated international predictions.

## Errors and warnings

- `TypeError`: invalid mapping or numeric type.
- `ValueError`: missing/extra features, invalid categories, impossible dates, invalid counts or unsupported country.
- `FileNotFoundError`: missing joblib artifact.
- `OverflowError`: adjusted ADR became non-finite after multiplication.

Valid values outside frozen training ranges do not block inference. They emit `OutOfDistributionWarning`:

```python
import warnings
from ml.predict import OutOfDistributionWarning, predict_adr

with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter("always", OutOfDistributionWarning)
    result = predict_adr(booking, "Portugal")
    for warning in captured:
        print(warning.message)
```

The UI should show an extrapolation notice instead of silently suppressing this warning.

## Streamlit integration and one-time model loading

Use `st.cache_resource`, not `st.cache_data`, for the fitted joblib pipeline:

```python
from pathlib import Path
import streamlit as st
from ml.predict import load_model, predict_adr

@st.cache_resource
def get_ml_model():
    model_path = Path(__file__).resolve().parents[1] / "models" / "stay_rule_global_xgboost.joblib"
    return load_model(model_path)

model = get_ml_model()
result = predict_adr(booking, country, model=model)
st.metric("Adjusted historical ADR", f"€{result['adjusted_adr']:.2f}")
```

`examples/ml_streamlit_integration.py` is a complete minimal UI example. User input and presentation belong in Streamlit; validation and calculations remain in the existing ML modules.

## Model limitations

- Training data covers only two Portuguese hotels.
- The model is not a country-trained international estimator.
- ICP is a broad 2021 economic index, not a hotel ADR index.
- Independent international validation was deferred because comparable licensed data with complete metadata was unavailable.
- Temporal shift, availability-aware label filtering and selection bias limit generalization.
- Expensive bookings may be underpredicted.
- Outputs are educational historical estimates, not guaranteed live prices or booking offers.
