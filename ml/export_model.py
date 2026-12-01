"""Reproduce and export the frozen historical ADR XGBoost pipeline.

This script intentionally reproduces the approved notebook procedure. It does
not perform hyperparameter tuning or model selection. The model artifact is
written only after the reproduced untouched-test metrics match the recorded
metrics within the configured tolerance.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


RANDOM_STATE = 42
TARGET = "adr"
RAW_DATASET_NAME = "Hotel Booking Demand"
INITIAL_FEATURES = [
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
]
CATEGORICAL_FEATURES = ["hotel", "arrival_date_month", "meal"]
NUMERICAL_FEATURES = [
    "lead_time",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
]
SELECTED_XGB_CONFIG_ID = 5
SELECTED_XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

EXPECTED_TEST_METRICS = {
    "mae": 32.8302,
    "rmse": 42.8336,
    "r2": 0.4345,
}
METRIC_TOLERANCE = 1e-3


def find_project_root(start: Path | None = None) -> Path:
    """Find the project root without depending on the current working directory."""

    current = (start or Path.cwd()).resolve()
    candidates = [current, *current.parents]
    for candidate in candidates:
        if (candidate / "data" / "raw" / "hotel_bookings.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate the project root from the current path")


def build_preprocessor() -> ColumnTransformer:
    """Create the approved training-only preprocessing transformer."""

    numeric_transformer = Pipeline(
        [("median_imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer(
        [
            ("numeric", numeric_transformer, NUMERICAL_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def build_model_pipeline() -> Pipeline:
    """Create a fresh preprocessing and frozen XGBoost pipeline."""

    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("estimator", XGBRegressor(**SELECTED_XGB_PARAMS)),
        ]
    )


def prepare_final_datasets(raw_path: Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict[str, object]]:
    """Reproduce cleaning, chronological splitting and label availability filtering."""

    df = pd.read_csv(raw_path)
    raw_row_count = len(df)
    raw_columns = list(df.columns)

    total_nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    total_guests = df[["adults", "children", "babies"]].fillna(0).sum(axis=1)
    max_adr = df[TARGET].max()
    exclusion_flags = pd.DataFrame(
        {
            "adr_nonpositive": df[TARGET] <= 0,
            "zero_guests": total_guests == 0,
            "zero_nights": total_nights == 0,
            "isolated_max_adr": df[TARGET] == max_adr,
        }
    )
    clean_df = df.loc[~exclusion_flags.any(axis=1)].copy()

    clean_df["arrival_date"] = pd.to_datetime(
        clean_df["arrival_date_year"].astype(str)
        + "-"
        + clean_df["arrival_date_month"]
        + "-"
        + clean_df["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
    )
    clean_df["estimated_booking_date"] = clean_df["arrival_date"] - pd.to_timedelta(
        clean_df["lead_time"], unit="D"
    )

    date_counts = clean_df["estimated_booking_date"].value_counts().sort_index()
    cumulative_counts = date_counts.cumsum()
    train_cutoff = (cumulative_counts - len(clean_df) * 0.70).abs().idxmin()
    validation_cutoff = (cumulative_counts - len(clean_df) * 0.85).abs().idxmin()
    clean_df["split"] = np.select(
        [
            clean_df["estimated_booking_date"] <= train_cutoff,
            (clean_df["estimated_booking_date"] > train_cutoff)
            & (clean_df["estimated_booking_date"] <= validation_cutoff),
            clean_df["estimated_booking_date"] > validation_cutoff,
        ],
        ["train", "validation", "test"],
        default="unassigned",
    )

    duplicate_key = clean_df[raw_columns].astype("string").fillna("<NA>").agg("|".join, axis=1)
    duplicate_group_split_counts = clean_df.assign(_duplicate_key=duplicate_key).groupby(
        "_duplicate_key"
    )["split"].nunique()
    if (duplicate_group_split_counts > 1).any():
        raise AssertionError("Identical records cross chronological split boundaries")

    clean_df["estimated_departure_date"] = clean_df["arrival_date"] + pd.to_timedelta(
        clean_df["stays_in_weekend_nights"] + clean_df["stays_in_week_nights"], unit="D"
    )
    clean_df["reservation_status_date"] = pd.to_datetime(
        clean_df["reservation_status_date"]
    )
    clean_df["label_available_date"] = clean_df["reservation_status_date"]
    checkout_mask = clean_df["reservation_status"].eq("Check-Out")
    clean_df.loc[checkout_mask, "label_available_date"] = clean_df.loc[
        checkout_mask, ["reservation_status_date", "estimated_departure_date"]
    ].max(axis=1)

    test_start_date = validation_cutoff + pd.Timedelta(days=1)
    final_training_mask = clean_df["split"].isin(["train", "validation"]) & clean_df[
        "label_available_date"
    ].lt(test_start_date)
    test_mask = clean_df["split"].eq("test")

    X_final_train = clean_df.loc[final_training_mask, INITIAL_FEATURES].copy()
    y_final_train = clean_df.loc[final_training_mask, TARGET].copy()
    X_test = clean_df.loc[test_mask, INITIAL_FEATURES].copy()
    y_test = clean_df.loc[test_mask, TARGET].copy()

    if len(X_final_train) != 87013 or len(X_test) != 17735:
        raise AssertionError(
            f"Unexpected split sizes: final_train={len(X_final_train)}, test={len(X_test)}"
        )
    if set(INITIAL_FEATURES) & {
        TARGET,
        "label_available_date",
        "reservation_status_date",
        "reservation_status",
    }:
        raise AssertionError("Prohibited feature included in model inputs")

    summary = {
        "raw_rows": raw_row_count,
        "clean_rows": len(clean_df),
        "final_training_rows": len(X_final_train),
        "test_rows": len(X_test),
        "train_cutoff": train_cutoff.date().isoformat(),
        "validation_cutoff": validation_cutoff.date().isoformat(),
        "test_start_date": test_start_date.date().isoformat(),
        "arrival_period_start": clean_df["arrival_date"].min().date().isoformat(),
        "arrival_period_end": clean_df["arrival_date"].max().date().isoformat(),
        "excluded_from_final_training": int((~final_training_mask & ~test_mask).sum()),
    }
    return X_final_train, y_final_train, X_test, y_test, summary


def calculate_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Calculate the frozen model's test metrics."""

    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": float(r2_score(y_true, predictions)),
    }


def package_versions() -> dict[str, str]:
    """Return versions needed to reproduce the exported artifact."""

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "matplotlib",
        "seaborn",
        "joblib",
        "jupyter",
        "ipykernel",
        "pytest",
    ]
    return {name: version(name) for name in packages}


def reproduce_and_export(project_root: Path | None = None) -> dict[str, object]:
    """Reproduce metrics, export the pipeline, and verify serialization consistency."""

    root = (project_root or find_project_root()).resolve()
    raw_path = root / "data" / "raw" / "hotel_bookings.csv"
    model_path = root / "models" / "stay_rule_global_xgboost.joblib"
    metadata_path = root / "models" / "stay_rule_global_xgboost.metadata.json"

    X_train, y_train, X_test, y_test, split_summary = prepare_final_datasets(raw_path)
    pipeline = build_model_pipeline()
    pipeline.fit(X_train, y_train)
    predictions_before = pipeline.predict(X_test)
    actual_metrics = calculate_metrics(y_test, predictions_before)

    metric_differences = {
        name: abs(actual_metrics[name] - EXPECTED_TEST_METRICS[name])
        for name in EXPECTED_TEST_METRICS
    }
    if any(value > METRIC_TOLERANCE for value in metric_differences.values()):
        raise RuntimeError(
            "Reproduced metrics differ from the approved results: "
            f"actual={actual_metrics}, expected={EXPECTED_TEST_METRICS}, "
            f"differences={metric_differences}"
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    restored_pipeline = joblib.load(model_path)
    predictions_after = restored_pipeline.predict(X_test)
    if not np.array_equal(predictions_before, predictions_after):
        raise RuntimeError("Predictions changed after joblib serialization")

    metadata = {
        "artifact": model_path.name,
        "model": "XGBoostRegressor",
        "selected_config_id": SELECTED_XGB_CONFIG_ID,
        "hyperparameters": SELECTED_XGB_PARAMS,
        "required_input_features": INITIAL_FEATURES,
        "training_numeric_ranges": {
            feature: {
                "min": float(X_train[feature].min()),
                "max": float(X_train[feature].max()),
            }
            for feature in NUMERICAL_FEATURES
        },
        "training_categorical_values": {
            feature: sorted(X_train[feature].dropna().unique().tolist())
            for feature in CATEGORICAL_FEATURES
        },
        "target": TARGET,
        "dataset": RAW_DATASET_NAME,
        "training_period": {
            "arrival_start": split_summary["arrival_period_start"],
            "arrival_end": split_summary["arrival_period_end"],
        },
        "split_summary": split_summary,
        "final_test_metrics": actual_metrics,
        "approved_metrics": EXPECTED_TEST_METRICS,
        "metric_differences": metric_differences,
        "metric_tolerance": METRIC_TOLERANCE,
        "random_state": RANDOM_STATE,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": package_versions(),
        "serialization_prediction_consistent": True,
        "tuning": "No tuning or model selection was performed during reproduction.",
        "limitations": [
            "Training data covers two Portuguese hotels only.",
            "Availability-aware filtering can introduce selection bias.",
            "Historical temporal distribution shift limits current-price claims.",
            "Expensive bookings can be underpredicted.",
            "ICP country adjustment is separate and is not hotel-specific validation.",
            "Independent international price validation is deferred.",
        ],
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = reproduce_and_export()
    print(json.dumps(result, indent=2))
