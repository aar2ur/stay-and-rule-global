"""Minimal Streamlit integration example for the frozen ADR model."""

from pathlib import Path

import streamlit as st

from ml.predict import load_model, predict_adr


@st.cache_resource
def get_ml_model():
    """Load the fitted joblib pipeline once per Streamlit process."""

    model_path = Path(__file__).resolve().parents[1] / "models" / "stay_rule_global_xgboost.joblib"
    return load_model(model_path)


st.title("Stay & Rule Global ML integration example")

country = st.selectbox(
    "Destination country",
    ["Portugal", "Kyrgyzstan", "Turkey", "France", "Thailand"],
)
booking = {
    "hotel": st.selectbox("Hotel type", ["City Hotel", "Resort Hotel"]),
    "lead_time": st.number_input("Lead time (days)", min_value=0, value=30, step=1),
    "arrival_date_month": st.selectbox(
        "Arrival month",
        [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
    ),
    "arrival_date_day_of_month": st.number_input(
        "Arrival day", min_value=1, max_value=31, value=15, step=1,
    ),
    "stays_in_weekend_nights": st.number_input(
        "Weekend nights", min_value=0, value=0, step=1,
    ),
    "stays_in_week_nights": st.number_input(
        "Week nights", min_value=1, value=1, step=1,
    ),
    "adults": st.number_input("Adults", min_value=1, value=2, step=1),
    "children": st.number_input("Children", min_value=0, value=0, step=1),
    "babies": st.number_input("Babies", min_value=0, value=0, step=1),
    "meal": st.selectbox("Meal", ["BB", "HB", "FB", "SC", "Undefined"]),
}

if st.button("Estimate ADR"):
    result = predict_adr(booking, country, model=get_ml_model())
    st.metric("Portuguese reference ADR", f"€{result['predicted_portugal_adr']:.2f}")
    st.metric("Country adjustment factor", f"{result['adjustment_factor']:.4f}")
    st.metric("Adjusted historical estimate", f"€{result['adjusted_adr']:.2f}")
