"""Streamlit host for the accommodation and review forms."""

import json
import re
import warnings
from base64 import b64encode
from datetime import date, timedelta
from html import escape
from pathlib import Path
from string import Template

import streamlit as st

from ml.predict import (
    ALLOWED_HOTELS, ALLOWED_MEALS, MONTH_MAX_DAYS, OutOfDistributionWarning,
    load_model, predict_adr, validate_model_input,
)
from ml.price_adjustment import SUPPORTED_COUNTRIES, validate_country
from nlp.sentiment import load_sentiment_model, predict_sentiment, review_input_status

UI_PATH = Path(__file__).resolve().parent / "ui"
COMPONENT_KEY = "stay_rule_forms"
COUNTRY_LABELS = {
    "Portugal": "Португалия",
    "Kyrgyzstan": "Кыргызстан",
    "Turkey": "Турция",
    "France": "Франция",
    "Thailand": "Таиланд",
}
HOTEL_LABELS = {"City Hotel": "Городской отель", "Resort Hotel": "Курортный отель"}
MEAL_LABELS = {"BB": "Завтрак", "HB": "Полупансион", "FB": "Полный пансион", "SC": "Без питания", "Undefined": "Не указано"}
SENTIMENT_NAMES = {"negative": "Негативный", "neutral": "Нейтральный", "positive": "Положительный"}
BOOKING_NUMBERS = (
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
)


@st.cache_resource
def get_price_model():
    return load_model()


@st.cache_resource
def get_sentiment_model():
    return load_sentiment_model()


@st.cache_data
def read_styles() -> str:
    vendor = UI_PATH / "vendor"

    def embed_font(match):
        font = b64encode((vendor / match[1]).read_bytes()).decode("ascii")
        return f"url('data:font/woff2;base64,{font}')"

    inter = re.sub(r"url\(['\"]?\./files/(inter-[\w-]+\.woff2)['\"]?\)", embed_font, (vendor / "inter.css").read_text(encoding="utf-8"))
    return "\n".join((
        (vendor / "heroui.min.css").read_text(encoding="utf-8"),
        inter,
        (UI_PATH / "app.css").read_text(encoding="utf-8"),
    ))


def options(values, labels):
    return "".join(f'<option value="{escape(value)}">{escape(labels[value])}</option>' for value in values)


def read_markup() -> str:
    icons = json.loads((UI_PATH / "vendor" / "solar.json").read_text(encoding="utf-8"))
    return Template((UI_PATH / "app.html").read_text(encoding="utf-8")).substitute(
        country_options=options(SUPPORTED_COUNTRIES, COUNTRY_LABELS),
        hotel_options=options(sorted(ALLOWED_HOTELS), HOTEL_LABELS),
        meal_options=options(sorted(ALLOWED_MEALS), MEAL_LABELS),
        default_date=(date.today() + timedelta(days=30)).isoformat(),
        buildings=icons["buildings-2-linear"],
        chat=icons["chat-round-line-linear"],
        arrow=icons["arrow-right-linear"],
        info=icons["info-circle-linear"],
    )


def price_result(fields):
    try:
        arrival = date.fromisoformat(fields["arrival_date"])
        booking = {name: float(str(fields[name])) for name in BOOKING_NUMBERS}
        booking.update(
            hotel=fields["hotel"],
            meal=fields["meal"],
            arrival_date_month=tuple(MONTH_MAX_DAYS)[arrival.month - 1],
            arrival_date_day_of_month=arrival.day,
        )
        validate_model_input(booking)
        validate_country(fields["country"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"error": "Проверьте параметры бронирования.", "error_type": "input"}
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", OutOfDistributionWarning)
            result = predict_adr(booking, fields["country"], model=get_price_model())
    except FileNotFoundError:
        return {"error": "Файл модели стоимости отсутствует. Проверьте раздел запуска в README.", "error_type": "model"}
    except Exception:
        return {"error": "Модель стоимости недоступна или несовместима. Проверьте доверенный артефакт и окружение.", "error_type": "model"}

    return {
        "country": COUNTRY_LABELS[result["country"]],
        "adjusted_adr": result["adjusted_adr"],
        "base_adr": result["predicted_portugal_adr"],
        "factor": result["adjustment_factor"],
        "adjusted_country": result["country"] != "Portugal",
        "extrapolation": any(issubclass(item.category, OutOfDistributionWarning) for item in captured),
    }


def review_result(fields):
    review = fields.get("review", "")
    if not isinstance(review, str):
        return {"error": "Введите текст отзыва.", "error_type": "input"}
    status = review_input_status(review)
    if status:
        return {"status": status, "label": None, "confidence": None, "error_type": "input"}
    try:
        result = predict_sentiment(review, model=get_sentiment_model())
    except FileNotFoundError:
        return {"error": "Файл модели тональности отсутствует. Проверьте раздел запуска в README.", "error_type": "model"}
    except Exception:
        return {"error": "Модель тональности недоступна или несовместима. Проверьте доверенный артефакт и окружение.", "error_type": "model"}
    return {**result, "label": SENTIMENT_NAMES.get(result["label"])}


def handle_submit():
    event = st.session_state[COMPONENT_KEY]["submit"]
    fields = event.get("fields") if isinstance(event, dict) else None
    if not isinstance(event, dict) or event.get("kind") not in ("price", "review"):
        return
    kind = event["kind"]
    if not isinstance(fields, dict):
        st.session_state.ui_results[kind] = {
            "request_id": event.get("id"), "error": "Некорректные поля запроса.", "error_type": "input",
        }
        return

    if kind == "price":
        result = price_result(fields)
    else:
        result = review_result(fields)
    st.session_state.ui_results[kind] = {"request_id": event.get("id"), **result}


def main():
    st.set_page_config(page_title="Stay & Rule Global", layout="centered")
    st.session_state.setdefault("ui_results", {})
    workspace = st.components.v2.component(
        "stay_rule_workspace",
        html=read_markup(),
        css=read_styles(),
        js=(UI_PATH / "app.js").read_text(encoding="utf-8"),
        isolate_styles=False,
    )
    workspace(key=COMPONENT_KEY, data=st.session_state.ui_results, on_submit_change=handle_submit)


if __name__ == "__main__":
    main()
