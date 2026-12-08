"""Streamlit host for the accommodation and review forms."""

import json
import logging
import re
import warnings
from base64 import b64encode
from datetime import date, timedelta
from functools import partial
from html import escape
from pathlib import Path
from secrets import token_urlsafe
from string import Template

import streamlit as st

from ml.predict import (
    ALLOWED_HOTELS, ALLOWED_MEALS, MONTH_MAX_DAYS, OutOfDistributionWarning,
    load_model, predict_adr, validate_model_input,
)
from ml.price_adjustment import SUPPORTED_COUNTRIES, validate_country
from nlp.sentiment import InvalidReviewBatch, analyze_reviews, load_sentiment_model, predict_sentiment, review_input_status
import rag.grounded as grounded
from rag.provider_config import ProviderSettings, read_corpus_profile, read_settings
from rag.quota import SESSION

UI_PATH = Path(__file__).resolve().parent / "ui"
COMPONENT_KEY = "stay_rule_forms"
RAG_COUNTRY_CODES = {"Portugal": "PRT", "Kyrgyzstan": "KGZ", "Turkey": "TUR", "France": "FRA", "Thailand": "THA"}
# Citizenship options intentionally cover common profiles only; backend still validates evidence applicability.
CITIZENSHIP_OPTIONS = {
    "USA": "United States", "GBR": "United Kingdom", "CAN": "Canada", "AUS": "Australia",
    "PRT": "Portugal", "FRA": "France", "DEU": "Germany", "ESP": "Spain", "ITA": "Italy",
    "NLD": "Netherlands", "POL": "Poland", "TUR": "Türkiye", "KGZ": "Kyrgyzstan",
    "KAZ": "Kazakhstan", "UZB": "Uzbekistan", "CHN": "China", "JPN": "Japan",
    "KOR": "South Korea", "IND": "India", "ISR": "Israel", "THA": "Thailand",
    "ARE": "United Arab Emirates", "SAU": "Saudi Arabia", "BRA": "Brazil", "MEX": "Mexico",
}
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

# Readable option labels; the interface switch translates surrounding labels.
COUNTRY_LABELS = {"Portugal": "Portugal", "Kyrgyzstan": "Kyrgyzstan", "Turkey": "Türkiye", "France": "France", "Thailand": "Thailand"}
HOTEL_LABELS = {"City Hotel": "City Hotel", "Resort Hotel": "Resort Hotel"}
MEAL_LABELS = {"BB": "Breakfast", "HB": "Half board", "FB": "Full board", "SC": "Self catering", "Undefined": "Not specified"}


@st.cache_resource
def get_price_model():
    return load_model()


@st.cache_resource
def get_sentiment_model():
    return load_sentiment_model()


@st.cache_resource
def get_rag_service():
    """Load the approved Phase 6B service once, only after a valid RAG request."""
    config_path = Path(__file__).resolve().parent / "rag" / "generation_config_phase6b.json"
    grounded.CONFIG = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        secrets = st.secrets.to_dict()
    except FileNotFoundError:
        secrets = {}
    try:
        return grounded.get_default_service(read_settings(secrets))
    except (grounded.GenerationError, ValueError, OSError):
        if read_corpus_profile(secrets) != "cloud":
            raise
        logging.getLogger(__name__).warning("Cloud RAG provider initialization failed; using reviewed local guidance")
        return grounded.get_default_service(ProviderSettings(provider="deterministic", corpus_profile="cloud"))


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


def citizenship_options() -> str:
    return "".join(
        f'<option value="{escape(code)}">{escape(label)} ({escape(code)})</option>'
        for code, label in CITIZENSHIP_OPTIONS.items()
    )


def read_markup(sentiment_enabled=True) -> str:
    icons = json.loads((UI_PATH / "vendor" / "solar.json").read_text(encoding="utf-8"))
    return Template((UI_PATH / "app.html").read_text(encoding="utf-8")).substitute(
        sentiment_start="" if sentiment_enabled else "<!--",
        sentiment_end="" if sentiment_enabled else "-->",
        country_options=options(SUPPORTED_COUNTRIES, COUNTRY_LABELS),
        citizenship_options=citizenship_options(),
        hotel_options=options(sorted(ALLOWED_HOTELS), HOTEL_LABELS),
        meal_options=options(sorted(ALLOWED_MEALS), MEAL_LABELS),
        default_date=(date.today() + timedelta(days=30)).isoformat(),
        default_checkout=(date.today() + timedelta(days=31)).isoformat(),
        buildings=icons["buildings-2-linear"],
        chat=icons["chat-round-line-linear"],
        arrow=icons["arrow-right-linear"],
        info=icons["info-circle-linear"],
    )


def _local_date(value, field):
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field} must be an ISO calendar date") from error


def stay_breakdown(check_in, check_out):
    """Count nights using the dataset's Saturday/Sunday weekend definition."""
    check_in = _local_date(check_in, "check_in_date")
    check_out = _local_date(check_out, "check_out_date")
    if check_out <= check_in:
        raise ValueError("check-out date must be later than check-in date")
    total = (check_out - check_in).days
    weekend = sum((check_in + timedelta(days=offset)).weekday() >= 5 for offset in range(total))
    return {"total_nights": total, "stays_in_weekend_nights": weekend,
            "stays_in_week_nights": total - weekend}


def booking_dates(fields, *, today=None):
    """Normalize new date inputs while retaining the frozen backend contract."""
    if "check_in_date" not in fields or "check_out_date" not in fields:
        return {"arrival_date": fields["arrival_date"],
                "lead_time": fields.get("lead_time", 0),
                "stays_in_weekend_nights": fields["stays_in_weekend_nights"],
                "stays_in_week_nights": fields["stays_in_week_nights"],
                "check_in_date": fields.get("arrival_date"), "check_out_date": None}
    check_in = _local_date(fields["check_in_date"], "check_in_date")
    check_out = _local_date(fields["check_out_date"], "check_out_date")
    breakdown = stay_breakdown(check_in, check_out)
    override = str(fields.get("lead_time_override", "")).strip()
    if override:
        lead_time = override
    else:
        today = today or date.today()
        lead_time = (check_in - today).days
    return {"arrival_date": check_in.isoformat(), "lead_time": lead_time,
            "stays_in_weekend_nights": breakdown["stays_in_weekend_nights"],
            "stays_in_week_nights": breakdown["stays_in_week_nights"],
            "check_in_date": check_in.isoformat(), "check_out_date": check_out.isoformat(),
            "total_nights": breakdown["total_nights"]}


def price_result(fields):
    try:
        dates = booking_dates(fields)
        arrival = date.fromisoformat(dates["arrival_date"])
        booking = {name: float(str(dates.get(name, fields[name]))) for name in BOOKING_NUMBERS}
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
        "nights": int(booking["stays_in_week_nights"] + booking["stays_in_weekend_nights"]),
        "total_adr": result["adjusted_adr"] * int(booking["stays_in_week_nights"] + booking["stays_in_weekend_nights"]),
        "check_in_date": dates.get("check_in_date"), "check_out_date": dates.get("check_out_date"),
        "lead_time": int(booking["lead_time"]), "week_nights": int(booking["stays_in_week_nights"]),
        "weekend_nights": int(booking["stays_in_weekend_nights"]),
        "hotel": fields.get("hotel"), "meal": fields.get("meal"),
        "guests": int(booking["adults"] + booking["children"] + booking["babies"]),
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


def review_batch_result(fields):
    try:
        return analyze_reviews(fields["reviews"], model_loader=get_sentiment_model)
    except InvalidReviewBatch:
        return {"error_type": "input"}
    except Exception:
        return {"error_type": "model"}


def _rag_request(fields):
    # Explicit Travel fields are independent of accommodation dates. Keep the
    # booking interval for legacy Combined callers that omit these fields.
    raw_date = fields.get("start_date", fields.get("check_in_date")) or None
    start_date = date.fromisoformat(raw_date) if raw_date else None
    raw_end = fields.get("end_date", fields.get("check_out_date")) or None
    end_date = date.fromisoformat(raw_end) if raw_end else None
    if "start_date" not in fields and fields.get("check_in_date") and end_date and end_date <= start_date:
        raise ValueError("check-out date must be later than check-in date")
    duration = fields.get("duration_days") or None
    return grounded.RAGRequest(
        RAG_COUNTRY_CODES.get(fields.get("destination") or fields.get("country"), fields.get("destination") or fields.get("country")),
        str(fields.get("citizenship", "")).strip().upper() or None,
        str(fields.get("question", "")),
        fields.get("passport_type") or "ordinary",
        fields.get("purpose") or "tourism",
        fields.get("language") or "en",
        start_date=start_date,
        end_date=end_date,
        duration_days=int(duration) if duration else None,
        additional_info={"lodging_type": fields.get("lodging_type")} if fields.get("lodging_type") else {},
    )


def rag_result(fields):
    """Return structured RAG state without allowing RAG failures to affect ML/NLP."""
    try:
        request = _rag_request(fields)
    except (TypeError, ValueError, OverflowError):
        return {"status": "clarification_required", "reason": "invalid_traveler_information",
                "answer": ("Проверьте направление, гражданство, даты и вопрос." if fields.get("language") == "ru"
                           else "Please check the destination, citizenship, dates and question."), "citations": [],
                "supporting_evidence": [], "missing_information": ["travel_dates"],
                "applicable_limitations": [], "runtime": {"attempts": 0}}
    status, reason, missing = grounded.preflight(request)
    if status:
        return grounded.infer(request)
    try:
        service = get_rag_service()
        if (isinstance(service, grounded.RAGService) and service.corpus_profile == "cloud"
                and service.config.get("provider") == "gemini"):
            return _hybrid_cloud_guidance(request, service)
        result = grounded.infer(request, service=service)
        return result
    except Exception as error:
        reason = error.code if isinstance(error, grounded.GenerationError) else "rag_service_unavailable"
        return {"status": "service_error", "reason": reason,
                "answer": grounded.guidance_error_text(reason, request.language,
                    "Справка о правилах въезда недоступна." if request.language == "ru"
                    else "Regulatory guidance is unavailable."),
                "travel_start_date": str(request.start_date) if request.start_date else None,
                "travel_end_date": str(request.end_date) if request.end_date else None,
                "citations": [], "supporting_evidence": [], "missing_information": [],
                "applicable_limitations": [], "runtime": {"attempts": 0}}


def _hybrid_cloud_guidance(request, service):
    local = grounded.RAGService(service.retriever, None, None,
                                config=dict(service.config, provider="deterministic", model_id=None))
    reviewed = grounded.infer(request, service=local)
    preset = grounded.approved_generation_intent(request, reviewed)
    if preset is not None:
        result = grounded.infer(preset, service=service)
        if result["status"] == "answered":
            selected = {item["record_id"] for item in reviewed["citations"]}
            generated = {item["record_id"] for item in result["citations"]}
            if generated and generated <= selected:
                # Date and duration handling belong to the original, local request.
                for name in ("travel_start_date", "travel_end_date", "evidence_review_dates",
                             "guidance_mode", "temporal_warning"):
                    result[name] = reviewed[name]
                return result
        if result["status"] == "service_error":
            error = result["runtime"].get("last_error", {})
            status = error.get("http_status")
            reason = result["reason"]
            if reason in {"missing_api_key", "authentication_error", "permission_denied", "configuration_error",
                          "model_unavailable", "timeout", "quota_exhausted", "transport_error"}:
                logging.getLogger(__name__).warning(
                    "Gemini guidance failed: reason=%s http_status=%s", reason,
                    status if type(status) is int and 100 <= status <= 599 else "-",
                )
    return reviewed


def combined_result(fields):
    # Regulatory dates are independent of the booking form's 0–709 day range.
    # Validate the range on the server rather than clamping or fabricating lead time.
    try:
        if fields.get("check_in_date"):
            override = str(fields.get("lead_time_override", "")).strip()
            lead = float(override) if override else (_local_date(fields["check_in_date"], "check_in_date") - date.today()).days
            if not 0 <= lead <= 709 or lead % 1:
                raise ValueError("Booking lead time out of range")
    except (TypeError, ValueError, OverflowError):
        price = {"error": ("Для оценки проживания укажите срок бронирования от 0 до 709 дней."
                           if fields.get("language") == "ru" else "The accommodation estimate requires a booking lead time of 0 to 709 days."),
                 "error_type": "input"}
    else:
        price = price_result(fields)
    try:
        rag = rag_result(fields)
    except Exception:
        rag = {"status": "service_error", "reason": "local_rag_service_unavailable",
               "answer": "RAG guidance is unavailable; the ML estimate is shown separately.", "citations": [],
               "supporting_evidence": [], "missing_information": [], "applicable_limitations": [],
               "runtime": {"attempts": 0}}
    return {"price": price, "rag": rag}


def handle_submit(*, sentiment_enabled=True):
    event = st.session_state[COMPONENT_KEY]["submit"]
    fields = event.get("fields") if isinstance(event, dict) else None
    if not isinstance(event, dict) or event.get("kind") not in ("price", "review", "rag", "combined"):
        return
    kind = event["kind"]
    if kind == "review" and not sentiment_enabled:
        return
    if not isinstance(fields, dict):
        st.session_state.ui_results[kind] = {
            "request_id": event.get("id"), "error": "Некорректные поля запроса.", "error_type": "input",
        }
        return

    if kind == "price":
        result = price_result(fields)
    elif kind == "review":
        if event.get("id") and st.session_state.ui_results.get(kind, {}).get("request_id") == event["id"]:
            return
        result = review_batch_result(fields) if "reviews" in fields else review_result(fields)
    else:
        request_id = event.get("id")
        if request_id and st.session_state.ui_results.get(kind, {}).get("request_id") == request_id:
            return
        # A browser payload never assigns its own quota identity.
        session_id = st.session_state.setdefault("_gemini_quota_session", token_urlsafe(24))
        scope = SESSION.set(session_id)
        try:
            result = rag_result(fields) if kind == "rag" else combined_result(fields)
        finally:
            SESSION.reset(scope)
    st.session_state.ui_results[kind] = {"request_id": event.get("id"), **result}


def main(*, sentiment_enabled=True):
    st.set_page_config(page_title="Stay & Rule Global", layout="centered")
    st.session_state.setdefault("ui_results", {})
    workspace = st.components.v2.component(
        "stay_rule_workspace",
        html=read_markup(sentiment_enabled),
        css=read_styles(),
        js=(UI_PATH / "app.js").read_text(encoding="utf-8"),
        isolate_styles=False,
    )
    callback = handle_submit if sentiment_enabled else partial(handle_submit, sentiment_enabled=False)
    workspace(key=COMPONENT_KEY, data=st.session_state.ui_results, on_submit_change=callback)


if __name__ == "__main__":
    main()
