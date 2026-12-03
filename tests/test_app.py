"""Exercise the actual UI callback and both model services without a server."""
import pytest

import app
from ml.price_adjustment import SUPPORTED_COUNTRIES


class Session(dict):
    def __getattr__(self, key):
        return self[key]


def submit(monkeypatch, kind, fields, request_id="test-request"):
    state = Session({app.COMPONENT_KEY: {"submit": {"id": request_id, "kind": kind, "fields": fields}}, "ui_results": {}})
    monkeypatch.setattr(app.st, "session_state", state)
    app.handle_submit()
    result = state.ui_results[kind]
    assert result["request_id"] == request_id
    return result


@pytest.mark.parametrize("review,status", [("   ", "empty"), ("Номер чистый", "unsupported_language"), ("Бөлмө таза", "unsupported_language")])
def test_input_checked_before_model_loading(monkeypatch, review, status):
    def forbidden():
        pytest.fail("Model must not be loaded for rejected text")
    monkeypatch.setattr(app, "get_sentiment_model", forbidden)
    result = submit(monkeypatch, "review", {"review": review})
    assert result["status"] == status and result["error_type"] == "input"


@pytest.mark.parametrize("review", [None, 42, []])
def test_non_string_input(monkeypatch, review):
    assert submit(monkeypatch, "review", {"review": review})["error_type"] == "input"


@pytest.mark.parametrize("error", [FileNotFoundError(), ValueError("bad artifact"), EOFError(), ImportError("incompatible"), RuntimeError("inference failed")])
def test_review_model_error_and_recovery(monkeypatch, error):
    def broken():
        raise error
    monkeypatch.setattr(app, "get_sentiment_model", broken)
    assert submit(monkeypatch, "review", {"review": "Great hotel room"})["error_type"] == "model"
    monkeypatch.setattr(app, "get_sentiment_model", app.load_sentiment_model)
    result = submit(monkeypatch, "review", {"review": "Excellent clean hotel room with friendly helpful staff and wonderful service"}, "retry-request")
    assert result["status"] == "ok" and result["label"] == "Положительный"


@pytest.mark.parametrize("country", SUPPORTED_COUNTRIES)
def test_ui_integrates_real_ml_and_nlp_for_each_country(monkeypatch, country):
    fields = {"arrival_date": "2027-07-15", "country": country, "hotel": "City Hotel", "meal": "BB",
              "lead_time": "30", "stays_in_weekend_nights": "0", "stays_in_week_nights": "1",
              "adults": "2", "children": "0", "babies": "0"}
    result = submit(monkeypatch, "price", fields)
    assert result["country"] == app.COUNTRY_LABELS[country]
    assert result["adjusted_adr"] > 0 and result["base_adr"] > 0
    assert result["nights"] == 1 and result["total_adr"] == pytest.approx(result["adjusted_adr"])
    review = submit(monkeypatch, "review", {"review": "Wonderful clean hotel room and excellent friendly staff"})
    assert review["status"] == "ok" and review["label"] == "Положительный"


def test_malformed_request_is_acknowledged(monkeypatch):
    assert submit(monkeypatch, "review", None)["error_type"] == "input"


def test_price_invalid_input_precedes_model_loading(monkeypatch):
    monkeypatch.setattr(app, "get_price_model", lambda: pytest.fail("must validate first"))
    assert submit(monkeypatch, "price", {"arrival_date": "bad"})["error_type"] == "input"


@pytest.mark.parametrize("error", [FileNotFoundError(), EOFError(), ValueError("corrupt"), ImportError("old version")])
def test_price_artifact_errors(monkeypatch, error):
    def broken():
        raise error
    monkeypatch.setattr(app, "get_price_model", broken)
    fields = {"arrival_date": "2027-07-15", "country": "Portugal", "hotel": "City Hotel", "meal": "BB",
              "lead_time": "30", "stays_in_weekend_nights": "0", "stays_in_week_nights": "1",
              "adults": "2", "children": "0", "babies": "0"}
    assert submit(monkeypatch, "price", fields)["error_type"] == "model"


def test_streamlit_host_wires_callback_and_both_views(monkeypatch):
    monkeypatch.setattr(app.st, "session_state", Session(ui_results={}))
    monkeypatch.setattr(app.st, "set_page_config", lambda **kwargs: None)
    calls = []
    def component(name, **kwargs):
        assert all(f'data-form="{kind}"' in kwargs["html"] for kind in ("price", "review", "rag", "combined"))
        assert 'name="citizenship"' in kwargs["html"] and 'value="USA" maxlength="3"' not in kwargs["html"]
        assert 'data-i18n="tab_rag"' in kwargs["html"] and 'data-result="total"' in kwargs["html"]
        for label in app.COUNTRY_LABELS.values():
            assert label in kwargs["html"]
        return lambda **props: calls.append(props)
    monkeypatch.setattr(app.st.components.v2, "component", component)
    app.main()
    assert calls[0]["on_submit_change"] is app.handle_submit


def test_rag_missing_question_does_not_load_local_service(monkeypatch):
    monkeypatch.setattr(app, "get_rag_service", lambda: pytest.fail("RAG service must remain lazy"))
    result = submit(monkeypatch, "rag", {"destination": "Portugal", "citizenship": "USA", "question": ""})
    assert result["status"] == "clarification_required"


def test_combined_workflow_keeps_ml_result_when_rag_fails(monkeypatch):
    fields = {"arrival_date": "2027-07-15", "country": "Portugal", "hotel": "City Hotel", "meal": "BB",
              "lead_time": "30", "stays_in_weekend_nights": "0", "stays_in_week_nights": "1", "adults": "2", "children": "0", "babies": "0",
              "citizenship": "USA", "language": "en", "question": "What passport rule applies?"}
    monkeypatch.setattr(app, "rag_result", lambda _: {"status": "service_error", "answer": "unavailable", "citations": []})
    result = submit(monkeypatch, "combined", fields)
    assert result["price"]["adjusted_adr"] > 0
    assert result["rag"]["status"] == "service_error"


def test_combined_and_standalone_rag_use_the_same_check_in_date():
    standalone = app._rag_request({"destination": "KGZ", "citizenship": "USA", "question": "Is visa required?", "start_date": "2027-01-02"})
    combined = app._rag_request({"destination": "KGZ", "citizenship": "USA", "question": "Is visa required?", "check_in_date": "2027-01-02"})
    assert standalone.start_date == combined.start_date
    assert standalone.start_date.isoformat() == "2027-01-02"
