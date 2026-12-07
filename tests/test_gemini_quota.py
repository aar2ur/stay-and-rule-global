"""Offline admission, privacy and end-to-end callback regressions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag.gemini import GeminiClient, GeminiTokenCounter
from rag.generation import GenerationError
from rag.grounded import RAGService
from rag.provider_config import read_settings
from rag.quota import GeminiQuota, QuotaPolicy, SESSION
from test_app import Session
from test_gemini import MESSAGES, SCHEMA, SDK, cloud_engine, response
from test_grounded import BASE, TODAY, engine


class Clock:
    now = 0

    def __call__(self):
        return self.now


def expect_error(code, action):
    with pytest.raises(GenerationError) as caught:
        action()
    assert caught.value.code == code
    return caught.value


class Failure(Exception):
    def __init__(self, code):
        self.code = code
        self.details = {"error": {"details": [{"reason": "API_KEY_INVALID"}]}}
        super().__init__("synthetic secret in upstream error")


@pytest.mark.parametrize("key,reason", [("", "missing_api_key"), ("invalid\r\nheader", "authentication_error")])
def test_lazy_invalid_credentials_never_construct_sdk(monkeypatch, key, reason):
    from google import genai

    factory = Mock(side_effect=AssertionError)
    monkeypatch.setattr(genai, "Client", factory)
    client = GeminiClient(api_key=key, defer_sdk=True)
    error = expect_error(reason, lambda: client.chat(MESSAGES, schema=SCHEMA))
    assert "placeholder" not in str(error)
    factory.assert_not_called()
    assert not client.quota.calls


@pytest.mark.parametrize("http,reason", [(400, "authentication_error"), (401, "authentication_error"),
    (504, "timeout"), (None, "timeout")])
def test_sanitized_failures_release_slot_without_retry(http, reason):
    sdk = SDK(Failure(http) if http else TimeoutError("synthetic secret"))
    client = GeminiClient(sdk_client=sdk)
    error = expect_error(reason, lambda: client.chat(MESSAGES, schema=SCHEMA))
    assert "secret" not in str(error)
    assert len(sdk.calls) == len(client.quota.calls) == 1
    sdk.result = response()
    assert client.chat(MESSAGES, schema=SCHEMA).structured["status"] == "insufficient_evidence"
    assert len(sdk.calls) == 2 and client.quota.active == 0


@pytest.mark.parametrize("operation", ["generation", "counting"])
def test_429_stops_every_session_until_cooldown_ends(operation):
    class CountSDK(SDK):
        def count_tokens(self, **kwargs):
            self.calls.append(kwargs)
            if isinstance(self.result, Exception):
                raise self.result
            return SimpleNamespace(total_tokens=100)

    clock = Clock()
    sdk = CountSDK(Failure(429))
    quota = GeminiQuota(QuotaPolicy(cooldown_seconds=15), clock=clock)
    client = GeminiClient(sdk_client=sdk, quota=quota)
    generate = lambda: client.chat(MESSAGES, schema=SCHEMA)
    count = lambda: GeminiTokenCounter(client).budget_with_schema(
        MESSAGES, {"context_tokens": 16384, "prompt_margin_tokens": 256, "output_tokens": 1024}, SCHEMA)
    expect_error("quota_exhausted", count if operation == "counting" else generate)
    clock.now = 14.99
    token = SESSION.set("other")
    try:
        expect_error("quota_cooldown", generate)
    finally:
        SESSION.reset(token)
    assert len(sdk.calls) == 1
    clock.now = 15
    sdk.result = response()
    generate()
    assert len(sdk.calls) == 2


def test_session_minute_and_application_minute_and_day():
    clock = Clock()
    quota = GeminiQuota(QuotaPolicy(session_rpm=1, app_rpm=2, app_rpd=3), clock=clock)
    client = GeminiClient(sdk_client=SDK(), quota=quota)

    def session_call(session):
        token = SESSION.set(session)
        try:
            return client.chat(MESSAGES, schema=SCHEMA)
        finally:
            SESSION.reset(token)

    session_call("a")
    expect_error("session_quota_limit", lambda: session_call("a"))
    session_call("b")
    expect_error("application_quota_limit", lambda: session_call("c"))
    clock.now = 60
    session_call("a")
    expect_error("application_quota_limit", lambda: session_call("b"))
    clock.now = 86400
    session_call("b")
    assert len(quota.calls) == 2


def test_count_and_repair_are_each_accounted_before_network(engine):
    sdk = SDK(response({"bad": "schema"}))
    counter = Mock(wraps=sdk.count_tokens)
    sdk.count_tokens = counter
    quota = GeminiQuota(QuotaPolicy(session_rpm=3))
    result = cloud_engine(engine, sdk, quota=quota).answer(BASE, as_of=TODAY)
    assert result["reason"] == "session_quota_limit"
    assert counter.call_count == 2 and len(sdk.calls) == 1 and len(quota.calls) == 3


def test_input_token_budget_stops_network_and_records_reported_usage():
    clock = Clock()
    quota = GeminiQuota(QuotaPolicy(input_tpm=1000), clock=clock)
    sdk = SDK()
    sdk.count_tokens = Mock(return_value=SimpleNamespace(total_tokens=901))
    client = GeminiClient(sdk_client=sdk, quota=quota)
    config = {"context_tokens": 16384, "prompt_margin_tokens": 256, "output_tokens": 1024}
    count = lambda: GeminiTokenCounter(client).budget_with_schema(MESSAGES, config, SCHEMA)
    count()
    assert quota.calls[0].input_tokens == 901
    expect_error("token_quota_limit", lambda: client.chat(MESSAGES, schema=SCHEMA))
    assert not sdk.calls
    clock.now = 60
    count()
    assert sdk.count_tokens.call_count == 2


def test_shared_concurrent_limit_and_duplicate_inflight_and_cooloff(engine):
    entered, release = Event(), Event()
    clock = Clock()

    class BlockingSDK(SDK):
        def generate_content(self, **kwargs):
            entered.set()
            assert release.wait(5)
            return super().generate_content(**kwargs)

    sdk = BlockingSDK()
    quota = GeminiQuota(clock=clock)
    service = cloud_engine(engine, sdk, quota=quota)
    with ThreadPoolExecutor() as pool:
        first = pool.submit(service.answer, BASE, as_of=TODAY)
        try:
            assert entered.wait(5)
            assert service.answer(BASE, as_of=TODAY)["reason"] == "duplicate_request"
            other = replace(BASE, question=BASE.question + " Please explain.")
            assert service.answer(other, as_of=TODAY)["reason"] == "provider_busy"
        finally:
            release.set()
        assert first.result(timeout=5)["status"] == "insufficient_evidence"
    assert service.answer(BASE, as_of=TODAY)["reason"] == "duplicate_request"
    assert len(sdk.calls) == 1
    assert all(isinstance(key[1], bytes) for key in quota.recent)
    clock.now = quota.policy.duplicate_seconds
    assert service.answer(BASE, as_of=TODAY)["status"] == "insufficient_evidence"
    assert len(sdk.calls) == 2


@pytest.mark.parametrize("language,fragment", [("en", "not approved"), ("ru", "не разрешены")])
def test_unapproved_record_denies_count_and_generation(engine, language, fragment):
    sdk = SDK()
    sdk.count_tokens = Mock(side_effect=AssertionError)
    service = cloud_engine(engine, sdk, approve_fixture=False)
    result = service.answer(replace(BASE, language=language), as_of=TODAY)
    assert result["reason"] == "external_evidence_not_approved" and fragment in result["answer"]
    assert not sdk.calls and not service.client.quota.calls
    sdk.count_tokens.assert_not_called()


def test_length_bound_and_deterministic_visa_without_key_or_quota(engine):
    engine.retriever.record_id = "fra-selected-visa-required"
    sdk = GeminiClient(api_key="", defer_sdk=True)
    config = dict(engine.config, provider="gemini", model_id=sdk.config.model_id,
                  output_tokens=1024, context_tokens=16384, prompt_margin_tokens=256,
                  timeout_seconds=30.0, max_question_chars=64)
    service = RAGService(engine.retriever, sdk, GeminiTokenCounter(sdk), config=config)
    request = replace(BASE, destination="FRA", citizenship="KGZ", question="Is a visa required?")
    assert service.answer(request, as_of=TODAY)["visa_outcome"] == "visa_required"
    assert service.answer(replace(request, question="x" * 65), as_of=TODAY)["reason"] == "question_too_long"
    assert sdk._sdk is None and not sdk.quota.calls


def test_apply_limits_and_timeout_with_env_precedence(monkeypatch):
    monkeypatch.setenv("RAG_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_SESSION_RPM", "3")
    settings = read_settings({"GEMINI_SESSION_RPM": 9, "GEMINI_TIMEOUT_SECONDS": 12})
    assert settings.quota.session_rpm == 3 and settings.timeout_seconds == 12
    expect_error("configuration_error", lambda: read_settings({"GEMINI_TIMEOUT_SECONDS": 31}))


def test_duplicate_callback_and_non_rag_availability_during_failure(monkeypatch):
    import app

    state = Session({app.COMPONENT_KEY: {}, "ui_results": {}})
    monkeypatch.setattr(app.st, "session_state", state)
    failure = Mock(side_effect=GenerationError("timeout", "safe synthetic failure"))
    monkeypatch.setattr(app, "get_rag_service", failure)
    monkeypatch.setattr(app, "price_result", lambda fields: {"adjusted_adr": 42})
    monkeypatch.setattr(app, "review_batch_result", lambda fields: {"accepted": 1})
    fields = {"destination": "France", "citizenship": "KGZ", "question": "Is a visa required?", "language": "ru"}
    state[app.COMPONENT_KEY]["submit"] = {"id": "first", "kind": "combined", "fields": fields}
    app.handle_submit()
    app.handle_submit()
    failure.assert_called_once()
    combined = state.ui_results["combined"]
    assert combined["price"]["adjusted_adr"] == 42
    assert "вовремя" in combined["rag"]["answer"]
    for kind, expected in (("price", "adjusted_adr"), ("review", "accepted")):
        state[app.COMPONENT_KEY]["submit"] = {"id": kind, "kind": kind, "fields": {"reviews": ["good"]}}
        app.handle_submit()
        assert expected in state.ui_results[kind]
    failure.assert_called_once()
