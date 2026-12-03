"""Mocked HTTP contract tests; these never execute a real language model."""
import json

import httpx
import pytest

from rag.lmstudio import LMStudioClient, LMStudioConfig, LMStudioError, local_url

MODEL = "test-local-model"
MESSAGES = [{"role": "user", "content": "Say ready"}]


def completion(**changes):
    payload = {"model": MODEL, "choices": [{"message": {"role": "assistant", "content": "READY"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}}
    payload.update(changes)
    return payload


def client_for(handler, **config):
    return LMStudioClient(LMStudioConfig(model_id=MODEL, **config), transport=httpx.MockTransport(handler))


def discovery(request):
    assert request.method == "GET"
    assert request.url.path == "/v1/models"
    return httpx.Response(200, json={"data": [{"id": MODEL}]})


def test_discovery_and_chat_contract():
    calls = []
    def handler(request):
        calls.append(request)
        if request.method == "GET":
            return discovery(request)
        assert request.url.path == "/v1/chat/completions"
        data = json.loads(request.content)
        assert data == {"model": MODEL, "messages": MESSAGES, "temperature": 0.2, "max_tokens": 40, "seed": 42, "stream": False}
        return httpx.Response(200, json=completion())
    with client_for(handler, temperature=0.2, max_tokens=40) as client:
        result = client.chat(MESSAGES)
        assert result.content == "READY"
        assert result.model == MODEL
        assert result.usage["completion_tokens"] == 1
        assert result.elapsed_seconds >= 0
    assert len(calls) == 2


@pytest.mark.parametrize("url", ["https://example.com/v1", "http://0.0.0.0:1234/v1", "http://192.168.1.2/v1",
                                  "http://127.0.0.1.example.com/v1", "http://user:secret@127.0.0.1/v1",
                                  "http://127.0.0.1/v1?target=remote", "http://127.0.0.1/v1#fragment", "ftp://127.0.0.1/v1",
                                  "http://127.0.0.1:0/v1", "http://127.0.0.1/api"])
def test_nonlocal_or_ambiguous_endpoint_rejected(url):
    with pytest.raises(ValueError):
        LMStudioConfig(base_url=url)


@pytest.mark.parametrize("url", ["http://localhost:1234/v1/", "http://127.0.0.1:1234/v1", "http://[::1]:1234/v1"])
def test_loopback_endpoints(url):
    assert local_url(url).endswith("/v1/")
    if "localhost" in url:
        assert local_url(url).startswith("http://127.0.0.1")


@pytest.mark.parametrize("changes", [{"temperature": float("nan")}, {"temperature": -1}, {"temperature": True},
                                      {"max_tokens": 0}, {"max_tokens": 2000}, {"max_tokens": True},
                                      {"timeout_seconds": 0}, {"timeout_seconds": float("inf")}, {"model_id": " "}])
def test_invalid_config(changes):
    with pytest.raises(ValueError):
        LMStudioConfig(**changes)


def test_env_configuration(monkeypatch):
    monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://localhost:4321/v1")
    monkeypatch.setenv("LMSTUDIO_MODEL_ID", MODEL)
    monkeypatch.setenv("LMSTUDIO_MAX_TOKENS", "50")
    monkeypatch.setenv("LMSTUDIO_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("LMSTUDIO_TEMPERATURE", "0.1")
    config = LMStudioConfig.from_env()
    assert config.model_id == MODEL and config.max_tokens == 50 and config.timeout_seconds == 20
    assert config.temperature == 0.1


@pytest.mark.parametrize("exception,code", [(httpx.ConnectError, "server_unavailable"), (httpx.ReadTimeout, "timeout"),
                                           (httpx.ConnectTimeout, "timeout"), (httpx.RemoteProtocolError, "transport_error")])
def test_network_errors_are_structured_without_retries(exception, code):
    calls = []
    def handler(request):
        calls.append(request)
        raise exception("mock failure", request=request)
    with client_for(handler) as client, pytest.raises(LMStudioError) as error:
        client.models()
    assert error.value.code == code
    assert error.value.retryable
    assert len(calls) == 1


@pytest.mark.parametrize("status,code,retryable", [(401, "authentication_error", False), (403, "authentication_error", False),
                                                  (429, "http_error", True), (500, "http_error", True), (400, "http_error", False),
                                                  (302, "redirect_rejected", False)])
def test_http_errors_and_redirects(status, code, retryable):
    def handler(request):
        return httpx.Response(status, headers={"Location": "https://example.com"}, text="private server text")
    with client_for(handler) as client, pytest.raises(LMStudioError) as error:
        client.models()
    assert error.value.as_dict()["code"] == code
    assert error.value.status_code == status
    assert error.value.retryable == retryable
    assert "private server text" not in str(error.value)


@pytest.mark.parametrize("payload", [{}, {"data": None}, {"data": [{"id": ""}]}, {"data": [{"id": 42}]},
                                     {"data": [{"id": MODEL}, {"id": MODEL}]}, {"error": "failure"}, []])
def test_malformed_discovery(payload):
    with client_for(lambda _: httpx.Response(200, json=payload)) as client, pytest.raises(LMStudioError) as error:
        client.models()
    assert error.value.code == "invalid_response"


def test_non_json_response():
    with client_for(lambda _: httpx.Response(200, text="<html>error</html>")) as client, pytest.raises(LMStudioError) as error:
        client.models()
    assert error.value.code == "invalid_response"


def test_empty_models_is_valid_discovery_but_cannot_generate():
    with client_for(lambda _: httpx.Response(200, json={"data": []})) as client:
        assert client.models() == []
        with pytest.raises(LMStudioError) as error:
            client.chat(MESSAGES)
        assert error.value.code == "model_unavailable"


def test_explicit_model_required_without_auto_select():
    def handler(_):
        pytest.fail("Unconfigured generation must not make a network request")
    with LMStudioClient(LMStudioConfig(), transport=httpx.MockTransport(handler)) as client, pytest.raises(LMStudioError) as error:
        client.chat(MESSAGES)
    assert error.value.code == "model_not_configured"


def test_model_disappears_after_discovery():
    def handler(request):
        return discovery(request) if request.method == "GET" else httpx.Response(404, json={"error": "model unloaded"})
    with client_for(handler) as client, pytest.raises(LMStudioError) as error:
        client.chat(MESSAGES)
    assert error.value.code == "model_unavailable"


@pytest.mark.parametrize("changes", [{"choices": []}, {"choices": [{}]}, {"model": "other-model"},
                                      {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]},
                                      {"choices": [{"message": {"role": "tool", "content": "READY"}, "finish_reason": "stop"}]},
                                      {"choices": [{"message": {"role": "assistant", "content": "READY"}, "finish_reason": "tool_calls"}]},
                                      {"usage": {"completion_tokens": -1}}])
def test_malformed_completions(changes):
    def handler(request):
        return discovery(request) if request.method == "GET" else httpx.Response(200, json=completion(**changes))
    with client_for(handler) as client, pytest.raises(LMStudioError) as error:
        client.chat(MESSAGES)
    assert error.value.code == "invalid_response"


def test_truncation_is_not_reported_as_success():
    def handler(request):
        return discovery(request) if request.method == "GET" else httpx.Response(200, json=completion(choices=[{"message": {"role": "assistant", "content": "partial"}, "finish_reason": "length"}]))
    with client_for(handler) as client, pytest.raises(LMStudioError) as error:
        client.chat(MESSAGES)
    assert error.value.code == "generation_truncated"


SCHEMA = {"type": "object", "properties": {"status": {"const": "ok"}}, "required": ["status"], "additionalProperties": False}


@pytest.mark.parametrize("content,valid", [('{"status":"ok"}', True), ('{"status":"wrong"}', False), ("not JSON", False),
                                         ('{"status":"ok","extra":1}', False)])
def test_structured_json_is_locally_validated(content, valid):
    def handler(request):
        if request.method == "GET":
            return discovery(request)
        assert json.loads(request.content)["response_format"]["json_schema"]["schema"] == SCHEMA
        return httpx.Response(200, json=completion(choices=[{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]))
    with client_for(handler) as client:
        if valid:
            assert client.chat(MESSAGES, schema=SCHEMA).structured == {"status": "ok"}
        else:
            with pytest.raises(LMStudioError) as error:
                client.chat(MESSAGES, schema=SCHEMA)
            assert error.value.code == "invalid_response"


def test_external_schema_reference_rejected_before_http():
    def handler(_):
        pytest.fail("External schema must be rejected before HTTP")
    with client_for(handler) as client, pytest.raises(ValueError):
        client.chat(MESSAGES, schema={"$ref": "https://example.com/schema"})


@pytest.mark.parametrize("messages", [[], [{"role": "tool", "content": "test"}], [{"role": "user", "content": " "}],
                                      [{"role": "user", "content": "test", "extra": 1}], [{"role": [], "content": "test"}]])
def test_invalid_messages_rejected(messages):
    with client_for(lambda _: pytest.fail("Invalid input must not send HTTP")) as client, pytest.raises(ValueError):
        client.chat(messages)
