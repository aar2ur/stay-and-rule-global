"""Small loopback-only HTTP client; no RAG prompting or answer generation policy."""
from __future__ import annotations

import ipaddress
import json
import math
import os
import time
from dataclasses import dataclass

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError


class LMStudioError(RuntimeError):
    """Stable application codes without exposing arbitrary server response bodies."""
    def __init__(self, code: str, message: str, *, retryable: bool = False, status_code: int | None = None):
        super().__init__(message)
        self.code, self.retryable, self.status_code = code, retryable, status_code

    def as_dict(self) -> dict:
        return {"code": self.code, "message": str(self), "retryable": self.retryable, "http_status": self.status_code}


def local_url(value: str) -> str:
    try:
        url = httpx.URL(value)
        host = url.host
        if host == "localhost":
            url = url.copy_with(host="127.0.0.1")
            host = "127.0.0.1"
        if (url.scheme not in {"http", "https"} or not ipaddress.ip_address(host).is_loopback
                or url.username or url.password or url.query or url.fragment
                or url.path.rstrip("/") != "/v1" or url.port == 0):
            raise ValueError("Invalid local endpoint")
        return str(url).rstrip("/") + "/"
    except (ValueError, TypeError, httpx.InvalidURL) as error:
        raise ValueError("LM Studio base URL must use a loopback address and /v1, without credentials/query") from error


@dataclass(frozen=True)
class LMStudioConfig:
    base_url: str = "http://127.0.0.1:1234/v1"
    model_id: str | None = None
    temperature: float = 0.0
    max_tokens: int = 256
    timeout_seconds: float = 90.0

    def __post_init__(self):
        local_url(self.base_url)
        if self.model_id is not None and (not isinstance(self.model_id, str) or not self.model_id.strip()):
            raise ValueError("A configured model ID must be a nonempty string")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)) or not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be finite and between zero and two")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or not 1 <= self.max_tokens <= 1024:
            raise ValueError("max_tokens must be an integer between 1 and 1024")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)) or not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 600:
            raise ValueError("Timeout must be finite, positive and at most 600 seconds")

    @classmethod
    def from_env(cls):
        return cls(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
                   model_id=os.getenv("LMSTUDIO_MODEL_ID") or None,
                   temperature=float(os.getenv("LMSTUDIO_TEMPERATURE", "0")),
                   max_tokens=int(os.getenv("LMSTUDIO_MAX_TOKENS", "256")),
                   timeout_seconds=float(os.getenv("LMSTUDIO_TIMEOUT_SECONDS", "90")))


@dataclass(frozen=True)
class ChatResult:
    model: str
    content: str
    finish_reason: str
    usage: dict
    elapsed_seconds: float
    structured: dict | list | None = None


def check_schema(schema: dict) -> None:
    """Avoid external JSON-schema references; the client must remain offline."""
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"$ref", "$dynamicRef"} and (not isinstance(item, str) or not item.startswith("#")):
                    raise ValueError("Only internal JSON-schema references are permitted")
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(schema)
    Draft202012Validator.check_schema(schema)


class LMStudioClient:
    def __init__(self, config: LMStudioConfig | None = None, *, transport: httpx.BaseTransport | None = None):
        self.config = config or LMStudioConfig.from_env()
        headers = {}
        if os.getenv("LMSTUDIO_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["LMSTUDIO_API_KEY"]
        self._http = httpx.Client(base_url=local_url(self.config.base_url), timeout=self.config.timeout_seconds,
                                  follow_redirects=False, trust_env=False, transport=transport, headers=headers)

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _request(self, method: str, endpoint: str, **kwargs) -> dict:
        try:
            response = self._http.request(method, endpoint, **kwargs)
        except httpx.TimeoutException as error:
            # No automatic retries: a timed-out request may still be generating remotely.
            raise LMStudioError("timeout", "Local model request timed out", retryable=True) from error
        except httpx.ConnectError as error:
            raise LMStudioError("server_unavailable", "Cannot connect to local LM Studio", retryable=True) from error
        except httpx.RequestError as error:
            raise LMStudioError("transport_error", "Local API transport failed", retryable=True) from error
        status = response.status_code
        if 300 <= status < 400:
            raise LMStudioError("redirect_rejected", "Local API redirects are not followed", status_code=status)
        if status in {401, 403}:
            raise LMStudioError("authentication_error", "Check local API authentication configuration", status_code=status)
        if status == 404 and endpoint == "chat/completions":
            raise LMStudioError("model_unavailable", "Configured model or chat endpoint is unavailable", status_code=status)
        if not 200 <= status < 300:
            raise LMStudioError("http_error", "Local API rejected the request", retryable=status == 429 or status >= 500, status_code=status)
        try:
            payload = response.json()
            if not isinstance(payload, dict) or "error" in payload:
                raise ValueError("Unexpected response envelope")
            return payload
        except (ValueError, TypeError) as error:
            raise LMStudioError("invalid_response", "Local API returned an invalid JSON envelope") from error

    def models(self) -> list[str]:
        payload = self._request("GET", "models")
        data = payload.get("data")
        if not isinstance(data, list) or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip() for row in data):
            raise LMStudioError("invalid_response", "Invalid model-discovery response")
        ids = [row["id"] for row in data]
        if len(ids) != len(set(ids)):
            raise LMStudioError("invalid_response", "Duplicate model identifiers")
        return ids

    def chat(self, messages: list[dict], *, schema: dict | None = None) -> ChatResult:
        if not isinstance(messages, list) or not messages or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                or not isinstance(m["role"], str) or m["role"] not in {"system", "user", "assistant"} or not isinstance(m["content"], str) or not m["content"].strip() for m in messages):
            raise ValueError("Nonempty text messages with system/user/assistant roles are required")
        if sum(len(m["content"]) for m in messages) > 12000:
            raise ValueError("Messages exceed the client text limit; actual context is tokenizer-dependent")
        if schema is not None:
            try:
                check_schema(schema)
            except (ValueError, SchemaError) as error:
                raise ValueError("Invalid or nonlocal output schema") from error
        model = self.config.model_id
        if not model:
            raise LMStudioError("model_not_configured", "Set an explicit model ID from /v1/models")
        start = time.perf_counter()
        if model not in self.models():
            raise LMStudioError("model_unavailable", "Configured model is not advertised by local API")
        payload = {"model": model, "messages": messages, "temperature": self.config.temperature,
                   "max_tokens": self.config.max_tokens, "stream": False, "seed": 42}
        if schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "local_smoke", "strict": True, "schema": schema}}
        response = self._request("POST", "chat/completions", json=payload)
        try:
            choices = response["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("One completion is required")
            choice = choices[0]
            message = choice["message"]
            content, finish = message["content"], choice["finish_reason"]
            if not isinstance(content, str) or not content.strip() or message.get("role") != "assistant":
                raise ValueError("Expected nonempty assistant text")
            if response.get("model") != model:
                raise ValueError("Response model identity differs from configured identifier")
            if finish == "length":
                raise LMStudioError("generation_truncated", "Model reached the output token limit")
            if finish != "stop":
                raise ValueError("Unexpected finish reason")
            usage = response.get("usage", {})
            if not isinstance(usage, dict) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for k, v in usage.items() if k in {"prompt_tokens", "completion_tokens", "total_tokens"}):
                raise ValueError("Invalid usage counters")
            structured = None
            if schema is not None:
                structured = json.loads(content)
                Draft202012Validator(schema).validate(structured)
            return ChatResult(model, content, finish, usage, time.perf_counter() - start, structured)
        except (KeyError, IndexError, TypeError, ValueError, ValidationError) as error:
            raise LMStudioError("invalid_response", "Invalid completion content, model identity or output schema") from error
