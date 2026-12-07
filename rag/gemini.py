"""Text-only Gemini Developer API adapter using the official Google GenAI SDK."""
import hashlib
import hmac
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from threading import Lock

import httpx
import httpx2
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from rag.generation import ChatResult, GenerationError
from rag.lmstudio import check_schema
from rag.provider_config import DEFAULT_GEMINI_MODEL
from rag.quota import GeminiQuota


def _temporary_auth_diagnostic(sdk, operation, error):
    """Operator-armed, time-limited logging only; never attempts a request."""
    try:
        import streamlit as st

        ticket = st.secrets.get("GEMINI_AUTH_DIAGNOSTIC")
        if ticket is None or set(ticket) != {"expiry", "nonce", "proof"}:
            return
        expiry, nonce, expected = ticket["expiry"], ticket["nonce"], ticket["proof"]
        now = int(time.time())
        if (type(expiry) is not int or not now < expiry <= now + 330
                or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                       for value in (nonce, expected))):
            return
        key = sdk._api_client.api_key
        message = f"stay-rule-phase12.26:{expiry}:{nonce}".encode("ascii")
        same = hmac.compare_digest(hmac.new(key.encode("ascii"), message, hashlib.sha256).hexdigest(), expected)
        status = getattr(error, "code", None)
        details = getattr(error, "details", None)
        if isinstance(details, dict):
            body = details.get("error", details)
            details = body.get("details") if isinstance(body, dict) else None
        safe_reasons = {
            "ACCESS_TOKEN_TYPE_UNSUPPORTED", "API_KEY_INVALID", "API_KEY_SERVICE_BLOCKED",
            "API_KEY_IP_ADDRESS_BLOCKED", "API_KEY_HTTP_REFERRER_BLOCKED",
            "SERVICE_DISABLED", "CONSUMER_INVALID", "USER_PROJECT_DENIED",
        }
        reason = next((item["reason"] for item in details if isinstance(item, dict)
                       and isinstance(item.get("reason"), str) and item["reason"] in safe_reasons), "-") if isinstance(details, list) else "-"
        logging.getLogger(__name__).warning(
            "Gemini auth diagnostic: same=%s operation=%s http_status=%s provider_reason=%s",
            "true" if same else "false", operation if operation in {"count_tokens", "generate_content"} else "-",
            status if type(status) is int and 100 <= status <= 599 else "-", reason,
        )
    except Exception:
        # Optional diagnostics must not change the original error or log secrets.
        return


@dataclass(frozen=True)
class GeminiConfig:
    model_id: str = DEFAULT_GEMINI_MODEL
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 30.0

    def __post_init__(self):
        if not re.fullmatch(r"gemini-[a-z0-9][a-z0-9.-]{0,90}", self.model_id):
            raise ValueError("Invalid Gemini model identifier")
        if self.temperature != 0 or isinstance(self.temperature, bool):
            raise ValueError("Only the approved temperature is supported")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 1024:
            raise ValueError("Invalid output budget")
        if isinstance(self.timeout_seconds, bool) or not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 90:
            raise ValueError("Invalid timeout")


def normalize_error(error: Exception) -> GenerationError:
    if isinstance(error, (httpx.TimeoutException, httpx2.TimeoutException, TimeoutError)):
        return GenerationError("timeout", "Generation request timed out", retryable=True)
    if isinstance(error, (httpx.RequestError, httpx2.RequestError)):
        return GenerationError("transport_error", "Generation transport unavailable", retryable=True)
    status = getattr(error, "code", None)
    status = status if type(status) is int else None
    code = {401: "authentication_error", 403: "permission_denied", 404: "model_unavailable",
            429: "quota_exhausted", 400: "request_rejected", 408: "timeout", 504: "timeout"}.get(status, "provider_error")
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        body = details.get("error", details)
        details = body.get("details") if isinstance(body, dict) else None
    if status == 400 and isinstance(details, list) and any(
        isinstance(item, dict) and item.get("reason") == "API_KEY_INVALID" for item in details
    ):
        code = "authentication_error"
    return GenerationError(code, "Generation provider rejected the request", retryable=status in {408, 429, 500, 502, 503, 504},
                           status_code=status if type(status) is int else None)


def split_messages(messages):
    # This service is stateless: no arbitrary roles, history, files or tool calls.
    if (not isinstance(messages, list) or len(messages) != 2
            or any(not isinstance(m, dict) or set(m) != {"role", "content"} for m in messages)
            or [m["role"] for m in messages] != ["system", "user"]
            or any(not isinstance(m["content"], str) or not m["content"].strip() for m in messages)
            or sum(len(m["content"]) for m in messages) > 12000):
        raise GenerationError("invalid_request", "Expected bounded system and user text")
    return messages[0]["content"], messages[1]["content"]


def api_schema(schema):
    """Equivalent string constraints for Gemini's JSON Schema subset."""
    if isinstance(schema, list):
        return [api_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {key: api_schema(value) for key, value in schema.items()}
    if "const" in result:
        result["enum"] = [result.pop("const")]
    if "enum" in result and all(isinstance(item, str) for item in result["enum"]):
        result.setdefault("type", "string")
    return result


class GeminiClient:
    def __init__(self, config=None, *, api_key="", sdk_client=None, quota=None, defer_sdk=False):
        self.config = config or GeminiConfig()
        self.quota = quota or GeminiQuota()
        self._sdk = sdk_client
        self._api_key = api_key
        self._sdk_lock = Lock()
        if not defer_sdk and sdk_client is None:
            self._models()

    def _models(self):
        with self._sdk_lock:
            if self._sdk is not None:
                return self._sdk.models
            key = self._api_key
            if isinstance(key, str):
                key = key.strip()
            if not key:
                logging.getLogger(__name__).warning("Gemini SDK initialization: outcome=skipped_missing_key")
                raise GenerationError("missing_api_key", "Configure the Gemini API key on the server")
            # Treat API keys as opaque. Reject only values unsafe for the
            # x-goog-api-key header; Google authenticates the credential.
            if not isinstance(key, str) or not re.fullmatch(r"[!-~]+", key):
                logging.getLogger(__name__).warning("Gemini SDK initialization: outcome=skipped_invalid_key_format")
                raise GenerationError("authentication_error", "Invalid Gemini credentials")
            from google import genai
            from google.genai import types
            # SDK/HTTP debug logs may include request/response details.
            prefixes = ("google_genai", "google.genai", "google.auth", "httpx", "httpx2", "httpcore", "httpcore2")
            for name in {*prefixes, *logging.Logger.manager.loggerDict.copy()}:
                if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
                    logger = logging.getLogger(name)
                    logger.setLevel(logging.CRITICAL + 1)
                    logger.disabled = True
            try:
                # Explicit Developer API mode, fixed host, no proxies or redirects,
                # one HTTP attempt. A timeout must not trigger duplicate generation.
                self._sdk = genai.Client(api_key=key, vertexai=False,
                    http_options=types.HttpOptions(
                        base_url="https://generativelanguage.googleapis.com", api_version="v1beta",
                        timeout=int(self.config.timeout_seconds * 1000),
                        retry_options=types.HttpRetryOptions(attempts=1),
                        client_args={"trust_env": False, "follow_redirects": False}))
            except Exception:
                logging.getLogger(__name__).warning("Gemini SDK initialization: outcome=failed")
                raise GenerationError("configuration_error", "Cannot initialize generation provider") from None
            logging.getLogger(__name__).warning("Gemini SDK initialization: outcome=ready")
            return self._sdk.models

    def close(self):
        if self._sdk is not None:
            self._sdk.close()

    def _call(self, operation, input_bytes, **kwargs):
        method = getattr(self._models(), operation)
        with self.quota.attempt(input_bytes) as entry:
            logging.getLogger(__name__).info("Gemini SDK attempt: %s", operation)
            try:
                response = method(**kwargs)
            except Exception as error:
                _temporary_auth_diagnostic(self._sdk, operation, error)
                raise normalize_error(error) from None
            actual = (getattr(response, "total_tokens", None) if operation == "count_tokens" else
                      getattr(getattr(response, "usage_metadata", None), "prompt_token_count", None))
            self.quota.record_usage(entry, actual)
            return response

    def chat(self, messages, *, schema=None):
        system, user = split_messages(messages)
        if schema is None:
            raise GenerationError("invalid_request", "An output schema is required")
        check_schema(schema)
        start = time.perf_counter()
        wire_schema = api_schema(schema)
        input_bytes = len((system + user + json.dumps(wire_schema, ensure_ascii=False)).encode("utf-8")) + 256
        response = self._call("generate_content", input_bytes, model=self.config.model_id,
            contents=user, config={"system_instruction": system,
                "temperature": self.config.temperature, "max_output_tokens": self.config.max_tokens,
                "candidate_count": 1, "response_mime_type": "application/json",
                "response_json_schema": wire_schema, "tools": [],
                "automatic_function_calling": {"disable": True}})
        try:
            feedback = response.prompt_feedback
            if feedback and feedback.block_reason and str(feedback.block_reason).split(".")[-1] != "BLOCK_REASON_UNSPECIFIED":
                raise GenerationError("safety_block", "Generation was blocked")
            candidates = response.candidates
            if not candidates or len(candidates) != 1:
                raise ValueError("One candidate required")
            candidate = candidates[0]
            if any(rating.blocked for rating in candidate.safety_ratings or []):
                raise GenerationError("safety_block", "Generation was blocked")
            finish = str(candidate.finish_reason).split(".")[-1]
            if finish == "MAX_TOKENS":
                raise GenerationError("generation_truncated", "Generation reached its output limit")
            if finish in {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"}:
                raise GenerationError("safety_block", "Generation was blocked")
            if finish != "STOP" or candidate.content.role != "model":
                raise ValueError("Unexpected completion")
            parts = candidate.content.parts
            if not parts or any(p.function_call or p.executable_code or p.code_execution_result or p.inline_data or p.file_data for p in parts):
                raise ValueError("Nontext response")
            content = "".join(p.text or "" for p in parts if not p.thought)
            if not content.strip() or len(content) > 12000:
                raise ValueError("Unbounded or empty response")
            structured = json.loads(content)
            Draft202012Validator(schema).validate(structured)
            metadata = response.usage_metadata
            counts = (metadata.prompt_token_count, metadata.candidates_token_count,
                      metadata.thoughts_token_count or 0, metadata.total_token_count)
            if any(type(n) is not int or n < 0 for n in counts) or counts[3] < sum(counts[:3]):
                raise ValueError("Invalid usage")
            if counts[1] + counts[2] > self.config.max_tokens:
                raise GenerationError("context_accounting_mismatch", "Invalid generation usage")
            # Versions may resolve a configured alias; never substitute a different family.
            version = response.model_version
            if not isinstance(version, str) or not (version == self.config.model_id or version.startswith(self.config.model_id + "-")):
                raise ValueError("Unexpected model identity")
            usage = {"prompt_tokens": counts[0], "completion_tokens": counts[1] + counts[2],
                     "visible_completion_tokens": counts[1], "thinking_tokens": counts[2], "total_tokens": counts[3]}
            return ChatResult(self.config.model_id, content, "stop", usage, time.perf_counter() - start, structured)
        except GenerationError:
            raise
        except (AttributeError, TypeError, ValueError, ValidationError):
            raise GenerationError("invalid_response", "Generation returned an unusable response") from None


class GeminiTokenCounter:
    """Server count plus schema/framing reserve; no Qwen files or tokenizer."""
    def __init__(self, client):
        self.client = client

    def budget_with_schema(self, messages, config, schema):
        system, user = split_messages(messages)
        # Developer API countTokens in SDK 3.7 rejects system_instruction in
        # CountTokensConfig. Count both texts together, reserving role framing.
        contents = system + "\n\n" + user
        response = self.client._call("count_tokens", len(contents.encode("utf-8")) + 256,
            model=self.client.config.model_id, contents=contents)
        count = getattr(response, "total_tokens", None)
        if type(count) is not int or count < 0:
            raise GenerationError("invalid_response", "Invalid token count")
        # countTokens is not a certified schema-inclusive upper bound. Reserve
        # one token per schema UTF-8 byte plus a separate framing margin.
        reserve = len(json.dumps(api_schema(schema), ensure_ascii=False).encode("utf-8")) + config["prompt_margin_tokens"]
        return {"tokenizer_prompt_tokens": count, "margin_tokens": reserve,
                "reserved_output_tokens": config["output_tokens"], "context_limit": config["context_tokens"],
                "method": "gemini_count_tokens_plus_schema_byte_reserve",
                "fits": count + reserve + config["output_tokens"] <= config["context_tokens"]}
