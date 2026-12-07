"""Explicit settings: environment wins over injected Streamlit Secrets."""
import os
import re
from dataclasses import dataclass, field
from collections.abc import Mapping

from rag.generation import GenerationError
from rag.quota import QuotaPolicy

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def read_corpus_profile(secrets: Mapping) -> str:
    profile = os.environ.get("RAG_CORPUS_PROFILE", secrets.get("RAG_CORPUS_PROFILE", "academic"))
    if not isinstance(profile, str) or profile.strip().lower() not in {"academic", "cloud"}:
        raise GenerationError("configuration_error", "Unknown corpus profile")
    return profile.strip().lower()


@dataclass(frozen=True)
class ProviderSettings:
    provider: str = "lmstudio"
    model_id: str = DEFAULT_GEMINI_MODEL
    api_key: str = field(default="", repr=False)
    quota: QuotaPolicy = field(default_factory=QuotaPolicy)
    max_question_chars: int = 2000
    timeout_seconds: int = 30
    corpus_profile: str = "academic"


def read_settings(secrets: Mapping | None = None) -> ProviderSettings:
    secrets = secrets if secrets is not None else {}
    def value(name, default):
        result = os.environ[name] if name in os.environ else secrets.get(name, default)
        if not isinstance(result, str):
            raise GenerationError("configuration_error", "Invalid generation configuration")
        return result.strip()

    def integer(name, default, low, high):
        result = os.environ[name] if name in os.environ else secrets.get(name, default)
        if isinstance(result, str) and re.fullmatch(r"[0-9]{1,9}", result.strip()):
            result = int(result)
        if type(result) is not int or not low <= result <= high:
            raise GenerationError("configuration_error", "Invalid generation limits")
        return result
    profile = read_corpus_profile(secrets)
    provider = value("RAG_PROVIDER", "gemini" if profile == "cloud" else "lmstudio").lower()
    if provider not in {"lmstudio", "gemini", "deterministic"} or provider == "deterministic" and profile != "cloud":
        raise GenerationError("configuration_error", "Unknown generation provider")
    if provider != "gemini":
        return ProviderSettings(provider=provider, corpus_profile=profile)
    model = value("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    if not re.fullmatch(r"gemini-[a-z0-9][a-z0-9.-]{0,90}", model):
        raise GenerationError("configuration_error", "Invalid Gemini model identifier")
    # These are local safety defaults, not Google project quota claims.
    defaults = QuotaPolicy()
    quota = QuotaPolicy(
        session_rpm=integer("GEMINI_SESSION_RPM", defaults.session_rpm, 1, 1000),
        app_rpm=integer("GEMINI_APP_RPM", defaults.app_rpm, 1, 1000),
        app_rpd=integer("GEMINI_APP_RPD", defaults.app_rpd, 1, 20_000),
        input_tpm=integer("GEMINI_INPUT_TPM", defaults.input_tpm, 1, 10_000_000),
        concurrency=integer("GEMINI_MAX_CONCURRENT", defaults.concurrency, 1, 8),
        cooldown_seconds=integer("GEMINI_COOLDOWN_SECONDS", defaults.cooldown_seconds, 1, 3600),
        duplicate_seconds=integer("GEMINI_DUPLICATE_SECONDS", defaults.duplicate_seconds, 1, 300),
    )
    # Credential validation is deferred to the provider so a bad key cannot
    # disable the deterministic visa branch.
    key = os.environ.get("GEMINI_API_KEY", secrets.get("GEMINI_API_KEY", ""))
    return ProviderSettings(provider, model, key.strip() if isinstance(key, str) else "",
        quota, integer("GEMINI_MAX_QUESTION_CHARS", 2000, 1, 4000),
        integer("GEMINI_TIMEOUT_SECONDS", 30, 1, 30), profile)
