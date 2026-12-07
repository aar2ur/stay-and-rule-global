"""Fail-fast, process-local admission for Gemini HTTP attempts."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hmac
from secrets import token_bytes
from threading import Lock
from time import monotonic

from rag.generation import GenerationError

SESSION = ContextVar("gemini_session", default="direct")


@dataclass(frozen=True)
class QuotaPolicy:
    session_rpm: int = 10
    app_rpm: int = 30
    app_rpd: int = 120
    input_tpm: int = 120_000
    concurrency: int = 1
    cooldown_seconds: int = 60
    duplicate_seconds: int = 10


@dataclass
class Attempt:
    started: float
    session: str
    input_tokens: int


class GeminiQuota:
    def __init__(self, policy=QuotaPolicy(), *, clock=monotonic):
        self.policy = policy
        self.clock = clock
        self.lock = Lock()
        self.calls = deque()
        self.recent = {}
        self.pending = set()
        self.active = 0
        self.cooldown_until = 0.0
        self.digest_key = token_bytes(32)
        self._request_attempted = ContextVar("gemini_request_attempted", default=None)

    @contextmanager
    def request(self, payload):
        """Hold an opaque per-session fingerprint across count, generate and repair."""
        key = (SESSION.get(), hmac.digest(self.digest_key, payload.encode("utf-8"), "sha256"))
        with self.lock:
            now = self.clock()
            self.recent = {k: until for k, until in self.recent.items() if until > now}
            if key in self.pending or key in self.recent:
                raise GenerationError("duplicate_request", "Duplicate guidance request")
            self.pending.add(key)
        scope = self._request_attempted.set(False)
        try:
            yield
        finally:
            attempted = self._request_attempted.get()
            self._request_attempted.reset(scope)
            with self.lock:
                self.pending.remove(key)
                # An in-flight request is always protected, but a local refusal
                # before the first SDK attempt must not poison a later submission.
                if attempted:
                    if len(self.recent) >= self.policy.app_rpd:
                        self.recent.pop(next(iter(self.recent)))
                    self.recent[key] = self.clock() + self.policy.duplicate_seconds

    @contextmanager
    def attempt(self, reserved_input):
        with self.lock:
            now = self.clock()
            if now < self.cooldown_until:
                raise GenerationError("quota_cooldown", "Generation is cooling down")
            if self.active >= self.policy.concurrency:
                raise GenerationError("provider_busy", "Generation is busy")
            while self.calls and self.calls[0].started <= now - 86400:
                self.calls.popleft()
            minute = [call for call in self.calls if call.started > now - 60]
            session = SESSION.get()
            if len(self.calls) >= self.policy.app_rpd or len(minute) >= self.policy.app_rpm:
                raise GenerationError("application_quota_limit", "Application request limit reached")
            if sum(call.session == session for call in minute) >= self.policy.session_rpm:
                raise GenerationError("session_quota_limit", "Session request limit reached")
            if sum(call.input_tokens for call in minute) + reserved_input > self.policy.input_tpm:
                raise GenerationError("token_quota_limit", "Application input-token budget reached")
            entry = Attempt(now, session, reserved_input)
            self.calls.append(entry)
            self.active += 1
        if self._request_attempted.get() is not None:
            self._request_attempted.set(True)
        try:
            yield entry
        except GenerationError as error:
            if error.code == "quota_exhausted":
                with self.lock:
                    self.cooldown_until = self.clock() + self.policy.cooldown_seconds
            raise
        finally:
            with self.lock:
                self.active -= 1

    def record_usage(self, entry, actual):
        if type(actual) is int and actual >= 0:
            with self.lock:
                entry.input_tokens = max(entry.input_tokens, actual)
