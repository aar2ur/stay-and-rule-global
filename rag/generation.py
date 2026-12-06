"""Provider-neutral text generation contract; no network or UI dependencies."""
from dataclasses import dataclass
from typing import Protocol


class GenerationError(RuntimeError):
    """Only safe application messages may cross the provider boundary."""
    def __init__(self, code: str, message: str, *, retryable=False, status_code=None):
        super().__init__(message)
        self.code, self.retryable, self.status_code = code, retryable, status_code

    def as_dict(self):
        return {"code": self.code, "message": str(self), "retryable": self.retryable,
                "http_status": self.status_code}


@dataclass(frozen=True)
class ChatResult:
    model: str
    content: str
    finish_reason: str
    usage: dict
    elapsed_seconds: float
    structured: dict | list | None = None


class GenerationConfig(Protocol):
    model_id: str | None
    temperature: float
    max_tokens: int
    timeout_seconds: float


class GenerationProvider(Protocol):
    config: GenerationConfig

    def chat(self, messages: list[dict], *, schema: dict | None = None) -> ChatResult: ...
    def close(self) -> None: ...


class TokenBudget(Protocol):
    def budget(self, messages: list[dict], config: dict) -> dict: ...
