"""LLM provider interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass

from discordtalk.core.conversation.events import ChatMessage


@dataclass(slots=True)
class LLMConfig:
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3:8b"
    api_key: str = "local"
    timeout_seconds: float = 60.0
    temperature: float = 0.7
    max_tokens: int = 300
    system_prompt: str = ""
    reasoning_effort: str = ""


@dataclass(slots=True)
class LLMChunk:
    text: str
    done: bool = False


@dataclass(frozen=True, slots=True)
class LLMHealthCheck:
    reachable: bool
    endpoint: str
    detail: str
    status_code: int | None = None


class LLMError(RuntimeError):
    """Base error for failures that can be shown safely to CLI users."""


class LLMConnectionError(LLMError):
    """The configured local server could not be reached."""


class LLMTimeoutError(LLMError):
    """The local server did not respond before the configured timeout."""


class LLMResponseError(LLMError):
    """The server returned an HTTP error or malformed response."""


class LLMMissingModelError(LLMResponseError):
    """The configured model is not available on the local server."""


class LLMEmptyResponseError(LLMResponseError):
    """The server completed successfully without generating text."""


class LLMProvider(ABC):
    """Local chat model backend (Ollama, llama.cpp, LM Studio, …)."""

    name: str = "base"

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def chat(self, messages: list[ChatMessage]) -> str:
        """Blocking full completion."""

    def stream(self, messages: list[ChatMessage]) -> Iterator[LLMChunk]:
        """Token/sentence streaming; default wraps chat()."""
        text = self.chat(messages)
        yield LLMChunk(text=text, done=True)

    async def astream(self, messages: list[ChatMessage]) -> AsyncIterator[LLMChunk]:
        for chunk in self.stream(messages):
            yield chunk

    def check_health(self) -> LLMHealthCheck:
        return LLMHealthCheck(True, self.name, "provider loaded")

    def warmup(self) -> None:
        """Best-effort model warmup without adding a conversation turn."""
        return

    def healthcheck(self) -> bool:
        """Backward-compatible boolean health check."""
        return self.check_health().reachable


LLMFactory = Callable[[LLMConfig], LLMProvider]
_REGISTRY: dict[str, LLMFactory] = {}


def register_llm(name: str, factory: LLMFactory) -> None:
    _REGISTRY[name] = factory


def create_llm(provider: str, config: LLMConfig) -> LLMProvider:
    try:
        factory = _REGISTRY[provider]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY)) or "(none registered)"
        raise KeyError(f"Unknown LLM provider '{provider}'. Known: {known}") from exc
    return factory(config)
