"""LLM provider interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Callable

from discordtalk.core.conversation.events import ChatMessage


@dataclass(slots=True)
class LLMConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:8b"
    temperature: float = 0.7
    max_tokens: int = 512
    system_prompt: str = ""


@dataclass(slots=True)
class LLMChunk:
    text: str
    done: bool = False


class LLMProvider(ABC):
    """Local chat model backend (Ollama, llama.cpp, LM Studio, …)."""

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def unload(self) -> None:
        ...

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

    def healthcheck(self) -> bool:
        return True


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
