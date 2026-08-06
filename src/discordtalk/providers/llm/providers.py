"""Ollama and OpenAI-compatible (llama.cpp / LM Studio) LLM providers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from discordtalk.core.conversation.events import ChatMessage
from discordtalk.providers.llm.base import LLMChunk, LLMConfig, LLMProvider, register_llm


def _to_openai_messages(messages: list[ChatMessage], system_prompt: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})
    for message in messages:
        out.append({"role": message.role, "content": message.content})
    return out


class OllamaLLM(LLMProvider):
    name = "ollama"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._client: httpx.Client | None = None

    def load(self) -> None:
        self._client = httpx.Client(base_url=self.config.base_url, timeout=120.0)

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError("LLM client not loaded. Call load() first.")
        return self._client

    def chat(self, messages: list[ChatMessage]) -> str:
        client = self._require_client()
        payload = {
            "model": self.config.model,
            "messages": _to_openai_messages(messages, self.config.system_prompt),
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }
        response = client.post("/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()
        return str(data.get("message", {}).get("content", ""))

    def stream(self, messages: list[ChatMessage]) -> Iterator[LLMChunk]:
        client = self._require_client()
        payload = {
            "model": self.config.model,
            "messages": _to_openai_messages(messages, self.config.system_prompt),
            "stream": True,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }
        with client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                data: dict[str, Any] = json.loads(line)
                piece = data.get("message", {}).get("content", "")
                done = bool(data.get("done"))
                if piece:
                    yield LLMChunk(text=piece, done=done)
                elif done:
                    yield LLMChunk(text="", done=True)

    def healthcheck(self) -> bool:
        try:
            client = self._require_client()
            response = client.get("/api/tags")
            return response.status_code == 200
        except Exception:
            return False


class OpenAICompatibleLLM(LLMProvider):
    """llama.cpp llama-server, LM Studio, KoboldCpp (OpenAI chat completions)."""

    name = "openai_compatible"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._client: httpx.Client | None = None

    def load(self) -> None:
        self._client = httpx.Client(base_url=self.config.base_url, timeout=120.0)

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError("LLM client not loaded. Call load() first.")
        return self._client

    def chat(self, messages: list[ChatMessage]) -> str:
        client = self._require_client()
        payload = {
            "model": self.config.model,
            "messages": _to_openai_messages(messages, self.config.system_prompt),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        response = client.post("/v1/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        return str(data["choices"][0]["message"]["content"])

    def stream(self, messages: list[ChatMessage]) -> Iterator[LLMChunk]:
        client = self._require_client()
        payload = {
            "model": self.config.model,
            "messages": _to_openai_messages(messages, self.config.system_prompt),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }
        with client.stream("POST", "/v1/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    yield LLMChunk(text="", done=True)
                    return
                data = json.loads(body)
                delta = data["choices"][0].get("delta", {}).get("content") or ""
                if delta:
                    yield LLMChunk(text=delta, done=False)

    def healthcheck(self) -> bool:
        try:
            client = self._require_client()
            response = client.get("/v1/models")
            return response.status_code == 200
        except Exception:
            return False


class EchoStubLLM(LLMProvider):
    name = "echo_stub"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def chat(self, messages: list[ChatMessage]) -> str:
        last = next((m.content for m in reversed(messages) if m.role == "user"), "")
        return f"Avalin heard: {last}"

    def healthcheck(self) -> bool:
        return self._loaded


register_llm("ollama", OllamaLLM)
register_llm("openai_compatible", OpenAICompatibleLLM)
register_llm("llamacpp", OpenAICompatibleLLM)
register_llm("lm_studio", OpenAICompatibleLLM)
register_llm("echo_stub", EchoStubLLM)
