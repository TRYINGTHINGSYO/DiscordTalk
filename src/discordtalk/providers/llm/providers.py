"""Local OpenAI-compatible LLM providers and an offline echo stub."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import httpx

from discordtalk.core.conversation.events import ChatMessage
from discordtalk.providers.llm.base import (
    LLMChunk,
    LLMConfig,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMHealthCheck,
    LLMMissingModelError,
    LLMProvider,
    LLMResponseError,
    LLMTimeoutError,
    register_llm,
)


def _api_root(base_url: str) -> str:
    """Return an OpenAI API root, accepting either host URLs or URLs ending in /v1."""
    value = base_url.strip().rstrip("/")
    if not value:
        raise LLMResponseError("DISCORDTALK_LLM_BASE_URL cannot be empty.")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise LLMResponseError("DISCORDTALK_LLM_BASE_URL must be an http:// or https:// URL.")
    if parsed.path.rstrip("/").endswith("/v1"):
        return value
    return f"{value}/v1"


def _to_openai_messages(
    messages: list[ChatMessage], fallback_system_prompt: str
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if fallback_system_prompt and not any(message.role == "system" for message in messages):
        out.append({"role": "system", "content": fallback_system_prompt})
    for message in messages:
        if message.role not in {"system", "user", "assistant"}:
            raise LLMResponseError(f"Unsupported chat message role: {message.role!r}")
        item = {"role": message.role, "content": message.content}
        if message.role == "user" and message.speaker_id:
            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", message.speaker_id).strip("_")
            if safe_name:
                item["name"] = safe_name[:64]
        out.append(item)
    return out


def _response_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
    except (ValueError, json.JSONDecodeError):
        return response.text.strip() or response.reason_phrase
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        if isinstance(error, str) and error.strip():
            return error.strip()
        detail = data.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
    return response.reason_phrase


def _raise_for_status(response: httpx.Response, model: str) -> None:
    if response.is_success:
        return
    detail = _response_detail(response)
    lowered = detail.lower()
    model_missing = "model" in lowered and any(
        phrase in lowered
        for phrase in ("not found", "missing", "does not exist", "unknown", "not loaded")
    )
    if model_missing:
        raise LLMMissingModelError(
            f"Model {model!r} is not available on the local LLM server: {detail}"
        )
    raise LLMResponseError(f"Local LLM server returned HTTP {response.status_code}: {detail}")


def _translate_transport_error(exc: httpx.HTTPError, endpoint: str) -> None:
    if isinstance(exc, httpx.TimeoutException):
        raise LLMTimeoutError(f"Local LLM request timed out at {endpoint}.") from exc
    if isinstance(exc, httpx.TransportError):
        raise LLMConnectionError(f"Local LLM server is unavailable at {endpoint}.") from exc
    raise exc


class OpenAICompatibleLLM(LLMProvider):
    """Chat Completions client for Ollama, LM Studio, llama.cpp, and KoboldCpp."""

    name = "openai-compatible"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.api_root = _api_root(config.base_url)
        self.chat_endpoint = f"{self.api_root}/chat/completions"
        self.models_endpoint = f"{self.api_root}/models"
        self._client: httpx.Client | None = None

    def load(self) -> None:
        if not self.config.model.strip():
            raise LLMMissingModelError("DISCORDTALK_LLM_MODEL cannot be empty.")
        if self.config.timeout_seconds <= 0:
            raise LLMResponseError("DISCORDTALK_LLM_TIMEOUT_SECONDS must be greater than zero.")
        headers = {"Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        self._client = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(self.config.timeout_seconds),
        )

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError("LLM client not loaded. Call load() first.")
        return self._client

    def _payload(self, messages: list[ChatMessage], *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": _to_openai_messages(messages, self.config.system_prompt),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": stream,
        }
        reasoning_effort = self.config.reasoning_effort.strip().lower()
        if reasoning_effort:
            if reasoning_effort not in {"none", "low", "medium", "high"}:
                raise LLMResponseError(
                    "DISCORDTALK_LLM_REASONING_EFFORT must be none, low, medium, high, or empty."
                )
            payload["reasoning_effort"] = reasoning_effort
        return payload

    def chat(self, messages: list[ChatMessage]) -> str:
        client = self._require_client()
        try:
            response = client.post(self.chat_endpoint, json=self._payload(messages, stream=False))
        except httpx.HTTPError as exc:
            _translate_transport_error(exc, self.chat_endpoint)
            raise AssertionError("unreachable")
        _raise_for_status(response, self.config.model)
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMResponseError("Local LLM server returned an invalid chat response.") from exc
        if not isinstance(content, str):
            raise LLMResponseError("Local LLM response content was not text.")
        content = content.strip()
        if not content:
            raise LLMEmptyResponseError("Local LLM server generated an empty response.")
        return content

    def stream(self, messages: list[ChatMessage]) -> Iterator[LLMChunk]:
        client = self._require_client()
        saw_text = False
        try:
            with client.stream(
                "POST",
                self.chat_endpoint,
                json=self._payload(messages, stream=True),
            ) as response:
                if not response.is_success:
                    response.read()
                _raise_for_status(response, self.config.model)
                for line in response.iter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        raise LLMResponseError(
                            "Local LLM stream contained a non-SSE response line."
                        )
                    body = line[5:].strip()
                    if body == "[DONE]":
                        if not saw_text:
                            raise LLMEmptyResponseError(
                                "Local LLM server generated an empty response."
                            )
                        yield LLMChunk(text="", done=True)
                        return
                    try:
                        data = json.loads(body)
                        choices = data["choices"]
                        choice = choices[0]
                    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                        raise LLMResponseError(
                            "Local LLM server returned an invalid streaming chunk."
                        ) from exc
                    delta = choice.get("delta")
                    if delta is not None and not isinstance(delta, dict):
                        raise LLMResponseError("Local LLM streaming delta was invalid.")
                    content = (delta or {}).get("content")
                    if content is None:
                        content = choice.get("text", "")
                    if not isinstance(content, str):
                        raise LLMResponseError("Local LLM streaming content was not text.")
                    finished = choice.get("finish_reason") is not None
                    if content:
                        saw_text = True
                        yield LLMChunk(text=content, done=finished)
                    elif finished:
                        if not saw_text:
                            raise LLMEmptyResponseError(
                                "Local LLM server generated an empty response."
                            )
                        yield LLMChunk(text="", done=True)
                        return
        except httpx.HTTPError as exc:
            _translate_transport_error(exc, self.chat_endpoint)
            raise AssertionError("unreachable")
        if not saw_text:
            raise LLMEmptyResponseError("Local LLM server generated an empty response.")
        yield LLMChunk(text="", done=True)

    def check_health(self) -> LLMHealthCheck:
        client = self._require_client()
        try:
            response = client.get(self.models_endpoint)
            if response.is_success:
                return LLMHealthCheck(
                    True,
                    self.models_endpoint,
                    f"reachable (HTTP {response.status_code})",
                    response.status_code,
                )
            response.read()
            return LLMHealthCheck(
                False,
                self.models_endpoint,
                f"HTTP {response.status_code}: {_response_detail(response)}",
                response.status_code,
            )
        except httpx.TimeoutException:
            return LLMHealthCheck(False, self.models_endpoint, "request timed out")
        except httpx.HTTPError as exc:
            return LLMHealthCheck(False, self.models_endpoint, f"unreachable ({exc})")

    def warmup(self) -> None:
        """Keep an Ollama model resident without generating a chat response."""
        parsed = urlsplit(self.api_root)
        if parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.port != 11434:
            return
        endpoint = f"{parsed.scheme}://{parsed.netloc}/api/generate"
        client = self._require_client()
        try:
            response = client.post(
                endpoint,
                json={
                    "model": self.config.model,
                    "prompt": "",
                    "stream": False,
                    "keep_alive": "10m",
                },
                timeout=min(15.0, self.config.timeout_seconds),
            )
        except httpx.HTTPError as exc:
            _translate_transport_error(exc, endpoint)
            raise AssertionError("unreachable")
        _raise_for_status(response, self.config.model)


class OllamaLLM(OpenAICompatibleLLM):
    """Backward-compatible Ollama provider name using Ollama's OpenAI endpoint."""

    name = "ollama"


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

    def check_health(self) -> LLMHealthCheck:
        return LLMHealthCheck(self._loaded, self.name, "stub provider loaded")


register_llm("openai-compatible", OpenAICompatibleLLM)
register_llm("openai_compatible", OpenAICompatibleLLM)
register_llm("ollama", OllamaLLM)
register_llm("llamacpp", OpenAICompatibleLLM)
register_llm("llama.cpp", OpenAICompatibleLLM)
register_llm("lm_studio", OpenAICompatibleLLM)
register_llm("lm-studio", OpenAICompatibleLLM)
register_llm("koboldcpp", OpenAICompatibleLLM)
register_llm("kobold-cpp", OpenAICompatibleLLM)
register_llm("echo_stub", EchoStubLLM)
