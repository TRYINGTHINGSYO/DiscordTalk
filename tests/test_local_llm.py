"""Tests for the OpenAI-compatible local LLM milestone."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from apps.local_client import main as local_main
from discordtalk.core.config import load_system_prompt
from discordtalk.core.config.settings import ResponseMode, Settings
from discordtalk.core.conversation.events import ChatMessage, SpeakerRef, Transcript
from discordtalk.core.conversation.policy import DecisionAction, ResponsePolicy
from discordtalk.core.conversation.session import ConversationSession, respond_to_transcript
from discordtalk.providers.llm.base import (
    LLMChunk,
    LLMConfig,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMMissingModelError,
    LLMProvider,
    LLMResponseError,
    LLMTimeoutError,
)
from discordtalk.providers.llm.providers import OpenAICompatibleLLM
from discordtalk.providers.tts.base import AudioChunk


def _provider(handler, *, timeout: float = 60.0) -> OpenAICompatibleLLM:
    config = LLMConfig(
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3:8b",
        api_key="local",
        timeout_seconds=timeout,
        temperature=0.7,
        max_tokens=300,
    )
    provider = OpenAICompatibleLLM(config)
    provider._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer local"},
        timeout=timeout,
    )
    return provider


def _transcript(text: str) -> Transcript:
    return Transcript(
        utterance_id="local-test",
        speaker=SpeakerRef(user_id="local", display_name="You", source="local_mic"),
        text=text,
    )


def test_request_construction_uses_openai_chat_contract() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Hello"}}]},
        )

    provider = _provider(handler)
    reply = provider.chat(
        [
            ChatMessage(role="system", content="You are Avalin."),
            ChatMessage(role="user", content="Hello"),
        ]
    )

    assert reply == "Hello"
    assert captured["method"] == "POST"
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["authorization"] == "Bearer local"
    assert captured["payload"] == {
        "model": "qwen3:8b",
        "messages": [
            {"role": "system", "content": "You are Avalin."},
            {"role": "user", "content": "Hello"},
        ],
        "temperature": 0.7,
        "max_tokens": 300,
        "stream": False,
    }


def test_reasoning_effort_can_disable_qwen_thinking_for_voice_latency() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Hi"}}]},
        )

    provider = OpenAICompatibleLLM(
        LLMConfig(model="qwen3:8b", reasoning_effort="none")
    )
    provider._client = httpx.Client(transport=httpx.MockTransport(handler))
    assert provider.chat([ChatMessage(role="user", content="Hello")]) == "Hi"
    assert captured["reasoning_effort"] == "none"


def test_ollama_warmup_keeps_model_loaded_without_chat_generation() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"done": True})

    provider = _provider(handler)
    provider.warmup()
    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    assert captured["payload"] == {
        "model": "qwen3:8b",
        "prompt": "",
        "stream": False,
        "keep_alive": "10m",
    }


def test_discord_speaker_name_is_safely_attached_to_openai_user_message() -> None:
    provider = _provider(lambda _request: httpx.Response(200))
    payload = provider._payload(
        [ChatMessage(role="user", content="Hello", speaker_id="Sample Display")],
        stream=True,
    )
    assert payload["messages"] == [
        {"role": "user", "content": "Hello", "name": "Sample_Display"}
    ]


def test_persona_and_shared_prompt_are_composed(tmp_path: Path) -> None:
    persona = tmp_path / "persona.yaml"
    prompts = tmp_path / "prompts.yaml"
    persona.write_text("system_prompt: You are Avalin.\n", encoding="utf-8")
    prompts.write_text("system_prompt: Keep answers brief.\n", encoding="utf-8")

    prompt = load_system_prompt(persona, prompts)

    assert prompt == "You are Avalin.\n\nKeep answers brief."


def test_wake_name_removed_and_empty_request_is_ignored() -> None:
    policy = ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"])
    request = policy.decide(_transcript("Avalin, tell me a joke"))
    empty = policy.decide(_transcript("Avalin."))

    assert request.cleaned_text == "tell me a joke"
    assert empty.action is DecisionAction.IGNORE
    assert empty.reason == "empty_after_wake_name"


def test_conversation_history_is_bounded_by_recent_message_count() -> None:
    provider = _CountingLLM()
    session = ConversationSession(system_prompt="You are Avalin.", max_messages=4)

    session.generate(provider, "one", stream=False)
    session.generate(provider, "two", stream=False)
    session.generate(provider, "three", stream=False)

    assert len(session.history) == 4
    assert [message.content for message in session.history] == [
        "two",
        "reply: two",
        "three",
        "reply: three",
    ]
    assert session.messages[0].role == "system"


def test_streaming_chunks_are_printable_and_accumulated_in_history() -> None:
    body = (
        'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":"there"},"finish_reason":null}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    provider = _provider(handler)
    session = ConversationSession(system_prompt="You are Avalin.")
    chunks: list[str] = []

    reply = session.generate(provider, "hello", stream=True, on_chunk=chunks.append)

    assert chunks == ["Hello ", "there"]
    assert reply == "Hello there"
    assert session.history[-1].content == "Hello there"


def test_connection_failure_is_translated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = _provider(handler)

    with pytest.raises(LLMConnectionError, match="unavailable"):
        provider.chat([ChatMessage(role="user", content="hello")])


def test_timeout_is_translated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    provider = _provider(handler, timeout=0.01)

    with pytest.raises(LLMTimeoutError, match="timed out"):
        provider.chat([ChatMessage(role="user", content="hello")])


def test_empty_response_is_rejected_without_history_commit() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})

    provider = _provider(handler)
    session = ConversationSession(system_prompt="You are Avalin.")

    with pytest.raises(LLMEmptyResponseError):
        session.generate(provider, "hello", stream=False)
    assert session.history == []


def test_invalid_response_and_missing_model_are_distinct() -> None:
    invalid = _provider(lambda _request: httpx.Response(200, json={"unexpected": True}))
    missing = _provider(
        lambda _request: httpx.Response(404, json={"error": "model qwen3:8b not found"})
    )

    with pytest.raises(LLMResponseError, match="invalid"):
        invalid.chat([ChatMessage(role="user", content="hello")])
    with pytest.raises(LLMMissingModelError, match="qwen3:8b"):
        missing.chat([ChatMessage(role="user", content="hello")])


def test_policy_rejection_never_calls_llm() -> None:
    provider = _CountingLLM()
    policy = ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"])
    session = ConversationSession(system_prompt="You are Avalin.")

    result = respond_to_transcript(
        transcript=_transcript("hello everyone"),
        policy=policy,
        session=session,
        provider=provider,
    )

    assert result.reply is None
    assert provider.calls == 0
    assert session.history == []


def test_history_is_memory_only_and_cleared_without_file_writes(tmp_path: Path) -> None:
    provider = _CountingLLM()
    session = ConversationSession(system_prompt="You are Avalin.")
    session.generate(provider, "private words", stream=False)

    assert session.history
    assert list(tmp_path.iterdir()) == []
    assert not any(isinstance(value, Path) for value in vars(session).values())

    session.clear()
    assert session.history == []
    assert [message.role for message in session.messages] == ["system"]


def test_health_check_uses_models_endpoint_only() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(503, json={"error": "not ready"})

    provider = _provider(handler)
    status = provider.check_health()

    assert status.reachable is False
    assert seen == [("GET", "/v1/models")]


def test_no_tts_cli_prints_reply_without_calling_tts(monkeypatch, capsys) -> None:
    stack, tts, speaker = _local_cli_stack(tts_setting=True)
    monkeypatch.setattr(local_main, "build_local_stack", lambda **_kwargs: stack)

    result = local_main.main(["--text", "Avalin, hello", "--no-stream", "--no-tts"])

    assert result == 0
    assert "Avalin: reply: hello" in capsys.readouterr().out
    assert tts.calls == []
    assert speaker.calls == []


def test_stub_tts_is_disabled_by_default(monkeypatch) -> None:
    assert Settings(_env_file=None).discordtalk_tts_enabled is False
    stack, tts, speaker = _local_cli_stack(tts_setting=False)
    monkeypatch.setattr(local_main, "build_local_stack", lambda **_kwargs: stack)

    result = local_main.main(["--text", "Avalin, hello", "--no-stream"])

    assert result == 0
    assert tts.calls == []
    assert speaker.calls == []


def test_tts_can_be_enabled_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("DISCORDTALK_TTS_ENABLED", "true")

    assert Settings(_env_file=None).discordtalk_tts_enabled is True


def test_explicit_stub_tts_playback(monkeypatch) -> None:
    stack, tts, speaker = _local_cli_stack(tts_setting=False)
    monkeypatch.setattr(local_main, "build_local_stack", lambda **_kwargs: stack)

    result = local_main.main(["--text", "Avalin, hello", "--no-stream", "--stub-tts"])

    assert result == 0
    assert tts.calls == ["load", "synthesize:reply: hello", "unload"]
    assert speaker.calls == ["start", "play", "stop"]


def test_microphone_session_does_not_call_stub_tts_by_default() -> None:
    from discordtalk.core.privacy import PrivacyPolicy
    from discordtalk.voice.local_loop import LocalMicSession

    class FakeASR:
        def transcribe(self, _utterance):
            return _transcript("Avalin, hello")

    class FakeUtterance:
        def clear_audio(self) -> None:
            pass

    tts = _RecordingTTS()
    session = LocalMicSession(
        microphone=object(),
        vad=object(),
        asr=FakeASR(),
        policy=ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"]),
        llm=_CountingLLM(),
        tts=tts,
        privacy=PrivacyPolicy(),
        stream_llm=False,
    )

    session._handle_utterance(FakeUtterance())

    assert tts.calls == []


class _CountingLLM(LLMProvider):
    name = "counting"

    def __init__(self) -> None:
        self.calls = 0

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def chat(self, messages: list[ChatMessage]) -> str:
        self.calls += 1
        user = next(message.content for message in reversed(messages) if message.role == "user")
        return f"reply: {user}"

    def stream(self, messages: list[ChatMessage]) -> Iterator[LLMChunk]:
        yield LLMChunk(self.chat(messages), done=True)


class _RecordingTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def load(self) -> None:
        self.calls.append("load")

    def unload(self) -> None:
        self.calls.append("unload")

    def synthesize(self, text: str) -> AudioChunk:
        self.calls.append(f"synthesize:{text}")
        return AudioChunk(pcm16_mono=b"\x00\x00", sample_rate=24_000, text=text, final=True)


class _RecordingSpeaker:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def start(self) -> None:
        self.calls.append("start")

    def stop(self) -> None:
        self.calls.append("stop")

    def play(self, _audio: bytes, _sample_rate: int) -> None:
        self.calls.append("play")


def _local_cli_stack(*, tts_setting: bool):
    settings = SimpleNamespace(
        discordtalk_response_mode=ResponseMode.WAKE_NAME,
        discordtalk_tts_enabled=tts_setting,
    )
    tts = _RecordingTTS()
    speaker = _RecordingSpeaker()
    stack = (
        settings,
        object(),
        speaker,
        object(),
        object(),
        _CountingLLM(),
        tts,
        ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"]),
        object(),
        {
            "system_prompt": "You are Avalin.",
            "history_max_messages": 12,
            "llm_provider": "counting",
            "llm_model": "test",
        },
    )
    return stack, tts, speaker
