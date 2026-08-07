"""Tests for Kokoro configuration and streamed local speech playback."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apps.local_client import main as local_main
from discordtalk.core.config.settings import ResponseMode, Settings
from discordtalk.core.conversation.events import ChatMessage
from discordtalk.core.conversation.policy import ResponsePolicy
from discordtalk.providers.llm.base import LLMChunk, LLMProvider
from discordtalk.providers.tts import create_tts
from discordtalk.providers.tts.base import (
    AudioChunk,
    TTSConfig,
    TTSDependencyError,
    TTSDeviceError,
    TTSEmptyAudioError,
    TTSLoadError,
    TTSProvider,
    TTSVoiceError,
)
from discordtalk.providers.tts.providers import DisabledTTS, KokoroTTS, ToneStubTTS
from discordtalk.voice.io import AudioOutput
from discordtalk.voice.playback import PlaybackController, SentenceChunker, text_for_speech


class _RecordingTTS(TTSProvider):
    name = "recording"

    def __init__(self, *, empty: bool = False) -> None:
        self.calls: list[str] = []
        self.audio_buffers: list[AudioChunk] = []
        self.empty = empty

    def load(self) -> None:
        self.calls.append("load")

    def unload(self) -> None:
        self.calls.append("unload")

    def synthesize(self, text: str) -> AudioChunk:
        self.calls.append(f"synthesize:{text}")
        chunk = AudioChunk(
            pcm16_mono=b"" if self.empty else b"\x00\x00",
            sample_rate=24_000,
            text=text,
            final=True,
        )
        self.audio_buffers.append(chunk)
        return chunk


class _RecordingOutput(AudioOutput):
    def __init__(self, *, block_first: bool = False) -> None:
        self.calls: list[str] = []
        self.played: list[bytes] = []
        self.block_first = block_first
        self.play_started = threading.Event()
        self.release = threading.Event()

    def start(self) -> None:
        self.calls.append("start")

    def stop(self) -> None:
        self.calls.append("stop")
        self.release.set()

    def play(self, pcm16_mono: bytes, sample_rate: int) -> None:
        self.calls.append(f"play:{sample_rate}")
        self.played.append(pcm16_mono)
        self.play_started.set()
        if self.block_first and len(self.played) == 1:
            self.release.wait(timeout=2.0)

    def interrupt(self) -> None:
        self.calls.append("interrupt")
        self.release.set()


class _StaticLLM(LLMProvider):
    name = "static"

    def __init__(self) -> None:
        self.calls = 0

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def chat(self, messages: list[ChatMessage]) -> str:
        self.calls += 1
        return "First sentence. Final fragment"

    def stream(self, messages: list[ChatMessage]) -> Iterator[LLMChunk]:
        self.calls += 1
        yield LLMChunk("First ")
        yield LLMChunk("sentence. Final ")
        yield LLMChunk("fragment", done=True)


def test_provider_selection_includes_real_stub_and_disabled() -> None:
    config = TTSConfig()

    assert isinstance(create_tts("kokoro", config), KokoroTTS)
    assert isinstance(create_tts("tone_stub", config), ToneStubTTS)
    assert isinstance(create_tts("disabled", config), DisabledTTS)


def test_disabled_provider_is_a_noop() -> None:
    provider = create_tts("disabled", TTSConfig())
    provider.load()

    audio = provider.synthesize("private words")

    assert audio.pcm16_mono == b""


def test_disabled_provider_setting_keeps_playback_off() -> None:
    settings = SimpleNamespace(
        discordtalk_tts_enabled=True,
        discordtalk_tts_provider="disabled",
    )

    assert not local_main._resolve_tts_enabled(
        settings,
        no_tts=False,
        stub_tts=False,
    )


def test_kokoro_settings_and_cli_overrides(monkeypatch) -> None:
    monkeypatch.setenv("DISCORDTALK_TTS_PROVIDER", "kokoro")
    monkeypatch.setenv("DISCORDTALK_TTS_ENABLED", "true")
    monkeypatch.setenv("DISCORDTALK_TTS_VOICE", "af_bella")
    monkeypatch.setenv("DISCORDTALK_TTS_SPEED", "1.15")
    monkeypatch.setenv("DISCORDTALK_TTS_DEVICE", "cpu")

    settings = Settings(_env_file=None)

    assert settings.discordtalk_tts_provider == "kokoro"
    assert settings.discordtalk_tts_enabled is True
    assert settings.discordtalk_tts_voice == "af_bella"
    assert settings.discordtalk_tts_speed == 1.15
    assert settings.discordtalk_tts_device == "cpu"
    args = local_main._build_parser().parse_args(
        [
            "--tts-provider",
            "kokoro",
            "--tts-voice",
            "af_heart",
            "--tts-speed",
            "0.9",
            "--tts-device",
            "cuda",
        ]
    )
    assert (args.tts_provider, args.tts_voice, args.tts_speed, args.tts_device) == (
        "kokoro",
        "af_heart",
        0.9,
        "cuda",
    )


def test_kokoro_voice_validation() -> None:
    provider = KokoroTTS(TTSConfig(voice="not_a_voice"))

    with pytest.raises(TTSVoiceError, match="--list-voices"):
        provider.validate_voice("not_a_voice")


def test_kokoro_rejects_unsupported_device() -> None:
    provider = KokoroTTS(TTSConfig(device="directml"))

    with pytest.raises(TTSLoadError, match="Unsupported Kokoro device"):
        provider.load()


def test_sentence_chunking_and_final_partial_flush() -> None:
    chunker = SentenceChunker()

    assert chunker.feed("Hello **there**. How are") == ["Hello there."]
    assert chunker.feed(" you? Last partial") == ["How are you?"]
    assert chunker.flush() == "Last partial"
    assert chunker.pending == ""


def test_streamed_chunks_accumulate_in_order_and_strip_markdown() -> None:
    chunker = SentenceChunker()
    spoken: list[str] = []

    for piece in ("See [the docs](https://example.com). ", "Use `--help`", " now"):
        spoken.extend(chunker.feed(piece))
    partial = chunker.flush()
    if partial:
        spoken.append(partial)

    assert spoken == ["See the docs.", "Use --help now"]
    assert text_for_speech("## **Hello** from https://example.com/path") == (
        "Hello from example.com"
    )


def test_playback_queue_preserves_order_and_clears_audio_buffers() -> None:
    provider = _RecordingTTS()
    output = _RecordingOutput()
    controller = PlaybackController(provider=provider, output=output, queue_size=2)
    controller.start()
    controller.begin_response()

    controller.enqueue("one")
    controller.enqueue("two")
    metrics = controller.wait_until_idle()
    controller.stop()

    assert provider.calls == ["load", "synthesize:one", "synthesize:two", "unload"]
    assert output.played == [b"\x00\x00", b"\x00\x00"]
    assert metrics.chunks_played == 2
    assert all(chunk.pcm16_mono == b"" for chunk in provider.audio_buffers)


def test_cancellation_interrupts_current_audio_and_clears_queue() -> None:
    provider = _RecordingTTS()
    output = _RecordingOutput(block_first=True)
    controller = PlaybackController(provider=provider, output=output, queue_size=3)
    controller.start()
    controller.begin_response()
    controller.enqueue("playing")
    assert output.play_started.wait(timeout=1.0)
    controller.enqueue("queued one")
    controller.enqueue("queued two")

    cleared = controller.cancel()
    controller.wait_until_idle()
    controller.stop(cancel=True)

    assert cleared == 2
    assert "interrupt" in output.calls
    assert "synthesize:queued one" not in provider.calls
    assert "synthesize:queued two" not in provider.calls


def test_empty_synthesis_is_reported() -> None:
    controller = PlaybackController(
        provider=_RecordingTTS(empty=True),
        output=_RecordingOutput(),
    )
    controller.start()
    controller.begin_response()
    controller.enqueue("hello")

    with pytest.raises(TTSEmptyAudioError, match="empty audio"):
        controller.wait_until_idle()
    controller.stop(cancel=True)


def test_playback_never_writes_audio_to_disk(tmp_path: Path) -> None:
    provider = _RecordingTTS()
    controller = PlaybackController(provider=provider, output=_RecordingOutput())
    controller.start()
    controller.begin_response()
    controller.enqueue("private spoken words")
    controller.wait_until_idle()
    controller.stop()

    assert list(tmp_path.iterdir()) == []
    assert all(not isinstance(value, Path) for value in vars(controller).values())


def test_kokoro_import_failure_is_clean(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "kokoro", None)
    provider = KokoroTTS(TTSConfig())

    with pytest.raises(TTSDependencyError, match="pip install"):
        provider.load()


def test_kokoro_empty_generation_is_clean(monkeypatch) -> None:
    class FakePipeline:
        def __init__(self, **_kwargs) -> None:
            self.model = SimpleNamespace(device="cpu")

        def load_voice(self, _voice: str) -> None:
            pass

        def __call__(self, *_args, **_kwargs):
            return iter([SimpleNamespace(audio=np.array([], dtype=np.float32))])

    monkeypatch.setitem(sys.modules, "kokoro", SimpleNamespace(KPipeline=FakePipeline))
    provider = KokoroTTS(TTSConfig(device="cpu"))
    provider.load()

    with pytest.raises(TTSEmptyAudioError, match="no audio"):
        provider.synthesize("Hello")


def test_kokoro_synthesis_uses_config_and_returns_pcm16(monkeypatch) -> None:
    captured: dict = {}

    class FakePipeline:
        def __init__(self, **kwargs) -> None:
            captured["init"] = kwargs
            self.model = SimpleNamespace(device="cpu")

        def load_voice(self, voice: str) -> None:
            captured["loaded_voice"] = voice

        def __call__(self, text: str, **kwargs):
            captured["call"] = (text, kwargs)
            return iter([SimpleNamespace(audio=np.array([-0.5, 0.5], dtype=np.float32))])

    monkeypatch.setitem(sys.modules, "kokoro", SimpleNamespace(KPipeline=FakePipeline))
    provider = KokoroTTS(TTSConfig(voice="af_heart", speed=1.2, device="cpu"))
    provider.load()

    audio = provider.synthesize("  Hello there.  ")

    assert captured["init"] == {
        "lang_code": "a",
        "repo_id": "hexgrad/Kokoro-82M",
        "device": "cpu",
    }
    assert captured["loaded_voice"] == "af_heart"
    assert captured["call"] == (
        "Hello there.",
        {"voice": "af_heart", "speed": 1.2, "split_pattern": None},
    )
    assert len(audio.pcm16_mono) == 4
    assert audio.sample_rate == 24_000


def test_audio_device_start_failure_is_clean() -> None:
    class BrokenOutput(_RecordingOutput):
        def start(self) -> None:
            raise RuntimeError("no output device")

    provider = _RecordingTTS()
    controller = PlaybackController(provider=provider, output=BrokenOutput())

    with pytest.raises(TTSDeviceError, match="no output device"):
        controller.start()
    assert provider.calls == ["load", "unload"]


def test_wake_name_rejection_never_starts_or_calls_tts(monkeypatch, capsys) -> None:
    settings = SimpleNamespace(
        discordtalk_response_mode=ResponseMode.WAKE_NAME,
        discordtalk_tts_enabled=True,
    )
    tts = _RecordingTTS()
    output = _RecordingOutput()
    llm = _StaticLLM()
    stack = (
        settings,
        object(),
        output,
        object(),
        object(),
        llm,
        tts,
        ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"]),
        object(),
        {
            "system_prompt": "You are Avalin.",
            "history_max_messages": 12,
            "llm_provider": "static",
            "llm_model": "test",
            "tts_provider": "recording",
            "tts_queue_size": 2,
        },
    )
    monkeypatch.setattr(local_main, "build_local_stack", lambda **_kwargs: stack)

    result = local_main.main(["--text", "hello everyone"])

    assert result == 0
    assert llm.calls == 0
    assert tts.calls == []
    assert output.calls == []
    assert "No response" in capsys.readouterr().out
