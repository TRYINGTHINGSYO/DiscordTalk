"""Tests for mic → VAD → ASR milestone (no live microphone required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from discordtalk.core.config.settings import ResponseMode, Settings
from discordtalk.core.conversation.events import AudioUtterance, SpeakerRef, Transcript
from discordtalk.core.conversation.policy import DecisionAction, ResponsePolicy
from discordtalk.providers.asr.base import ASRConfig
from discordtalk.providers.asr.device import resolve_asr_device
from discordtalk.providers.asr.faster_whisper_provider import EchoStubASR, FasterWhisperASR
from discordtalk.providers.vad.base import VADConfig, VADResult, VADState
from discordtalk.providers.vad.providers import EnergyStubVAD
from discordtalk.voice.capture import TurnCollector
from discordtalk.voice.io import f32_to_pcm16_bytes


def _speaker() -> SpeakerRef:
    return SpeakerRef(user_id="local", display_name="You", source="local_mic")


def _pcm_tone(seconds: float, sample_rate: int = 16_000, amplitude: float = 0.2) -> bytes:
    n = int(seconds * sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate
    wave = (amplitude * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return f32_to_pcm16_bytes(wave)


def test_wake_name_with_transcribed_text() -> None:
    policy = ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"])
    transcript = Transcript(
        utterance_id="u1",
        speaker=_speaker(),
        text="Avalin, what time is it?",
        language="en",
        duration_s=1.2,
    )
    decision = policy.decide(transcript)
    assert decision.action is DecisionAction.RESPOND
    assert "time" in decision.cleaned_text.lower()


def test_empty_transcription_is_ignored() -> None:
    policy = ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"])
    decision = policy.decide(
        Transcript(utterance_id="u2", speaker=_speaker(), text="   ")
    )
    assert decision.action is DecisionAction.IGNORE
    assert decision.reason == "empty_transcript"


def test_echo_stub_empty_audio_returns_empty_text() -> None:
    asr = EchoStubASR(ASRConfig(model="stub", language="en"))
    asr.load()
    utterance = AudioUtterance(
        speaker=_speaker(),
        pcm16_mono=b"",
        sample_rate=16_000,
        started_at=0.0,
        ended_at=0.0,
    )
    transcript = asr.transcribe(utterance)
    assert transcript.text == ""
    assert transcript.duration_s == 0.0


def test_faster_whisper_warmup_executes_with_memory_only_silence() -> None:
    class Model:
        def __init__(self) -> None:
            self.audio: np.ndarray | None = None
            self.consumed = False

        def transcribe(self, audio, **kwargs):
            self.audio = audio

            def segments():
                self.consumed = True
                if False:
                    yield None

            return segments(), object()

    provider = FasterWhisperASR(ASRConfig(model="test", sample_rate=16_000))
    model = Model()
    provider._model = model

    provider.warmup()

    assert model.audio is not None
    assert model.audio.dtype == np.float32
    assert model.audio.shape == (4_000,)
    assert not model.audio.any()
    assert model.consumed


def test_maximum_utterance_cutoff() -> None:
    collector = TurnCollector(
        speaker=_speaker(),
        sample_rate=16_000,
        max_utterance_s=0.5,
        min_speech_ms=50,
    )
    chunk = _pcm_tone(0.2)
    started = VADResult(
        state=VADState.SPEECH,
        speech_probability=0.9,
        speech_started=True,
    )
    assert collector.feed(chunk, started) is None

    continuing = VADResult(state=VADState.SPEECH, speech_probability=0.9)
    # 0.2 + 0.2 + 0.2 = 0.6s > 0.5s max
    assert collector.feed(chunk, continuing) is None
    utterance = collector.feed(chunk, continuing)
    assert utterance is not None
    assert utterance.duration_s >= 0.5
    assert collector.active is False
    assert utterance.pcm16_mono  # still in memory until caller clears


def test_audio_buffer_cleanup_after_transcription() -> None:
    asr = EchoStubASR(ASRConfig(model="stub"))
    asr.load()
    utterance = AudioUtterance(
        speaker=_speaker(),
        pcm16_mono=_pcm_tone(0.3),
        sample_rate=16_000,
        started_at=0.0,
        ended_at=0.3,
    )
    assert len(utterance.pcm16_mono) > 0
    _ = asr.transcribe(utterance)
    utterance.clear_audio()
    assert utterance.pcm16_mono == b""


def test_turn_collector_discards_short_noise() -> None:
    collector = TurnCollector(
        speaker=_speaker(),
        sample_rate=16_000,
        max_utterance_s=10.0,
        min_speech_ms=300,
    )
    tiny = _pcm_tone(0.05)
    collector.feed(
        tiny,
        VADResult(state=VADState.SPEECH, speech_probability=0.8, speech_started=True),
    )
    result = collector.feed(
        b"",
        VADResult(
            state=VADState.SILENCE,
            speech_probability=0.0,
            discarded_short=True,
        ),
    )
    assert result is None
    assert collector.active is False


def test_provider_configuration_language_auto() -> None:
    cfg = ASRConfig(model="distil-large-v3", language="auto")
    assert cfg.resolved_language() is None
    cfg2 = ASRConfig(model="distil-large-v3", language="en")
    assert cfg2.resolved_language() == "en"


def test_cpu_fallback_when_cuda_missing() -> None:
    device, compute = resolve_asr_device("cuda", "float16", cuda_count=0)
    assert device == "cpu"
    assert compute == "int8"


def test_cuda_kept_when_available() -> None:
    device, compute = resolve_asr_device("cuda", "float16", cuda_count=1)
    assert device == "cuda"
    assert compute == "float16"


def test_cpu_float16_request_becomes_int8() -> None:
    device, compute = resolve_asr_device("cpu", "float16", cuda_count=0)
    assert device == "cpu"
    assert compute == "int8"


def test_privacy_defaults_still_locked() -> None:
    settings = Settings(_env_file=None)
    assert settings.discordtalk_store_raw_audio is False
    assert settings.discordtalk_store_transcripts is False
    assert settings.discordtalk_delete_buffers_after_asr is True
    assert settings.discordtalk_max_utterance_s == 30.0
    assert settings.discordtalk_vad_min_speech_ms == 180


def test_energy_stub_vad_turn_complete_sample_based() -> None:
    vad = EnergyStubVAD(
        VADConfig(
            sample_rate=16_000,
            silence_ms=100,
            min_speech_ms=50,
            threshold=0.5,
        )
    )
    vad.load()
    speech = (np.ones(1600, dtype=np.float32) * 0.2)  # 100 ms loud
    silence = np.zeros(1600, dtype=np.float32)
    r1 = vad.process(speech, 16_000)
    assert r1.speech_started or r1.state is VADState.SPEECH
    # Need >= 100 ms silence
    r2 = vad.process(silence, 16_000)
    assert r2.turn_complete is True
