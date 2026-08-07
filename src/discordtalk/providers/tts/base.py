"""TTS provider interface, errors, health information, and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass


@dataclass(slots=True)
class TTSConfig:
    voice: str = "af_heart"
    speed: float = 1.0
    sample_rate: int = 24_000
    device: str = "auto"
    model: str = "hexgrad/Kokoro-82M"


@dataclass(slots=True)
class AudioChunk:
    pcm16_mono: bytes
    sample_rate: int
    text: str = ""
    final: bool = False


@dataclass(frozen=True, slots=True)
class TTSHealth:
    ready: bool
    provider: str
    detail: str
    voice: str
    device: str


class TTSError(RuntimeError):
    """Base class for user-facing text-to-speech failures."""


class TTSDependencyError(TTSError):
    """The selected provider dependency cannot be imported."""


class TTSLoadError(TTSError):
    """The model or selected device could not be initialized."""


class TTSVoiceError(TTSError):
    """The selected voice is invalid or unavailable."""


class TTSEmptyAudioError(TTSError):
    """Synthesis completed without usable audio."""


class TTSDeviceError(TTSError):
    """The model or speaker device is unavailable."""


class TTSInterruptedError(TTSError):
    """Playback or synthesis was interrupted."""


class TTSProvider(ABC):
    """Text-to-speech backend (Kokoro, Qwen3-TTS, Zonos, …)."""

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def unload(self) -> None:
        ...

    @abstractmethod
    def synthesize(self, text: str) -> AudioChunk:
        """Synthesize a full utterance."""

    def stream_sentences(self, sentences: Iterator[str]) -> Iterator[AudioChunk]:
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            chunk = self.synthesize(sentence)
            yield AudioChunk(
                pcm16_mono=chunk.pcm16_mono,
                sample_rate=chunk.sample_rate,
                text=sentence,
                final=False,
            )
        yield AudioChunk(pcm16_mono=b"", sample_rate=0, text="", final=True)

    def list_voices(self) -> tuple[str, ...]:
        return ()

    def validate_voice(self, voice: str | None = None) -> None:
        selected = (voice or "").strip()
        known = self.list_voices()
        if known and selected not in known:
            raise TTSVoiceError(
                f"Voice '{selected}' is not supported by {self.name}. "
                "Use --list-voices to see valid choices."
            )

    def cancel(self) -> None:
        """Best-effort cancellation hook for providers with interruptible inference."""

    def healthcheck(self) -> bool:
        return True

    def check_health(self) -> TTSHealth:
        return TTSHealth(
            ready=self.healthcheck(),
            provider=self.name,
            detail="provider loaded" if self.healthcheck() else "provider not loaded",
            voice="",
            device="",
        )


TTSFactory = Callable[[TTSConfig], TTSProvider]
_REGISTRY: dict[str, TTSFactory] = {}


def register_tts(name: str, factory: TTSFactory) -> None:
    _REGISTRY[name] = factory


def create_tts(provider: str, config: TTSConfig) -> TTSProvider:
    try:
        factory = _REGISTRY[provider]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY)) or "(none registered)"
        raise KeyError(f"Unknown TTS provider '{provider}'. Known: {known}") from exc
    return factory(config)
