"""TTS provider interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Callable


@dataclass(slots=True)
class TTSConfig:
    voice: str = "af_heart"
    sample_rate: int = 24_000
    device: str = "cpu"
    model: str = "kokoro"


@dataclass(slots=True)
class AudioChunk:
    pcm16_mono: bytes
    sample_rate: int
    text: str = ""
    final: bool = False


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

    def healthcheck(self) -> bool:
        return True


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
