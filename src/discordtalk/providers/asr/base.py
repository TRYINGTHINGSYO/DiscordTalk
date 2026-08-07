"""ASR provider interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from discordtalk.core.conversation.events import AudioUtterance, Transcript


@dataclass(slots=True)
class ASRConfig:
    model: str
    device: str = "cuda"
    compute_type: str = "float16"
    language: str | None = "en"
    sample_rate: int = 16_000

    def resolved_language(self) -> str | None:
        """Return Whisper language code, or None for automatic detection."""
        if self.language is None:
            return None
        value = self.language.strip().lower()
        if value in ("", "auto", "detect", "none"):
            return None
        return value


class ASRProvider(ABC):
    """Speech-to-text backend (faster-whisper, Parakeet, etc.)."""

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory."""

    @abstractmethod
    def unload(self) -> None:
        """Release GPU/CPU resources."""

    @abstractmethod
    def transcribe(self, utterance: AudioUtterance) -> Transcript:
        """Transcribe one finalized utterance."""

    def warmup(self) -> None:
        """Prime the provider without retaining audio or transcript data."""

    def healthcheck(self) -> bool:
        return True


ASRFactory = Callable[[ASRConfig], ASRProvider]
_REGISTRY: dict[str, ASRFactory] = {}


def register_asr(name: str, factory: ASRFactory) -> None:
    _REGISTRY[name] = factory


def create_asr(provider: str, config: ASRConfig) -> ASRProvider:
    try:
        factory = _REGISTRY[provider]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY)) or "(none registered)"
        raise KeyError(f"Unknown ASR provider '{provider}'. Known: {known}") from exc
    return factory(config)
