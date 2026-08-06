"""Voice activity detection interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np


class VADState(str, Enum):
    SILENCE = "silence"
    SPEECH = "speech"


@dataclass(slots=True)
class VADConfig:
    sample_rate: int = 16_000
    silence_ms: int = 700
    speech_pad_ms: int = 120
    threshold: float = 0.5
    min_speech_ms: int = 250


@dataclass(slots=True)
class VADResult:
    state: VADState
    speech_probability: float
    turn_complete: bool = False
    speech_started: bool = False
    discarded_short: bool = False


class VADProvider(ABC):
    """Per-speaker VAD. Maintain one instance (or resettable state) per user."""

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def unload(self) -> None:
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear per-speaker turn state."""

    @abstractmethod
    def process(self, pcm_f32_mono: np.ndarray, sample_rate: int) -> VADResult:
        """Feed a chunk; return current state and whether the turn just ended."""

    def healthcheck(self) -> bool:
        return True


VADFactory = Callable[[VADConfig], VADProvider]
_REGISTRY: dict[str, VADFactory] = {}


def register_vad(name: str, factory: VADFactory) -> None:
    _REGISTRY[name] = factory


def create_vad(provider: str, config: VADConfig) -> VADProvider:
    try:
        factory = _REGISTRY[provider]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY)) or "(none registered)"
        raise KeyError(f"Unknown VAD provider '{provider}'. Known: {known}") from exc
    return factory(config)
