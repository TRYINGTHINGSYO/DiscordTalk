"""In-memory speech-turn collection for local microphone capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic

from discordtalk.core.conversation.events import AudioUtterance, SpeakerRef
from discordtalk.providers.vad.base import VADResult, VADState


@dataclass
class TurnCollector:
    """
    Buffers PCM only while a turn is active. Never writes audio to disk.

    Finalizes on VAD turn_complete or when max_utterance_s is exceeded.
    """

    speaker: SpeakerRef
    sample_rate: int
    max_utterance_s: float = 30.0
    min_speech_ms: int = 180
    _chunks: list[bytes] = field(default_factory=list)
    _started_at: float | None = None
    _active: bool = False
    _samples: int = 0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def buffered_duration_s(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return self._samples / float(self.sample_rate)

    def clear(self) -> None:
        self._chunks.clear()
        self._started_at = None
        self._active = False
        self._samples = 0

    def feed(self, pcm16_mono: bytes, vad: VADResult) -> AudioUtterance | None:
        if vad.discarded_short:
            self.clear()
            return None

        if vad.speech_started and not self._active:
            self.clear()
            self._active = True
            self._started_at = monotonic()

        if self._active and pcm16_mono:
            self._chunks.append(pcm16_mono)
            self._samples += len(pcm16_mono) // 2

        if self._active and self.buffered_duration_s >= self.max_utterance_s:
            return self._finalize(reason="max_utterance")

        if self._active and vad.turn_complete:
            return self._finalize(reason="silence")

        # Keep buffering during speech; ignore pure silence when inactive.
        if vad.state is VADState.SPEECH and not self._active:
            self._active = True
            self._started_at = monotonic()
            if pcm16_mono:
                self._chunks.append(pcm16_mono)
                self._samples += len(pcm16_mono) // 2

        return None

    def force_finalize(self) -> AudioUtterance | None:
        if not self._active or not self._chunks:
            self.clear()
            return None
        return self._finalize(reason="forced")

    def _finalize(self, *, reason: str) -> AudioUtterance | None:
        pcm = b"".join(self._chunks)
        started = self._started_at or monotonic()
        ended = monotonic()
        duration_ms = (len(pcm) / 2 / self.sample_rate) * 1000.0 if self.sample_rate else 0.0
        self.clear()
        if duration_ms < self.min_speech_ms or not pcm:
            return None
        _ = reason
        return AudioUtterance(
            speaker=self.speaker,
            pcm16_mono=pcm,
            sample_rate=self.sample_rate,
            started_at=started,
            ended_at=ended,
        )
