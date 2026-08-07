"""Conversation domain events flowing through the Avalin pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from time import time
from typing import Any
from uuid import uuid4


def _new_id() -> str:
    return uuid4().hex


class EventKind(str, Enum):
    SPEECH_STARTED = "speech_started"
    SPEECH_ENDED = "speech_ended"
    TRANSCRIPT_READY = "transcript_ready"
    RESPONSE_REQUESTED = "response_requested"
    RESPONSE_IGNORED = "response_ignored"
    LLM_TOKEN = "llm_token"
    LLM_SENTENCE = "llm_sentence"
    TTS_AUDIO = "tts_audio"
    PLAYBACK_STARTED = "playback_started"
    PLAYBACK_FINISHED = "playback_finished"
    INTERRUPT = "interrupt"
    ERROR = "error"


@dataclass(slots=True)
class SpeakerRef:
    user_id: str
    display_name: str = ""
    source: str = "unknown"  # "discord" | "local_mic"
    guild_id: str | None = None
    channel_id: str | None = None


@dataclass(slots=True)
class AudioUtterance:
    """One finalized speech turn for a single speaker (post-VAD)."""

    speaker: SpeakerRef
    pcm16_mono: bytes
    sample_rate: int
    started_at: float
    ended_at: float
    utterance_id: str = field(default_factory=_new_id)

    @property
    def duration_s(self) -> float:
        if self.sample_rate > 0 and self.pcm16_mono:
            return len(self.pcm16_mono) / 2 / float(self.sample_rate)
        return max(0.0, self.ended_at - self.started_at)

    def clear_audio(self) -> None:
        """Drop PCM immediately (privacy: no retained recordings)."""
        self.pcm16_mono = b""


@dataclass(slots=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(slots=True)
class Transcript:
    utterance_id: str
    speaker: SpeakerRef
    text: str
    language: str | None = None
    language_probability: float | None = None
    confidence: float | None = None
    duration_s: float | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)
    created_at: float = field(default_factory=time)


@dataclass(slots=True)
class ChatMessage:
    role: str  # system | user | assistant
    content: str
    speaker_id: str | None = None
    created_at: float = field(default_factory=time)


@dataclass(slots=True)
class PipelineEvent:
    kind: EventKind
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time)
    event_id: str = field(default_factory=_new_id)
