"""Low-latency conversational relevance and bounded Discord turn context."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from enum import Enum
from time import monotonic

from discordtalk.core.conversation.events import Transcript
from discordtalk.core.conversation.policy import mentions_wake_name, strip_wake_name


class TurnRelevance(str, Enum):
    DIRECT_TO_AVALIN = "direct_to_avalin"
    FOLLOW_UP_TO_AVALIN = "follow_up_to_avalin"
    GENERAL_CONVERSATION = "general_conversation"
    BACKGROUND = "background"
    IGNORE = "ignore"
    INTERRUPTION = "interruption"


@dataclass(frozen=True, slots=True)
class TurnDecision:
    relevance: TurnRelevance
    cleaned_text: str
    should_respond: bool
    reason: str
    meaningful: bool = True


@dataclass(slots=True)
class ConversationTimelineEntry:
    speaker_id: str
    speaker_name: str
    timestamp: float
    transcript: str
    relevance: TurnRelevance
    responded: bool = False
    assistant_response: str = ""


_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"^(?:what|when|where|why|who|whose|which|how|is|are|was|were|do|does|did|"
    r"can|could|would|will|should|has|have|tell|explain)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_START = re.compile(
    r"^(?:and\b|also\b|what about\b|how about\b|then\b|so\b|but\b)",
    re.IGNORECASE,
)
_CORRECTION_START = re.compile(
    r"^(?:no\b|wait\b|actually\b|sorry\b|i meant\b|rather\b|never mind\b)",
    re.IGNORECASE,
)
_INTERRUPTION = re.compile(
    r"^(?:please\s+)?(?:stop|wait|hold on|shut up|never mind|cancel)(?:\b|$)",
    re.IGNORECASE,
)
_FILLERS = {
    "ah",
    "eh",
    "er",
    "erm",
    "hmm",
    "hm",
    "mhm",
    "mm",
    "uh",
    "uhh",
    "um",
    "umm",
}
_HALLUCINATION_PHRASES = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "amara.org",
    "[music]",
    "[applause]",
)


def normalize_transcript(text: str) -> str:
    return _SPACE_RE.sub(" ", text or "").strip()


def is_meaningful_transcript(text: str, *, active_follow_up: bool = False) -> bool:
    """Reject noise-like ASR finals while retaining short meaningful follow-ups."""
    cleaned = normalize_transcript(text)
    if not cleaned:
        return False
    lowered = cleaned.casefold().strip(" .,!?:;[]()")
    words = _WORD_RE.findall(lowered)
    if not words or lowered in _FILLERS:
        return False
    if any(phrase in lowered for phrase in _HALLUCINATION_PHRASES):
        return False
    if len(words) >= 3 and len(set(words)) == 1:
        return False
    return not (len(words) == 1 and len(words[0]) <= 2 and not active_follow_up)


class ConversationalTurnManager:
    """Classify turns with cheap stateful heuristics and retain no persistent data."""

    def __init__(
        self,
        *,
        wake_names: list[str],
        active_seconds: float = 30.0,
        require_name_for_new_conversation: bool = True,
        timeline_size: int = 20,
    ) -> None:
        self.wake_names = wake_names or ["Avalin"]
        self.active_seconds = max(1.0, active_seconds)
        self.require_name_for_new_conversation = require_name_for_new_conversation
        self.timeline: deque[ConversationTimelineEntry] = deque(maxlen=max(2, timeline_size))
        self._active_until_by_speaker: dict[str, float] = {}

    def clear(self) -> None:
        self.timeline.clear()
        self._active_until_by_speaker.clear()

    def is_active_for(self, speaker_id: str, *, now: float | None = None) -> bool:
        current = monotonic() if now is None else now
        expires = self._active_until_by_speaker.get(speaker_id, 0.0)
        if current > expires:
            self._active_until_by_speaker.pop(speaker_id, None)
            return False
        return True

    def is_immediate_barge_in(self, transcript: Transcript, *, assistant_speaking: bool) -> bool:
        if not assistant_speaking:
            return False
        text = normalize_transcript(transcript.text)
        residual = (
            strip_wake_name(text, self.wake_names)
            if mentions_wake_name(text, self.wake_names)
            else text
        )
        return bool(
            _INTERRUPTION.match(residual)
            or mentions_wake_name(text, self.wake_names)
            or (
                self.is_active_for(transcript.speaker.user_id)
                and _CORRECTION_START.match(residual)
            )
        )

    def classify(
        self,
        transcript: Transcript,
        *,
        assistant_speaking: bool = False,
        now: float | None = None,
    ) -> TurnDecision:
        current = monotonic() if now is None else now
        text = normalize_transcript(transcript.text)
        direct = mentions_wake_name(text, self.wake_names)
        cleaned = strip_wake_name(text, self.wake_names) if direct else text
        active = self.is_active_for(transcript.speaker.user_id, now=current)

        if (assistant_speaking or active) and _INTERRUPTION.match(cleaned):
            decision = TurnDecision(
                TurnRelevance.INTERRUPTION,
                "",
                False,
                "spoken_interruption",
            )
        elif not is_meaningful_transcript(text, active_follow_up=active):
            decision = TurnDecision(
                TurnRelevance.IGNORE,
                "",
                False,
                "empty_filler_or_asr_noise",
                meaningful=False,
            )
        elif direct:
            if not cleaned:
                decision = TurnDecision(
                    TurnRelevance.IGNORE,
                    "",
                    False,
                    "empty_after_wake_name",
                )
            else:
                decision = TurnDecision(
                    TurnRelevance.DIRECT_TO_AVALIN,
                    cleaned,
                    True,
                    "wake_name_match",
                )
                self._activate(transcript.speaker.user_id, current)
        elif active and self._looks_like_follow_up(cleaned):
            decision = TurnDecision(
                TurnRelevance.FOLLOW_UP_TO_AVALIN,
                cleaned,
                True,
                "active_same_speaker_follow_up",
            )
            self._activate(transcript.speaker.user_id, current)
        elif not self.require_name_for_new_conversation and _QUESTION_START.match(cleaned):
            decision = TurnDecision(
                TurnRelevance.DIRECT_TO_AVALIN,
                cleaned,
                True,
                "direct_question_without_required_name",
            )
            self._activate(transcript.speaker.user_id, current)
        elif len(_WORD_RE.findall(cleaned)) <= 1:
            decision = TurnDecision(
                TurnRelevance.BACKGROUND,
                cleaned,
                False,
                "isolated_background_fragment",
            )
        else:
            decision = TurnDecision(
                TurnRelevance.GENERAL_CONVERSATION,
                cleaned,
                False,
                "not_addressed_to_avalin",
            )

        self.timeline.append(
            ConversationTimelineEntry(
                speaker_id=transcript.speaker.user_id,
                speaker_name=transcript.speaker.display_name or transcript.speaker.user_id,
                timestamp=current,
                transcript=text,
                relevance=decision.relevance,
            )
        )
        return decision

    def record_response(self, speaker_id: str, response: str, *, now: float | None = None) -> None:
        for entry in reversed(self.timeline):
            if entry.speaker_id == speaker_id and not entry.responded:
                entry.responded = True
                entry.assistant_response = normalize_transcript(response)
                break
        self._activate(speaker_id, monotonic() if now is None else now)

    def _activate(self, speaker_id: str, now: float) -> None:
        self._active_until_by_speaker[speaker_id] = now + self.active_seconds

    @staticmethod
    def _looks_like_follow_up(text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        return bool(
            stripped.endswith("?")
            or _QUESTION_START.match(stripped)
            or _FOLLOW_UP_START.match(stripped)
            or _CORRECTION_START.match(stripped)
        )


def should_publish_transcript(mode: str, decision: TurnDecision) -> bool:
    selected = mode.strip().lower()
    if selected == "off" or not decision.meaningful:
        return False
    if selected == "all":
        return True
    if selected != "smart":
        raise ValueError("Transcript mode must be off, smart, or all.")
    return decision.relevance in {
        TurnRelevance.DIRECT_TO_AVALIN,
        TurnRelevance.FOLLOW_UP_TO_AVALIN,
        TurnRelevance.INTERRUPTION,
    }
