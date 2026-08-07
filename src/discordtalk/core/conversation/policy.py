"""Decide whether Avalin should respond to a transcript."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from discordtalk.core.config.settings import ResponseMode
from discordtalk.core.conversation.events import Transcript


class DecisionAction(str, Enum):
    RESPOND = "respond"
    IGNORE = "ignore"
    WAIT_MANUAL = "wait_manual"


@dataclass(frozen=True, slots=True)
class ResponseDecision:
    action: DecisionAction
    reason: str
    cleaned_text: str


_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize(text: str) -> str:
    return _PUNCT_RE.sub(" ", text).lower()


def strip_wake_name(text: str, wake_names: list[str]) -> str:
    """Remove the first wake-name mention, leaving the residual question/command."""
    cleaned = text.strip()
    for name in sorted(wake_names, key=len, reverse=True):
        match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", cleaned, re.IGNORECASE)
        if match is None:
            continue
        before = cleaned[: match.start()].rstrip(" ,.-:")
        after = cleaned[match.end() :].lstrip(" ,.-:")
        residual = f"{before} {after}".strip(" ,.-:")
        return residual
    return cleaned


def mentions_wake_name(text: str, wake_names: list[str]) -> bool:
    normalized = f" {_normalize(text)} "
    for name in wake_names:
        token = _normalize(name).strip()
        if token and f" {token} " in normalized:
            return True
    return False


class ResponsePolicy:
    """Wake-name / manual / conversation / always gating."""

    def __init__(
        self,
        *,
        mode: ResponseMode = ResponseMode.WAKE_NAME,
        wake_names: list[str] | None = None,
        conversation_active: bool = False,
    ) -> None:
        self.mode = mode
        self.wake_names = wake_names or ["Avalin", "avalin"]
        self.conversation_active = conversation_active

    def decide(self, transcript: Transcript) -> ResponseDecision:
        text = (transcript.text or "").strip()
        if not text:
            return ResponseDecision(DecisionAction.IGNORE, "empty_transcript", "")

        if self.mode is ResponseMode.ALWAYS:
            cleaned = (
                strip_wake_name(text, self.wake_names)
                if mentions_wake_name(text, self.wake_names)
                else text
            )
            if not cleaned:
                return ResponseDecision(DecisionAction.IGNORE, "empty_after_wake_name", "")
            return ResponseDecision(DecisionAction.RESPOND, "always_mode", cleaned)

        if self.mode is ResponseMode.MANUAL:
            return ResponseDecision(DecisionAction.WAIT_MANUAL, "manual_mode", text)

        if self.mode is ResponseMode.CONVERSATION:
            if self.conversation_active or mentions_wake_name(text, self.wake_names):
                cleaned = (
                    strip_wake_name(text, self.wake_names)
                    if mentions_wake_name(text, self.wake_names)
                    else text
                )
                if not cleaned:
                    return ResponseDecision(DecisionAction.IGNORE, "empty_after_wake_name", "")
                return ResponseDecision(DecisionAction.RESPOND, "conversation_mode", cleaned)
            return ResponseDecision(DecisionAction.IGNORE, "conversation_inactive", text)

        # Default: wake_name
        if mentions_wake_name(text, self.wake_names):
            cleaned = strip_wake_name(text, self.wake_names)
            if not cleaned:
                return ResponseDecision(DecisionAction.IGNORE, "empty_after_wake_name", "")
            return ResponseDecision(DecisionAction.RESPOND, "wake_name_match", cleaned)
        return ResponseDecision(DecisionAction.IGNORE, "no_wake_name", text)

    def enter_conversation(self) -> None:
        self.conversation_active = True

    def leave_conversation(self) -> None:
        self.conversation_active = False
