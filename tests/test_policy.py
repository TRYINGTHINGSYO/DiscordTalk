"""Tests for wake-name response policy and privacy defaults."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from discordtalk.core.config.settings import ResponseMode, Settings
from discordtalk.core.conversation.events import SpeakerRef, Transcript
from discordtalk.core.conversation.policy import (
    DecisionAction,
    ResponsePolicy,
    mentions_wake_name,
    strip_wake_name,
)
from discordtalk.core.privacy import ConsentState, SelfHearingGuard


def _transcript(text: str) -> Transcript:
    return Transcript(
        utterance_id="t1",
        speaker=SpeakerRef(user_id="1", display_name="Sample User", source="discord"),
        text=text,
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Avalin, what is the capital of Norway?", True),
        ("What do you think, Avalin?", True),
        ("Hey Avalin, settle this argument.", True),
        ("I think Norway is nice.", False),
        ("available options later", False),
    ],
)
def test_mentions_wake_name(text: str, expected: bool) -> None:
    assert mentions_wake_name(text, ["Avalin", "avalin"]) is expected


def test_strip_wake_name() -> None:
    assert strip_wake_name("Avalin, what is 2+2?", ["Avalin"]) == "what is 2+2?"


def test_wake_name_mode_responds_only_when_addressed() -> None:
    policy = ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"])
    hit = policy.decide(_transcript("Avalin, hello"))
    miss = policy.decide(_transcript("hello everyone"))
    assert hit.action is DecisionAction.RESPOND
    assert hit.cleaned_text.lower().startswith("hello")
    assert miss.action is DecisionAction.IGNORE


def test_manual_mode_waits() -> None:
    policy = ResponsePolicy(mode=ResponseMode.MANUAL, wake_names=["Avalin"])
    decision = policy.decide(_transcript("Avalin, hello"))
    assert decision.action is DecisionAction.WAIT_MANUAL


def test_conversation_mode_requires_opt_in() -> None:
    policy = ResponsePolicy(
        mode=ResponseMode.CONVERSATION,
        wake_names=["Avalin"],
        conversation_active=False,
    )
    assert policy.decide(_transcript("random chatter")).action is DecisionAction.IGNORE
    policy.enter_conversation()
    assert policy.decide(_transcript("random chatter")).action is DecisionAction.RESPOND


def test_privacy_defaults_locked_down() -> None:
    settings = Settings()
    assert settings.discordtalk_store_raw_audio is False
    assert settings.discordtalk_store_transcripts is False
    assert settings.discordtalk_auto_activate is False
    assert settings.discordtalk_response_mode is ResponseMode.WAKE_NAME
    assert "Avalin" in settings.wake_names


def test_consent_ignore_user() -> None:
    consent = ConsentState()
    consent.ignore_user(42)
    assert consent.is_user_allowed(42) is False
    consent.unignore_user(42)
    assert consent.is_user_allowed(42) is True


def test_self_hearing_guard_ignores_bot() -> None:
    guard = SelfHearingGuard(bot_user_id=99)
    assert guard.should_ignore_user(99) is True
    assert guard.should_ignore_user(1) is False
