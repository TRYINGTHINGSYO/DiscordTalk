"""Privacy controls — consent, storage policy, self-hearing guards."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic


@dataclass
class PrivacyPolicy:
    """Runtime privacy flags. Defaults match locked-down settings."""

    store_raw_audio: bool = False
    store_transcripts: bool = False
    delete_buffers_after_asr: bool = True
    ignore_self_audio: bool = True
    require_activation_announcement: bool = True
    auto_activate: bool = False
    allowed_channel_ids: list[int] = field(default_factory=list)


@dataclass
class ConsentState:
    """Per-guild / per-session consent and ignore lists."""

    transcription_active: bool = False
    ignored_user_ids: set[int] = field(default_factory=set)
    announced_at: float | None = None
    activation_channel_id: int | None = None
    assistant_name: str = "Avalin"

    def activate(self, *, announce: bool = True, channel_id: int | None = None) -> str | None:
        self.transcription_active = True
        self.activation_channel_id = channel_id
        self.announced_at = monotonic()
        if announce:
            return (
                f"{self.assistant_name} transcription is now **active**. "
                "Raw audio is not stored. Use `/deactivate` or `/ignore-me` anytime."
            )
        return None

    def deactivate(self, *, announce: bool = True) -> str | None:
        self.transcription_active = False
        self.activation_channel_id = None
        if announce:
            return f"{self.assistant_name} transcription is now **inactive**."
        return None

    def ignore_user(self, user_id: int) -> None:
        self.ignored_user_ids.add(user_id)

    def unignore_user(self, user_id: int) -> None:
        self.ignored_user_ids.discard(user_id)

    def is_user_allowed(self, user_id: int) -> bool:
        return user_id not in self.ignored_user_ids


@dataclass
class SelfHearingGuard:
    """Prevent Avalin from treating its own Discord playback as user speech."""

    bot_user_id: int | None = None
    speaking: bool = False
    speaking_started_at: float | None = None
    ignore_window_s: float = 0.35

    def mark_speaking(self, active: bool) -> None:
        self.speaking = active
        self.speaking_started_at = monotonic() if active else None

    def should_ignore_user(self, user_id: int) -> bool:
        if self.bot_user_id is not None and user_id == self.bot_user_id:
            return True
        if not self.speaking or self.speaking_started_at is None:
            return False
        # Optionally suppress early echo during the opening of playback.
        return (monotonic() - self.speaking_started_at) < self.ignore_window_s
