"""Compact, asynchronous Discord transcript message publishing."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from discordtalk.core.conversation.events import Transcript

DISCORD_MESSAGE_LIMIT = 2_000


class DiscordTextClient(Protocol):
    def get_channel(self, channel_id: int) -> object | None: ...


class TranscriptMode(str, Enum):
    OFF = "off"
    SMART = "smart"
    ALL = "all"


class TranscriptDisplay(str, Enum):
    MESSAGES = "messages"
    ROLLING = "rolling"


def _compact(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _escape_discord_markdown(value: str) -> str:
    escaped = value.replace("\\", "\\\\")
    for marker in ("`", "*", "_", "~", "|", ">"):
        escaped = escaped.replace(marker, f"\\{marker}")
    return escaped.replace("@", "@\u200b")


def transcript_speaker_label(transcript: Transcript) -> str:
    """Prefer the Discord display name, with privacy-safe fallbacks."""
    display_name = _compact(transcript.speaker.display_name)
    if display_name:
        return display_name
    user_id = _compact(transcript.speaker.user_id)
    return user_id or "Discord user"


def format_transcript_message(transcript: Transcript) -> str | None:
    """Return a compact, mention-safe Discord message for a final transcript."""
    text = _compact(transcript.text)
    if not text:
        return None
    label = _escape_discord_markdown(transcript_speaker_label(transcript))
    prefix = f"🎤 **{label}:** "
    available = max(1, DISCORD_MESSAGE_LIMIT - len(prefix))
    safe_text = _escape_discord_markdown(text)
    if len(safe_text) > available:
        safe_text = safe_text[: max(1, available - 1)].rstrip() + "…"
    return prefix + safe_text


def format_assistant_message(text: str, assistant_name: str = "Avalin") -> str | None:
    """Return one compact final response, never a stream of partial messages."""
    cleaned = _compact(text)
    if not cleaned:
        return None
    label = _escape_discord_markdown(_compact(assistant_name) or "Assistant")
    prefix = f"**{label}:** "
    available = max(1, DISCORD_MESSAGE_LIMIT - len(prefix))
    safe_text = _escape_discord_markdown(cleaned)
    if len(safe_text) > available:
        safe_text = safe_text[: max(1, available - 1)].rstrip() + "…"
    return prefix + safe_text


@dataclass(slots=True)
class DiscordTranscriptPublisher:
    """Publish compact transcript/response messages or one rolling message."""

    client: DiscordTextClient
    guild_id: int | None
    assistant_name: str = "Avalin"
    configured_channel_id: int | None = None
    fallback_channel_id: int | None = None
    display: TranscriptDisplay = TranscriptDisplay.MESSAGES
    rolling_lines: int = 8
    _rolling_message: object | None = None
    _recent_lines: deque[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.display, TranscriptDisplay):
            self.display = TranscriptDisplay(str(self.display).lower())
        self.rolling_lines = max(2, min(20, self.rolling_lines))
        self._recent_lines = deque(maxlen=self.rolling_lines)

    def set_fallback_channel_id(self, channel_id: int | None) -> None:
        self.fallback_channel_id = channel_id

    def clear_fallback_channel_id(self) -> None:
        self.fallback_channel_id = None
        self._rolling_message = None
        if self._recent_lines is not None:
            self._recent_lines.clear()

    async def __call__(self, transcript: Transcript) -> int | None:
        message = format_transcript_message(transcript)
        if message is None:
            return None
        return await self._publish(message)

    async def publish_assistant(self, text: str) -> int | None:
        message = format_assistant_message(text, self.assistant_name)
        if message is None:
            return None
        return await self._publish(message)

    async def _publish(self, message: str) -> int:
        channel_id = self.configured_channel_id or self.fallback_channel_id
        if channel_id is None:
            raise LookupError("No Discord transcript text channel is configured for this session.")
        channel = self.client.get_channel(channel_id)
        if channel is None:
            fetch_channel = getattr(self.client, "fetch_channel", None)
            if callable(fetch_channel):
                channel = await fetch_channel(channel_id)
        if channel is None:
            raise LookupError("The configured Discord transcript text channel was not found.")
        channel_guild_id = getattr(getattr(channel, "guild", None), "id", None)
        if (
            self.guild_id is not None
            and channel_guild_id is not None
            and int(channel_guild_id) != self.guild_id
        ):
            raise PermissionError("The transcript text channel is outside the configured guild.")
        send = getattr(channel, "send", None)
        if not callable(send):
            raise TypeError("The configured Discord transcript channel cannot receive messages.")
        if self.display is TranscriptDisplay.ROLLING:
            assert self._recent_lines is not None
            self._recent_lines.append(message)
            selected: list[str] = []
            remaining = DISCORD_MESSAGE_LIMIT
            for line in reversed(self._recent_lines):
                separator = 1 if selected else 0
                if len(line) + separator > remaining:
                    continue
                selected.append(line)
                remaining -= len(line) + separator
            content = "\n".join(reversed(selected)) or message[-DISCORD_MESSAGE_LIMIT:]
            edit = getattr(self._rolling_message, "edit", None)
            if callable(edit):
                try:
                    await edit(content=content)
                except Exception:  # noqa: BLE001 - stale/deleted rolling message; replace it
                    self._rolling_message = await send(content)
            else:
                self._rolling_message = await send(content)
        else:
            await send(message)
        return channel_id
