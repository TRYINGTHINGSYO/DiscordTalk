"""Discord voice adapter — isolates experimental discord-ext-voice-recv."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import Protocol

from discordtalk.core.conversation.events import SpeakerRef
from discordtalk.core.privacy.policy import ConsentState, SelfHearingGuard


@dataclass(slots=True)
class DiscordAudioPacket:
    user_id: int
    display_name: str
    pcm16: bytes
    sample_rate: int
    channels: int = 2
    guild_id: int | None = None
    channel_id: int | None = None
    is_bot: bool = False
    received_at: float = field(default_factory=monotonic)


AudioPacketHandler = Callable[[DiscordAudioPacket], Awaitable[None] | None]


class DiscordVoiceGateway(ABC):
    """Join/leave channels, play audio, receive per-user streams."""

    @property
    def connected_channel_id(self) -> int | None:
        return None

    @property
    def connected_guild_id(self) -> int | None:
        return None

    @property
    def is_connected(self) -> bool:
        return False

    @property
    def voice_client_connected(self) -> bool:
        return self.is_connected

    @property
    def is_receiving(self) -> bool:
        return False

    @property
    def is_playing(self) -> bool:
        return False

    @property
    def packet_router_alive(self) -> bool:
        return False

    @property
    def packet_count(self) -> int:
        return 0

    @property
    def dropped_packet_count(self) -> int:
        return 0

    @property
    def decode_error_count(self) -> int:
        return 0

    @property
    def voice_client_instance_count(self) -> int:
        return 1 if self.is_connected else 0

    @property
    def voice_ws_state(self) -> str:
        return "connected" if self.is_connected else "disconnected"

    @property
    def voice_session_generation(self) -> int:
        return 0

    @property
    def reconnect_owner(self) -> str:
        return "discord.py" if self.is_connected else "none"

    @property
    def reconnect_attempt(self) -> int:
        return 0

    @property
    def last_close_code(self) -> int | None:
        return None

    @property
    def dave_session_ready(self) -> bool:
        return False

    @property
    def receive_sink_generation(self) -> int:
        return 0

    @property
    def transport_reconnecting(self) -> bool:
        return False

    @abstractmethod
    async def connect(self, channel_id: int) -> None:
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        ...

    @abstractmethod
    async def start_receive(self) -> None:
        ...

    @abstractmethod
    async def stop_receive(self) -> None:
        ...

    @abstractmethod
    async def play_pcm16(self, pcm16_mono: bytes, sample_rate: int) -> None:
        ...

    @abstractmethod
    async def stop_playback(self) -> None:
        ...

    @abstractmethod
    def set_packet_handler(self, handler: AudioPacketHandler) -> None:
        ...


class VoiceRecvWatchdog:
    """Detect stalled receive sinks and request reconnect."""

    def __init__(self, *, stall_timeout_s: float = 15.0) -> None:
        self.stall_timeout_s = stall_timeout_s
        self._last_packet_at = monotonic()
        self.reconnect_requested = False

    def note_packet(self) -> None:
        self._last_packet_at = monotonic()
        self.reconnect_requested = False

    def tick(self) -> bool:
        stalled = (monotonic() - self._last_packet_at) >= self.stall_timeout_s
        if stalled:
            self.reconnect_requested = True
        return stalled


class DiscordAdapter:
    """
    High-level Discord façade used by the bot app.

    Real discord.py + discord-ext-voice-recv wiring lives behind DiscordVoiceGateway
    so the experimental receive extension can be swapped or restarted safely.
    """

    def __init__(
        self,
        gateway: DiscordVoiceGateway,
        *,
        consent: ConsentState | None = None,
        self_guard: SelfHearingGuard | None = None,
        allowed_channel_ids: list[int] | None = None,
        on_diagnostic: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.gateway = gateway
        self.consent = consent or ConsentState()
        self.self_guard = self_guard or SelfHearingGuard()
        self.allowed_channel_ids = allowed_channel_ids or []
        self.on_diagnostic = on_diagnostic
        self.watchdog = VoiceRecvWatchdog()
        self._packet_handler: AudioPacketHandler | None = None
        self.filtered_packets = 0

    def channel_allowed(self, channel_id: int) -> bool:
        return not self.allowed_channel_ids or channel_id in self.allowed_channel_ids

    @property
    def channel_allowlist_enabled(self) -> bool:
        return bool(self.allowed_channel_ids)

    async def join(self, channel_id: int) -> None:
        if not self.channel_allowed(channel_id):
            raise PermissionError("That voice channel is not in the DiscordTalk allowlist.")
        await self.gateway.connect(channel_id)

    async def start_receive(self) -> None:
        await self.gateway.start_receive()

    async def stop_receive(self) -> None:
        await self.gateway.stop_receive()

    async def leave(self) -> None:
        await self.gateway.disconnect()

    def on_audio(self, handler: AudioPacketHandler) -> None:
        self._packet_handler = handler

        def _wrapped(packet: DiscordAudioPacket) -> None:
            def drop(reason: str) -> None:
                self.filtered_packets += 1
                packet.pcm16 = b""
                if self.on_diagnostic is not None:
                    self.on_diagnostic(
                        "packet_filtered",
                        {
                            "user_id": packet.user_id,
                            "guild_id": packet.guild_id,
                            "channel_id": packet.channel_id,
                            "reason": reason,
                        },
                    )

            self.watchdog.note_packet()
            if packet.is_bot:
                drop("bot_account")
                return
            if self.self_guard.bot_user_id == packet.user_id:
                drop("self_audio")
                return
            if not self.consent.transcription_active:
                drop("listening_inactive")
                return
            if not self.consent.is_user_allowed(packet.user_id):
                drop("user_ignored")
                return
            if packet.channel_id is not None and not self.channel_allowed(packet.channel_id):
                drop("channel_not_allowed")
                return
            if handler is not None:
                handler(packet)

        self.gateway.set_packet_handler(_wrapped)

    def speaker_ref(self, packet: DiscordAudioPacket) -> SpeakerRef:
        return SpeakerRef(
            user_id=str(packet.user_id),
            display_name=packet.display_name,
            source="discord",
            guild_id=str(packet.guild_id) if packet.guild_id is not None else None,
            channel_id=str(packet.channel_id) if packet.channel_id is not None else None,
        )


class PlaceholderGateway(DiscordVoiceGateway):
    """Scaffold gateway until discord.py voice-recv is wired (milestones 4–5)."""

    def __init__(self) -> None:
        self._handler: AudioPacketHandler | None = None
        self.connected_channel: int | None = None
        self.receiving = False

    @property
    def connected_channel_id(self) -> int | None:
        return self.connected_channel

    @property
    def is_connected(self) -> bool:
        return self.connected_channel is not None

    @property
    def is_receiving(self) -> bool:
        return self.receiving

    async def connect(self, channel_id: int) -> None:
        self.connected_channel = channel_id

    async def disconnect(self) -> None:
        self.receiving = False
        self.connected_channel = None

    async def start_receive(self) -> None:
        if self.connected_channel is None:
            raise RuntimeError("Discord voice receive requested while disconnected.")
        self.receiving = True

    async def stop_receive(self) -> None:
        self.receiving = False

    async def play_pcm16(self, pcm16_mono: bytes, sample_rate: int) -> None:
        _ = (pcm16_mono, sample_rate)

    async def stop_playback(self) -> None:
        return None

    def set_packet_handler(self, handler: AudioPacketHandler) -> None:
        self._handler = handler


class SlashCommandSpec(Protocol):
    name: str
    description: str


PLANNED_COMMANDS: tuple[tuple[str, str], ...] = (
    ("join", "Join your current permitted voice channel."),
    ("leave", "Leave the voice channel."),
    ("activate", "Enable transcription with a visible announcement."),
    ("deactivate", "Disable transcription."),
    ("privacy", "Show privacy defaults and current consent state."),
    ("ignore-me", "Stop listening to your audio until you opt back in."),
    ("unignore-me", "Allow your audio to be processed again."),
    ("stop", "Stop current playback and clear queued speech."),
    ("ask", "Send a request when Discord response mode is manual."),
    ("clear-history", "Clear this channel's in-memory conversation history."),
    ("status", "Show mode, queue depth, and health."),
    ("voice-status", "Show private Discord voice connection and receive state."),
)
