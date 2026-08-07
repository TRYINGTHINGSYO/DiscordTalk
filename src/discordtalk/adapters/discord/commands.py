"""Discord command authorization and voice-session lifecycle."""

from __future__ import annotations

from dataclasses import dataclass

from discordtalk.adapters.discord.adapter import DiscordAdapter
from discordtalk.adapters.discord.runtime import DiscordVoiceSession
from discordtalk.core.config.settings import ResponseMode


@dataclass(frozen=True, slots=True)
class CommandContext:
    user_id: int
    guild_id: int | None
    voice_channel_id: int | None


class DiscordCommandService:
    """SDK-neutral slash-command operations, suitable for focused tests."""

    def __init__(
        self,
        *,
        adapter: DiscordAdapter,
        session: DiscordVoiceSession,
        guild_id: int | None = None,
        announce_listening: bool = True,
    ) -> None:
        self.adapter = adapter
        self.session = session
        self.guild_id = guild_id
        self.announce_listening = announce_listening
        self.current_channel_id: int | None = None

    def authorize_guild(self, context: CommandContext) -> None:
        if context.guild_id is None:
            raise PermissionError("DiscordTalk commands can only be used in a server.")
        if self.guild_id is not None and context.guild_id != self.guild_id:
            raise PermissionError("This server is not configured for DiscordTalk.")

    def authorize_same_channel(self, context: CommandContext) -> None:
        self.authorize_guild(context)
        if self.current_channel_id is None:
            raise RuntimeError("Avalin is not connected to a voice channel.")
        if context.voice_channel_id != self.current_channel_id:
            raise PermissionError("Join Avalin's voice channel to use this command.")

    async def join(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        channel_id = context.voice_channel_id
        if channel_id is None:
            raise ValueError("Join an allowlisted voice channel first.")
        if not self.adapter.channel_allowed(channel_id):
            raise PermissionError("That voice channel is not in the DiscordTalk allowlist.")
        if self.current_channel_id is not None and self.current_channel_id != channel_id:
            await self.leave_internal()
        await self.adapter.join(channel_id)
        try:
            await self.session.start()
        except Exception:
            await self.adapter.leave()
            raise
        self.current_channel_id = channel_id
        return "Joined the voice channel. Listening remains off until `/activate`."

    async def leave_internal(self) -> None:
        self.adapter.consent.deactivate(announce=False)
        await self.session.close()
        await self.adapter.leave()
        self.current_channel_id = None

    async def leave(self, context: CommandContext) -> str:
        self.authorize_same_channel(context)
        await self.leave_internal()
        return "Left voice. Audio buffers and channel conversation history were cleared."

    def activate(self, context: CommandContext) -> str:
        self.authorize_same_channel(context)
        message = self.adapter.consent.activate(
            announce=self.announce_listening,
            channel_id=self.current_channel_id,
        )
        return message or "Listening is active."

    async def deactivate(self, context: CommandContext) -> str:
        self.authorize_same_channel(context)
        message = self.adapter.consent.deactivate(announce=self.announce_listening)
        await self.session.clear_audio_buffers()
        return message or "Listening is inactive."

    def privacy(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        state = "active" if self.adapter.consent.transcription_active else "inactive"
        return (
            f"Listening is **{state}**. Raw audio and transcripts are not stored. "
            "Audio buffers are memory-only and cleared after ASR. Use `/ignore-me`, "
            "`/deactivate`, or `/leave` at any time."
        )

    async def ignore_me(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        await self.session.ignore_user(context.user_id)
        return "Your voice packets will be ignored before buffering until `/unignore-me`."

    def unignore_me(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        self.session.unignore_user(context.user_id)
        return "Your voice packets may be processed again while listening is active."

    async def stop(self, context: CommandContext) -> str:
        self.authorize_same_channel(context)
        await self.session.stop_playback()
        return "Stopped current speech and cleared queued playback."

    async def ask(self, context: CommandContext, prompt: str) -> str:
        self.authorize_same_channel(context)
        if self.session.policy.mode is not ResponseMode.MANUAL:
            raise RuntimeError(
                "`/ask` is available when DISCORDTALK_DISCORD_RESPONSE_MODE=manual."
            )
        await self.session.manual_request(prompt)
        return "Manual request completed."

    async def clear_history(self, context: CommandContext) -> str:
        self.authorize_same_channel(context)
        await self.session.clear_history()
        return "This voice channel's in-memory conversation history was cleared."

    def status(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        status = self.session.status
        listening = "active" if self.adapter.consent.transcription_active else "inactive"
        channel = self.current_channel_id or "not connected"
        return (
            f"channel={channel}; listening={listening}; "
            f"packet_queue={status.packet_depth}/{status.packet_capacity}; "
            f"turn_queue={status.turn_depth}/{status.turn_capacity}; "
            f"playback_queue={status.playback_depth}; dropped_turns={status.dropped_turns}; "
            f"dropped_packets={status.dropped_packets}; processed_turns={status.processed_turns}"
        )
