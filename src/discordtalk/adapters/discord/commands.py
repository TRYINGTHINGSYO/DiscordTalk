"""Discord command authorization and voice-session lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from discordtalk.adapters.discord.adapter import DiscordAdapter
from discordtalk.adapters.discord.runtime import DiscordVoiceSession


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
        assistant_name: str = "Avalin",
        on_diagnostic: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.adapter = adapter
        self.session = session
        self.guild_id = guild_id
        self.announce_listening = announce_listening
        self.assistant_name = assistant_name.strip() or "Assistant"
        self.on_diagnostic = on_diagnostic
        self._session_channel_id: int | None = None
        self._transition_channel_id: int | None = None
        self._operation_lock = asyncio.Lock()

    @property
    def current_channel_id(self) -> int | None:
        return self._session_channel_id

    def synchronize_session_channel(self, channel_id: int | None) -> None:
        """Synchronize command state only after the voice session transition completes."""
        self._session_channel_id = channel_id

    @property
    def transition_channel_id(self) -> int | None:
        return self._transition_channel_id

    def authorize_guild(self, context: CommandContext) -> None:
        if context.guild_id is None:
            raise PermissionError("DiscordTalk commands can only be used in a server.")
        if self.guild_id is not None and context.guild_id != self.guild_id:
            raise PermissionError("This server is not allowed.")

    def authorize_same_channel(self, context: CommandContext) -> None:
        self.authorize_guild(context)
        session_channel = self._session_channel_id
        gateway = self.adapter.gateway
        if session_channel is None:
            raise RuntimeError(f"{self.assistant_name} is not connected to a voice channel.")
        if not gateway.voice_client_connected:
            raise RuntimeError(
                f"{self.assistant_name}'s Discord voice client is not connected."
            )
        if gateway.connected_channel_id != session_channel:
            raise RuntimeError("Discord voice session state is not synchronized. Run `/join` again.")
        if context.voice_channel_id != session_channel:
            raise PermissionError(
                f"Join {self.assistant_name}'s voice channel to use this command."
            )

    async def join(self, context: CommandContext) -> str:
        async with self._operation_lock:
            return await self._join(context)

    async def _join(self, context: CommandContext) -> str:
        try:
            self.authorize_guild(context)
        except PermissionError:
            self._log_join_authorization(context, "wrong_guild")
            raise
        channel_id = context.voice_channel_id
        if channel_id is None:
            self._log_join_authorization(context, "caller_not_in_voice")
            raise ValueError("Join a voice channel first.")
        if not self.adapter.channel_allowed(channel_id):
            self._log_join_authorization(context, "channel_not_allowed")
            raise PermissionError("That voice channel is not in the DiscordTalk allowlist.")
        self._log_join_authorization(context, "allowed")
        if (
            self._session_channel_id == channel_id
            and self.adapter.gateway.voice_client_connected
            and self.adapter.gateway.connected_channel_id == channel_id
        ):
            return "Already connected to your voice channel."
        if self._session_channel_id is not None:
            await self._move(channel_id)
            return "Moved to your voice channel. Listening remains off until `/activate`."
        await self.adapter.join(channel_id)
        try:
            self._confirm_gateway_connection(channel_id)
            await self.session.start()
        except Exception:
            await self.adapter.leave()
            raise
        self.synchronize_session_channel(channel_id)
        return "Joined the voice channel. Listening remains off until `/activate`."

    def _confirm_gateway_connection(self, channel_id: int) -> None:
        gateway = self.adapter.gateway
        if not gateway.voice_client_connected or gateway.connected_channel_id != channel_id:
            raise RuntimeError("Discord voice client did not connect to the requested channel.")

    def _log_join_authorization(self, context: CommandContext, result: str) -> None:
        if self.on_diagnostic is None:
            return
        self.on_diagnostic(
            "join_authorization",
            {
                "guild_id": context.guild_id,
                "voice_channel_id": context.voice_channel_id,
                "channel_allowlist_enabled": self.adapter.channel_allowlist_enabled,
                "result": result,
            },
        )

    async def _move(self, channel_id: int) -> None:
        self.adapter.consent.deactivate(announce=False)
        await self.adapter.stop_receive()
        await self.session.close()
        self._transition_channel_id = channel_id
        try:
            await self.adapter.join(channel_id)
            self._confirm_gateway_connection(channel_id)
            await self.session.start()
        except Exception:
            await self.adapter.leave()
            self.synchronize_session_channel(None)
            raise
        finally:
            self._transition_channel_id = None
        self.synchronize_session_channel(channel_id)

    async def leave_internal(self) -> None:
        async with self._operation_lock:
            await self._leave_internal()

    async def _leave_internal(self) -> None:
        self.adapter.consent.deactivate(announce=False)
        await self.adapter.stop_receive()
        await self.session.close()
        await self.adapter.leave()
        self.synchronize_session_channel(None)

    async def leave(self, context: CommandContext) -> str:
        async with self._operation_lock:
            self.authorize_same_channel(context)
            await self._leave_internal()
            return "Left voice. Audio buffers and channel conversation history were cleared."

    async def activate(self, context: CommandContext) -> str:
        async with self._operation_lock:
            self.authorize_same_channel(context)
            message = self.adapter.consent.activate(
                announce=self.announce_listening,
                channel_id=self._session_channel_id,
            )
            try:
                await self.adapter.start_receive()
            except Exception:
                self.adapter.consent.deactivate(announce=False)
                raise
            return message or "Listening is active."

    async def deactivate(self, context: CommandContext) -> str:
        async with self._operation_lock:
            self.authorize_same_channel(context)
            message = self.adapter.consent.deactivate(announce=self.announce_listening)
            await self.adapter.stop_receive()
            await self.session.clear_audio_buffers()
            return message or "Listening is inactive."

    def privacy(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        state = "active" if self.adapter.consent.transcription_active else "inactive"
        transcript_notice = (
            f" Discord transcript mode is `{self.session.transcript_mode.value}`; posted messages "
            "follow that server's retention policy."
            if self.session.post_transcripts
            else " Final transcript posting to Discord is disabled."
        )
        return (
            f"Listening is **{state}**. Raw audio and local transcript files are not stored. "
            "Audio buffers are memory-only and cleared after ASR."
            f"{transcript_notice} Use `/ignore-me`, `/deactivate`, or `/leave` at any time."
        )

    async def ignore_me(self, context: CommandContext) -> str:
        async with self._operation_lock:
            self.authorize_guild(context)
            await self.session.ignore_user(context.user_id)
            return "Your voice packets will be ignored before buffering until `/unignore-me`."

    def unignore_me(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        self.session.unignore_user(context.user_id)
        return "Your voice packets may be processed again while listening is active."

    async def stop(self, context: CommandContext) -> str:
        async with self._operation_lock:
            self.authorize_same_channel(context)
            await self.session.stop_playback()
            return "Stopped current speech and cleared queued playback."

    async def ask(self, context: CommandContext, prompt: str) -> str:
        async with self._operation_lock:
            self.authorize_same_channel(context)
            await self.session.manual_request(prompt)
            return "Typed request completed through Discord voice playback."

    async def clear_history(self, context: CommandContext) -> str:
        async with self._operation_lock:
            self.authorize_same_channel(context)
            await self.session.clear_history()
            return "This voice channel's in-memory conversation history was cleared."

    def status(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        status = self.session.status
        listening = "active" if self.adapter.consent.transcription_active else "inactive"
        channel = self._session_channel_id or "not connected"
        return (
            f"channel={channel}; listening={listening}; "
            f"packet_queue={status.packet_depth}/{status.packet_capacity}; "
            f"turn_queue={status.turn_depth}/{status.turn_capacity}; "
            f"playback_queue={status.playback_depth}; dropped_turns={status.dropped_turns}; "
            f"dropped_packets={status.dropped_packets}; processed_turns={status.processed_turns}"
        )

    def voice_status(self, context: CommandContext) -> str:
        self.authorize_guild(context)
        status = self.session.status
        gateway = self.adapter.gateway
        speaker_packets = sum(self.session.router.speaker_packet_counts.values())
        return (
            f"connected={'yes' if gateway.is_connected else 'no'}; "
            f"voice_client_connected={'yes' if gateway.voice_client_connected else 'no'}; "
            f"active_guild={gateway.connected_guild_id or self.guild_id or 'unknown'}; "
            f"active_voice_channel={gateway.connected_channel_id or 'none'}; "
            f"session_channel={self._session_channel_id or 'none'}; "
            f"listening_active={'yes' if self.adapter.consent.transcription_active else 'no'}; "
            f"receive_sink_active={'yes' if gateway.is_receiving else 'no'}; "
            f"packet_router_alive={'yes' if gateway.packet_router_alive else 'no'}; "
            f"voice_client_instance_count={gateway.voice_client_instance_count}; "
            f"voice_ws_state={gateway.voice_ws_state}; "
            f"voice_session_generation={gateway.voice_session_generation}; "
            f"reconnect_owner={gateway.reconnect_owner}; "
            f"reconnect_attempt={gateway.reconnect_attempt}; "
            f"last_close_code={gateway.last_close_code or 'none'}; "
            f"dave_session_ready={'yes' if gateway.dave_session_ready else 'no'}; "
            f"receive_sink_generation={gateway.receive_sink_generation}; "
            f"tracked_speakers={len(self.session.router.active_user_ids)}; "
            f"packets={gateway.packet_count}; speaker_packets={speaker_packets}; "
            f"packets_dropped={gateway.dropped_packet_count}; "
            f"opus_decode_errors={gateway.decode_error_count}; "
            f"crypto_errors={getattr(gateway, 'crypto_error_count', 0)}; "
            f"finalized_turns={self.session.router.finalized_turn_count}; "
            f"conversation_timeline={len(self.session.turn_manager.timeline)}; "
            f"silero_model_load_count={self.session.router.silero_model_load_count}; "
            f"packet_queue={status.packet_depth}/{status.packet_capacity}; "
            f"asr_queue={status.turn_depth}/{status.turn_capacity}; "
            f"playback={'busy' if self.session.playback.is_busy else 'idle'}"
        )
