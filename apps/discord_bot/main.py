"""DiscordTalk live Discord voice bot and offline configuration CLI."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _unknown_interaction(error: Exception) -> bool:
    return int(getattr(error, "code", 0) or 0) == 10062


class DiscordTalkInstanceLock:
    """Process-wide, per-guild lock that never stores credentials or configuration."""

    def __init__(self, guild_id: int, *, directory: Path | None = None) -> None:
        base = directory or Path(tempfile.gettempdir())
        self.path = base / f"discordtalk-guild-{guild_id}.lock"
        self._handle = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, PermissionError):
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
            self._handle = None


async def execute_interaction_command(
    interaction,
    operation: Callable[[], object],
    *,
    visible: bool = False,
    on_diagnostic: Callable[[str, dict[str, object]], None] | None = None,
) -> bool:
    """Acknowledge immediately, then safely deliver one command result."""
    acknowledged_here = False
    try:
        if not interaction.response.is_done():
            await interaction.response.defer(ephemeral=not visible, thinking=True)
            acknowledged_here = True
    except Exception as exc:  # noqa: BLE001 - Discord transport errors vary by response state
        event = "interaction_expired" if _unknown_interaction(exc) else "interaction_defer_error"
        if on_diagnostic is not None:
            on_diagnostic(event, {"error_type": type(exc).__name__})
        return False

    succeeded = True
    try:
        result = operation()
        if inspect.isawaitable(result):
            result = await result
        message = str(result)
        ephemeral = not visible
    except (PermissionError, ValueError, RuntimeError, LookupError) as exc:
        succeeded = False
        message = str(exc)
        ephemeral = True
    except Exception as exc:  # noqa: BLE001 - provider failures must not escape the command task
        succeeded = False
        if on_diagnostic is not None:
            on_diagnostic("command_error", {"error_type": type(exc).__name__})
        message = "DiscordTalk could not complete that command. Check the private host logs."
        ephemeral = True

    try:
        if acknowledged_here:
            await interaction.edit_original_response(content=message)
        else:
            await interaction.followup.send(message, ephemeral=ephemeral)
    except Exception as exc:  # noqa: BLE001 - Discord transport errors vary by response state
        event = "interaction_expired" if _unknown_interaction(exc) else "interaction_reply_error"
        if on_diagnostic is not None:
            on_diagnostic(event, {"error_type": type(exc).__name__})
        return False
    return succeeded


def discord_receive_healthy(
    gateway,
    *,
    receive_enabled: bool,
    listening_active: bool,
) -> bool:
    """Treat discord.py-owned transport reconnects as pending, not sink failures."""
    return bool(
        not receive_enabled
        or not listening_active
        or gateway.transport_reconnecting
        or (
            gateway.voice_client_connected
            and gateway.is_receiving
            and gateway.packet_router_alive
        )
    )


async def recover_discord_receive(
    gateway,
    *,
    session_channel_id: int | None,
    listening_active: bool,
    on_diagnostic: Callable[[str, dict[str, object]], None] | None = None,
) -> str:
    """Recover only the receive sink; discord.py exclusively owns voice transport reconnects."""
    if session_channel_id is None or not listening_active:
        return "inactive"
    if gateway.transport_reconnecting:
        if on_diagnostic is not None:
            on_diagnostic(
                "voice_reconnect_delegated",
                {
                    "reconnect_owner": gateway.reconnect_owner,
                    "reconnect_attempt": gateway.reconnect_attempt,
                    "voice_ws_state": gateway.voice_ws_state,
                    "last_close_code": gateway.last_close_code,
                },
            )
        return "delegated"
    if not gateway.voice_client_connected:
        if on_diagnostic is not None:
            on_diagnostic(
                "receive_recovery_waiting_for_transport",
                {
                    "reconnect_owner": gateway.reconnect_owner,
                    "voice_ws_state": gateway.voice_ws_state,
                    "last_close_code": gateway.last_close_code,
                },
            )
        return "waiting"
    await gateway.restart_receive()
    return "restarted"


def _configuration(settings, guild_override: int | None = None) -> tuple[int | None, list[str]]:
    errors: list[str] = []
    guild_invalid = False
    try:
        guild_id = guild_override or settings.configured_discord_guild_id
    except ValueError:
        guild_id = None
        guild_invalid = True
        errors.append("DISCORDTALK_DISCORD_GUILD_ID must be an integer.")
    if guild_id is None and not guild_invalid:
        errors.append("DISCORDTALK_DISCORD_GUILD_ID is required for private-server mode.")
    try:
        _channels = settings.discord_allowed_channel_ids
    except ValueError:
        errors.append("DISCORDTALK_DISCORD_ALLOWED_CHANNEL_IDS must be comma-separated integers.")
    try:
        _transcript_channel_id = settings.discord_transcript_channel_id
    except ValueError:
        errors.append("DISCORDTALK_DISCORD_TRANSCRIPT_CHANNEL_ID must be an integer.")
    if settings.effective_discord_transcript_mode not in {"off", "smart", "all"}:
        errors.append("DISCORD_TRANSCRIPT_MODE must be off, smart, or all.")
    if settings.discord_transcript_display.strip().lower() not in {"messages", "rolling"}:
        errors.append("DISCORD_TRANSCRIPT_DISPLAY must be messages or rolling.")
    if settings.voice_crypto_error_threshold < 2:
        errors.append("VOICE_CRYPTO_ERROR_THRESHOLD must be at least 2.")
    if settings.voice_recovery_cooldown_seconds < 1:
        errors.append("VOICE_RECOVERY_COOLDOWN_SECONDS must be at least 1.")
    if settings.discordtalk_llm_reasoning_effort.strip().lower() not in {
        "",
        "none",
        "low",
        "medium",
        "high",
    }:
        errors.append(
            "DISCORDTALK_LLM_REASONING_EFFORT must be empty, none, low, medium, or high."
        )
    if settings.discordtalk_discord_max_concurrent_turns < 1:
        errors.append("DISCORDTALK_DISCORD_MAX_CONCURRENT_TURNS must be at least 1.")
    if settings.discordtalk_discord_turn_queue_size < 1:
        errors.append("DISCORDTALK_DISCORD_TURN_QUEUE_SIZE must be at least 1.")
    if settings.discordtalk_discord_packet_queue_size < 1:
        errors.append("DISCORDTALK_DISCORD_PACKET_QUEUE_SIZE must be at least 1.")
    return guild_id, errors


def print_configuration(settings, *, guild_id: int | None, errors: list[str]) -> None:
    from discordtalk.adapters.discord.adapter import PLANNED_COMMANDS

    print("DiscordTalk Discord voice configuration")
    print(f"  token_configured={bool(settings.discord_token)} (value never displayed)")
    print(f"  guild_id={guild_id or '(not configured)'}")
    try:
        channels = settings.discord_allowed_channel_ids
    except ValueError:
        channels = "(invalid)"
    print(f"  allowed_channel_ids={channels}")
    allowlisting = bool(channels) if isinstance(channels, list) else "(invalid)"
    print(f"  channel_allowlisting={allowlisting}")
    print(f"  receive_enabled={settings.discordtalk_discord_receive_enabled}")
    print(f"  auto_reconnect={settings.discordtalk_discord_auto_reconnect}")
    print(f"  response_mode={settings.discordtalk_discord_response_mode.value}")
    print(f"  announce_listening={settings.discordtalk_discord_announce_listening}")
    print(f"  transcript_mode={settings.effective_discord_transcript_mode}")
    print(f"  transcript_display={settings.discord_transcript_display}")
    print(f"  post_ai_responses={settings.discord_post_ai_responses}")
    try:
        transcript_channel = settings.discord_transcript_channel_id
    except ValueError:
        transcript_channel = "(invalid)"
    print(f"  transcript_channel_id={transcript_channel or '(activation channel)'}")
    print(
        "  queues="
        f"packets:{settings.discordtalk_discord_packet_queue_size}, "
        f"turns:{settings.discordtalk_discord_turn_queue_size}, "
        f"workers:{settings.discordtalk_discord_max_concurrent_turns}, "
        f"playback:{settings.discordtalk_tts_queue_size}"
    )
    print(f"  asr={settings.discordtalk_asr_provider}/{settings.discordtalk_asr_model}")
    print(f"  llm={settings.discordtalk_llm_provider}/{settings.discordtalk_llm_model}")
    print(
        f"  tts={settings.discordtalk_tts_provider} "
        f"enabled={settings.discordtalk_tts_enabled} voice={settings.discordtalk_tts_voice}"
    )
    print(
        "  privacy=memory-only audio; no local transcript files; "
        "Discord transcript messages follow server retention"
    )
    print("  slash_commands=" + ",".join(f"/{name}" for name, _description in PLANNED_COMMANDS))
    if errors:
        for error in errors:
            print(f"  [ERROR] {error}")
    else:
        print("  configuration=valid")


def build_discord_stack(
    client,
    settings,
    *,
    guild_id: int | None,
    debug_transcripts: bool = False,
    transcript_publisher=None,
):
    from discordtalk.adapters.discord import (
        ConversationalTurnManager,
        DiscordAdapter,
        DiscordCommandService,
        DiscordPyVoiceGateway,
        DiscordVoiceSession,
        PerUserAudioRouter,
    )
    from discordtalk.adapters.discord.runtime import privacy_safe_log
    from discordtalk.core.config import load_persona, load_system_prompt
    from discordtalk.core.conversation import ConversationSession, ResponsePolicy
    from discordtalk.core.privacy import ConsentState, PrivacyPolicy, SelfHearingGuard
    from discordtalk.providers.asr import ASRConfig, create_asr
    from discordtalk.providers.llm import LLMConfig, create_llm
    from discordtalk.providers.tts import TTSConfig, create_tts
    from discordtalk.providers.vad import VADConfig, create_vad_factory

    persona = load_persona(settings.discordtalk_persona_path)
    system_prompt = load_system_prompt(
        settings.discordtalk_persona_path, settings.discordtalk_prompts_path
    )
    asr_config = ASRConfig(
        model=settings.discordtalk_asr_model,
        device=settings.discordtalk_asr_device,
        compute_type=settings.discordtalk_asr_compute_type,
        language=settings.discordtalk_asr_language,
        sample_rate=settings.discordtalk_asr_sample_rate,
    )
    vad_config = VADConfig(
        sample_rate=settings.discordtalk_asr_sample_rate,
        silence_ms=settings.discordtalk_vad_silence_ms,
        speech_pad_ms=settings.discordtalk_vad_speech_pad_ms,
        threshold=settings.discordtalk_vad_threshold,
        min_speech_ms=settings.discordtalk_vad_min_speech_ms,
    )
    llm_config = LLMConfig(
        base_url=settings.discordtalk_llm_base_url,
        model=settings.discordtalk_llm_model,
        api_key=settings.discordtalk_llm_api_key,
        timeout_seconds=settings.discordtalk_llm_timeout_seconds,
        temperature=settings.discordtalk_llm_temperature,
        max_tokens=settings.discordtalk_llm_max_tokens,
        system_prompt=system_prompt,
        reasoning_effort=settings.discordtalk_llm_reasoning_effort,
    )
    selected_tts = settings.discordtalk_tts_provider if settings.discordtalk_tts_enabled else "disabled"
    tts_config = TTSConfig(
        voice=settings.discordtalk_tts_voice,
        speed=settings.discordtalk_tts_speed,
        sample_rate=settings.discordtalk_tts_sample_rate,
        device=settings.discordtalk_tts_device,
        model="hexgrad/Kokoro-82M",
    )
    guard = SelfHearingGuard()
    gateway = DiscordPyVoiceGateway(
        client,
        receive_enabled=settings.discordtalk_discord_receive_enabled,
        crypto_error_threshold=settings.voice_crypto_error_threshold,
        recovery_cooldown_seconds=settings.voice_recovery_cooldown_seconds,
        on_diagnostic=privacy_safe_log,
    )
    adapter = DiscordAdapter(
        gateway,
        consent=ConsentState(
            transcription_active=False,
            assistant_name=settings.discordtalk_assistant_name,
        ),
        self_guard=guard,
        allowed_channel_ids=settings.discord_allowed_channel_ids,
        on_diagnostic=privacy_safe_log,
    )
    router = PerUserAudioRouter(
        vad_factory=create_vad_factory(settings.discordtalk_vad_provider, vad_config),
        output_sample_rate=settings.discordtalk_asr_sample_rate,
        max_utterance_s=settings.discordtalk_max_utterance_s,
        min_speech_ms=settings.discordtalk_vad_min_speech_ms,
        on_diagnostic=privacy_safe_log,
    )
    session = DiscordVoiceSession(
        adapter=adapter,
        router=router,
        asr=create_asr(settings.discordtalk_asr_provider, asr_config),
        llm=create_llm(settings.discordtalk_llm_provider, llm_config),
        tts=create_tts(selected_tts, tts_config),
        policy=ResponsePolicy(
            mode=settings.discordtalk_discord_response_mode,
            wake_names=settings.wake_names or list(persona.get("wake_names", ["Avalin"])),
        ),
        privacy=PrivacyPolicy(
            store_raw_audio=False,
            store_transcripts=False,
            delete_buffers_after_asr=True,
            ignore_self_audio=True,
            require_activation_announcement=True,
            auto_activate=False,
            allowed_channel_ids=settings.discord_allowed_channel_ids,
        ),
        conversation=ConversationSession(
            system_prompt=system_prompt,
            max_messages=settings.discordtalk_llm_history_max_messages,
        ),
        tts_enabled=settings.discordtalk_tts_enabled,
        max_concurrent_turns=settings.discordtalk_discord_max_concurrent_turns,
        packet_queue_size=settings.discordtalk_discord_packet_queue_size,
        turn_queue_size=settings.discordtalk_discord_turn_queue_size,
        playback_queue_size=settings.discordtalk_tts_queue_size,
        debug_transcripts=debug_transcripts,
        post_transcripts=settings.discordtalk_discord_post_transcripts,
        transcript_mode=settings.effective_discord_transcript_mode,
        post_ai_responses=settings.discord_post_ai_responses,
        transcript_publisher=transcript_publisher,
        turn_manager=ConversationalTurnManager(
            wake_names=settings.wake_names or list(persona.get("wake_names", ["Avalin"])),
            active_seconds=settings.avalin_active_conversation_seconds,
            require_name_for_new_conversation=(
                settings.avalin_require_name_for_new_conversation
            ),
        ),
    )
    commands = DiscordCommandService(
        adapter=adapter,
        session=session,
        guild_id=guild_id,
        announce_listening=settings.discordtalk_discord_announce_listening,
        assistant_name=settings.discordtalk_assistant_name,
        on_diagnostic=privacy_safe_log,
    )
    return gateway, adapter, session, commands


async def run_live(
    settings,
    *,
    guild_id: int | None,
    sync_commands: bool,
    debug_transcripts: bool = False,
) -> int:
    from discordtalk.adapters.discord import (
        CommandContext,
        DiscordTranscriptPublisher,
        ReceiveWatchdog,
        TranscriptDisplay,
        check_discord_imports,
    )
    from discordtalk.adapters.discord.runtime import privacy_safe_log

    discord, _voice_recv = check_discord_imports()
    intents = discord.Intents.none()
    intents.guilds = True
    intents.voice_states = True
    client = discord.Client(intents=intents)
    tree = discord.app_commands.CommandTree(client)
    transcript_publisher = None
    if (
        settings.effective_discord_transcript_mode != "off"
        or settings.discord_post_ai_responses
    ):
        transcript_publisher = DiscordTranscriptPublisher(
            client=client,
            guild_id=guild_id,
            assistant_name=settings.discordtalk_assistant_name,
            configured_channel_id=settings.discord_transcript_channel_id,
            display=TranscriptDisplay(settings.discord_transcript_display.lower()),
        )
    gateway, adapter, session, commands = build_discord_stack(
        client,
        settings,
        guild_id=guild_id,
        debug_transcripts=debug_transcripts,
        transcript_publisher=transcript_publisher,
    )
    guild_scope = discord.Object(id=guild_id) if guild_id is not None else None

    def context(interaction) -> CommandContext:
        voice = getattr(interaction.user, "voice", None)
        channel = getattr(voice, "channel", None)
        return CommandContext(
            user_id=int(interaction.user.id),
            guild_id=int(interaction.guild_id) if interaction.guild_id is not None else None,
            voice_channel_id=int(channel.id) if channel is not None else None,
        )

    async def respond(interaction, operation, *, visible: bool = False) -> bool:
        return await execute_interaction_command(
            interaction,
            operation,
            visible=visible,
            on_diagnostic=privacy_safe_log,
        )

    def remember_text_channel(interaction) -> None:
        if transcript_publisher is None:
            return
        channel_id = getattr(interaction, "channel_id", None)
        transcript_publisher.set_fallback_channel_id(
            int(channel_id) if channel_id is not None else None
        )

    async def recover_receive() -> None:
        await recover_discord_receive(
            gateway,
            session_channel_id=commands.current_channel_id,
            listening_active=adapter.consent.transcription_active,
            on_diagnostic=privacy_safe_log,
        )

    watchdog = ReceiveWatchdog(
        is_healthy=lambda: discord_receive_healthy(
            gateway,
            receive_enabled=settings.discordtalk_discord_receive_enabled,
            listening_active=adapter.consent.transcription_active,
        ),
        recover=recover_receive,
        interval_s=max(1.0, settings.discordtalk_discord_watchdog_timeout_seconds / 2),
        on_diagnostic=privacy_safe_log,
    )

    @tree.command(
        name="join",
        description="Join your current permitted voice channel.",
        guild=guild_scope,
    )
    async def join(interaction):
        ctx = context(interaction)
        moving = (
            commands.current_channel_id is not None
            and ctx.voice_channel_id is not None
            and commands.current_channel_id != ctx.voice_channel_id
        )
        if moving:
            await watchdog.stop()
        joined = await respond(
            interaction, lambda: commands.join(ctx), visible=True
        )
        if (
            not joined
            and adapter.consent.transcription_active
            and settings.discordtalk_discord_auto_reconnect
        ):
            watchdog.start()
        if joined and commands.current_channel_id:
            remember_text_channel(interaction)
            privacy_safe_log(
                "channel_joined",
                {"guild_id": ctx.guild_id, "channel_id": commands.current_channel_id},
            )

    @tree.command(name="leave", description="Leave voice and clear session memory.", guild=guild_scope)
    async def leave(interaction):
        ctx = context(interaction)

        async def leave_authorized() -> str:
            commands.authorize_same_channel(ctx)
            await watchdog.stop()
            return await commands.leave(ctx)

        left = await respond(
            interaction, leave_authorized, visible=True
        )
        if left:
            if transcript_publisher is not None:
                transcript_publisher.clear_fallback_channel_id()
            privacy_safe_log(
                "channel_left", {"guild_id": ctx.guild_id, "channel_id": ctx.voice_channel_id}
            )

    @tree.command(name="activate", description="Announce and enable voice transcription.", guild=guild_scope)
    async def activate(interaction):
        ctx = context(interaction)
        previous_text_channel_id = (
            transcript_publisher.fallback_channel_id
            if transcript_publisher is not None
            else None
        )
        remember_text_channel(interaction)
        activated = await respond(interaction, lambda: commands.activate(ctx), visible=True)
        if not activated and transcript_publisher is not None:
            transcript_publisher.set_fallback_channel_id(previous_text_channel_id)
        if activated:
            if settings.discordtalk_discord_auto_reconnect:
                watchdog.start()
            privacy_safe_log(
                "listening_activated",
                {"guild_id": ctx.guild_id, "channel_id": ctx.voice_channel_id},
            )

    @tree.command(name="deactivate", description="Disable voice transcription.", guild=guild_scope)
    async def deactivate(interaction):
        ctx = context(interaction)

        async def deactivate_authorized() -> str:
            commands.authorize_same_channel(ctx)
            await watchdog.stop()
            return await commands.deactivate(ctx)

        if await respond(interaction, deactivate_authorized, visible=True):
            privacy_safe_log(
                "listening_deactivated",
                {"guild_id": ctx.guild_id, "channel_id": ctx.voice_channel_id},
            )

    @tree.command(name="status", description="Show DiscordTalk session and queue status.", guild=guild_scope)
    async def status(interaction):
        await respond(interaction, lambda: commands.status(context(interaction)))

    @tree.command(
        name="voice-status",
        description="Privately show Discord voice and receive state.",
        guild=guild_scope,
    )
    async def voice_status(interaction):
        await respond(interaction, lambda: commands.voice_status(context(interaction)))

    @tree.command(name="privacy", description="Show active privacy and consent controls.", guild=guild_scope)
    async def privacy(interaction):
        await respond(interaction, lambda: commands.privacy(context(interaction)), visible=True)

    @tree.command(name="ignore-me", description="Ignore your voice before buffering.", guild=guild_scope)
    async def ignore_me(interaction):
        await respond(interaction, lambda: commands.ignore_me(context(interaction)))

    @tree.command(name="unignore-me", description="Allow your voice to be processed again.", guild=guild_scope)
    async def unignore_me(interaction):
        await respond(interaction, lambda: commands.unignore_me(context(interaction)))

    @tree.command(name="stop", description="Stop current and queued assistant speech.", guild=guild_scope)
    async def stop(interaction):
        await respond(interaction, lambda: commands.stop(context(interaction)), visible=True)

    @tree.command(
        name="ask",
        description="Send a typed request and speak the reply in Discord voice.",
        guild=guild_scope,
    )
    async def ask(interaction, prompt: str):
        await respond(
            interaction,
            lambda: commands.ask(context(interaction), prompt),
            visible=True,
        )

    @tree.command(name="clear-history", description="Clear this channel's in-memory chat history.", guild=guild_scope)
    async def clear_history(interaction):
        await respond(interaction, lambda: commands.clear_history(context(interaction)))

    @client.event
    async def on_voice_state_update(member, before, after) -> None:
        current = commands.current_channel_id
        if current is None:
            return
        before_id = int(before.channel.id) if before.channel is not None else None
        after_id = int(after.channel.id) if after.channel is not None else None
        if int(member.id) != adapter.self_guard.bot_user_id:
            if before_id == current and after_id != current:
                await asyncio.to_thread(session.router.drop_user, int(member.id))
            return
        if after_id is not None and after_id == commands.transition_channel_id:
            gateway.note_channel_moved(after_id)
            return
        if after_id is not None and after_id != current:
            if adapter.channel_allowed(after_id):
                await watchdog.stop()
                adapter.consent.deactivate(announce=False)
                await adapter.stop_receive()
                await session.close()
                gateway.note_channel_moved(after_id)
                try:
                    await session.start()
                except Exception as exc:  # noqa: BLE001 - leave safely after failed reset
                    privacy_safe_log("bot_move_reset_failed", {"error_type": type(exc).__name__})
                    await adapter.leave()
                    commands.synchronize_session_channel(None)
                else:
                    commands.synchronize_session_channel(after_id)
                    privacy_safe_log(
                        "bot_moved", {"from_channel": current, "to_channel": after_id}
                    )
            else:
                privacy_safe_log("bot_moved_disallowed", {"channel_id": after_id})
                await watchdog.stop()
                await commands.leave_internal()
        elif after_id is None:
            privacy_safe_log("voice_disconnected", {"channel_id": current})
            if not settings.discordtalk_discord_auto_reconnect:
                await watchdog.stop()
                await session.close()
                commands.synchronize_session_channel(None)

    @client.event
    async def on_ready() -> None:
        adapter.self_guard.bot_user_id = int(client.user.id)
        print(f"DiscordTalk connected as {client.user} (token remains redacted).")
        if sync_commands:
            synced = await tree.sync(guild=guild_scope)
            scope = f"guild {guild_id}" if guild_scope else "global"
            print(f"Synced {len(synced)} ready-for-use command(s) to {scope}.")
            await client.close()

    try:
        await client.start(settings.discord_token, reconnect=settings.discordtalk_discord_auto_reconnect)
    except KeyboardInterrupt:
        pass
    finally:
        await watchdog.stop()
        if commands.current_channel_id is not None:
            await commands.leave_internal()
        else:
            await session.close()
        if not client.is_closed():
            await client.close()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DiscordTalk Discord voice bot")
    parser.add_argument("--dry-run", action="store_true", help="Validate without connecting")
    parser.add_argument("--check-config", action="store_true", help="Strict config validation")
    parser.add_argument("--sync-commands", action="store_true", help="Connect only to sync slash commands")
    parser.add_argument("--guild-id", type=int, default=None, help="Override guild for command scope")
    parser.add_argument("--verbose", action="store_true", help="Enable privacy-safe operational logs")
    parser.add_argument(
        "--voice-debug",
        action="store_true",
        help="Enable privacy-safe receive/VAD/queue diagnostics without transcript contents",
    )
    parser.add_argument(
        "--debug-transcripts",
        action="store_true",
        help="Temporarily include transcript text in private host logs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from discordtalk.adapters.discord import configure_voice_library_logging
    from discordtalk.core.config import get_settings

    args = _build_parser().parse_args(argv)
    settings = get_settings()
    configured_level = getattr(
        logging,
        settings.log_level.strip().upper(),
        logging.INFO,
    )
    logging.basicConfig(
        level=(
            logging.DEBUG
            if args.verbose or args.voice_debug or args.debug_transcripts
            or settings.discord_voice_debug
            else configured_level
        )
    )
    configure_voice_library_logging()
    if args.voice_debug or settings.discord_voice_debug:
        print("Discord voice diagnostics enabled (audio, transcripts, prompts, and token hidden).")
    if args.debug_transcripts:
        print("WARNING: transcript debug logging is enabled; do not share the host logs.")
    guild_id, errors = _configuration(settings, args.guild_id)
    if args.dry_run or args.check_config:
        print_configuration(settings, guild_id=guild_id, errors=errors)
        if args.check_config and not settings.discord_token:
            print("  [ERROR] DISCORDTALK_DISCORD_TOKEN is not configured.")
            return 2
        return 2 if errors else 0
    if errors:
        print_configuration(settings, guild_id=guild_id, errors=errors)
        return 2
    if not settings.discord_token:
        print("Configuration error: DISCORDTALK_DISCORD_TOKEN is required.", file=sys.stderr)
        return 2
    instance_lock = DiscordTalkInstanceLock(int(guild_id or 0))
    if not instance_lock.acquire():
        print(
            "DiscordTalk is already running for this server. Stop the existing bot process first.",
            file=sys.stderr,
        )
        return 3
    try:
        return asyncio.run(
            run_live(
                settings,
                guild_id=guild_id,
                sync_commands=args.sync_commands,
                debug_transcripts=args.debug_transcripts,
            )
        )
    except KeyboardInterrupt:
        print("\nDiscordTalk stopped; voice buffers and history cleared.")
        return 0
    finally:
        instance_lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
