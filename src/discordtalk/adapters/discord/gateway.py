"""The only module coupled to discord.py and experimental discord-ext-voice-recv."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from time import monotonic

import numpy as np

from discordtalk.adapters.discord.adapter import (
    AudioPacketHandler,
    DiscordAudioPacket,
    DiscordVoiceGateway,
)
from discordtalk.adapters.discord.dave_compat import build_dave_voice_client_class
from discordtalk.voice.io import f32_to_pcm16_bytes, pcm16_bytes_to_f32, resample_linear


class DiscordDependencyError(RuntimeError):
    """Discord voice dependencies are absent or incompatible."""


def check_discord_imports() -> tuple[object, object]:
    try:
        import discord
        from discord.ext import voice_recv
    except (ImportError, AttributeError) as exc:
        raise DiscordDependencyError(
            'Discord voice requires: pip install -e ".[discord]"'
        ) from exc
    return discord, voice_recv


def pcm16_mono_to_discord(pcm16_mono: bytes, sample_rate: int) -> bytes:
    """Resample mono PCM16 to Discord AudioSource's 48 kHz stereo PCM format."""
    mono = pcm16_bytes_to_f32(pcm16_mono)
    pcm48 = resample_linear(mono, sample_rate, 48_000)
    stereo = np.repeat(pcm48[:, None], 2, axis=1).reshape(-1)
    return f32_to_pcm16_bytes(stereo)


class DiscordPyVoiceGateway(DiscordVoiceGateway):
    """discord.py gateway with voice-recv isolated behind the project interface."""

    def __init__(
        self,
        client: object,
        *,
        receive_enabled: bool = True,
        crypto_error_threshold: int = 10,
        recovery_cooldown_seconds: float = 5.0,
        on_diagnostic: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.client = client
        self.receive_enabled = receive_enabled
        self.crypto_error_threshold = max(2, crypto_error_threshold)
        self.recovery_cooldown_seconds = max(1.0, recovery_cooldown_seconds)
        self.on_diagnostic = on_diagnostic
        self._handler: AudioPacketHandler | None = None
        self._voice_client: object | None = None
        self._channel_id: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sink: object | None = None
        self._packets_by_user: dict[int, int] = {}
        self._packet_count = 0
        self._dropped_packet_count = 0
        self._decode_error_count = 0
        self._crypto_error_count = 0
        self._connect_lock = asyncio.Lock()
        self._receive_lock = asyncio.Lock()
        self._receive_requested = False
        self._receive_sink_generation = 0
        self._receive_refresh_task: asyncio.Task[None] | None = None
        self._crypto_recovery_task: asyncio.Task[None] | None = None
        self._last_crypto_recovery_at = 0.0
        self._intentional_disconnect = False
        self._connection_expected = False

    @property
    def connected_channel_id(self) -> int | None:
        return self._channel_id

    @property
    def connected_guild_id(self) -> int | None:
        client = self._voice_client
        channel = getattr(client, "channel", None)
        guild = getattr(channel, "guild", None)
        return int(guild.id) if guild is not None else None

    @property
    def is_listening(self) -> bool:
        client = self._voice_client
        return bool(client and getattr(client, "is_listening", lambda: False)())

    @property
    def is_receiving(self) -> bool:
        return self.is_listening

    @property
    def is_connected(self) -> bool:
        return self.voice_client_connected

    @property
    def voice_client_connected(self) -> bool:
        client = self._voice_client
        if client is None or not getattr(client, "is_connected", lambda: False)():
            return False
        connection = getattr(client, "_connection", None)
        ws = getattr(connection, "ws", None)
        socket = getattr(ws, "socket", None)
        return not bool(getattr(ws, "closed", False) or getattr(socket, "closed", False))

    @property
    def is_playing(self) -> bool:
        client = self._voice_client
        return bool(client and getattr(client, "is_playing", lambda: False)())

    @property
    def packet_router_alive(self) -> bool:
        client = self._voice_client
        reader = getattr(client, "_reader", None)
        router = getattr(reader, "packet_router", None)
        return bool(router is not None and getattr(router, "is_alive", lambda: False)())

    @property
    def packet_count(self) -> int:
        return self._packet_count

    @property
    def dropped_packet_count(self) -> int:
        return self._dropped_packet_count

    @property
    def decode_error_count(self) -> int:
        return self._decode_error_count

    @property
    def crypto_error_count(self) -> int:
        return self._crypto_error_count

    @property
    def voice_client_instance_count(self) -> int:
        clients = getattr(self.client, "voice_clients", None)
        if clients is None:
            return 1 if self._voice_client is not None else 0
        guild_id = self.connected_guild_id
        if guild_id is None:
            return sum(1 for client in clients if client is self._voice_client)
        return sum(
            1
            for client in clients
            if int(
                getattr(
                    getattr(client, "guild", None)
                    or getattr(getattr(client, "channel", None), "guild", None),
                    "id",
                    0,
                )
                or 0
            )
            == guild_id
        )

    @property
    def voice_ws_state(self) -> str:
        connection = getattr(self._voice_client, "_connection", None)
        ws = getattr(connection, "ws", None)
        socket = getattr(ws, "socket", None)
        if bool(getattr(ws, "closed", False) or getattr(socket, "closed", False)):
            return "closed"
        state = getattr(connection, "state", None)
        return str(getattr(state, "name", state or "disconnected"))

    @property
    def voice_session_generation(self) -> int:
        connection = getattr(self._voice_client, "_connection", None)
        return int(getattr(connection, "discordtalk_session_generation", 0) or 0)

    @property
    def reconnect_owner(self) -> str:
        return "discord.py" if self._connection_expected else "none"

    @property
    def reconnect_attempt(self) -> int:
        connection = getattr(self._voice_client, "_connection", None)
        return int(getattr(connection, "discordtalk_reconnect_attempt", 0) or 0)

    @property
    def last_close_code(self) -> int | None:
        connection = getattr(self._voice_client, "_connection", None)
        value = getattr(connection, "discordtalk_last_close_code", None)
        return int(value) if value is not None else None

    @property
    def dave_session_ready(self) -> bool:
        connection = getattr(self._voice_client, "_connection", None)
        session = getattr(connection, "dave_session", None)
        return bool(session is not None and getattr(session, "ready", False))

    @property
    def receive_sink_generation(self) -> int:
        return self._receive_sink_generation

    @property
    def transport_reconnecting(self) -> bool:
        if self._intentional_disconnect or not self._connection_expected:
            return False
        client = self._voice_client
        if client is None or self.voice_client_connected:
            return False
        connection = getattr(client, "_connection", None)
        runner = getattr(connection, "_runner", None)
        return bool(runner is not None and not runner.done())

    def _diagnostic(self, event: str, fields: dict[str, object]) -> None:
        enriched = dict(fields)
        if event == "rtp_packet_observed":
            self._packet_count += 1
            if self._packet_count != 1 and self._packet_count % 50:
                return
            event = "rtp_packet_progress"
            enriched["packet_count"] = self._packet_count
        elif event == "opus_decode_error":
            self._decode_error_count += 1
            self._dropped_packet_count += 1
            enriched["decode_error_count"] = self._decode_error_count
            enriched["dropped_packet_count"] = self._dropped_packet_count
        elif event == "dave_packet_discarded":
            self._dropped_packet_count += 1
            enriched["dropped_packet_count"] = self._dropped_packet_count
            if self._dropped_packet_count != 1 and self._dropped_packet_count % 10:
                return
        elif event == "voice_crypto_error":
            self._crypto_error_count += 1
            self._dropped_packet_count += 1
            enriched["crypto_error_count"] = self._crypto_error_count
            enriched["dropped_packet_count"] = self._dropped_packet_count
            if bool(enriched.get("threshold_reached")):
                self._request_crypto_recovery()
            elif self._crypto_error_count != 1 and self._crypto_error_count % 10:
                return
        if self.on_diagnostic is not None:
            self.on_diagnostic(event, enriched)

    def _request_crypto_recovery(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def schedule() -> None:
            task = self._crypto_recovery_task
            if task is not None and not task.done():
                return
            if monotonic() - self._last_crypto_recovery_at < self.recovery_cooldown_seconds:
                return
            self._crypto_recovery_task = loop.create_task(
                self._recover_receive_after_crypto_errors(),
                name="discordtalk-crypto-recovery",
            )

        loop.call_soon_threadsafe(schedule)

    async def _recover_receive_after_crypto_errors(self) -> None:
        self._last_crypto_recovery_at = monotonic()
        self._diagnostic(
            "voice_crypto_recovery_requested",
            {
                "crypto_error_count": self._crypto_error_count,
                "cooldown_seconds": self.recovery_cooldown_seconds,
                "reconnect_owner": self.reconnect_owner,
            },
        )
        await self.restart_receive()

    def note_channel_moved(self, channel_id: int) -> None:
        """Update cached state after an external Discord move event."""
        self._channel_id = channel_id

    def set_packet_handler(self, handler: AudioPacketHandler) -> None:
        self._handler = handler

    def _on_voice_ready(self, client: object, generation: int, resumed: bool) -> None:
        """Schedule receive replacement after discord.py finishes a fresh handshake."""
        if self._voice_client is not None and client is not self._voice_client:
            self._diagnostic(
                "stale_voice_client_ready_ignored",
                {
                    "voice_session_generation": generation,
                    "voice_client_instance_count": self.voice_client_instance_count,
                },
            )
            return
        if (
            generation <= 1
            or resumed
            or not self._receive_requested
            or self._intentional_disconnect
        ):
            return
        task = self._receive_refresh_task
        if task is not None and not task.done():
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        self._receive_refresh_task = loop.create_task(
            self._refresh_receive_after_reconnect(client, generation),
            name="discordtalk-receive-reattach",
        )

    async def _refresh_receive_after_reconnect(self, client: object, generation: int) -> None:
        await asyncio.sleep(0)
        async with self._receive_lock:
            if (
                client is not self._voice_client
                or self._intentional_disconnect
                or not self._receive_requested
                or not self.voice_client_connected
                or generation != self.voice_session_generation
            ):
                return
            await self._stop_receive_locked(clear_request=False)
            discord, voice_recv = check_discord_imports()
            self._start_listening(discord, voice_recv)
            self._diagnostic(
                "receive_sink_reattached",
                {
                    "voice_session_generation": generation,
                    "receive_sink_generation": self._receive_sink_generation,
                    "reconnect_owner": "discord.py",
                },
            )

    async def _wait_for_discord_reconnect(self, timeout: float = 30.0) -> bool:
        client = self._voice_client
        wait_until_connected = getattr(client, "wait_until_connected", None)
        if not callable(wait_until_connected):
            return False
        return bool(await asyncio.to_thread(wait_until_connected, timeout))

    def _registered_voice_clients_for_guild(self, guild_id: int) -> list[object]:
        clients = getattr(self.client, "voice_clients", [])
        return [
            client
            for client in clients
            if int(
                getattr(
                    getattr(client, "guild", None)
                    or getattr(getattr(client, "channel", None), "guild", None),
                    "id",
                    0,
                )
                or 0
            )
            == guild_id
        ]

    async def connect(self, channel_id: int) -> None:
        async with self._connect_lock:
            discord, voice_recv = check_discord_imports()
            channel = self.client.get_channel(channel_id)
            if channel is None or not isinstance(
                channel, (discord.VoiceChannel, discord.StageChannel)
            ):
                raise LookupError(f"Discord voice channel {channel_id} was not found.")
            self._loop = asyncio.get_running_loop()
            previous_channel_id = self._channel_id
            self._intentional_disconnect = False
            self._connection_expected = True

            if self.transport_reconnecting:
                self._diagnostic(
                    "voice_reconnect_delegated",
                    {
                        "reconnect_owner": "discord.py",
                        "reconnect_attempt": self.reconnect_attempt,
                        "voice_ws_state": self.voice_ws_state,
                    },
                )
                if not await self._wait_for_discord_reconnect():
                    raise RuntimeError(
                        "Discord voice is reconnecting. Wait for it to finish, then run `/join` again."
                    )

            if self._voice_client is not None and self._voice_client.is_connected():
                if previous_channel_id != channel_id:
                    await self._voice_client.move_to(channel)
            else:
                stale_client = self._voice_client
                if stale_client is not None:
                    await stale_client.disconnect(force=True)
                    self._clear_dave_state(stale_client)
                    self._voice_client = None
                registered = self._registered_voice_clients_for_guild(int(channel.guild.id))
                if registered:
                    raise RuntimeError(
                        "An existing Discord voice client is still registered for this server. "
                        "Wait for disconnect cleanup before joining again."
                    )
                self._voice_client = None
                factory_kwargs = {
                    "on_diagnostic": self._diagnostic,
                    "on_voice_ready": self._on_voice_ready,
                }
                if "crypto_error_threshold" in inspect.signature(
                    build_dave_voice_client_class
                ).parameters:
                    factory_kwargs["crypto_error_threshold"] = self.crypto_error_threshold
                receive_client = build_dave_voice_client_class(
                    discord,
                    voice_recv,
                    **factory_kwargs,
                )
                self._voice_client = await channel.connect(cls=receive_client)
            self._channel_id = channel_id
            self._packets_by_user.clear()
            if previous_channel_id != channel_id:
                self._packet_count = 0
                self._dropped_packet_count = 0
                self._decode_error_count = 0
                self._crypto_error_count = 0
            instance_count = self.voice_client_instance_count
            if instance_count != 1:
                raise RuntimeError(
                    f"Discord voice client invariant failed: expected 1 instance, found {instance_count}."
                )
            if self.on_diagnostic is not None:
                self.on_diagnostic(
                    "voice_connection_state",
                    {
                        "connected": True,
                        "guild_id": int(channel.guild.id),
                        "channel_id": channel_id,
                        "moved": previous_channel_id is not None
                        and previous_channel_id != channel_id,
                        "receive_active": self.is_receiving,
                        "voice_client_instance_count": instance_count,
                        "voice_ws_state": self.voice_ws_state,
                        "voice_session_generation": self.voice_session_generation,
                        "reconnect_owner": self.reconnect_owner,
                    },
                )

    async def start_receive(self) -> None:
        async with self._receive_lock:
            if not self.receive_enabled:
                raise RuntimeError("Discord voice receiving is disabled by configuration.")
            if not self.is_connected:
                raise RuntimeError("Discord voice receive requested while disconnected.")
            self._receive_requested = True
            if not self.is_receiving:
                discord, voice_recv = check_discord_imports()
                self._start_listening(discord, voice_recv)
            else:
                discord, _voice_recv = check_discord_imports()
            if self.on_diagnostic is not None:
                connection = getattr(self._voice_client, "_connection", None)
                self.on_diagnostic(
                    "receive_loop_started",
                    {
                        "guild_id": self.connected_guild_id,
                        "channel_id": self._channel_id,
                        "receive_active": self.is_receiving,
                        "opus_loaded": bool(discord.opus.is_loaded()),
                        "dave_protocol_version": int(
                            getattr(connection, "dave_protocol_version", 0) or 0
                        ),
                        "dave_session_active": getattr(connection, "dave_session", None)
                        is not None,
                        "dave_session_ready": self.dave_session_ready,
                        "packet_router_alive": self.packet_router_alive,
                        "sink_wants_opus": False,
                        "voice_session_generation": self.voice_session_generation,
                        "receive_sink_generation": self.receive_sink_generation,
                    },
                )

    async def stop_receive(self) -> None:
        async with self._receive_lock:
            await self._stop_receive_locked(clear_request=True)

    async def _stop_receive_locked(self, *, clear_request: bool) -> None:
        if clear_request:
            self._receive_requested = False
        client = self._voice_client
        was_listening = self.is_listening
        if client is not None and was_listening:
            client.stop_listening()
        self._sink = None
        if self.on_diagnostic is not None and was_listening:
            self.on_diagnostic(
                "receive_loop_stopped",
                {
                    "guild_id": self.connected_guild_id,
                    "channel_id": self._channel_id,
                    "receive_active": False,
                    "receive_sink_generation": self.receive_sink_generation,
                },
            )

    def _start_listening(self, discord: object, voice_recv: object) -> None:
        gateway = self

        class MemorySink(voice_recv.AudioSink):  # type: ignore[attr-defined, valid-type, misc]
            def wants_opus(self) -> bool:
                return False

            def write(self, user, data) -> None:
                if (
                    user is None
                    or data.pcm is None
                    or gateway._handler is None
                    or gateway._loop is None
                ):
                    return
                voice_client = gateway._voice_client
                channel = getattr(voice_client, "channel", None)
                guild = getattr(channel, "guild", None)
                packet = DiscordAudioPacket(
                    user_id=int(user.id),
                    display_name=str(getattr(user, "display_name", user.id)),
                    pcm16=bytes(data.pcm),
                    sample_rate=48_000,
                    channels=2,
                    guild_id=int(guild.id) if guild is not None else None,
                    channel_id=int(channel.id) if channel is not None else None,
                    is_bot=bool(getattr(user, "bot", False)),
                )
                gateway._packets_by_user[packet.user_id] = (
                    gateway._packets_by_user.get(packet.user_id, 0) + 1
                )
                if gateway.on_diagnostic is not None:
                    gateway._diagnostic(
                        "packet_received",
                        {
                            "user_id": packet.user_id,
                            "guild_id": packet.guild_id,
                            "channel_id": packet.channel_id,
                            "user_packet_count": gateway._packets_by_user[packet.user_id],
                            "packet_count": gateway._packet_count,
                        },
                    )
                gateway._loop.call_soon_threadsafe(gateway._handler, packet)

            def cleanup(self) -> None:
                return None

        _ = discord
        self._sink = MemorySink()
        self._receive_sink_generation += 1
        sink_generation = self._receive_sink_generation
        client = self._voice_client
        if client is None:
            raise RuntimeError("Discord voice client is not connected.")
        if client.is_listening():
            client.stop_listening()
        def after(error: Exception | None) -> None:
            if self.on_diagnostic is not None:
                self.on_diagnostic(
                    "receive_sink_stopped",
                    {
                        "error_type": type(error).__name__ if error is not None else "none",
                        "receive_sink_generation": sink_generation,
                    },
                )

        client.listen(self._sink, after=after)

    async def restart_receive(self) -> None:
        async with self._receive_lock:
            if (
                self._voice_client is None
                or not self.receive_enabled
                or not self._receive_requested
                or self.transport_reconnecting
                or not self.voice_client_connected
            ):
                return
            await self._stop_receive_locked(clear_request=False)
            discord, voice_recv = check_discord_imports()
            self._start_listening(discord, voice_recv)

    @staticmethod
    def _clear_dave_state(client: object) -> None:
        connection = getattr(client, "_connection", None)
        if connection is None:
            return
        session = getattr(connection, "dave_session", None)
        if session is not None:
            reset = getattr(session, "reset", None)
            if callable(reset):
                reset()
        connection.dave_session = None
        connection.dave_protocol_version = 0
        pending = getattr(connection, "dave_pending_transitions", None)
        if hasattr(pending, "clear"):
            pending.clear()

    async def disconnect(self) -> None:
        async with self._connect_lock:
            self._intentional_disconnect = True
            self._connection_expected = False
            refresh_task = self._receive_refresh_task
            self._receive_refresh_task = None
            if refresh_task is not None and not refresh_task.done():
                refresh_task.cancel()
                await asyncio.gather(refresh_task, return_exceptions=True)
            crypto_task = self._crypto_recovery_task
            self._crypto_recovery_task = None
            if crypto_task is not None and not crypto_task.done():
                crypto_task.cancel()
                await asyncio.gather(crypto_task, return_exceptions=True)
            client = self._voice_client
            guild_id = self.connected_guild_id
            channel_id = self._channel_id
            await self.stop_receive()
            self._packets_by_user.clear()
            if client is not None:
                if getattr(client, "is_playing", lambda: False)():
                    client.stop_playing()
                await client.disconnect(force=True)
                self._clear_dave_state(client)
            self._voice_client = None
            self._channel_id = None
            self._sink = None
            if self.on_diagnostic is not None:
                self.on_diagnostic(
                    "voice_connection_state",
                    {
                        "connected": False,
                        "guild_id": guild_id,
                        "channel_id": channel_id,
                        "receive_active": False,
                        "voice_client_instance_count": self.voice_client_instance_count,
                        "reconnect_owner": self.reconnect_owner,
                        "dave_session_ready": False,
                    },
                )

    async def play_pcm16(self, pcm16_mono: bytes, sample_rate: int) -> None:
        discord, _voice_recv = check_discord_imports()
        client = self._voice_client
        if client is None or not client.is_connected():
            raise RuntimeError("Discord voice playback requested while disconnected.")
        data = bytearray(pcm16_mono_to_discord(pcm16_mono, sample_rate))

        class MemorySource(discord.AudioSource):  # type: ignore[attr-defined, valid-type, misc]
            def __init__(self, pcm: bytearray) -> None:
                self.pcm = pcm
                self.offset = 0

            def read(self) -> bytes:
                # 20 ms, 48 kHz, stereo, signed 16-bit = 3840 bytes.
                frame = bytes(self.pcm[self.offset : self.offset + 3840])
                self.offset += len(frame)
                if frame and len(frame) < 3840:
                    frame += b"\x00" * (3840 - len(frame))
                return frame

            def is_opus(self) -> bool:
                return False

            def cleanup(self) -> None:
                self.pcm.clear()

        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def after(error: Exception | None) -> None:
            loop = self._loop
            if loop is None or loop.is_closed():
                return

            def settle() -> None:
                if future.done():
                    return
                if error is None:
                    future.set_result(None)
                else:
                    future.set_exception(error)

            loop.call_soon_threadsafe(settle)

        source = MemorySource(data)
        client.play(source, after=after)
        try:
            await future
        finally:
            source.cleanup()

    async def stop_playback(self) -> None:
        client = self._voice_client
        if client is not None and getattr(client, "is_playing", lambda: False)():
            client.stop_playing()
