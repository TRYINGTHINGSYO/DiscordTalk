"""The only module coupled to discord.py and experimental discord-ext-voice-recv."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import numpy as np

from discordtalk.adapters.discord.adapter import (
    AudioPacketHandler,
    DiscordAudioPacket,
    DiscordVoiceGateway,
)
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
        on_diagnostic: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.client = client
        self.receive_enabled = receive_enabled
        self.on_diagnostic = on_diagnostic
        self._handler: AudioPacketHandler | None = None
        self._voice_client: object | None = None
        self._channel_id: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sink: object | None = None

    @property
    def connected_channel_id(self) -> int | None:
        return self._channel_id

    @property
    def is_listening(self) -> bool:
        client = self._voice_client
        return bool(client and getattr(client, "is_listening", lambda: False)())

    @property
    def is_connected(self) -> bool:
        client = self._voice_client
        return bool(client and getattr(client, "is_connected", lambda: False)())

    def note_channel_moved(self, channel_id: int) -> None:
        """Update cached state after an external Discord move event."""
        self._channel_id = channel_id

    def set_packet_handler(self, handler: AudioPacketHandler) -> None:
        self._handler = handler

    async def connect(self, channel_id: int) -> None:
        discord, voice_recv = check_discord_imports()
        channel = self.client.get_channel(channel_id)
        if channel is None or not isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
            raise LookupError(f"Discord voice channel {channel_id} was not found.")
        self._loop = asyncio.get_running_loop()
        if self._voice_client is not None and self._voice_client.is_connected():
            await self._voice_client.move_to(channel)
        else:
            self._voice_client = await channel.connect(cls=voice_recv.VoiceRecvClient)
        self._channel_id = channel_id
        if self.receive_enabled:
            self._start_listening(discord, voice_recv)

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
                gateway._loop.call_soon_threadsafe(gateway._handler, packet)

            def cleanup(self) -> None:
                return None

        _ = discord
        self._sink = MemorySink()
        client = self._voice_client
        if client is None:
            raise RuntimeError("Discord voice client is not connected.")
        if client.is_listening():
            client.stop_listening()
        def after(error: Exception | None) -> None:
            if self.on_diagnostic is not None:
                self.on_diagnostic(
                    "receive_sink_stopped",
                    {"error_type": type(error).__name__ if error is not None else "none"},
                )

        client.listen(self._sink, after=after)

    async def restart_receive(self) -> None:
        if self._voice_client is None or not self.receive_enabled:
            return
        discord, voice_recv = check_discord_imports()
        if self._voice_client.is_listening():
            self._voice_client.stop_listening()
        self._start_listening(discord, voice_recv)

    async def disconnect(self) -> None:
        client = self._voice_client
        self._voice_client = None
        self._channel_id = None
        self._sink = None
        if client is None:
            return
        if getattr(client, "is_listening", lambda: False)():
            client.stop_listening()
        if getattr(client, "is_playing", lambda: False)():
            client.stop_playing()
        await client.disconnect(force=True)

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
