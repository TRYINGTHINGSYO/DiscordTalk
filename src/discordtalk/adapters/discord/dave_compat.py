"""Compatibility bridge between discord.py DAVE and discord-ext-voice-recv.

discord.py 2.7 encrypts Opus media with DAVE before applying the normal voice
transport encryption.  discord-ext-voice-recv 0.5.2a179 removes only the
transport layer, so its Opus decoder otherwise receives encrypted bytes.
This module keeps that alpha-extension workaround isolated from the rest of
DiscordTalk.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

DiagnosticCallback = Callable[[str, dict[str, object]], None]
VoiceReadyCallback = Callable[[object, int, bool], None]


class PersistentOpusDecodeError(RuntimeError):
    """The same receive stream repeatedly failed after decoder resets."""


def voice_close_reconnect_mode(close_code: int) -> str:
    """Describe Discord's required recovery without handling reconnect ourselves."""
    if close_code in (4006, 4009):
        return "fresh_session"
    if close_code == 4015:
        return "resume"
    if close_code in (4014, 4021, 4022):
        return "stop"
    return "fresh_session"


class OpusDecodeRecovery:
    """Classify isolated, repeated, and persistent Opus failures per SSRC."""

    def __init__(
        self,
        *,
        ssrc: int,
        user_id: Callable[[], int | None],
        reset_threshold: int = 3,
        restart_threshold: int = 9,
        on_diagnostic: DiagnosticCallback | None = None,
    ) -> None:
        self.ssrc = ssrc
        self.user_id = user_id
        self.reset_threshold = max(2, reset_threshold)
        self.restart_threshold = max(self.reset_threshold + 1, restart_threshold)
        self.on_diagnostic = on_diagnostic
        self.total_errors = 0
        self.consecutive_errors = 0
        self.decoder_resets = 0

    def success(self) -> None:
        self.consecutive_errors = 0

    def failure(self, error: Exception) -> str:
        self.total_errors += 1
        self.consecutive_errors += 1
        fields: dict[str, object] = {
            "ssrc": self.ssrc,
            "error_type": type(error).__name__,
            "consecutive_errors": self.consecutive_errors,
            "stream_error_count": self.total_errors,
        }
        user_id = self.user_id()
        if user_id is not None:
            fields["user_id"] = user_id
        self._diagnostic("opus_decode_error", fields)

        if self.consecutive_errors >= self.restart_threshold:
            self._diagnostic(
                "opus_receive_persistent_failure",
                {
                    "ssrc": self.ssrc,
                    "user_id": user_id,
                    "consecutive_errors": self.consecutive_errors,
                    "decoder_resets": self.decoder_resets,
                },
            )
            return "restart_receive"
        if self.consecutive_errors % self.reset_threshold == 0:
            self.decoder_resets += 1
            self._diagnostic(
                "opus_decoder_reset",
                {
                    "ssrc": self.ssrc,
                    "user_id": user_id,
                    "consecutive_errors": self.consecutive_errors,
                    "decoder_resets": self.decoder_resets,
                },
            )
            return "reset_decoder"
        return "drop_packet"

    def _diagnostic(self, event: str, fields: dict[str, object]) -> None:
        if self.on_diagnostic is not None:
            self.on_diagnostic(event, fields)


class DAVEOpusDecryptor:
    """Remove Discord's DAVE media layer after RTP transport decryption."""

    def __init__(
        self,
        *,
        voice_client: object,
        transport_decrypt: Callable[[object], bytes],
        media_type: object,
        opus_silence: bytes,
        crypto_error_threshold: int = 10,
        on_diagnostic: DiagnosticCallback | None = None,
    ) -> None:
        self.voice_client = voice_client
        self.transport_decrypt = transport_decrypt
        self.media_type = media_type
        self.opus_silence = opus_silence
        self.on_diagnostic = on_diagnostic
        self.crypto_error_threshold = max(2, crypto_error_threshold)
        self._transport_crypto_errors = 0
        self._active_users: set[int] = set()
        self._unknown_ssrcs: set[int] = set()
        self._failed_users: set[int] = set()

    def __call__(self, packet: object) -> bytes:
        try:
            payload = self.transport_decrypt(packet)
        except Exception as exc:
            if type(exc).__name__ != "CryptoError":
                raise
            self._transport_crypto_errors += 1
            self._diagnostic(
                "voice_crypto_error",
                {
                    "ssrc": int(packet.ssrc),
                    "consecutive_errors": self._transport_crypto_errors,
                    "recovery_threshold": self.crypto_error_threshold,
                    "threshold_reached": (
                        self._transport_crypto_errors >= self.crypto_error_threshold
                    ),
                },
            )
            return self.opus_silence
        self._transport_crypto_errors = 0
        self._diagnostic("rtp_packet_observed", {"ssrc": int(packet.ssrc)})
        connection = getattr(self.voice_client, "_connection", None)
        session = getattr(connection, "dave_session", None)
        protocol_version = int(getattr(connection, "dave_protocol_version", 0) or 0)
        if session is None or protocol_version == 0:
            return payload

        ssrc = int(packet.ssrc)
        get_user_id = getattr(self.voice_client, "_get_id_from_ssrc", None)
        user_id = get_user_id(ssrc) if callable(get_user_id) else None
        if user_id is None:
            self._diagnostic(
                "dave_packet_discarded",
                {"reason": "unknown_sender", "ssrc": ssrc},
            )
            if ssrc not in self._unknown_ssrcs:
                self._unknown_ssrcs.add(ssrc)
                self._diagnostic(
                    "dave_packet_dropped",
                    {
                        "reason": "unknown_sender",
                        "ssrc": ssrc,
                        "protocol_version": protocol_version,
                    },
                )
            return self.opus_silence

        user_id = int(user_id)
        try:
            decrypted = session.decrypt(user_id, self.media_type, payload)
        except Exception as exc:  # noqa: BLE001 - native DAVE errors are not a stable public type
            self._diagnostic(
                "dave_packet_discarded",
                {"reason": "decryption_failed", "ssrc": ssrc, "user_id": user_id},
            )
            if user_id not in self._failed_users:
                self._failed_users.add(user_id)
                self._diagnostic(
                    "dave_decryption_failed",
                    {
                        "user_id": user_id,
                        "ssrc": ssrc,
                        "protocol_version": protocol_version,
                        "error_type": type(exc).__name__,
                    },
                )
            return self.opus_silence

        if not decrypted:
            self._diagnostic(
                "dave_packet_discarded",
                {"reason": "empty_frame", "ssrc": ssrc, "user_id": user_id},
            )
            if user_id not in self._failed_users:
                self._failed_users.add(user_id)
                self._diagnostic(
                    "dave_decryption_failed",
                    {
                        "user_id": user_id,
                        "ssrc": ssrc,
                        "protocol_version": protocol_version,
                        "error_type": "EmptyDAVEFrame",
                    },
                )
            return self.opus_silence

        if user_id not in self._active_users:
            self._active_users.add(user_id)
            self._diagnostic(
                "dave_decryption_active",
                {
                    "user_id": user_id,
                    "ssrc": ssrc,
                    "protocol_version": protocol_version,
                },
            )
        return bytes(decrypted)

    def _diagnostic(self, event: str, fields: dict[str, object]) -> None:
        if self.on_diagnostic is not None:
            self.on_diagnostic(event, fields)


def build_dave_voice_client_class(
    discord: Any,
    voice_recv: Any,
    *,
    on_diagnostic: DiagnosticCallback | None = None,
    on_voice_ready: VoiceReadyCallback | None = None,
    crypto_error_threshold: int = 10,
) -> type:
    """Return a VoiceRecvClient that DAVE-decrypts Opus before decoding it."""
    try:
        import davey
        from discord.ext.voice_recv import rtp
        from discord.ext.voice_recv.gateway import hook as voice_recv_hook
        from discord.ext.voice_recv.opus import PacketDecoder
        from discord.ext.voice_recv.reader import AudioReader
        from discord.ext.voice_recv.router import PacketRouter
        from discord.opus import Decoder, OpusError
        from discord.voice_state import VoiceConnectionState
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            'Discord DAVE voice support is unavailable. Install with: pip install -e ".[discord]"'
        ) from exc

    class ResilientPacketDecoder(PacketDecoder):
        def __init__(self, router, ssrc: int) -> None:
            super().__init__(router, ssrc)
            voice_client = router.reader.voice_client
            self._recovery = OpusDecodeRecovery(
                ssrc=ssrc,
                user_id=lambda: voice_client._get_id_from_ssrc(ssrc),
                on_diagnostic=on_diagnostic,
            )

        def _process_packet(self, packet):
            try:
                data = super()._process_packet(packet)
            except OpusError as exc:
                action = self._recovery.failure(exc)
                self._last_seq = packet.sequence
                self._last_ts = packet.timestamp
                if action == "reset_decoder":
                    self._decoder = None if self.sink.wants_opus() else Decoder()
                elif action == "restart_receive":
                    self.router.reader.error = PersistentOpusDecodeError(
                        "Persistent Opus decode failure"
                    )
                    self.router.reader.stop()
                return None
            self._recovery.success()
            return data

    class ResilientPacketRouter(PacketRouter):
        def get_decoder(self, ssrc: int):
            with self._lock:
                decoder = self.decoders.get(ssrc)
                if decoder is None:
                    decoder = self.decoders[ssrc] = ResilientPacketDecoder(self, ssrc)
                return decoder

    class DAVEAudioReader(AudioReader):
        def __init__(self, sink, voice_client, *, after=None) -> None:
            super().__init__(sink, voice_client, after=after)
            self.packet_router = ResilientPacketRouter(sink, self)
            self.decryptor.decrypt_rtp = DAVEOpusDecryptor(
                voice_client=voice_client,
                transport_decrypt=self.decryptor.decrypt_rtp,
                media_type=davey.MediaType.audio,
                opus_silence=rtp.OPUS_SILENCE,
                crypto_error_threshold=crypto_error_threshold,
                on_diagnostic=on_diagnostic,
            )

    class DiscordTalkVoiceConnectionState(VoiceConnectionState):
        """Instrument discord.py's reconnect owner without replacing its state machine."""

        def __init__(self, voice_client) -> None:
            super().__init__(voice_client, hook=voice_recv_hook)
            self.discordtalk_session_generation = 0
            self.discordtalk_reconnect_attempt = 0
            self.discordtalk_last_close_code: int | None = None
            self.discordtalk_resume_requested = False

        def _current_close_code(self) -> int | None:
            ws = getattr(self, "ws", None)
            socket = getattr(ws, "socket", None)
            for source in (socket, ws):
                value = getattr(source, "close_code", None)
                if value is not None:
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        return None
            return None

        async def _connect_websocket(self, resume: bool):
            self.discordtalk_resume_requested = bool(resume)
            if self.discordtalk_session_generation:
                self.discordtalk_reconnect_attempt += 1
                if on_diagnostic is not None:
                    on_diagnostic(
                        "voice_reconnect_started",
                        {
                            "reconnect_owner": "discord.py",
                            "reconnect_attempt": self.discordtalk_reconnect_attempt,
                            "resume_requested": bool(resume),
                            "last_close_code": self.discordtalk_last_close_code,
                        },
                    )
            return await super()._connect_websocket(resume)

        async def _handshake_websocket(self) -> None:
            await super()._handshake_websocket()
            self.discordtalk_session_generation += 1
            if on_diagnostic is not None:
                on_diagnostic(
                    "voice_session_ready",
                    {
                        "voice_session_generation": self.discordtalk_session_generation,
                        "reconnect_owner": "discord.py",
                        "reconnect_attempt": self.discordtalk_reconnect_attempt,
                        "resume_requested": self.discordtalk_resume_requested,
                        "dave_session_ready": bool(self.can_encrypt),
                    },
                )
            if on_voice_ready is not None:
                on_voice_ready(
                    self.voice_client,
                    self.discordtalk_session_generation,
                    self.discordtalk_resume_requested,
                )

        async def disconnect(self, *args, **kwargs) -> None:
            close_code = self._current_close_code()
            if close_code is not None:
                self.discordtalk_last_close_code = close_code
                if on_diagnostic is not None:
                    on_diagnostic(
                        "voice_ws_closed",
                        {
                            "last_close_code": close_code,
                            "reconnect_mode": voice_close_reconnect_mode(close_code),
                            "voice_session_generation": self.discordtalk_session_generation,
                            "reconnect_owner": "discord.py",
                        },
                    )
            await super().disconnect(*args, **kwargs)

        async def soft_disconnect(self, *args, **kwargs) -> None:
            close_code = self._current_close_code()
            if close_code is not None:
                self.discordtalk_last_close_code = close_code
            await super().soft_disconnect(*args, **kwargs)

    class DAVEVoiceRecvClient(voice_recv.VoiceRecvClient):
        def create_connection_state(self):
            return DiscordTalkVoiceConnectionState(self)

        def listen(self, sink, *, after=None) -> None:
            if not self.is_connected():
                raise discord.ClientException("Not connected to voice.")
            if not isinstance(sink, voice_recv.AudioSink):
                raise TypeError(f"sink must be an AudioSink not {sink.__class__.__name__}")
            if self.is_listening():
                raise discord.ClientException("Already receiving audio.")
            self._reader = DAVEAudioReader(sink, self, after=after)
            self._reader.start()

    DAVEVoiceRecvClient.__name__ = "DAVEVoiceRecvClient"
    return DAVEVoiceRecvClient
