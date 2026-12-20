from __future__ import annotations

import asyncio
import builtins
import math
import struct
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from discordtalk.adapters.discord import (
    CommandContext,
    DiscordAdapter,
    DiscordAudioPacket,
    DiscordCommandService,
    DiscordDependencyError,
    DiscordPlaybackController,
    DiscordTranscriptPublisher,
    DiscordVoiceGateway,
    DiscordVoiceSession,
    PerUserAudioRouter,
    ReceiveWatchdog,
    check_discord_imports,
    discord_pcm_to_asr,
    downmix_pcm16,
    format_transcript_message,
    pcm16_mono_to_discord,
)
from discordtalk.adapters.discord.dave_compat import (
    DAVEOpusDecryptor,
    OpusDecodeRecovery,
    voice_close_reconnect_mode,
)
from discordtalk.core.config.settings import ResponseMode, Settings
from discordtalk.core.conversation.events import AudioUtterance, SpeakerRef, Transcript
from discordtalk.core.conversation.policy import ResponsePolicy
from discordtalk.core.conversation.session import ConversationSession
from discordtalk.core.privacy import ConsentState, PrivacyPolicy, SelfHearingGuard
from discordtalk.providers.asr.base import ASRProvider
from discordtalk.providers.llm.base import LLMChunk, LLMProvider
from discordtalk.providers.tts.base import AudioChunk, TTSProvider
from discordtalk.providers.vad import create_vad, create_vad_factory
from discordtalk.providers.vad.base import VADConfig


class FakeGateway(DiscordVoiceGateway):
    def __init__(self) -> None:
        self.handler = None
        self.channel_id: int | None = None
        self.connected_channels: list[int] = []
        self.disconnects = 0
        self.receiving = False
        self.receive_starts = 0
        self.receive_stops = 0
        self.played: list[bytes] = []
        self.stops = 0

    @property
    def connected_channel_id(self) -> int | None:
        return self.channel_id

    @property
    def connected_guild_id(self) -> int | None:
        return 20 if self.channel_id is not None else None

    @property
    def is_connected(self) -> bool:
        return self.channel_id is not None

    @property
    def is_receiving(self) -> bool:
        return self.receiving

    async def connect(self, channel_id: int) -> None:
        self.connected_channels.append(channel_id)
        self.channel_id = channel_id

    async def disconnect(self) -> None:
        await self.stop_receive()
        self.disconnects += 1
        self.channel_id = None

    async def start_receive(self) -> None:
        if self.channel_id is None:
            raise RuntimeError("disconnected")
        if not self.receiving:
            self.receive_starts += 1
        self.receiving = True

    async def stop_receive(self) -> None:
        if self.receiving:
            self.receive_stops += 1
        self.receiving = False

    async def play_pcm16(self, pcm16_mono: bytes, sample_rate: int) -> None:
        _ = sample_rate
        self.played.append(pcm16_mono)

    async def stop_playback(self) -> None:
        self.stops += 1

    def set_packet_handler(self, handler) -> None:
        self.handler = handler


class FakeASR(ASRProvider):
    name = "fake"

    def __init__(self, text: str = "Avalin, hello") -> None:
        self.text = text
        self.calls = 0
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def transcribe(self, utterance: AudioUtterance) -> Transcript:
        self.calls += 1
        return Transcript(
            utterance_id=utterance.utterance_id,
            speaker=utterance.speaker,
            text=self.text,
        )


class FakeLLM(LLMProvider):
    name = "fake"

    def __init__(self, pieces: tuple[str, ...] = ("First sentence. ", "Last part")) -> None:
        self.pieces = pieces
        self.calls = 0
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def chat(self, messages) -> str:
        self.calls += 1
        return "".join(self.pieces)

    def stream(self, messages) -> Iterator[LLMChunk]:
        _ = messages
        self.calls += 1
        for piece in self.pieces:
            yield LLMChunk(piece)


class FakeTTS(TTSProvider):
    name = "fake"

    def __init__(self, *, empty: bool = False) -> None:
        self.empty = empty
        self.calls: list[str] = []
        self.loaded = False
        self.cancelled = 0
        self.audio_buffers: list[AudioChunk] = []

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def synthesize(self, text: str) -> AudioChunk:
        self.calls.append(text)
        audio = AudioChunk(
            pcm16_mono=b"" if self.empty else text.encode(), sample_rate=24_000, text=text
        )
        self.audio_buffers.append(audio)
        return audio

    def cancel(self) -> None:
        self.cancelled += 1


def pcm_stereo(value_left: int, value_right: int, frames: int = 960) -> bytes:
    return struct.pack("<hh", value_left, value_right) * frames


def packet(
    user_id: int,
    pcm: bytes,
    *,
    bot: bool = False,
    channel_id: int = 10,
) -> DiscordAudioPacket:
    return DiscordAudioPacket(
        user_id=user_id,
        display_name=f"user-{user_id}",
        pcm16=pcm,
        sample_rate=48_000,
        channels=2,
        guild_id=20,
        channel_id=channel_id,
        is_bot=bot,
    )


def utterance(user_id: str = "1") -> AudioUtterance:
    return AudioUtterance(
        speaker=SpeakerRef(user_id, f"user-{user_id}", "discord", "20", "10"),
        pcm16_mono=b"\x01\x00" * 4000,
        sample_rate=16_000,
        started_at=1.0,
        ended_at=1.25,
    )


def make_router(*, max_utterance_s: float = 20.0) -> PerUserAudioRouter:
    config = VADConfig(sample_rate=16_000, silence_ms=20, min_speech_ms=20, threshold=0.5)
    return PerUserAudioRouter(
        vad_factory=lambda: create_vad("energy_stub", config),
        max_utterance_s=max_utterance_s,
        min_speech_ms=20,
    )


def make_session(
    *,
    asr_text: str = "Avalin, hello",
    tts_enabled: bool = True,
    allowed_channel_ids: list[int] | None = None,
    post_transcripts: bool = False,
    transcript_mode: str | None = None,
    post_ai_responses: bool = False,
    transcript_publisher=None,
    on_diagnostic=None,
):
    gateway = FakeGateway()
    consent = ConsentState()
    adapter = DiscordAdapter(
        gateway,
        consent=consent,
        self_guard=SelfHearingGuard(bot_user_id=999),
        allowed_channel_ids=[10] if allowed_channel_ids is None else allowed_channel_ids,
    )
    asr = FakeASR(asr_text)
    llm = FakeLLM()
    tts = FakeTTS()
    session_kwargs = {}
    if on_diagnostic is not None:
        session_kwargs["on_diagnostic"] = on_diagnostic
    session = DiscordVoiceSession(
        adapter=adapter,
        router=make_router(),
        asr=asr,
        llm=llm,
        tts=tts,
        policy=ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"]),
        privacy=PrivacyPolicy(),
        conversation=ConversationSession(system_prompt="persona", max_messages=4),
        tts_enabled=tts_enabled,
        max_concurrent_turns=1,
        turn_queue_size=2,
        playback_queue_size=2,
        post_transcripts=post_transcripts,
        transcript_mode=transcript_mode,
        post_ai_responses=post_ai_responses,
        transcript_publisher=transcript_publisher,
        **session_kwargs,
    )
    return gateway, adapter, session, asr, llm, tts


def test_discord_settings_parse_supported_namespace() -> None:
    settings = Settings(
        discordtalk_discord_token="secret",
        discordtalk_discord_guild_id="123",
        discordtalk_discord_allowed_channel_ids="10, 11",
    )
    assert settings.discord_token == "secret"
    assert settings.configured_discord_guild_id == 123
    assert settings.discord_allowed_channel_ids == [10, 11]


def test_explicit_empty_discord_channel_allowlist_overrides_legacy_value() -> None:
    settings = Settings(
        discordtalk_allowed_channel_ids="10",
        discordtalk_discord_allowed_channel_ids="",
    )
    assert settings.discord_allowed_channel_ids == []


def test_discord_transcript_settings_parse_optional_channel() -> None:
    settings = Settings(
        discordtalk_discord_post_transcripts=True,
        discordtalk_discord_transcript_channel_id="123456",
    )
    assert settings.discordtalk_discord_post_transcripts
    assert settings.discord_transcript_channel_id == 123456

    fallback = Settings(discordtalk_discord_transcript_channel_id="")
    assert fallback.discord_transcript_channel_id is None


def test_empty_channel_allowlist_permits_any_channel() -> None:
    adapter = DiscordAdapter(FakeGateway(), allowed_channel_ids=[])
    assert not adapter.channel_allowlist_enabled
    assert adapter.channel_allowed(10)
    assert adapter.channel_allowed(999)


def test_explicit_channel_allowlist_only_permits_included_channel() -> None:
    adapter = DiscordAdapter(FakeGateway(), allowed_channel_ids=[10, 11])
    assert adapter.channel_allowlist_enabled
    assert adapter.channel_allowed(10)
    assert not adapter.channel_allowed(999)


def test_downmix_and_resample_discord_pcm() -> None:
    mono = downmix_pcm16(pcm_stereo(10_000, -2_000), 2)
    assert mono.size == 960
    assert mono[0] == pytest.approx(4_000 / 32_768)
    converted = discord_pcm_to_asr(pcm_stereo(8_000, 8_000))
    assert len(converted) == 320 * 2
    discord_pcm = pcm16_mono_to_discord(converted, 16_000)
    assert len(discord_pcm) == 960 * 2 * 2
    stereo = np.frombuffer(discord_pcm, dtype="<i2").reshape(-1, 2)
    assert np.array_equal(stereo[:, 0], stereo[:, 1])


def test_concrete_gateway_receive_move_and_memory_playback_use_discord_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from discordtalk.adapters.discord import gateway as gateway_module

    class FakeAudioSink:
        pass

    class FakeAudioSource:
        pass

    class FakeVoiceChannel:
        def __init__(self, channel_id: int, guild_id: int = 20) -> None:
            self.id = channel_id
            self.guild = type("Guild", (), {"id": guild_id})()
            self.voice_client = None

        async def connect(self, *, cls):
            _ = cls
            self.voice_client = FakeVoiceClient(self)
            return self.voice_client

    class FakeStageChannel(FakeVoiceChannel):
        pass

    class FakeVoiceClient:
        def __init__(self, channel) -> None:
            self.channel = channel
            self.connected = True
            self.listening = False
            self.sink = None
            self.after_receive = None
            self.played_pcm = bytearray()

        def is_connected(self) -> bool:
            return self.connected

        def is_listening(self) -> bool:
            return self.listening

        def is_playing(self) -> bool:
            return False

        async def move_to(self, channel) -> None:
            self.channel = channel
            channel.voice_client = self

        def listen(self, sink, *, after) -> None:
            self.sink = sink
            self.after_receive = after
            self.listening = True

        def stop_listening(self) -> None:
            self.listening = False
            if self.after_receive is not None:
                self.after_receive(None)

        def play(self, source, *, after) -> None:
            while frame := source.read():
                self.played_pcm.extend(frame)
            after(None)

        def stop_playing(self) -> None:
            return None

        async def disconnect(self, *, force: bool) -> None:
            _ = force
            self.connected = False

    class FakeDiscord:
        VoiceChannel = FakeVoiceChannel
        StageChannel = FakeStageChannel
        AudioSource = FakeAudioSource

        class opus:
            @staticmethod
            def is_loaded() -> bool:
                return True

    class FakeVoiceRecv:
        AudioSink = FakeAudioSink
        VoiceRecvClient = object

    class FakeClient:
        def __init__(self, channels) -> None:
            self.channels = {channel.id: channel for channel in channels}

        def get_channel(self, channel_id: int):
            return self.channels.get(channel_id)

    channels = [FakeVoiceChannel(10), FakeVoiceChannel(11)]
    diagnostics: list[tuple[str, dict[str, object]]] = []
    gateway = gateway_module.DiscordPyVoiceGateway(
        FakeClient(channels),
        on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
    )
    monkeypatch.setattr(
        gateway_module,
        "check_discord_imports",
        lambda: (FakeDiscord, FakeVoiceRecv),
    )
    monkeypatch.setattr(
        gateway_module,
        "build_dave_voice_client_class",
        lambda discord, voice_recv, on_diagnostic=None, on_voice_ready=None: (
            voice_recv.VoiceRecvClient
        ),
    )

    async def scenario() -> None:
        received: list[DiscordAudioPacket] = []
        gateway.set_packet_handler(received.append)
        await gateway.connect(10)
        assert gateway.is_connected and not gateway.is_receiving
        await gateway.start_receive()
        assert gateway.is_receiving
        voice_client = channels[0].voice_client
        assert voice_client.sink.wants_opus() is False
        user = type("User", (), {"id": 123, "display_name": "speaker", "bot": False})()
        data = type("VoiceData", (), {"pcm": pcm_stereo(100, -100)})()
        voice_client.sink.write(user, data)
        await asyncio.sleep(0)
        assert len(received) == 1
        assert received[0].user_id == 123
        assert received[0].guild_id == 20
        assert received[0].channel_id == 10

        await gateway.stop_receive()
        await gateway.connect(11)
        assert gateway.connected_channel_id == 11
        assert not gateway.is_receiving
        await gateway.start_receive()
        assert gateway.is_receiving

        mono = (np.ones(2_400, dtype=np.int16) * 1_000).tobytes()
        await gateway.play_pcm16(mono, 24_000)
        assert voice_client.played_pcm
        played = np.frombuffer(voice_client.played_pcm, dtype="<i2").reshape(-1, 2)
        assert np.array_equal(played[:, 0], played[:, 1])
        assert len(voice_client.played_pcm) % 3_840 == 0
        await gateway.disconnect()
        assert not gateway.is_connected and not gateway.is_receiving

    asyncio.run(scenario())
    names = [event for event, _fields in diagnostics]
    assert "receive_loop_started" in names
    assert "receive_loop_stopped" in names
    assert "packet_received" in names
    assert all("token" not in fields for _event, fields in diagnostics)


def test_dave_opus_is_decrypted_before_decoder_and_reports_safe_diagnostics() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.calls: list[tuple[int, object, bytes]] = []

        def decrypt(self, user_id: int, media_type: object, payload: bytes) -> bytes:
            self.calls.append((user_id, media_type, payload))
            return b"valid-opus"

    session = FakeSession()
    connection = type(
        "Connection",
        (),
        {"dave_session": session, "dave_protocol_version": 1},
    )()
    voice_client = type(
        "VoiceClient",
        (),
        {
            "_connection": connection,
            "_get_id_from_ssrc": lambda self, ssrc: 123 if ssrc == 456 else None,
        },
    )()
    diagnostics: list[tuple[str, dict[str, object]]] = []
    decrypt = DAVEOpusDecryptor(
        voice_client=voice_client,
        transport_decrypt=lambda packet: b"transport-decrypted-dave-frame",
        media_type="audio",
        opus_silence=b"silence",
        on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
    )

    assert decrypt(type("Packet", (), {"ssrc": 456})()) == b"valid-opus"
    assert session.calls == [(123, "audio", b"transport-decrypted-dave-frame")]
    assert diagnostics == [
        ("rtp_packet_observed", {"ssrc": 456}),
        (
            "dave_decryption_active",
            {"user_id": 123, "ssrc": 456, "protocol_version": 1},
        )
    ]
    assert all("payload" not in fields and "token" not in fields for _, fields in diagnostics)


def test_dave_unknown_sender_and_decryption_failure_never_reach_opus_decoder() -> None:
    class BrokenSession:
        def decrypt(self, user_id: int, media_type: object, payload: bytes) -> bytes:
            _ = user_id, media_type, payload
            raise ValueError("secret frame must not be logged")

    connection = type(
        "Connection",
        (),
        {"dave_session": BrokenSession(), "dave_protocol_version": 1},
    )()
    voice_client = type(
        "VoiceClient",
        (),
        {
            "_connection": connection,
            "_get_id_from_ssrc": lambda self, ssrc: None if ssrc == 1 else 789,
        },
    )()
    diagnostics: list[tuple[str, dict[str, object]]] = []
    decrypt = DAVEOpusDecryptor(
        voice_client=voice_client,
        transport_decrypt=lambda packet: b"private-encrypted-frame",
        media_type="audio",
        opus_silence=b"opus-silence",
        on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
    )

    assert decrypt(type("Packet", (), {"ssrc": 1})()) == b"opus-silence"
    assert decrypt(type("Packet", (), {"ssrc": 2})()) == b"opus-silence"
    assert [event for event, _ in diagnostics] == [
        "rtp_packet_observed",
        "dave_packet_discarded",
        "dave_packet_dropped",
        "rtp_packet_observed",
        "dave_packet_discarded",
        "dave_decryption_failed",
    ]
    assert diagnostics[-1][1]["error_type"] == "ValueError"
    assert "secret frame" not in repr(diagnostics)


def test_non_dave_voice_payload_passes_through_unchanged() -> None:
    connection = type(
        "Connection",
        (),
        {"dave_session": None, "dave_protocol_version": 0},
    )()
    voice_client = type("VoiceClient", (), {"_connection": connection})()
    decrypt = DAVEOpusDecryptor(
        voice_client=voice_client,
        transport_decrypt=lambda packet: b"plain-opus",
        media_type="audio",
        opus_silence=b"silence",
    )
    assert decrypt(type("Packet", (), {"ssrc": 99})()) == b"plain-opus"


def test_opus_corruption_is_dropped_then_decoder_and_receive_are_recovered() -> None:
    diagnostics: list[tuple[str, dict[str, object]]] = []
    recovery = OpusDecodeRecovery(
        ssrc=456,
        user_id=lambda: 123,
        reset_threshold=2,
        restart_threshold=5,
        on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
    )
    error = RuntimeError("private payload detail")

    assert recovery.failure(error) == "drop_packet"
    assert recovery.failure(error) == "reset_decoder"
    assert recovery.failure(error) == "drop_packet"
    assert recovery.failure(error) == "reset_decoder"
    assert recovery.failure(error) == "restart_receive"
    assert recovery.total_errors == 5
    assert recovery.decoder_resets == 2
    assert [event for event, _ in diagnostics].count("opus_decode_error") == 5
    assert "opus_decoder_reset" in [event for event, _ in diagnostics]
    assert diagnostics[-1][0] == "opus_receive_persistent_failure"
    assert "private payload detail" not in repr(diagnostics)


def test_isolated_opus_error_and_packet_loss_do_not_poison_next_packet() -> None:
    recovery = OpusDecodeRecovery(ssrc=1, user_id=lambda: None)
    assert recovery.failure(RuntimeError("corrupt")) == "drop_packet"
    # A jitter-buffer packet-loss warning is not a decode exception. A later
    # successful packet clears the consecutive failure streak and processing continues.
    recovery.success()
    assert recovery.consecutive_errors == 0
    assert recovery.failure(RuntimeError("later corrupt")) == "drop_packet"


def test_silero_weights_load_once_for_multiple_speakers_and_repeated_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProbability:
        def __init__(self, value: float) -> None:
            self.value = value

        def item(self) -> float:
            return self.value

    class FakeModel:
        streams: ClassVar[list[FakeModel]] = []

        def __init__(self, *, base: bool = False) -> None:
            self.base = base
            self.reset_count = 0
            if not base:
                self.streams.append(self)

        def __deepcopy__(self, memo):
            _ = memo
            return type(self)()

        def eval(self):
            return self

        def reset_states(self) -> None:
            self.reset_count += 1

        def __call__(self, frame: np.ndarray, sample_rate: int) -> FakeProbability:
            _ = sample_rate
            return FakeProbability(0.9 if float(np.mean(np.abs(frame))) > 0.5 else 0.0)

    class FakeNoGrad:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback) -> bool:
            _ = exc_type, exc, traceback
            return False

    class FakeSileroPackage:
        def __init__(self) -> None:
            self.loads = 0

        def load_silero_vad(self):
            self.loads += 1
            return FakeModel(base=True)

    silero_package = FakeSileroPackage()
    fake_torch = SimpleNamespace(
        no_grad=FakeNoGrad,
        from_numpy=lambda value: value,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "silero_vad",
        SimpleNamespace(load_silero_vad=silero_package.load_silero_vad),
    )
    config = VADConfig(sample_rate=16_000, silence_ms=20, min_speech_ms=20, threshold=0.5)
    factory = create_vad_factory("silero", config)
    diagnostics: list[str] = []
    router = PerUserAudioRouter(
        vad_factory=factory,
        min_speech_ms=20,
        on_diagnostic=lambda event, fields: diagnostics.append(event),
    )

    for user_id in (1, 2):
        for _turn in range(2):
            assert router.feed(packet(user_id, pcm_stereo(30_000, 30_000))) is None
            router.feed(packet(user_id, pcm_stereo(30_000, 30_000)))
            assert router.feed(packet(user_id, pcm_stereo(0, 0))) is None
            result = router.feed(packet(user_id, pcm_stereo(0, 0)))
            assert result is not None

    assert silero_package.loads == 1
    assert factory.model_load_count == 1
    assert router.silero_model_load_count == 1
    assert len(FakeModel.streams) == 2
    assert all(model.reset_count >= 3 for model in FakeModel.streams)
    assert router.finalized_turn_count == 4
    assert diagnostics.count("turn_finalized") == 4
    router.clear()


def test_silero_load_failure_is_reported_once_not_retried_per_packet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def fail_load():
        nonlocal attempts
        attempts += 1
        raise RuntimeError("private model path")

    monkeypatch.setitem(
        sys.modules,
        "silero_vad",
        SimpleNamespace(load_silero_vad=fail_load),
    )
    factory = create_vad_factory("silero", VADConfig())
    diagnostics: list[tuple[str, dict[str, object]]] = []
    router = PerUserAudioRouter(
        vad_factory=factory,
        on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
    )

    with pytest.raises(RuntimeError, match="private model path"):
        router.feed(packet(1, pcm_stereo(1_000, 1_000)))
    assert router.feed(packet(1, pcm_stereo(1_000, 1_000))) is None
    assert attempts == 1
    assert diagnostics == [("vad_load_failed", {"error_type": "RuntimeError"})]
    assert "private model path" not in repr(diagnostics)


def test_per_user_buffers_are_isolated_for_simultaneous_speakers() -> None:
    router = make_router()
    assert router.feed(packet(1, pcm_stereo(16_000, 16_000))) is None
    assert router.feed(packet(2, pcm_stereo(8_000, 8_000))) is None
    first = router.feed(packet(1, pcm_stereo(0, 0)))
    second = router.feed(packet(2, pcm_stereo(0, 0)))
    assert first is not None and first.speaker.user_id == "1"
    assert second is not None and second.speaker.user_id == "2"
    assert first.pcm16_mono != second.pcm16_mono
    router.clear()
    assert router.active_user_ids == ()


def test_tiny_segment_rejected_and_max_utterance_finalized() -> None:
    tiny_config = VADConfig(sample_rate=16_000, silence_ms=20, min_speech_ms=100, threshold=0.5)
    tiny = PerUserAudioRouter(
        vad_factory=lambda: create_vad("energy_stub", tiny_config), min_speech_ms=100
    )
    tiny.feed(packet(1, pcm_stereo(16_000, 16_000)))
    assert tiny.feed(packet(1, pcm_stereo(0, 0))) is None
    limited = make_router(max_utterance_s=0.03)
    limited.feed(packet(1, pcm_stereo(16_000, 16_000)))
    result = limited.feed(packet(1, pcm_stereo(16_000, 16_000)))
    assert result is not None
    assert result.duration_s >= 0.03


def test_adapter_filters_activation_ignore_bot_self_and_channel_before_handler() -> None:
    gateway = FakeGateway()
    consent = ConsentState()
    self_guard = SelfHearingGuard(bot_user_id=99)
    adapter = DiscordAdapter(
        gateway,
        consent=consent,
        self_guard=self_guard,
        allowed_channel_ids=[10],
    )
    accepted: list[int] = []
    adapter.on_audio(lambda value: accepted.append(value.user_id))
    assert gateway.handler is not None
    gateway.handler(packet(1, b""))
    consent.activate(announce=False, channel_id=10)
    bot_packet = packet(1, b"bot-audio", bot=True)
    gateway.handler(bot_packet)
    assert bot_packet.pcm16 == b""
    gateway.handler(packet(99, b""))
    consent.ignore_user(2)
    gateway.handler(packet(2, b""))
    gateway.handler(packet(3, b"", channel_id=999))
    self_guard.mark_speaking(True)
    gateway.handler(packet(1, b""))
    self_guard.mark_speaking(False)
    assert accepted == [1]


def test_command_authorization_activation_ignore_and_cleanup() -> None:
    async def scenario() -> None:
        gateway, adapter, session, *_ = make_session(tts_enabled=False)
        service = DiscordCommandService(
            adapter=adapter, session=session, guild_id=20, announce_listening=True
        )
        wrong = CommandContext(1, 999, 10)
        with pytest.raises(PermissionError):
            await service.join(wrong)
        ctx = CommandContext(1, 20, 10)
        joined = await service.join(ctx)
        assert gateway.channel_id == 10 and not adapter.consent.transcription_active
        assert not gateway.is_receiving
        assert "until `/activate`" in joined
        assert "active" in await service.activate(ctx)
        assert adapter.consent.transcription_active
        assert gateway.is_receiving and gateway.receive_starts == 1
        assert gateway.handler is not None
        gateway.handler(packet(2, pcm_stereo(16_000, 16_000)))
        await session.packet_queue.join()
        assert session.router.active_user_ids == (2,)
        await service.deactivate(ctx)
        assert not adapter.consent.transcription_active
        assert not gateway.is_receiving and gateway.receive_stops == 1
        assert session.router.active_user_ids == ()
        await service.activate(ctx)
        await service.ignore_me(ctx)
        assert 1 in adapter.consent.ignored_user_ids
        service.unignore_me(ctx)
        assert 1 not in adapter.consent.ignored_user_ids
        session.conversation._history.append(object())  # type: ignore[arg-type]
        await service.clear_history(ctx)
        assert session.conversation.history == []
        await service.leave(ctx)
        assert gateway.channel_id is None
        assert not gateway.is_receiving and gateway.receive_stops == 2
        assert not adapter.consent.transcription_active

    asyncio.run(scenario())


class _FakeInteractionResponse:
    def __init__(self, *, done: bool = False, defer_error: Exception | None = None) -> None:
        self.done = done
        self.defer_error = defer_error
        self.deferred: list[dict[str, bool]] = []

    def is_done(self) -> bool:
        return self.done

    async def defer(self, *, ephemeral: bool, thinking: bool) -> None:
        if self.defer_error is not None:
            raise self.defer_error
        self.done = True
        self.deferred.append({"ephemeral": ephemeral, "thinking": thinking})


class _FakeFollowup:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    async def send(self, message: str, *, ephemeral: bool) -> None:
        self.messages.append((message, ephemeral))


class _FakeInteraction:
    def __init__(
        self,
        *,
        done: bool = False,
        defer_error: Exception | None = None,
        edit_error: Exception | None = None,
    ) -> None:
        self.response = _FakeInteractionResponse(done=done, defer_error=defer_error)
        self.followup = _FakeFollowup()
        self.edits: list[str] = []
        self.edit_error = edit_error

    async def edit_original_response(self, *, content: str) -> None:
        if self.edit_error is not None:
            raise self.edit_error
        self.edits.append(content)


def test_interaction_deferred_success_failure_and_already_responded_selection() -> None:
    from apps.discord_bot.main import execute_interaction_command

    async def scenario() -> None:
        success = _FakeInteraction()
        assert await execute_interaction_command(success, lambda: "completed")
        assert success.response.deferred == [{"ephemeral": True, "thinking": True}]
        assert success.edits == ["completed"]
        assert success.followup.messages == []

        failure = _FakeInteraction()
        assert not await execute_interaction_command(
            failure,
            lambda: (_ for _ in ()).throw(RuntimeError("Join a voice channel first.")),
        )
        assert failure.response.deferred
        assert failure.edits == ["Join a voice channel first."]
        assert failure.followup.messages == []

        responded = _FakeInteraction(done=True)
        assert await execute_interaction_command(responded, lambda: "followup")
        assert responded.response.deferred == []
        assert responded.edits == []
        assert responded.followup.messages == [("followup", True)]

    asyncio.run(scenario())


def test_expired_interaction_is_diagnosed_without_running_or_retrying_response() -> None:
    from apps.discord_bot.main import execute_interaction_command

    class UnknownInteraction(Exception):
        code = 10062

    async def scenario() -> None:
        diagnostics: list[tuple[str, dict[str, object]]] = []
        operation_calls = 0

        def operation() -> str:
            nonlocal operation_calls
            operation_calls += 1
            return "must not run"

        interaction = _FakeInteraction(defer_error=UnknownInteraction("expired"))
        assert not await execute_interaction_command(
            interaction,
            operation,
            on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
        )
        assert operation_calls == 0
        assert diagnostics == [("interaction_expired", {"error_type": "UnknownInteraction"})]
        assert interaction.edits == [] and interaction.followup.messages == []

        diagnostics.clear()
        expired_reply = _FakeInteraction(edit_error=UnknownInteraction("expired after work"))
        assert not await execute_interaction_command(
            expired_reply,
            lambda: "completed",
            on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
        )
        assert expired_reply.response.deferred
        assert diagnostics == [("interaction_expired", {"error_type": "UnknownInteraction"})]

    asyncio.run(scenario())


def test_slow_join_defers_and_serializes_activate_against_connected_session() -> None:
    from apps.discord_bot.main import execute_interaction_command

    async def scenario() -> None:
        gateway, adapter, session, *_ = make_session(tts_enabled=False)
        service = DiscordCommandService(adapter=adapter, session=session, guild_id=20)
        context = CommandContext(1, 20, 10)
        start_entered = asyncio.Event()
        release_start = asyncio.Event()
        original_start = session.start

        async def slow_start() -> None:
            start_entered.set()
            await release_start.wait()
            await original_start()

        session.start = slow_start  # type: ignore[method-assign]
        join_interaction = _FakeInteraction()
        join_task = asyncio.create_task(
            execute_interaction_command(
                join_interaction,
                lambda: service.join(context),
                visible=True,
            )
        )
        await start_entered.wait()
        assert join_interaction.response.deferred
        assert gateway.voice_client_connected
        assert service.current_channel_id is None

        activate_interaction = _FakeInteraction()
        activate_task = asyncio.create_task(
            execute_interaction_command(
                activate_interaction,
                lambda: service.activate(context),
                visible=True,
            )
        )
        await asyncio.sleep(0)
        assert activate_interaction.response.deferred
        assert not activate_task.done()

        release_start.set()
        assert await join_task
        assert await activate_task
        assert service.current_channel_id == 10
        service.authorize_same_channel(context)
        assert gateway.connected_channel_id == 10
        assert gateway.is_receiving
        assert "Joined" in join_interaction.edits[0]
        assert "active" in activate_interaction.edits[0]
        await service.leave(context)

    asyncio.run(scenario())


def test_activate_before_join_and_slow_ask_return_clean_deferred_responses() -> None:
    from apps.discord_bot.main import execute_interaction_command

    async def scenario() -> None:
        _gateway, adapter, session, *_ = make_session(tts_enabled=False)
        service = DiscordCommandService(adapter=adapter, session=session, guild_id=20)
        context = CommandContext(1, 20, 10)

        early = _FakeInteraction()
        assert not await execute_interaction_command(
            early,
            lambda: service.activate(context),
            visible=True,
        )
        assert early.response.deferred
        assert early.edits == ["Avalin is not connected to a voice channel."]

        await service.join(context)
        ask_entered = asyncio.Event()
        release_ask = asyncio.Event()

        async def slow_request(text: str) -> None:
            _ = text
            ask_entered.set()
            await release_ask.wait()

        session.manual_request = slow_request  # type: ignore[method-assign]
        ask = _FakeInteraction()
        ask_task = asyncio.create_task(
            execute_interaction_command(
                ask,
                lambda: service.ask(context, "hello"),
                visible=True,
            )
        )
        await ask_entered.wait()
        assert ask.response.deferred and not ask_task.done()
        release_ask.set()
        assert await ask_task
        assert ask.edits == ["Typed request completed through Discord voice playback."]
        await service.leave(context)

    asyncio.run(scenario())


def test_join_errors_are_specific_and_authorization_diagnostics_are_safe() -> None:
    async def scenario() -> None:
        _gateway, adapter, session, *_ = make_session(tts_enabled=False)
        diagnostics: list[tuple[str, dict[str, object]]] = []
        service = DiscordCommandService(
            adapter=adapter,
            session=session,
            guild_id=20,
            on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
        )
        with pytest.raises(PermissionError, match="This server is not allowed"):
            await service.join(CommandContext(1, 999, 10))
        with pytest.raises(ValueError, match="Join a voice channel first"):
            await service.join(CommandContext(1, 20, None))
        with pytest.raises(PermissionError, match="not in the DiscordTalk allowlist"):
            await service.join(CommandContext(1, 20, 999))
        assert [fields["result"] for _event, fields in diagnostics] == [
            "wrong_guild",
            "caller_not_in_voice",
            "channel_not_allowed",
        ]
        assert all(event == "join_authorization" for event, _fields in diagnostics)
        assert all("token" not in fields for _event, fields in diagnostics)
        assert diagnostics[-1][1] == {
            "guild_id": 20,
            "voice_channel_id": 999,
            "channel_allowlist_enabled": True,
            "result": "channel_not_allowed",
        }

    asyncio.run(scenario())


def test_join_moves_between_guild_channels_without_disconnect_and_resets_session() -> None:
    async def scenario() -> None:
        gateway, adapter, session, *_ = make_session(
            tts_enabled=False, allowed_channel_ids=[]
        )
        service = DiscordCommandService(adapter=adapter, session=session, guild_id=20)
        first = CommandContext(1, 20, 10)
        second = CommandContext(1, 20, 11)
        await service.join(first)
        await service.activate(first)
        session.conversation._history.append(object())  # type: ignore[arg-type]
        moved = await service.join(second)
        assert gateway.connected_channels == [10, 11]
        assert gateway.disconnects == 0
        assert gateway.channel_id == 11
        assert service.current_channel_id == 11
        assert not adapter.consent.transcription_active
        assert not gateway.is_receiving
        assert gateway.receive_starts == 1
        assert gateway.receive_stops == 1
        assert session.conversation.history == []
        assert "Listening remains off" in moved
        await service.activate(second)
        assert gateway.is_receiving and gateway.receive_starts == 2
        await service.leave(second)

    asyncio.run(scenario())


def test_manual_mode_requires_slash_request_and_never_responds_to_voice() -> None:
    async def scenario() -> None:
        gateway, adapter, session, _asr, llm, _tts = make_session(tts_enabled=False)
        session.policy.mode = ResponseMode.MANUAL
        service = DiscordCommandService(adapter=adapter, session=session, guild_id=20)
        ctx = CommandContext(1, 20, 10)
        await service.join(ctx)
        await session._process_turn(utterance())
        assert llm.calls == 0
        await service.ask(ctx, "manual hello")
        assert llm.calls == 1
        await service.leave(ctx)
        assert gateway.channel_id is None

    asyncio.run(scenario())


def test_ask_works_in_wake_mode_and_uses_discord_gateway_playback() -> None:
    async def scenario() -> None:
        gateway, adapter, session, _asr, llm, tts = make_session(tts_enabled=True)
        service = DiscordCommandService(adapter=adapter, session=session, guild_id=20)
        ctx = CommandContext(1, 20, 10)
        await service.join(ctx)
        assert not gateway.is_receiving
        result = await service.ask(ctx, "say hello to everyone")
        assert "Discord voice playback" in result
        assert llm.calls == 1
        assert tts.calls == ["First sentence.", "Last part"]
        assert gateway.played == [b"First sentence.", b"Last part"]
        assert not gateway.is_receiving
        await service.leave(ctx)

    asyncio.run(scenario())


def test_voice_status_reports_connection_receive_speakers_queues_and_playback() -> None:
    async def scenario() -> None:
        _gateway, adapter, session, *_ = make_session(tts_enabled=False)
        service = DiscordCommandService(adapter=adapter, session=session, guild_id=20)
        ctx = CommandContext(1, 20, 10)
        disconnected = service.voice_status(ctx)
        assert "connected=no" in disconnected
        assert "voice_client_connected=no" in disconnected
        assert "receive_sink_active=no" in disconnected
        assert "packet_router_alive=no" in disconnected
        assert "voice_client_instance_count=0" in disconnected
        assert "voice_ws_state=disconnected" in disconnected
        assert "reconnect_owner=none" in disconnected
        assert "last_close_code=none" in disconnected
        assert "dave_session_ready=no" in disconnected
        await service.join(ctx)
        joined = service.voice_status(ctx)
        assert "connected=yes" in joined
        assert "voice_client_connected=yes" in joined
        assert "active_guild=20" in joined
        assert "active_voice_channel=10" in joined
        assert "session_channel=10" in joined
        assert "listening_active=no" in joined
        assert "voice_client_instance_count=1" in joined
        assert "voice_session_generation=0" in joined
        assert "receive_sink_generation=0" in joined
        assert "tracked_speakers=0" in joined
        assert "packet_queue=0/250" in joined
        assert "asr_queue=0/2" in joined
        assert "playback=idle" in joined
        await service.activate(ctx)
        active = service.voice_status(ctx)
        assert "listening_active=yes" in active
        assert "receive_sink_active=yes" in active
        await service.leave(ctx)

    asyncio.run(scenario())


def test_no_llm_call_when_wake_name_policy_rejects_discord_turn() -> None:
    async def scenario() -> None:
        _gateway, _adapter, session, _asr, llm, _tts = make_session(
            asr_text="hello without the name", tts_enabled=False
        )
        await session.start()
        await session._process_turn(utterance())
        assert llm.calls == 0
        await session.close()

    asyncio.run(scenario())


def test_transcript_and_assistant_delivery_order_with_concurrent_llm() -> None:
    async def scenario() -> None:
        order: list[str] = []
        posted: list[Transcript] = []
        release_transcript = asyncio.Event()
        assistant_posted = asyncio.Event()

        class Publisher:
            async def __call__(self, transcript: Transcript) -> int:
                order.append("transcript_send_started")
                posted.append(transcript)
                await release_transcript.wait()
                order.append("transcript_send_completed")
                return 99

            async def publish_assistant(self, response: str) -> None:
                assert response.strip()
                order.append("assistant_posted")
                assistant_posted.set()

        class OrderedLLM(FakeLLM):
            def stream(self, messages) -> Iterator[LLMChunk]:
                order.append("llm_started")
                yield from super().stream(messages)

        _gateway, adapter, session, *_ = make_session(
            tts_enabled=False,
            post_transcripts=True,
            post_ai_responses=True,
            transcript_publisher=Publisher(),
        )
        session.llm = OrderedLLM()
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        try:
            await asyncio.wait_for(session._process_turn(utterance()), timeout=2)
            await asyncio.sleep(0)
            assert order == ["transcript_send_started", "llm_started"]
            assert posted[0].text == "Avalin, hello"
            release_transcript.set()
            await asyncio.wait_for(assistant_posted.wait(), timeout=2)
            assert order == [
                "transcript_send_started",
                "llm_started",
                "transcript_send_completed",
                "assistant_posted",
            ]
        finally:
            await session.close()

    asyncio.run(scenario())


def test_transcript_posting_disabled_never_calls_publisher() -> None:
    async def scenario() -> None:
        posted: list[Transcript] = []

        async def publish(transcript: Transcript) -> int:
            posted.append(transcript)
            return 99

        _gateway, adapter, session, *_ = make_session(
            tts_enabled=False,
            post_transcripts=False,
            transcript_publisher=publish,
        )
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        await session._process_turn(utterance())
        assert posted == []
        await session.close()

    asyncio.run(scenario())


def test_empty_final_transcript_is_not_posted() -> None:
    async def scenario() -> None:
        posted: list[Transcript] = []

        async def publish(transcript: Transcript) -> int:
            posted.append(transcript)
            return 99

        _gateway, adapter, session, _asr, llm, _tts = make_session(
            asr_text="   ",
            tts_enabled=False,
            post_transcripts=True,
            transcript_publisher=publish,
        )
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        await session._process_turn(utterance())
        assert posted == []
        assert llm.calls == 0
        await session.close()

    asyncio.run(scenario())


def test_duplicate_finalized_transcript_is_posted_once() -> None:
    async def scenario() -> None:
        posted: list[str] = []

        async def publish(transcript: Transcript) -> int:
            posted.append(transcript.utterance_id)
            return 99

        _gateway, adapter, session, *_ = make_session(
            tts_enabled=False,
            post_transcripts=True,
            transcript_publisher=publish,
        )
        value = utterance()
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        await session._process_turn(value)
        await session._process_turn(value)
        assert posted == [value.utterance_id]
        await session.close()

    asyncio.run(scenario())


def test_transcript_message_uses_display_name_and_safe_fallback() -> None:
    named = Transcript(
        utterance_id="named",
        speaker=SpeakerRef("42", "Sample User", "discord", "20", "10"),
        text="what are we doing tonight?",
    )
    assert format_transcript_message(named) == (
        "🎤 **Sample User:** what are we doing tonight?"
    )

    fallback = Transcript(
        utterance_id="fallback",
        speaker=SpeakerRef("42", "", "discord", "20", "10"),
        text="hello",
    )
    assert format_transcript_message(fallback) == "🎤 **42:** hello"


def test_transcript_publisher_uses_active_session_channel_fallback() -> None:
    class FakeTextChannel:
        def __init__(self) -> None:
            self.guild = SimpleNamespace(id=20)
            self.messages: list[str] = []

        async def send(self, message: str) -> None:
            self.messages.append(message)

    class FakeTextClient:
        def __init__(self, channel) -> None:
            self.channel = channel
            self.lookups: list[int] = []

        def get_channel(self, channel_id: int):
            self.lookups.append(channel_id)
            return self.channel if channel_id == 55 else None

    async def scenario() -> None:
        channel = FakeTextChannel()
        client = FakeTextClient(channel)
        publisher = DiscordTranscriptPublisher(client=client, guild_id=20)
        publisher.set_fallback_channel_id(55)
        transcript = Transcript(
            utterance_id="fallback-channel",
            speaker=SpeakerRef("42", "Sample User", "discord", "20", "10"),
            text="hello",
        )
        assert await publisher(transcript) == 55
        assert client.lookups == [55]
        assert channel.messages == ["🎤 **Sample User:** hello"]

    asyncio.run(scenario())


def test_pipeline_latency_diagnostics_cover_speech_end_to_playback() -> None:
    async def scenario() -> None:
        diagnostics: list[tuple[str, dict[str, object]]] = []

        async def publish(_transcript: Transcript) -> int:
            await asyncio.sleep(0)
            return 99

        gateway, adapter, session, *_ = make_session(
            tts_enabled=True,
            post_transcripts=True,
            transcript_publisher=publish,
            on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
        )
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        session._enqueue_utterance(utterance(), packet(1, b""))
        await session.turn_queue.join()
        await session._transcribed.join()

        fields_by_event = {event: fields for event, fields in diagnostics}
        assert "vad_end" in fields_by_event
        assert "speech_end_to_asr_ms" in fields_by_event["asr_completed"]
        assert "transcript_post_latency_ms" in fields_by_event["transcript_posted"]
        assert "llm_first_token_latency_ms" in fields_by_event["llm_first_token"]
        assert "speech_end_to_llm_completed_ms" in fields_by_event["llm_completed"]
        assert "speech_end_to_tts_started_ms" in fields_by_event["tts_started"]
        assert "speech_end_to_playback_started_ms" in fields_by_event[
            "discord_playback_started"
        ]
        assert "total_speech_end_to_playback_ms" in fields_by_event["speech_played"]
        assert gateway.played
        await session.close()

    asyncio.run(scenario())


def test_pipeline_diagnostics_are_privacy_safe_unless_transcript_debug_is_explicit() -> None:
    async def scenario() -> None:
        _gateway, adapter, session, *_ = make_session(tts_enabled=False)
        diagnostics: list[tuple[str, dict[str, object]]] = []
        session.on_diagnostic = lambda event, fields: diagnostics.append((event, fields))
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        session.accept_packet(packet(1, pcm_stereo(16_000, 16_000)))
        session.accept_packet(packet(1, pcm_stereo(0, 0)))
        await session.packet_queue.join()
        await session.turn_queue.join()
        await session._transcribed.join()
        names = [event for event, _fields in diagnostics]
        assert "asr_started" in names
        assert "asr_completed" in names
        assert "wake_name_accepted" in names
        assert "llm_started" in names
        assert "llm_completed" in names
        assert all("Avalin, hello" not in repr(fields) for _event, fields in diagnostics)

        diagnostics.clear()
        session.debug_transcripts = True
        await session._process_turn(utterance())
        assert any(
            event == "transcript_debug" and fields["text"] == "Avalin, hello"
            for event, fields in diagnostics
        )
        await session.close()

    asyncio.run(scenario())


def test_streamed_llm_accumulates_history_and_speaks_sentence_chunks() -> None:
    async def scenario() -> None:
        gateway, _adapter, session, _asr, llm, tts = make_session()
        await session.start()
        await session._process_turn(utterance())
        assert llm.calls == 1
        assert [message.content for message in session.conversation.history] == [
            "hello",
            "First sentence. Last part",
        ]
        assert tts.calls == ["First sentence.", "Last part"]
        assert gateway.played == [b"First sentence.", b"Last part"]
        assert all(audio.pcm16_mono == b"" for audio in tts.audio_buffers)
        await session.close()

    asyncio.run(scenario())


def test_concurrent_asr_completion_is_reordered_to_turn_fifo() -> None:
    class ReorderingASR(FakeASR):
        def transcribe(self, value: AudioUtterance) -> Transcript:
            if value.speaker.user_id == "1":
                time.sleep(0.05)
            return Transcript(
                utterance_id=value.utterance_id,
                speaker=value.speaker,
                text=f"Avalin, request {value.speaker.user_id}",
            )

    class RecordingLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__(("ok",))
            self.user_order: list[str] = []

        def stream(self, messages) -> Iterator[LLMChunk]:
            self.user_order.append(messages[-1].content)
            yield LLMChunk("ok")

    class ImmediateRouter:
        def __init__(self) -> None:
            self.next_user = 1

        def feed(self, _packet):
            result = utterance(str(self.next_user))
            self.next_user += 1
            return result

        def clear(self):
            return None

        def drop_user(self, _user_id):
            return None

    async def scenario() -> None:
        gateway = FakeGateway()
        adapter = DiscordAdapter(gateway, allowed_channel_ids=[10])
        llm = RecordingLLM()
        session = DiscordVoiceSession(
            adapter=adapter,
            router=ImmediateRouter(),  # type: ignore[arg-type]
            asr=ReorderingASR(),
            llm=llm,
            tts=FakeTTS(),
            policy=ResponsePolicy(mode=ResponseMode.WAKE_NAME, wake_names=["Avalin"]),
            privacy=PrivacyPolicy(),
            conversation=ConversationSession(max_messages=6),
            tts_enabled=False,
            max_concurrent_turns=2,
            turn_queue_size=2,
        )
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        session.accept_packet(packet(1, b""))
        session.accept_packet(packet(2, b""))
        await session.packet_queue.join()
        await session.turn_queue.join()
        await session._transcribed.join()
        assert llm.user_order == ["request 1", "request 2"]
        await session.close()

    asyncio.run(scenario())


def test_recoverable_asr_and_llm_failures_do_not_kill_turn_workers() -> None:
    class FlakyASR(FakeASR):
        def transcribe(self, value: AudioUtterance) -> Transcript:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary ASR failure")
            return Transcript(
                utterance_id=value.utterance_id,
                speaker=value.speaker,
                text="Avalin, second request",
            )

    class FlakyLLM(FakeLLM):
        def stream(self, messages) -> Iterator[LLMChunk]:
            _ = messages
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary LLM failure")
            yield LLMChunk("Recovered.")

    async def scenario() -> None:
        diagnostics: list[str] = []
        _gateway, adapter, session, _asr, llm, _tts = make_session(
            tts_enabled=False,
            on_diagnostic=lambda event, fields: diagnostics.append(event),
        )
        flaky_asr = FlakyASR()
        session.asr = flaky_asr
        await session.start()
        adapter.consent.activate(announce=False, channel_id=10)
        session._enqueue_utterance(utterance("1"))
        session._enqueue_utterance(utterance("2"))
        await session.turn_queue.join()
        await session._transcribed.join()
        assert flaky_asr.calls == 2
        assert llm.calls == 1
        assert "asr_error" in diagnostics

        flaky_llm = FlakyLLM()
        session.llm = flaky_llm
        session._enqueue_utterance(utterance("3"))
        session._enqueue_utterance(utterance("4"))
        await session.turn_queue.join()
        await session._transcribed.join()
        assert flaky_llm.calls == 2
        assert "response_error" in diagnostics
        assert session.conversation.history[-1].content == "Recovered."
        await session.close()

    asyncio.run(scenario())


def test_playback_fifo_empty_audio_error_and_cancel_queue_clear() -> None:
    async def scenario() -> None:
        gateway = FakeGateway()
        tts = FakeTTS()
        controller = DiscordPlaybackController(
            provider=tts,
            gateway=gateway,
            self_guard=SelfHearingGuard(),
            queue_size=3,
        )
        await controller.start()
        response = controller.begin_response()
        await controller.enqueue("one", response_id=response)
        await controller.enqueue("two", response_id=response)
        await controller.wait_until_idle()
        assert tts.calls == ["one", "two"]
        assert gateway.played == [b"one", b"two"]
        response = controller.begin_response()
        await controller.enqueue("cancelled", response_id=response)
        await controller.cancel()
        assert controller.queue_depth == 0 and gateway.stops == 1
        await controller.close()

        errors: list[str] = []
        empty = DiscordPlaybackController(
            provider=FakeTTS(empty=True),
            gateway=FakeGateway(),
            self_guard=SelfHearingGuard(),
            on_diagnostic=lambda event, fields: errors.append(event),
        )
        await empty.start()
        response = empty.begin_response()
        await empty.enqueue("empty", response_id=response)
        await empty.wait_until_idle()
        assert errors == ["tts_queued", "tts_started", "playback_error"]
        await empty.close()

    asyncio.run(scenario())


def test_tts_worker_survives_one_recoverable_synthesis_failure() -> None:
    class FlakyTTS(FakeTTS):
        def synthesize(self, text: str) -> AudioChunk:
            if not self.calls:
                self.calls.append(text)
                raise RuntimeError("temporary TTS failure")
            return super().synthesize(text)

    async def scenario() -> None:
        gateway = FakeGateway()
        tts = FlakyTTS()
        diagnostics: list[str] = []
        controller = DiscordPlaybackController(
            provider=tts,
            gateway=gateway,
            self_guard=SelfHearingGuard(),
            on_diagnostic=lambda event, fields: diagnostics.append(event),
        )
        await controller.start()
        response = controller.begin_response()
        await controller.enqueue("fails", response_id=response)
        await controller.wait_until_idle()
        response = controller.begin_response()
        await controller.enqueue("works", response_id=response)
        await controller.wait_until_idle()
        assert "playback_error" in diagnostics
        assert gateway.played == [b"works"]
        await controller.close()

    asyncio.run(scenario())


def test_turn_queue_drop_is_visible_and_audio_is_cleared() -> None:
    _gateway, _adapter, session, *_ = make_session(tts_enabled=False)
    session.turn_queue = asyncio.Queue(maxsize=1)
    first = utterance("1")
    dropped = utterance("2")
    session._enqueue_utterance(first)
    session._enqueue_utterance(dropped)
    assert session.dropped_turns == 1
    assert dropped.pcm16_mono == b""


def test_packet_ingress_queue_is_bounded_and_drops_pcm_safely() -> None:
    _gateway, _adapter, session, *_ = make_session(tts_enabled=False)
    session.packet_queue = asyncio.Queue(maxsize=1)
    session._started = True
    kept = packet(1, b"kept")
    dropped = packet(2, b"secret-pcm")
    session.accept_packet(kept)
    session.accept_packet(dropped)
    assert session.dropped_packets == 1
    assert dropped.pcm16 == b""


def test_receive_watchdog_recovers_stopped_sink() -> None:
    async def scenario() -> None:
        state = {"healthy": False}

        async def recover() -> None:
            state["healthy"] = True

        watchdog = ReceiveWatchdog(is_healthy=lambda: state["healthy"], recover=recover)
        assert await watchdog.check_once()
        assert watchdog.recovery_count == 1

    asyncio.run(scenario())


def test_4006_fresh_session_replaces_old_sink_once_and_uses_new_dave_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from discordtalk.adapters.discord.gateway import DiscordPyVoiceGateway

    class FakeDAVE:
        ready = True

        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    class OldSink:
        def __init__(self) -> None:
            self.destroyed = False

        def cleanup(self) -> None:
            self.destroyed = True

    class Runner:
        @staticmethod
        def done() -> bool:
            return False

    old_dave = FakeDAVE()
    new_dave = FakeDAVE()
    connection = SimpleNamespace(
        state=SimpleNamespace(name="connected"),
        _runner=Runner(),
        discordtalk_session_generation=2,
        discordtalk_reconnect_attempt=1,
        discordtalk_last_close_code=4006,
        dave_session=new_dave,
        dave_protocol_version=1,
        dave_pending_transitions={},
    )
    old_sink = OldSink()

    class VoiceClient:
        def __init__(self) -> None:
            self._connection = connection
            self.connected = True
            self.listening = True
            self.sink = old_sink
            self.after = None
            self.channel = SimpleNamespace(id=10, guild=SimpleNamespace(id=20))

        def is_connected(self) -> bool:
            return self.connected

        def is_listening(self) -> bool:
            return self.listening

        def stop_listening(self) -> None:
            self.listening = False
            self.sink.cleanup()
            if self.after is not None:
                self.after(None)

    voice_client = VoiceClient()
    client = SimpleNamespace(voice_clients=[voice_client])
    diagnostics: list[tuple[str, dict[str, object]]] = []
    gateway = DiscordPyVoiceGateway(
        client, on_diagnostic=lambda event, fields: diagnostics.append((event, fields))
    )
    gateway._voice_client = voice_client
    gateway._channel_id = 10
    gateway._connection_expected = True
    gateway._receive_requested = True
    gateway._receive_sink_generation = 1
    gateway._sink = old_sink

    new_sink = object()

    def start_new_sink(discord, voice_recv) -> None:
        _ = discord, voice_recv
        gateway._receive_sink_generation += 1
        gateway._sink = new_sink
        voice_client.sink = new_sink
        voice_client.listening = True

    monkeypatch.setattr(gateway, "_start_listening", start_new_sink)
    monkeypatch.setattr(
        "discordtalk.adapters.discord.gateway.check_discord_imports",
        lambda: (object(), object()),
    )

    async def scenario() -> None:
        gateway._loop = asyncio.get_running_loop()
        gateway._on_voice_ready(voice_client, 2, False)
        first_task = gateway._receive_refresh_task
        gateway._on_voice_ready(voice_client, 2, False)
        assert gateway._receive_refresh_task is first_task
        assert first_task is not None
        await first_task

    asyncio.run(scenario())
    assert gateway.last_close_code == 4006
    assert gateway.reconnect_owner == "discord.py"
    assert gateway.voice_session_generation == 2
    assert gateway.reconnect_attempt == 1
    assert gateway.dave_session_ready
    assert connection.dave_session is new_dave and connection.dave_session is not old_dave
    assert old_sink.destroyed
    assert gateway._sink is new_sink
    assert gateway.receive_sink_generation == 2
    assert [name for name, _fields in diagnostics].count("receive_sink_reattached") == 1
    assert all(
        forbidden not in repr(diagnostics).lower()
        for forbidden in ("voice_token", "encryption_key", "pcm16", "payload_bytes")
    )


def test_voice_close_4006_requires_fresh_session_not_resume() -> None:
    assert voice_close_reconnect_mode(4006) == "fresh_session"
    assert voice_close_reconnect_mode(4009) == "fresh_session"
    assert voice_close_reconnect_mode(4015) == "resume"
    assert voice_close_reconnect_mode(4014) == "stop"


def test_resumed_voice_session_preserves_receive_sink_and_dave_state() -> None:
    from discordtalk.adapters.discord.gateway import DiscordPyVoiceGateway

    dave_session = SimpleNamespace(ready=True)
    connection = SimpleNamespace(
        state=SimpleNamespace(name="connected"),
        discordtalk_session_generation=2,
        discordtalk_reconnect_attempt=1,
        discordtalk_last_close_code=4015,
        dave_session=dave_session,
    )
    voice_client = SimpleNamespace(_connection=connection)
    gateway = DiscordPyVoiceGateway(SimpleNamespace())
    gateway._voice_client = voice_client
    gateway._receive_requested = True
    old_sink = object()
    gateway._sink = old_sink

    async def scenario() -> None:
        gateway._loop = asyncio.get_running_loop()
        gateway._on_voice_ready(voice_client, 2, True)
        await asyncio.sleep(0)

    asyncio.run(scenario())
    assert gateway._receive_refresh_task is None
    assert gateway._sink is old_sink
    assert connection.dave_session is dave_session


def test_watchdog_defers_to_discord_py_transport_reconnect_and_only_repairs_sink() -> None:
    from apps.discord_bot.main import discord_receive_healthy, recover_discord_receive

    class Gateway:
        transport_reconnecting = True
        reconnect_owner = "discord.py"
        reconnect_attempt = 1
        voice_ws_state = "websocket_connected"
        last_close_code = 4006
        voice_client_connected = False
        is_receiving = False
        packet_router_alive = False

        def __init__(self) -> None:
            self.receive_restarts = 0

        async def restart_receive(self) -> None:
            self.receive_restarts += 1

    gateway = Gateway()
    diagnostics: list[tuple[str, dict[str, object]]] = []

    async def scenario() -> None:
        assert discord_receive_healthy(
            gateway, receive_enabled=True, listening_active=True
        )
        result = await recover_discord_receive(
            gateway,
            session_channel_id=10,
            listening_active=True,
            on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
        )
        assert result == "delegated"
        assert gateway.receive_restarts == 0

        gateway.transport_reconnecting = False
        gateway.voice_client_connected = True
        assert not discord_receive_healthy(
            gateway, receive_enabled=True, listening_active=True
        )
        result = await recover_discord_receive(
            gateway,
            session_channel_id=10,
            listening_active=True,
        )
        assert result == "restarted"
        assert gateway.receive_restarts == 1

    asyncio.run(scenario())
    assert diagnostics == [
        (
            "voice_reconnect_delegated",
            {
                "reconnect_owner": "discord.py",
                "reconnect_attempt": 1,
                "voice_ws_state": "websocket_connected",
                "last_close_code": 4006,
            },
        )
    ]


def test_closed_voice_websocket_is_reconnecting_even_before_state_flag_changes() -> None:
    from discordtalk.adapters.discord.gateway import DiscordPyVoiceGateway

    connection = SimpleNamespace(
        state=SimpleNamespace(name="connected"),
        ws=SimpleNamespace(closed=True),
        _runner=SimpleNamespace(done=lambda: False),
    )
    voice_client = SimpleNamespace(
        _connection=connection,
        is_connected=lambda: True,
        channel=SimpleNamespace(id=10, guild=SimpleNamespace(id=20)),
    )
    gateway = DiscordPyVoiceGateway(SimpleNamespace(voice_clients=[voice_client]))
    gateway._voice_client = voice_client
    gateway._channel_id = 10
    gateway._connection_expected = True

    assert not gateway.voice_client_connected
    assert gateway.voice_ws_state == "closed"
    assert gateway.transport_reconnecting
    assert gateway.voice_client_instance_count == 1


def test_intentional_leave_clears_dave_sink_and_prevents_reconnect() -> None:
    from discordtalk.adapters.discord.gateway import DiscordPyVoiceGateway

    class DAVE:
        ready = True

        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    dave = DAVE()
    connection = SimpleNamespace(
        state=SimpleNamespace(name="connected"),
        _runner=None,
        dave_session=dave,
        dave_protocol_version=1,
        dave_pending_transitions={7: 1},
        discordtalk_session_generation=1,
    )

    class VoiceClient:
        def __init__(self) -> None:
            self._connection = connection
            self.channel = SimpleNamespace(id=10, guild=SimpleNamespace(id=20))
            self.connected = True
            self.listening = True
            self.disconnect_calls = 0

        def is_connected(self) -> bool:
            return self.connected

        def is_listening(self) -> bool:
            return self.listening

        def is_playing(self) -> bool:
            return False

        def stop_listening(self) -> None:
            self.listening = False

        async def disconnect(self, *, force: bool) -> None:
            assert force
            self.disconnect_calls += 1
            self.connected = False

    voice_client = VoiceClient()
    gateway = DiscordPyVoiceGateway(SimpleNamespace(voice_clients=[voice_client]))
    gateway._voice_client = voice_client
    gateway._channel_id = 10
    gateway._connection_expected = True
    gateway._receive_requested = True
    gateway._sink = object()

    asyncio.run(gateway.disconnect())
    assert voice_client.disconnect_calls == 1
    assert dave.reset_calls == 1
    assert connection.dave_session is None
    assert connection.dave_protocol_version == 0
    assert connection.dave_pending_transitions == {}
    assert gateway._voice_client is None
    assert gateway._sink is None
    assert not gateway.transport_reconnecting
    assert gateway.reconnect_owner == "none"


def test_single_instance_lock_rejects_duplicate_and_releases(tmp_path: Path) -> None:
    from apps.discord_bot.main import DiscordTalkInstanceLock

    first = DiscordTalkInstanceLock(20, directory=tmp_path)
    duplicate = DiscordTalkInstanceLock(20, directory=tmp_path)
    replacement = DiscordTalkInstanceLock(20, directory=tmp_path)
    assert first.acquire()
    try:
        assert not duplicate.acquire()
    finally:
        first.release()
    assert replacement.acquire()
    replacement.release()


def test_persistent_receive_failures_use_bounded_recovery_backoff() -> None:
    async def scenario() -> None:
        state = {"healthy": False}
        recoveries = 0
        diagnostics: list[tuple[str, dict[str, object]]] = []

        async def recover() -> None:
            nonlocal recoveries
            recoveries += 1
            state["healthy"] = True

        watchdog = ReceiveWatchdog(
            is_healthy=lambda: state["healthy"],
            recover=recover,
            interval_s=0.05,
            max_backoff_s=0.2,
            on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
        )
        for _ in range(4):
            state["healthy"] = False
            assert await watchdog.check_once()

        assert recoveries == 4
        delays = [float(fields["backoff_seconds"]) for _, fields in diagnostics]
        assert delays == [0.05, 0.1, 0.2, 0.2]

    asyncio.run(scenario())


def test_clean_discord_dependency_import_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "discord" or name.startswith("discord.ext"):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(DiscordDependencyError, match="pip install"):
        check_discord_imports()


def test_discord_cli_dry_run_never_connects_or_prints_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from apps.discord_bot import main as bot_main
    from discordtalk.core import config

    settings = Settings(
        discordtalk_discord_token="do-not-display-this-token",
        discordtalk_discord_guild_id="20",
        discordtalk_discord_allowed_channel_ids="10",
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    assert bot_main.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "token_configured=True" in output
    assert "do-not-display-this-token" not in output


def test_discord_cli_check_config_accepts_empty_channel_allowlist_and_redacts_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from apps.discord_bot import main as bot_main
    from discordtalk.core import config

    settings = Settings(
        discordtalk_discord_token="never-print-this-token",
        discordtalk_discord_guild_id="20",
        discordtalk_discord_allowed_channel_ids="",
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    assert bot_main.main(["--check-config"]) == 0
    output = capsys.readouterr().out
    assert "configuration=valid" in output
    assert "allowed_channel_ids=[]" in output
    assert "channel_allowlisting=False" in output
    assert "never-print-this-token" not in output


def test_discord_cli_check_config_reports_missing_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from apps.discord_bot import main as bot_main
    from discordtalk.core import config

    settings = Settings(
        discordtalk_discord_token="",
        discordtalk_discord_guild_id="",
        discordtalk_discord_allowed_channel_ids="10",
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    assert bot_main.main(["--check-config"]) == 2
    assert "not configured" in capsys.readouterr().out


def test_privacy_path_never_writes_audio_or_transcripts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    writes: list[Path] = []
    original = Path.write_bytes

    def tracked(self: Path, data: bytes) -> int:
        writes.append(self)
        return original(self, data)

    monkeypatch.setattr(Path, "write_bytes", tracked)
    router = make_router()
    router.feed(packet(1, pcm_stereo(16_000, 16_000)))
    result = router.feed(packet(1, pcm_stereo(0, 0)))
    assert result is not None
    result.clear_audio()
    router.clear()
    assert writes == []
    assert list(tmp_path.iterdir()) == []


def test_pcm_fixture_is_valid_signed_audio() -> None:
    samples = np.frombuffer(pcm_stereo(100, -100, frames=4), dtype="<i2")
    assert samples.tolist() == [100, -100] * 4
    assert math.isfinite(float(samples.mean()))


def test_smart_transcript_session_posts_only_turns_that_engage_avalin() -> None:
    posted: list[str] = []

    async def publish(item: Transcript) -> int:
        posted.append(item.text)
        return 99

    async def scenario() -> None:
        _gateway, adapter, session, asr, llm, _tts = make_session(
            tts_enabled=False,
            post_transcripts=True,
            transcript_mode="smart",
            transcript_publisher=publish,
        )
        adapter.consent.transcription_active = True
        asr.text = "We are just talking to each other."
        await session._process_turn(utterance())
        await asyncio.sleep(0)
        assert posted == []
        assert llm.calls == 0

        asr.text = "Avalin, say hello."
        await session._process_turn(utterance())
        await asyncio.sleep(0)
        assert posted == ["Avalin, say hello."]
        assert llm.calls == 1

    asyncio.run(scenario())


def test_new_turn_generation_cancels_stale_stream_before_history_or_playback() -> None:
    class BlockingLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__()
            self.first = threading.Event()
            self.release = threading.Event()

        def stream(self, messages) -> Iterator[LLMChunk]:
            _ = messages
            yield LLMChunk("Old answer starts")
            self.first.set()
            self.release.wait(timeout=2)
            yield LLMChunk(" and must be stale.")

    async def scenario() -> None:
        _gateway, _adapter, session, _asr, _llm, _tts = make_session(tts_enabled=False)
        blocking = BlockingLLM()
        session.llm = blocking
        generation = asyncio.create_task(session._generate_and_speak("old request"))
        assert await asyncio.to_thread(blocking.first.wait, 1)
        await session._cancel_active_response(reason="newer_turn", user_id="1")
        blocking.release.set()
        from discordtalk.adapters.discord.runtime import LLMGenerationCancelled

        with pytest.raises(LLMGenerationCancelled):
            await generation
        assert session.conversation.history == []

    asyncio.run(scenario())


def test_crypto_recovery_threshold_schedules_only_one_sink_restart() -> None:
    from discordtalk.adapters.discord.gateway import DiscordPyVoiceGateway

    async def scenario() -> None:
        gateway = DiscordPyVoiceGateway(
            SimpleNamespace(voice_clients=[]),
            crypto_error_threshold=3,
            recovery_cooldown_seconds=5,
        )
        gateway._loop = asyncio.get_running_loop()
        restarts = 0

        async def restart() -> None:
            nonlocal restarts
            restarts += 1

        gateway.restart_receive = restart  # type: ignore[method-assign]
        fields = {
            "ssrc": 1,
            "consecutive_errors": 3,
            "recovery_threshold": 3,
            "threshold_reached": True,
        }
        gateway._diagnostic("voice_crypto_error", fields)
        gateway._diagnostic("voice_crypto_error", fields)
        await asyncio.sleep(0.01)
        assert restarts == 1

    asyncio.run(scenario())
