from __future__ import annotations

import asyncio
import builtins
import math
import struct
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from discordtalk.adapters.discord import (
    CommandContext,
    DiscordAdapter,
    DiscordAudioPacket,
    DiscordCommandService,
    DiscordDependencyError,
    DiscordPlaybackController,
    DiscordVoiceGateway,
    DiscordVoiceSession,
    PerUserAudioRouter,
    ReceiveWatchdog,
    check_discord_imports,
    discord_pcm_to_asr,
    downmix_pcm16,
    pcm16_mono_to_discord,
)
from discordtalk.core.config.settings import ResponseMode, Settings
from discordtalk.core.conversation.events import AudioUtterance, SpeakerRef, Transcript
from discordtalk.core.conversation.policy import ResponsePolicy
from discordtalk.core.conversation.session import ConversationSession
from discordtalk.core.privacy import ConsentState, PrivacyPolicy, SelfHearingGuard
from discordtalk.providers.asr.base import ASRProvider
from discordtalk.providers.llm.base import LLMChunk, LLMProvider
from discordtalk.providers.tts.base import AudioChunk, TTSProvider
from discordtalk.providers.vad import create_vad
from discordtalk.providers.vad.base import VADConfig


class FakeGateway(DiscordVoiceGateway):
    def __init__(self) -> None:
        self.handler = None
        self.channel_id: int | None = None
        self.played: list[bytes] = []
        self.stops = 0

    async def connect(self, channel_id: int) -> None:
        self.channel_id = channel_id

    async def disconnect(self) -> None:
        self.channel_id = None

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


def make_session(*, asr_text: str = "Avalin, hello", tts_enabled: bool = True):
    gateway = FakeGateway()
    consent = ConsentState()
    adapter = DiscordAdapter(
        gateway,
        consent=consent,
        self_guard=SelfHearingGuard(bot_user_id=999),
        allowed_channel_ids=[10],
    )
    asr = FakeASR(asr_text)
    llm = FakeLLM()
    tts = FakeTTS()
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
    adapter = DiscordAdapter(
        gateway,
        consent=consent,
        self_guard=SelfHearingGuard(bot_user_id=99),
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
    gateway.handler(packet(1, b""))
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
        assert "until `/activate`" in joined
        assert "active" in service.activate(ctx)
        assert adapter.consent.transcription_active
        assert gateway.handler is not None
        gateway.handler(packet(2, pcm_stereo(16_000, 16_000)))
        await session.packet_queue.join()
        assert session.router.active_user_ids == (2,)
        await service.deactivate(ctx)
        assert not adapter.consent.transcription_active
        assert session.router.active_user_ids == ()
        service.activate(ctx)
        await service.ignore_me(ctx)
        assert 1 in adapter.consent.ignored_user_ids
        service.unignore_me(ctx)
        assert 1 not in adapter.consent.ignored_user_ids
        session.conversation._history.append(object())  # type: ignore[arg-type]
        await service.clear_history(ctx)
        assert session.conversation.history == []
        await service.leave(ctx)
        assert gateway.channel_id is None
        assert not adapter.consent.transcription_active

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
        assert errors == ["playback_error"]
        await empty.close()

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


def test_discord_cli_check_config_reports_missing_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from apps.discord_bot import main as bot_main
    from discordtalk.core import config

    settings = Settings(discordtalk_discord_allowed_channel_ids="10")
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
