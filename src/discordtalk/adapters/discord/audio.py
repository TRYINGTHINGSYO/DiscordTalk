"""Per-user Discord PCM conversion, VAD, and memory-only turn buffering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock

import numpy as np

from discordtalk.adapters.discord.adapter import DiscordAudioPacket
from discordtalk.core.conversation.events import AudioUtterance, SpeakerRef
from discordtalk.providers.vad.base import VADProvider
from discordtalk.voice.capture import TurnCollector
from discordtalk.voice.io import f32_to_pcm16_bytes, pcm16_bytes_to_f32, resample_linear

VADFactory = Callable[[], VADProvider]
DiagnosticSink = Callable[[str, dict[str, object]], None]


def downmix_pcm16(pcm16: bytes, channels: int) -> np.ndarray:
    """Decode interleaved signed PCM16 and average channels into float32 mono."""
    if channels < 1:
        raise ValueError("Discord PCM channel count must be at least one.")
    samples = np.frombuffer(pcm16, dtype="<i2")
    usable = samples.size - (samples.size % channels)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    frames = samples[:usable].reshape(-1, channels).astype(np.float32)
    return np.mean(frames, axis=1, dtype=np.float32) / 32768.0


def discord_pcm_to_asr(
    pcm16: bytes,
    *,
    input_sample_rate: int = 48_000,
    channels: int = 2,
    output_sample_rate: int = 16_000,
) -> bytes:
    """Convert Discord's decoded PCM to mono PCM16 suitable for ASR/VAD."""
    mono = downmix_pcm16(pcm16, channels)
    resampled = resample_linear(mono, input_sample_rate, output_sample_rate)
    return f32_to_pcm16_bytes(resampled)


@dataclass(slots=True)
class _UserAudioState:
    vad: VADProvider
    collector: TurnCollector

    def clear(self) -> None:
        self.collector.clear()
        self.vad.reset()


class PerUserAudioRouter:
    """Maintain completely independent VAD and turn buffers for each Discord user."""

    def __init__(
        self,
        *,
        vad_factory: VADFactory,
        output_sample_rate: int = 16_000,
        max_utterance_s: float = 20.0,
        min_speech_ms: int = 250,
        on_diagnostic: DiagnosticSink | None = None,
    ) -> None:
        self.vad_factory = vad_factory
        self.output_sample_rate = output_sample_rate
        self.max_utterance_s = max_utterance_s
        self.min_speech_ms = min_speech_ms
        self.on_diagnostic = on_diagnostic
        self._users: dict[int, _UserAudioState] = {}
        self._speaker_packet_counts: dict[int, int] = {}
        self.finalized_turn_count = 0
        self._vad_load_error_type: str | None = None
        self._lock = RLock()

    @property
    def active_user_ids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._users)

    @property
    def speaker_packet_counts(self) -> dict[int, int]:
        with self._lock:
            return dict(self._speaker_packet_counts)

    @property
    def silero_model_load_count(self) -> int:
        return int(getattr(self.vad_factory, "model_load_count", 0))

    def _new_state(self, packet: DiscordAudioPacket) -> _UserAudioState:
        vad = self.vad_factory()
        vad.load()
        if self.on_diagnostic is not None:
            self.on_diagnostic(
                "vad_stream_ready",
                {
                    "user_id": packet.user_id,
                    "provider": vad.name,
                    "silero_model_load_count": self.silero_model_load_count,
                },
            )
        speaker = SpeakerRef(
            user_id=str(packet.user_id),
            display_name=packet.display_name,
            source="discord",
            guild_id=str(packet.guild_id) if packet.guild_id is not None else None,
            channel_id=str(packet.channel_id) if packet.channel_id is not None else None,
        )
        return _UserAudioState(
            vad=vad,
            collector=TurnCollector(
                speaker=speaker,
                sample_rate=self.output_sample_rate,
                max_utterance_s=self.max_utterance_s,
                min_speech_ms=self.min_speech_ms,
            ),
        )

    def feed(self, packet: DiscordAudioPacket) -> AudioUtterance | None:
        with self._lock:
            if self._vad_load_error_type is not None:
                return None
            state = self._users.get(packet.user_id)
            if state is None:
                try:
                    state = self._new_state(packet)
                except Exception as exc:
                    self._vad_load_error_type = type(exc).__name__
                    if self.on_diagnostic is not None:
                        self.on_diagnostic(
                            "vad_load_failed",
                            {"error_type": self._vad_load_error_type},
                        )
                    raise
                self._users[packet.user_id] = state
            self._speaker_packet_counts[packet.user_id] = (
                self._speaker_packet_counts.get(packet.user_id, 0) + 1
            )
            pcm_asr = discord_pcm_to_asr(
                packet.pcm16,
                input_sample_rate=packet.sample_rate,
                channels=packet.channels,
                output_sample_rate=self.output_sample_rate,
            )
            audio = pcm16_bytes_to_f32(pcm_asr)
            result = state.vad.process(audio, self.output_sample_rate)
            if result.speech_started and self.on_diagnostic is not None:
                self.on_diagnostic(
                    "speech_started",
                    {
                        "user_id": packet.user_id,
                        "guild_id": packet.guild_id,
                        "channel_id": packet.channel_id,
                    },
                )
            utterance = state.collector.feed(pcm_asr, result)
            if utterance is not None or result.discarded_short:
                state.vad.reset()
            if utterance is not None and self.on_diagnostic is not None:
                self.finalized_turn_count += 1
                self.on_diagnostic(
                    "speech_ended",
                    {
                        "user_id": packet.user_id,
                        "guild_id": packet.guild_id,
                        "channel_id": packet.channel_id,
                        "duration_ms": round(utterance.duration_s * 1000),
                    },
                )
                self.on_diagnostic(
                    "turn_finalized",
                    {
                        "user_id": packet.user_id,
                        "duration_ms": round(utterance.duration_s * 1000),
                        "finalized_turn_count": self.finalized_turn_count,
                    },
                )
            elif utterance is not None:
                self.finalized_turn_count += 1
            return utterance

    def drop_user(self, user_id: int) -> None:
        with self._lock:
            state = self._users.pop(user_id, None)
            if state is not None:
                state.clear()
                state.vad.unload()
            self._speaker_packet_counts.pop(user_id, None)

    def clear(self) -> None:
        with self._lock:
            for user_id in tuple(self._users):
                self.drop_user(user_id)
            self._speaker_packet_counts.clear()
