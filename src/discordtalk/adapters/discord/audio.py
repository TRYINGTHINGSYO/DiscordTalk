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
    ) -> None:
        self.vad_factory = vad_factory
        self.output_sample_rate = output_sample_rate
        self.max_utterance_s = max_utterance_s
        self.min_speech_ms = min_speech_ms
        self._users: dict[int, _UserAudioState] = {}
        self._lock = RLock()

    @property
    def active_user_ids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._users)

    def _new_state(self, packet: DiscordAudioPacket) -> _UserAudioState:
        vad = self.vad_factory()
        vad.load()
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
            state = self._users.get(packet.user_id)
            if state is None:
                state = self._new_state(packet)
                self._users[packet.user_id] = state
            pcm_asr = discord_pcm_to_asr(
                packet.pcm16,
                input_sample_rate=packet.sample_rate,
                channels=packet.channels,
                output_sample_rate=self.output_sample_rate,
            )
            audio = pcm16_bytes_to_f32(pcm_asr)
            result = state.vad.process(audio, self.output_sample_rate)
            return state.collector.feed(pcm_asr, result)

    def drop_user(self, user_id: int) -> None:
        with self._lock:
            state = self._users.pop(user_id, None)
            if state is not None:
                state.clear()
                state.vad.unload()

    def clear(self) -> None:
        with self._lock:
            for user_id in tuple(self._users):
                self.drop_user(user_id)
