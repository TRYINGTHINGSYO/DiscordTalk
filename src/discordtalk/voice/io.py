"""Audio utilities: resampling, per-user buffers, local mic/speaker I/O."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from time import time

import numpy as np

from discordtalk.core.conversation.events import AudioUtterance, SpeakerRef


def pcm16_bytes_to_f32(pcm16: bytes) -> np.ndarray:
    if not pcm16:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def f32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Lightweight linear resampler (swap for soxr/librosa later if needed)."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    duration = samples.size / float(src_rate)
    dst_count = max(1, round(duration * dst_rate))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_count, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


@dataclass
class SpeakerBuffer:
    speaker: SpeakerRef
    sample_rate: int
    chunks: deque[bytes] = field(default_factory=deque)
    started_at: float | None = None
    last_audio_at: float | None = None

    def append(self, pcm16: bytes, *, now: float | None = None) -> None:
        ts = now if now is not None else time()
        if self.started_at is None:
            self.started_at = ts
        self.last_audio_at = ts
        if pcm16:
            self.chunks.append(pcm16)

    def clear(self) -> None:
        self.chunks.clear()
        self.started_at = None
        self.last_audio_at = None

    def finalize(self, *, ended_at: float | None = None) -> AudioUtterance:
        pcm = b"".join(self.chunks)
        started = self.started_at or time()
        ended = ended_at if ended_at is not None else (self.last_audio_at or time())
        utterance = AudioUtterance(
            speaker=self.speaker,
            pcm16_mono=pcm,
            sample_rate=self.sample_rate,
            started_at=started,
            ended_at=ended,
        )
        self.clear()
        return utterance


class SpeakerBufferBank:
    """One audio buffer per Discord/local speaker — never mix before ASR."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self._buffers: dict[str, SpeakerBuffer] = {}

    def get(self, speaker: SpeakerRef) -> SpeakerBuffer:
        buf = self._buffers.get(speaker.user_id)
        if buf is None:
            buf = SpeakerBuffer(speaker=speaker, sample_rate=self.sample_rate)
            self._buffers[speaker.user_id] = buf
        else:
            buf.speaker = speaker
        return buf

    def drop(self, user_id: str) -> None:
        self._buffers.pop(user_id, None)

    def clear_all(self) -> None:
        for buf in self._buffers.values():
            buf.clear()
        self._buffers.clear()


class AudioInput(ABC):
    """Microphone or other local capture source."""

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @abstractmethod
    def read(self, frames: int) -> bytes:
        """Return PCM16 mono bytes."""

    @abstractmethod
    def frames(self) -> Iterator[bytes]:
        ...


class AudioOutput(ABC):
    """Local speakers / headphones."""

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @abstractmethod
    def play(self, pcm16_mono: bytes, sample_rate: int) -> None:
        ...

    @abstractmethod
    def interrupt(self) -> None:
        ...


class SoundDeviceMicrophone(AudioInput):
    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        channels: int = 1,
        device: int | str | None = None,
        block_size: int = 960,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device
        self.block_size = block_size
        self._stream = None

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=self.block_size,
            device=self.device,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def read(self, frames: int) -> bytes:
        if self._stream is None:
            raise RuntimeError("Microphone not started")
        data, _overflowed = self._stream.read(frames)
        return bytes(data)

    def frames(self) -> Iterator[bytes]:
        while self._stream is not None:
            yield self.read(self.block_size)


class SoundDeviceSpeaker(AudioOutput):
    def __init__(
        self,
        *,
        sample_rate: int = 24_000,
        device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._interrupted = False

    def start(self) -> None:
        import sounddevice as sd

        sd.check_output_settings(
            device=self.device,
            channels=1,
            dtype="float32",
            samplerate=self.sample_rate,
        )
        self._interrupted = False

    def stop(self) -> None:
        self.interrupt()

    def play(self, pcm16_mono: bytes, sample_rate: int) -> None:
        import sounddevice as sd

        self._interrupted = False
        audio = pcm16_bytes_to_f32(pcm16_mono)
        if sample_rate != self.sample_rate:
            audio = resample_linear(audio, sample_rate, self.sample_rate)
            sample_rate = self.sample_rate
        # Blocking by design: PlaybackController owns one worker and prevents overlap.
        if not self._interrupted:
            sd.play(audio, samplerate=sample_rate, device=self.device, blocking=True)

    def interrupt(self) -> None:
        import sounddevice as sd

        self._interrupted = True
        sd.stop()


# Convenience aliases for registry-style construction later
MicFactory = Callable[..., AudioInput]
SpeakerFactory = Callable[..., AudioOutput]
