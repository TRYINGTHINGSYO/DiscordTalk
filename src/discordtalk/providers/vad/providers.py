"""Silero VAD + energy-based stub for offline tests."""

from __future__ import annotations

import numpy as np

from discordtalk.providers.vad.base import VADConfig, VADProvider, VADResult, VADState, register_vad

# Silero expects 512-sample windows at 16 kHz (256 at 8 kHz).
_SILERO_WINDOW_16K = 512


class SileroVAD(VADProvider):
    name = "silero"

    def __init__(self, config: VADConfig) -> None:
        self.config = config
        self._model = None
        self._pending = np.zeros(0, dtype=np.float32)
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "torch is required for Silero VAD. Install with: pip install -e \".[vad]\""
            ) from exc
        self._model, _utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self.reset()

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def _silence_needed(self, sample_rate: int) -> int:
        return max(1, int(self.config.silence_ms * sample_rate / 1000))

    def _min_speech_needed(self, sample_rate: int) -> int:
        return max(1, int(self.config.min_speech_ms * sample_rate / 1000))

    def process(self, pcm_f32_mono: np.ndarray, sample_rate: int) -> VADResult:
        if self._model is None:
            raise RuntimeError("VAD model not loaded. Call load() first.")
        if sample_rate not in (8_000, 16_000):
            raise ValueError(f"Silero VAD supports 8 kHz or 16 kHz, got {sample_rate}")

        import torch

        window = _SILERO_WINDOW_16K if sample_rate == 16_000 else 256
        if pcm_f32_mono.dtype != np.float32:
            pcm_f32_mono = pcm_f32_mono.astype(np.float32, copy=False)
        if pcm_f32_mono.size:
            self._pending = np.concatenate([self._pending, pcm_f32_mono])

        speech_started = False
        turn_complete = False
        discarded_short = False
        last_prob = 0.0

        while self._pending.size >= window:
            frame = self._pending[:window]
            self._pending = self._pending[window:]
            with torch.no_grad():
                last_prob = float(self._model(torch.from_numpy(frame), sample_rate).item())
            is_speech = last_prob >= self.config.threshold

            if is_speech:
                if not self._in_speech:
                    self._in_speech = True
                    speech_started = True
                    self._speech_samples = 0
                    self._silence_samples = 0
                self._speech_samples += window
                self._silence_samples = 0
            elif self._in_speech:
                self._silence_samples += window
                if self._silence_samples >= self._silence_needed(sample_rate):
                    if self._speech_samples >= self._min_speech_needed(sample_rate):
                        turn_complete = True
                    else:
                        discarded_short = True
                    self._in_speech = False
                    self._speech_samples = 0
                    self._silence_samples = 0

        state = VADState.SPEECH if self._in_speech else VADState.SILENCE
        return VADResult(
            state=state,
            speech_probability=last_prob,
            turn_complete=turn_complete,
            speech_started=speech_started,
            discarded_short=discarded_short,
        )

    def healthcheck(self) -> bool:
        return self._model is not None


class EnergyStubVAD(VADProvider):
    """Sample-counted RMS energy gate for tests without torch."""

    name = "energy_stub"

    def __init__(self, config: VADConfig) -> None:
        self.config = config
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False
        self.reset()

    def reset(self) -> None:
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def process(self, pcm_f32_mono: np.ndarray, sample_rate: int) -> VADResult:
        if pcm_f32_mono.size == 0:
            return VADResult(state=VADState.SILENCE, speech_probability=0.0)

        rms = float(np.sqrt(np.mean(np.square(pcm_f32_mono), dtype=np.float64)))
        speaking = rms >= self.config.threshold * 0.02
        samples = int(pcm_f32_mono.size)
        speech_started = False
        turn_complete = False
        discarded_short = False

        silence_needed = max(1, int(self.config.silence_ms * sample_rate / 1000))
        min_speech = max(1, int(self.config.min_speech_ms * sample_rate / 1000))

        if speaking:
            if not self._in_speech:
                self._in_speech = True
                speech_started = True
                self._speech_samples = 0
                self._silence_samples = 0
            self._speech_samples += samples
            self._silence_samples = 0
        elif self._in_speech:
            self._silence_samples += samples
            if self._silence_samples >= silence_needed:
                if self._speech_samples >= min_speech:
                    turn_complete = True
                else:
                    discarded_short = True
                self._in_speech = False
                self._speech_samples = 0
                self._silence_samples = 0

        state = VADState.SPEECH if self._in_speech else VADState.SILENCE
        return VADResult(
            state=state,
            speech_probability=min(1.0, rms * 20.0),
            turn_complete=turn_complete,
            speech_started=speech_started,
            discarded_short=discarded_short,
        )

    def healthcheck(self) -> bool:
        return self._loaded


register_vad("silero", SileroVAD)
register_vad("energy_stub", EnergyStubVAD)
