"""Silero VAD + energy-based stub for offline tests."""

from __future__ import annotations

from time import monotonic

import numpy as np

from voicebot.vad.base import VADConfig, VADProvider, VADResult, VADState, register_vad


class SileroVAD(VADProvider):
    name = "silero"

    def __init__(self, config: VADConfig) -> None:
        self.config = config
        self._model = None
        self._in_speech = False
        self._last_speech_at: float | None = None

    def load(self) -> None:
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

    def unload(self) -> None:
        self._model = None
        self.reset()

    def reset(self) -> None:
        self._in_speech = False
        self._last_speech_at = None

    def process(self, pcm_f32_mono: np.ndarray, sample_rate: int) -> VADResult:
        if self._model is None:
            raise RuntimeError("VAD model not loaded. Call load() first.")
        raise NotImplementedError(
            "Wire Silero frame loop + silence timer (milestone 6). "
            f"Expected silence_ms={self.config.silence_ms}."
        )


class EnergyStubVAD(VADProvider):
    """Simple RMS energy gate for scaffold/unit tests without torch."""

    name = "energy_stub"

    def __init__(self, config: VADConfig) -> None:
        self.config = config
        self._in_speech = False
        self._last_speech_at: float | None = None
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False
        self.reset()

    def reset(self) -> None:
        self._in_speech = False
        self._last_speech_at = None

    def process(self, pcm_f32_mono: np.ndarray, sample_rate: int) -> VADResult:
        if pcm_f32_mono.size == 0:
            return VADResult(state=VADState.SILENCE, speech_probability=0.0)
        rms = float(np.sqrt(np.mean(np.square(pcm_f32_mono), dtype=np.float64)))
        speaking = rms >= 0.01
        now = monotonic()
        turn_complete = False

        if speaking:
            self._in_speech = True
            self._last_speech_at = now
        elif self._in_speech and self._last_speech_at is not None:
            silence_ms = (now - self._last_speech_at) * 1000.0
            if silence_ms >= self.config.silence_ms:
                turn_complete = True
                self._in_speech = False
                self._last_speech_at = None

        state = VADState.SPEECH if self._in_speech else VADState.SILENCE
        return VADResult(
            state=state,
            speech_probability=min(1.0, rms * 20.0),
            turn_complete=turn_complete,
        )

    def healthcheck(self) -> bool:
        return self._loaded


register_vad("silero", SileroVAD)
register_vad("energy_stub", EnergyStubVAD)
