"""Kokoro / Qwen / stub TTS providers."""

from __future__ import annotations

import math
import struct

from discordtalk.providers.tts.base import AudioChunk, TTSConfig, TTSProvider, register_tts


class KokoroTTS(TTSProvider):
    name = "kokoro"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._pipeline = None

    def load(self) -> None:
        try:
            from kokoro import KPipeline  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "kokoro is not installed. Install with: pip install -e \".[tts-kokoro]\""
            ) from exc
        self._pipeline = KPipeline(lang_code="a")

    def unload(self) -> None:
        self._pipeline = None

    def synthesize(self, text: str) -> AudioChunk:
        if self._pipeline is None:
            raise RuntimeError("TTS model not loaded. Call load() first.")
        raise NotImplementedError("Wire Kokoro KPipeline synthesis in milestone 3.")

    def healthcheck(self) -> bool:
        return self._pipeline is not None


class QwenTTS(TTSProvider):
    """Placeholder for Qwen3-TTS CustomVoice upgrade path."""

    name = "qwen3_tts"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._loaded = False

    def load(self) -> None:
        self._loaded = True
        # Real load lands in a later milestone once Kokoro playback works.

    def unload(self) -> None:
        self._loaded = False

    def synthesize(self, text: str) -> AudioChunk:
        raise NotImplementedError("Qwen3-TTS integration is a quality upgrade milestone.")

    def healthcheck(self) -> bool:
        return self._loaded


class ToneStubTTS(TTSProvider):
    """Generates a short sine tone so local/Discord playback can be tested without models."""

    name = "tone_stub"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def synthesize(self, text: str) -> AudioChunk:
        sr = self.config.sample_rate
        duration_s = min(1.5, 0.25 + 0.04 * max(1, len(text.split())))
        frequency = 440.0
        n_samples = int(sr * duration_s)
        frames = bytearray()
        for i in range(n_samples):
            sample = int(16000 * math.sin(2 * math.pi * frequency * (i / sr)))
            frames.extend(struct.pack("<h", sample))
        return AudioChunk(pcm16_mono=bytes(frames), sample_rate=sr, text=text, final=True)

    def healthcheck(self) -> bool:
        return self._loaded


register_tts("kokoro", KokoroTTS)
register_tts("qwen3_tts", QwenTTS)
register_tts("tone_stub", ToneStubTTS)
