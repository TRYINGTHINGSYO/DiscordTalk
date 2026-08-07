"""Kokoro, tone-stub, and disabled text-to-speech providers."""

from __future__ import annotations

import logging
import math
import struct
import sys

import numpy as np

from discordtalk.providers.tts.base import (
    AudioChunk,
    TTSConfig,
    TTSDependencyError,
    TTSEmptyAudioError,
    TTSHealth,
    TTSLoadError,
    TTSProvider,
    TTSVoiceError,
    register_tts,
)

# Voices shipped for English by hexgrad/Kokoro-82M. The `kokoro` distribution
# installs the English Misaki G2P dependencies used by these two language codes.
KOKORO_ENGLISH_VOICES = (
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
)


class _KnownPhonemizerMismatchFilter(logging.Filter):
    """Suppress only phonemizer's known word-alignment warning, not other warnings."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "words count mismatch" not in record.getMessage()


class KokoroTTS(TTSProvider):
    name = "kokoro"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._pipeline = None
        self._resolved_device = ""

    def _validate_config(self) -> None:
        self.validate_voice(self.config.voice)
        if self.config.sample_rate != 24_000:
            raise TTSLoadError("Kokoro outputs 24000 Hz audio; set the TTS sample rate to 24000.")
        if not 0.5 <= self.config.speed <= 2.0:
            raise TTSLoadError("Kokoro speed must be between 0.5 and 2.0.")
        if self.config.device not in {"auto", "cpu", "cuda", "mps"}:
            raise TTSLoadError(
                "Unsupported Kokoro device. Choose one of: auto, cpu, cuda, mps."
            )

    def list_voices(self) -> tuple[str, ...]:
        return KOKORO_ENGLISH_VOICES

    def load(self) -> None:
        if self._pipeline is not None:
            return
        self._validate_config()
        try:
            from kokoro import KPipeline  # type: ignore
        except ImportError as exc:
            version_note = ""
            if sys.version_info >= (3, 13):
                version_note = " The official package currently requires Python 3.10-3.12."
            raise TTSDependencyError(
                "Kokoro is not installed. Install with: pip install -e \".[tts]\"."
                f"{version_note}"
            ) from exc

        device = None if self.config.device == "auto" else self.config.device
        lang_code = "a" if self.config.voice.startswith("a") else "b"
        try:
            pipeline = KPipeline(
                lang_code=lang_code,
                repo_id=self.config.model,
                device=device,
            )
            # Loading the selected voice here makes invalid/missing voices fail
            # before a streamed reply reaches its first sentence.
            pipeline.load_voice(self.config.voice)
        except Exception as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            if "voice" in detail.lower() or "404" in detail:
                raise TTSVoiceError(
                    f"Could not load Kokoro voice '{self.config.voice}': {detail}"
                ) from exc
            raise TTSLoadError(f"Could not load Kokoro on {self.config.device}: {detail}") from exc
        self._pipeline = pipeline
        phonemizer_logger = logging.getLogger("phonemizer")
        if not any(isinstance(item, _KnownPhonemizerMismatchFilter) for item in phonemizer_logger.filters):
            phonemizer_logger.addFilter(_KnownPhonemizerMismatchFilter())
        model = getattr(pipeline, "model", None)
        model_device = getattr(model, "device", None)
        self._resolved_device = str(model_device or device or "auto")

    def unload(self) -> None:
        self._pipeline = None

    def synthesize(self, text: str) -> AudioChunk:
        if self._pipeline is None:
            raise TTSLoadError("Kokoro is not loaded. Call load() first.")
        clean_text = text.strip()
        if not clean_text:
            raise TTSEmptyAudioError("Kokoro received empty text.")

        pieces: list[np.ndarray] = []
        try:
            results = self._pipeline(
                clean_text,
                voice=self.config.voice,
                speed=self.config.speed,
                split_pattern=None,
            )
            for result in results:
                audio = getattr(result, "audio", None)
                if audio is None and isinstance(result, (tuple, list)) and len(result) >= 3:
                    audio = result[2]
                if audio is None:
                    continue
                if hasattr(audio, "detach"):
                    audio = audio.detach()
                if hasattr(audio, "cpu"):
                    audio = audio.cpu()
                if hasattr(audio, "numpy"):
                    audio = audio.numpy()
                samples = np.asarray(audio, dtype=np.float32).reshape(-1)
                if samples.size:
                    pieces.append(samples)
        except TTSEmptyAudioError:
            raise
        except Exception as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            raise TTSLoadError(f"Kokoro synthesis failed: {detail}") from exc

        if not pieces:
            raise TTSEmptyAudioError("Kokoro returned no audio for the generated text.")
        samples = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        if not pcm16:
            raise TTSEmptyAudioError("Kokoro returned an empty audio buffer.")
        return AudioChunk(
            pcm16_mono=pcm16,
            sample_rate=24_000,
            text=clean_text,
            final=True,
        )

    def healthcheck(self) -> bool:
        return self._pipeline is not None

    def check_health(self) -> TTSHealth:
        self._validate_config()
        return TTSHealth(
            ready=self._pipeline is not None,
            provider=self.name,
            detail=(
                "model and selected voice loaded"
                if self._pipeline is not None
                else "provider configuration valid; model not loaded"
            ),
            voice=self.config.voice,
            device=self._resolved_device or self.config.device,
        )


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


class DisabledTTS(TTSProvider):
    """No-op provider for explicitly disabled text-to-speech."""

    name = "disabled"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def synthesize(self, text: str) -> AudioChunk:
        return AudioChunk(pcm16_mono=b"", sample_rate=self.config.sample_rate, text=text, final=True)


register_tts("kokoro", KokoroTTS)
register_tts("qwen3_tts", QwenTTS)
register_tts("tone_stub", ToneStubTTS)
register_tts("disabled", DisabledTTS)
register_tts("none", DisabledTTS)
register_tts("noop", DisabledTTS)
