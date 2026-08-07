"""faster-whisper ASR provider with lazy load and CUDA/CPU fallback."""

from __future__ import annotations

import numpy as np

from discordtalk.core.conversation.events import AudioUtterance, Transcript, TranscriptSegment
from discordtalk.providers.asr.base import ASRConfig, ASRProvider, register_asr
from discordtalk.providers.asr.device import resolve_asr_device
from discordtalk.voice.io import pcm16_bytes_to_f32


class FasterWhisperASR(ASRProvider):
    name = "faster_whisper"

    def __init__(self, config: ASRConfig) -> None:
        self.config = config
        self._model = None
        self.resolved_device: str | None = None
        self.resolved_compute_type: str | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is not installed. "
                'Install with: pip install -e ".[asr]"'
            ) from exc

        device, compute_type = resolve_asr_device(self.config.device, self.config.compute_type)
        self.resolved_device = device
        self.resolved_compute_type = compute_type
        self._model = WhisperModel(
            self.config.model,
            device=device,
            compute_type=compute_type,
        )

    def unload(self) -> None:
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self.load()

    def transcribe(self, utterance: AudioUtterance) -> Transcript:
        self._ensure_loaded()
        assert self._model is not None

        audio = pcm16_bytes_to_f32(utterance.pcm16_mono)
        if audio.size == 0:
            return Transcript(
                utterance_id=utterance.utterance_id,
                speaker=utterance.speaker,
                text="",
                language=self.config.resolved_language(),
                duration_s=0.0,
                segments=[],
            )

        language = self.config.resolved_language()
        segments_iter, info = self._model.transcribe(
            audio,
            language=language,
            vad_filter=False,
            beam_size=1,
        )

        segments: list[TranscriptSegment] = []
        parts: list[str] = []
        for segment in segments_iter:
            text = (segment.text or "").strip()
            segments.append(
                TranscriptSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=text,
                )
            )
            if text:
                parts.append(text)

        text = " ".join(parts).strip()
        duration = float(getattr(info, "duration", None) or utterance.duration_s)
        lang = getattr(info, "language", None) or language
        lang_prob = getattr(info, "language_probability", None)
        confidence = float(lang_prob) if lang_prob is not None else None

        return Transcript(
            utterance_id=utterance.utterance_id,
            speaker=utterance.speaker,
            text=text,
            language=lang,
            language_probability=float(lang_prob) if lang_prob is not None else None,
            confidence=confidence,
            duration_s=duration,
            segments=segments,
        )

    def warmup(self) -> None:
        """Prime model execution with short in-memory silence."""
        self._ensure_loaded()
        assert self._model is not None

        silence = np.zeros(max(1, self.config.sample_rate // 4), dtype=np.float32)
        segments_iter, _info = self._model.transcribe(
            silence,
            language=self.config.resolved_language(),
            vad_filter=False,
            beam_size=1,
        )
        # faster-whisper is lazy: consuming the iterator executes inference.
        for _segment in segments_iter:
            pass

    def healthcheck(self) -> bool:
        return self._model is not None


class EchoStubASR(ASRProvider):
    """Deterministic stub for offline tests / scaffold smoke runs."""

    name = "echo_stub"

    def __init__(self, config: ASRConfig) -> None:
        self.config = config
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def transcribe(self, utterance: AudioUtterance) -> Transcript:
        seconds = utterance.duration_s
        if not utterance.pcm16_mono:
            text = ""
        else:
            text = (
                f"[stub transcript {seconds:.2f}s from "
                f"{utterance.speaker.display_name or utterance.speaker.user_id}]"
            )
        return Transcript(
            utterance_id=utterance.utterance_id,
            speaker=utterance.speaker,
            text=text,
            language=self.config.resolved_language() or "en",
            language_probability=1.0,
            confidence=1.0,
            duration_s=seconds,
            segments=[],
        )

    def healthcheck(self) -> bool:
        return self._loaded


register_asr("faster_whisper", FasterWhisperASR)
register_asr("echo_stub", EchoStubASR)
