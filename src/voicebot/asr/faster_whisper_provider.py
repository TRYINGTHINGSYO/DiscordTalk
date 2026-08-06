"""Stub / placeholder faster-whisper ASR (install optional `asr` extras to wire real backend)."""

from __future__ import annotations

from voicebot.asr.base import ASRConfig, ASRProvider, register_asr
from voicebot.conversation.events import AudioUtterance, Transcript


class FasterWhisperASR(ASRProvider):
    name = "faster_whisper"

    def __init__(self, config: ASRConfig) -> None:
        self.config = config
        self._model = None

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is not installed. "
                "Install with: pip install -e \".[asr]\""
            ) from exc
        self._model = WhisperModel(
            self.config.model,
            device=self.config.device,
            compute_type=self.config.compute_type,
        )

    def unload(self) -> None:
        self._model = None

    def transcribe(self, utterance: AudioUtterance) -> Transcript:
        if self._model is None:
            raise RuntimeError("ASR model not loaded. Call load() first.")
        # Real wiring converts pcm16 → float32 numpy and calls model.transcribe.
        raise NotImplementedError(
            "Wire pcm16 decoding + WhisperModel.transcribe in milestone 1–2."
        )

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
        text = f"[stub transcript {seconds:.2f}s from {utterance.speaker.display_name or utterance.speaker.user_id}]"
        return Transcript(
            utterance_id=utterance.utterance_id,
            speaker=utterance.speaker,
            text=text,
            language=self.config.language,
            confidence=1.0,
        )

    def healthcheck(self) -> bool:
        return self._loaded


register_asr("faster_whisper", FasterWhisperASR)
register_asr("echo_stub", EchoStubASR)
