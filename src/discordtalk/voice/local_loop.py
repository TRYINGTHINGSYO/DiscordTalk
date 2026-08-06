"""Local microphone listen loop: capture → resample → VAD → ASR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from discordtalk.providers.asr.base import ASRProvider
from discordtalk.voice.capture import TurnCollector
from discordtalk.voice.io import (
    AudioInput,
    f32_to_pcm16_bytes,
    pcm16_bytes_to_f32,
    resample_linear,
)
from discordtalk.core.conversation.events import SpeakerRef, Transcript
from discordtalk.core.conversation.policy import DecisionAction, ResponsePolicy
from discordtalk.providers.llm.base import LLMProvider
from discordtalk.core.privacy.policy import PrivacyPolicy
from discordtalk.providers.tts.base import AudioChunk, TTSProvider
from discordtalk.providers.vad.base import VADProvider


OnTranscript = Callable[[Transcript], None]
OnDecision = Callable[[str, str], None]  # action, detail
AudioSink = Callable[[AudioChunk], None]


@dataclass
class LocalMicConfig:
    input_sample_rate: int = 48_000
    asr_sample_rate: int = 16_000
    block_frames: int = 960  # 20 ms at 48 kHz
    max_utterance_s: float = 20.0
    min_speech_ms: int = 250


class LocalMicSession:
    """
    Runs one local listening session.

    Privacy: PCM stays in memory only; cleared after each transcription.
    """

    def __init__(
        self,
        *,
        microphone: AudioInput,
        vad: VADProvider,
        asr: ASRProvider,
        policy: ResponsePolicy,
        llm: LLMProvider,
        tts: TTSProvider,
        privacy: PrivacyPolicy,
        config: LocalMicConfig | None = None,
        on_audio: AudioSink | None = None,
        on_transcript: OnTranscript | None = None,
        speaker: SpeakerRef | None = None,
    ) -> None:
        self.microphone = microphone
        self.vad = vad
        self.asr = asr
        self.policy = policy
        self.llm = llm
        self.tts = tts
        self.privacy = privacy
        self.config = config or LocalMicConfig()
        self.on_audio = on_audio
        self.on_transcript = on_transcript
        self.speaker = speaker or SpeakerRef(
            user_id="local",
            display_name="You",
            source="local_mic",
        )
        self.collector = TurnCollector(
            speaker=self.speaker,
            sample_rate=self.config.asr_sample_rate,
            max_utterance_s=self.config.max_utterance_s,
            min_speech_ms=self.config.min_speech_ms,
        )
        self._stop = False

    def request_stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        self._stop = False
        self.microphone.start()
        try:
            while not self._stop:
                pcm_in = self.microphone.read(self.config.block_frames)
                if not pcm_in:
                    continue
                self._handle_block(pcm_in)
        finally:
            leftover = self.collector.force_finalize()
            if leftover is not None:
                self._handle_utterance(leftover)
            self.microphone.stop()
            self.collector.clear()

    def _handle_block(self, pcm_input: bytes) -> None:
        f32_in = pcm16_bytes_to_f32(pcm_input)
        f32_asr = resample_linear(
            f32_in,
            self.config.input_sample_rate,
            self.config.asr_sample_rate,
        )
        pcm_asr = f32_to_pcm16_bytes(f32_asr)
        vad_result = self.vad.process(f32_asr, self.config.asr_sample_rate)

        if vad_result.speech_started:
            print("  [speech] started")

        if vad_result.discarded_short:
            print("  [speech] discarded (too short / noise)")

        utterance = self.collector.feed(pcm_asr, vad_result)
        if utterance is not None:
            print("  [speech] ended -> transcribing")
            self._handle_utterance(utterance)

    def _handle_utterance(self, utterance) -> None:
        try:
            transcript = self.asr.transcribe(utterance)
        finally:
            if self.privacy.delete_buffers_after_asr:
                utterance.clear_audio()
            elif not self.privacy.store_raw_audio:
                utterance.clear_audio()

        if self.on_transcript is not None:
            self.on_transcript(transcript)

        text = (transcript.text or "").strip()
        if not text:
            print("  [asr] (empty transcript)")
            return

        print(f"  [asr] {text}")
        if transcript.language:
            detail = transcript.language
            if transcript.duration_s is not None:
                detail += f", {transcript.duration_s:.2f}s"
            print(f"         lang={detail}")

        decision = self.policy.decide(transcript)
        if decision.action is not DecisionAction.RESPOND:
            print(f"  [policy] ignore ({decision.reason})")
            return

        print(f"  [policy] respond ({decision.reason})")
        from discordtalk.core.conversation.events import ChatMessage

        history = [
            ChatMessage(
                role="user",
                content=decision.cleaned_text,
                speaker_id=transcript.speaker.user_id,
            )
        ]
        reply = self.llm.chat(history)
        print(f"  [llm] {reply}")
        audio = self.tts.synthesize(reply)
        if self.on_audio is not None and audio.pcm16_mono:
            self.on_audio(audio)
