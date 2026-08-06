"""Orchestrates ASR → policy → LLM → TTS with bounded queues."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from typing import Callable

from discordtalk.providers.asr.base import ASRProvider
from discordtalk.core.conversation.events import AudioUtterance, ChatMessage, Transcript
from discordtalk.core.conversation.policy import DecisionAction, ResponsePolicy
from discordtalk.providers.llm.base import LLMProvider
from discordtalk.core.privacy.policy import PrivacyPolicy
from discordtalk.providers.tts.base import AudioChunk, TTSProvider


AudioSink = Callable[[AudioChunk], None]


@dataclass
class WorkerQueues:
    asr: queue.Queue[AudioUtterance]
    llm: queue.Queue[Transcript]
    tts: queue.Queue[str]


@dataclass
class VoicePipeline:
    asr: ASRProvider
    llm: LLMProvider
    tts: TTSProvider
    policy: ResponsePolicy
    privacy: PrivacyPolicy = field(default_factory=PrivacyPolicy)
    on_audio: AudioSink | None = None
    history: list[ChatMessage] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.queues = WorkerQueues(
            asr=queue.Queue(maxsize=4),
            llm=queue.Queue(maxsize=2),
            tts=queue.Queue(maxsize=4),
        )
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start_workers(self) -> None:
        self._stop.clear()
        for target, name in (
            (self._asr_worker, "avalin-asr"),
            (self._llm_worker, "avalin-llm"),
            (self._tts_worker, "avalin-tts"),
        ):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop_workers(self) -> None:
        self._stop.set()
        for q in (self.queues.asr, self.queues.llm, self.queues.tts):
            try:
                q.put_nowait(None)  # type: ignore[arg-type]
            except queue.Full:
                pass

    def submit_utterance(self, utterance: AudioUtterance) -> None:
        self.queues.asr.put(utterance, timeout=1.0)

    def handle_transcript_sync(self, transcript: Transcript) -> AudioChunk | None:
        """Single-threaded path used by the local client scaffold."""
        decision = self.policy.decide(transcript)
        if decision.action is not DecisionAction.RESPOND:
            return None
        self.history.append(
            ChatMessage(role="user", content=decision.cleaned_text, speaker_id=transcript.speaker.user_id)
        )
        reply = self.llm.chat(self.history)
        self.history.append(ChatMessage(role="assistant", content=reply))
        audio = self.tts.synthesize(reply)
        if self.on_audio is not None:
            self.on_audio(audio)
        return audio

    def _asr_worker(self) -> None:
        while not self._stop.is_set():
            utterance = self.queues.asr.get()
            if utterance is None:
                break
            try:
                transcript = self.asr.transcribe(utterance)
                if self.privacy.delete_buffers_after_asr or not self.privacy.store_raw_audio:
                    utterance.clear_audio()
                if not self.privacy.store_transcripts:
                    # Transcript exists only in-memory for the active turn.
                    pass
                self.queues.llm.put(transcript, timeout=1.0)
            except Exception:
                # Scaffold: real logging lands with structured logger later.
                continue

    def _llm_worker(self) -> None:
        while not self._stop.is_set():
            transcript = self.queues.llm.get()
            if transcript is None:
                break
            try:
                decision = self.policy.decide(transcript)
                if decision.action is not DecisionAction.RESPOND:
                    continue
                self.history.append(
                    ChatMessage(
                        role="user",
                        content=decision.cleaned_text,
                        speaker_id=transcript.speaker.user_id,
                    )
                )
                # Stream tokens later; first version buffers then sentence-splits.
                reply = self.llm.chat(self.history)
                self.history.append(ChatMessage(role="assistant", content=reply))
                self.queues.tts.put(reply, timeout=1.0)
            except Exception:
                continue

    def _tts_worker(self) -> None:
        while not self._stop.is_set():
            text = self.queues.tts.get()
            if text is None:
                break
            try:
                audio = self.tts.synthesize(text)
                if self.on_audio is not None:
                    self.on_audio(audio)
            except Exception:
                continue
