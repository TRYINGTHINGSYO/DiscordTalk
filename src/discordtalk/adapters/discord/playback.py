"""Bounded, serialized Discord TTS synthesis and in-memory playback."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from discordtalk.adapters.discord.adapter import DiscordVoiceGateway
from discordtalk.core.privacy.policy import SelfHearingGuard
from discordtalk.providers.tts.base import TTSError, TTSProvider

DiagnosticSink = Callable[[str, dict[str, object]], None]


@dataclass(frozen=True, slots=True)
class SpeechItem:
    response_id: int
    text: str
    speech_ended_at: float | None = None
    llm_first_token_at: float | None = None
    first_in_response: bool = False
    turn_metrics: dict[str, object] | None = None


class DiscordPlaybackController:
    """One FIFO worker prevents overlapping Discord speech playback."""

    def __init__(
        self,
        *,
        provider: TTSProvider,
        gateway: DiscordVoiceGateway,
        self_guard: SelfHearingGuard,
        queue_size: int = 4,
        on_diagnostic: DiagnosticSink | None = None,
    ) -> None:
        self.provider = provider
        self.gateway = gateway
        self.self_guard = self_guard
        self.queue: asyncio.Queue[SpeechItem | None] = asyncio.Queue(maxsize=max(1, queue_size))
        self.on_diagnostic = on_diagnostic
        self._response_id = 0
        self._worker: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def queue_depth(self) -> int:
        return self.queue.qsize()

    @property
    def is_busy(self) -> bool:
        return self.self_guard.speaking or self.queue_depth > 0

    async def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._closed = False
            self._worker = asyncio.create_task(self._run(), name="discordtalk-tts")

    def begin_response(self) -> int:
        self._response_id += 1
        return self._response_id

    async def enqueue(
        self,
        text: str,
        *,
        response_id: int,
        speech_ended_at: float | None = None,
        llm_first_token_at: float | None = None,
        first_in_response: bool = False,
        turn_metrics: dict[str, object] | None = None,
    ) -> None:
        cleaned = text.strip()
        if not cleaned or self._closed or response_id != self._response_id:
            return
        await self.queue.put(
            SpeechItem(
                response_id,
                cleaned,
                speech_ended_at,
                llm_first_token_at,
                first_in_response,
                turn_metrics,
            )
        )
        if self.on_diagnostic is not None:
            self.on_diagnostic(
                "tts_queued",
                {"playback_queue_depth": self.queue_depth},
            )

    async def wait_until_idle(self) -> None:
        await self.queue.join()

    async def cancel(self) -> None:
        self._response_id += 1
        self.provider.cancel()
        while True:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            else:
                self.queue.task_done()
        await self.gateway.stop_playback()
        self.self_guard.mark_speaking(False)

    async def close(self) -> None:
        if self._closed:
            return
        await self.cancel()
        self._closed = True
        worker = self._worker
        if worker is not None:
            await self.queue.put(None)
            await worker
        self._worker = None

    async def _run(self) -> None:
        while True:
            item = await self.queue.get()
            try:
                if item is None:
                    return
                if item.response_id != self._response_id:
                    continue
                synthesis_started = monotonic()
                if self.on_diagnostic is not None:
                    tts_started_fields: dict[str, object] = {
                        "playback_queue_depth": self.queue_depth,
                        "first_in_response": item.first_in_response,
                    }
                    if item.speech_ended_at is not None:
                        tts_started_fields["speech_end_to_tts_started_ms"] = round(
                            (synthesis_started - item.speech_ended_at) * 1000
                        )
                    if item.llm_first_token_at is not None:
                        tts_started_fields["llm_first_token_to_tts_started_ms"] = round(
                            (synthesis_started - item.llm_first_token_at) * 1000
                        )
                    self.on_diagnostic(
                        "tts_started",
                        tts_started_fields,
                    )
                audio = await asyncio.to_thread(self.provider.synthesize, item.text)
                if not audio.pcm16_mono:
                    raise TTSError("TTS provider generated empty audio.")
                synthesis_completed_at = monotonic()
                synthesis_ms = round((synthesis_completed_at - synthesis_started) * 1000)
                if item.first_in_response and item.turn_metrics is not None:
                    item.turn_metrics["tts_first_chunk_ms"] = synthesis_ms
                if self.on_diagnostic is not None:
                    self.on_diagnostic(
                        "tts_completed",
                        {
                            "tts_latency_ms": synthesis_ms,
                            "playback_queue_depth": self.queue_depth,
                        },
                    )
                if item.response_id != self._response_id:
                    audio.pcm16_mono = b""
                    continue
                self.self_guard.mark_speaking(True)
                playback_started = monotonic()
                if item.first_in_response and item.turn_metrics is not None:
                    item.turn_metrics["playback_started_at"] = playback_started
                    if item.speech_ended_at is not None:
                        item.turn_metrics["speech_end_to_playback_ms"] = round(
                            (playback_started - item.speech_ended_at) * 1000
                        )
                if self.on_diagnostic is not None:
                    playback_started_fields: dict[str, object] = {
                        "playback_queue_depth": self.queue_depth,
                        "tts_complete_to_playback_started_ms": round(
                            (playback_started - synthesis_completed_at) * 1000
                        ),
                        "first_in_response": item.first_in_response,
                    }
                    if item.speech_ended_at is not None:
                        playback_started_fields["speech_end_to_playback_started_ms"] = round(
                            (playback_started - item.speech_ended_at) * 1000
                        )
                    self.on_diagnostic(
                        "discord_playback_started",
                        playback_started_fields,
                    )
                try:
                    await self.gateway.play_pcm16(audio.pcm16_mono, audio.sample_rate)
                finally:
                    audio.pcm16_mono = b""
                    self.self_guard.mark_speaking(False)
                if self.on_diagnostic is not None:
                    playback_completed_at = monotonic()
                    playback_ms = round((playback_completed_at - playback_started) * 1000)
                    if item.turn_metrics is not None:
                        item.turn_metrics["playback_completed_at"] = playback_completed_at
                    completed_fields: dict[str, object] = {
                        "playback_latency_ms": playback_ms,
                        "playback_queue_depth": self.queue_depth,
                        "first_in_response": item.first_in_response,
                    }
                    if item.speech_ended_at is not None:
                        completed_fields["speech_end_to_playback_completed_ms"] = round(
                            (playback_completed_at - item.speech_ended_at) * 1000
                        )
                    self.on_diagnostic(
                        "discord_playback_completed",
                        completed_fields,
                    )
                    speech_fields: dict[str, object] = {
                        "tts_latency_ms": synthesis_ms,
                        "playback_latency_ms": playback_ms,
                        "first_in_response": item.first_in_response,
                    }
                    if item.speech_ended_at is not None:
                        speech_fields["total_speech_end_to_playback_ms"] = round(
                            (playback_completed_at - item.speech_ended_at) * 1000
                        )
                    self.on_diagnostic(
                        "speech_played",
                        speech_fields,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - worker must survive one failed sentence
                if self.on_diagnostic is not None:
                    self.on_diagnostic("playback_error", {"error_type": type(exc).__name__})
            finally:
                self.queue.task_done()
