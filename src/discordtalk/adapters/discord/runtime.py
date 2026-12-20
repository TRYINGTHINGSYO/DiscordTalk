"""Testable Discord voice session orchestration without Discord SDK imports."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import monotonic

from discordtalk.adapters.discord.adapter import DiscordAdapter, DiscordAudioPacket
from discordtalk.adapters.discord.audio import PerUserAudioRouter
from discordtalk.adapters.discord.playback import DiscordPlaybackController
from discordtalk.adapters.discord.transcripts import TranscriptMode
from discordtalk.adapters.discord.turns import (
    ConversationalTurnManager,
    TurnDecision,
    TurnRelevance,
    should_publish_transcript,
)
from discordtalk.core.conversation.events import AudioUtterance, Transcript
from discordtalk.core.conversation.policy import ResponsePolicy
from discordtalk.core.conversation.session import ConversationSession
from discordtalk.core.privacy.policy import PrivacyPolicy
from discordtalk.providers.asr.base import ASRProvider
from discordtalk.providers.llm.base import LLMProvider
from discordtalk.providers.tts.base import TTSProvider
from discordtalk.voice.playback import SentenceChunker

logger = logging.getLogger("discordtalk.discord")
TranscriptPublisher = Callable[[Transcript], Awaitable[int | None]]


class LLMGenerationCancelled(RuntimeError):
    """A newer Discord turn invalidated an in-flight streamed response."""


def privacy_safe_log(event: str, fields: dict[str, object]) -> None:
    """Log identifiers, timings, and state only; never transcript or prompt content."""
    if event == "turn_summary":
        logger.info(
            "[TURN] speaker=%s relevance=%s VAD-endpoint=%sms ASR=%sms decision=%sms "
            "LLM-first-token=%sms first-sentence=%sms TTS-first-chunk=%sms "
            "speech-end-to-playback=%sms LLM-total=%sms",
            fields.get("speaker", "unknown"),
            fields.get("relevance", "unknown"),
            fields.get("vad_endpoint_ms", "n/a"),
            fields.get("asr_ms", "n/a"),
            fields.get("decision_ms", "n/a"),
            fields.get("llm_first_token_ms", "n/a"),
            fields.get("first_sentence_ms", "n/a"),
            fields.get("tts_first_chunk_ms", "n/a"),
            fields.get("speech_end_to_playback_ms", "n/a"),
            fields.get("llm_total_ms", "n/a"),
        )
        return
    if event == "policy_decision":
        logger.info(
            "[DECISION] user_id=%s relevance=%s action=%s reason=%s latency_ms=%s",
            fields.get("user_id", "unknown"),
            fields.get("relevance", "unknown"),
            fields.get("action", "unknown"),
            fields.get("reason", "unknown"),
            fields.get("decision_latency_ms", "n/a"),
        )
        return
    if event == "warmup_ready":
        logger.info(
            "[WARMUP] %s ready (provider=%s)",
            fields.get("component", "component"),
            fields.get("provider", "unknown"),
        )
        return
    safe = " ".join(f"{key}={value}" for key, value in sorted(fields.items()))
    if event.endswith(("_failed", "_error")) or event in {
        "opus_receive_persistent_failure",
        "voice_crypto_recovery_requested",
    }:
        logger.warning("event=%s %s", event, safe)
    elif event in {
        "voice_connection_state",
        "channel_joined",
        "channel_left",
        "listening_activated",
        "listening_deactivated",
        "spoken_response_cancelled",
        "response_cancelled",
        "warmup_ready",
    }:
        logger.info("event=%s %s", event, safe)
    else:
        logger.debug("event=%s %s", event, safe)


class _AggregateVoiceWarningFilter(logging.Filter):
    def __init__(self, *, label: str, pattern: str, interval_s: float = 30.0) -> None:
        super().__init__()
        self.label = label
        self.pattern = pattern
        self.interval_s = max(1.0, interval_s)
        self._count = 0
        self._last_emit = monotonic()
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "secret_key" in message or "Packet data:" in message or "data=" in message:
            return False
        if self.pattern not in message:
            return True
        with self._lock:
            self._count += 1
            now = monotonic()
            if now - self._last_emit < self.interval_s:
                return False
            count = self._count
            self._count = 0
            self._last_emit = now
        record.msg = "[VOICE WARN] %s count=%s during last %.0fs"
        record.args = (self.label, count, self.interval_s)
        return True


def configure_voice_library_logging(*, interval_s: float = 30.0) -> None:
    """Aggregate extension noise and permanently reject its secret-bearing debug line."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    opus_logger = logging.getLogger("discord.ext.voice_recv.opus")
    reader_logger = logging.getLogger("discord.ext.voice_recv.reader")
    if not any(getattr(item, "label", None) == "packet-loss events" for item in opus_logger.filters):
        opus_logger.addFilter(
            _AggregateVoiceWarningFilter(
                label="packet-loss events",
                pattern="packets were lost",
                interval_s=interval_s,
            )
        )
    if not any(getattr(item, "label", None) == "crypto decode errors" for item in reader_logger.filters):
        reader_logger.addFilter(
            _AggregateVoiceWarningFilter(
                label="crypto decode errors",
                pattern="CryptoError decoding packet data",
                interval_s=interval_s,
            )
        )


@dataclass(frozen=True, slots=True)
class QueueStatus:
    packet_depth: int
    packet_capacity: int
    turn_depth: int
    turn_capacity: int
    playback_depth: int
    dropped_turns: int
    processed_turns: int
    dropped_packets: int


@dataclass(frozen=True, slots=True)
class _QueuedTurn:
    sequence: int
    utterance: AudioUtterance
    speech_started_at: float
    speech_ended_at: float
    endpoint_delay_ms: int


@dataclass(frozen=True, slots=True)
class _TranscribedTurn:
    sequence: int
    transcript: Transcript | None
    latency_ms: int
    speech_started_at: float
    speech_ended_at: float
    endpoint_delay_ms: int
    assistant_was_speaking: bool = False
    error_type: str | None = None


class DiscordVoiceSession:
    """A single shared, memory-only assistant session for one Discord voice channel."""

    def __init__(
        self,
        *,
        adapter: DiscordAdapter,
        router: PerUserAudioRouter,
        asr: ASRProvider,
        llm: LLMProvider,
        tts: TTSProvider,
        policy: ResponsePolicy,
        privacy: PrivacyPolicy,
        conversation: ConversationSession,
        tts_enabled: bool = True,
        max_concurrent_turns: int = 2,
        packet_queue_size: int = 250,
        turn_queue_size: int = 4,
        playback_queue_size: int = 4,
        debug_transcripts: bool = False,
        post_transcripts: bool = False,
        transcript_mode: str | TranscriptMode | None = None,
        post_ai_responses: bool = False,
        transcript_publisher: TranscriptPublisher | None = None,
        turn_manager: ConversationalTurnManager | None = None,
        on_diagnostic: Callable[[str, dict[str, object]], None] = privacy_safe_log,
    ) -> None:
        self.adapter = adapter
        self.router = router
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.policy = policy
        self.privacy = privacy
        self.conversation = conversation
        self.tts_enabled = tts_enabled
        self.max_concurrent_turns = max(1, max_concurrent_turns)
        self.debug_transcripts = debug_transcripts
        selected_mode = transcript_mode or ("all" if post_transcripts else "off")
        self.transcript_mode = (
            selected_mode
            if isinstance(selected_mode, TranscriptMode)
            else TranscriptMode(str(selected_mode).lower())
        )
        self.post_transcripts = self.transcript_mode is not TranscriptMode.OFF
        self.post_ai_responses = post_ai_responses
        self.transcript_publisher = transcript_publisher
        self.turn_manager = turn_manager or ConversationalTurnManager(
            wake_names=policy.wake_names,
            active_seconds=30.0,
        )
        self.packet_queue: asyncio.Queue[DiscordAudioPacket | None] = asyncio.Queue(
            maxsize=max(1, packet_queue_size)
        )
        self.turn_queue: asyncio.Queue[_QueuedTurn | None] = asyncio.Queue(
            maxsize=max(1, turn_queue_size)
        )
        self._transcribed: asyncio.Queue[_TranscribedTurn] = asyncio.Queue(
            maxsize=max(1, turn_queue_size)
        )
        self.playback = DiscordPlaybackController(
            provider=tts,
            gateway=adapter.gateway,
            self_guard=adapter.self_guard,
            queue_size=playback_queue_size,
            on_diagnostic=on_diagnostic,
        )
        self.on_diagnostic = on_diagnostic
        self._workers: list[asyncio.Task[None]] = []
        self._audio_worker: asyncio.Task[None] | None = None
        self._response_worker: asyncio.Task[None] | None = None
        self._response_idle = asyncio.Event()
        self._response_idle.set()
        self._llm_lock = asyncio.Lock()
        self._delivery_lock = asyncio.Lock()
        self._transcript_tasks: set[asyncio.Task[None]] = set()
        self._message_tasks: set[asyncio.Task[None]] = set()
        self._recent_transcript_ids: deque[str] = deque()
        self._recent_transcript_id_set: set[str] = set()
        self._transcript_dedupe_capacity = 256
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._closing = False
        self._next_sequence = 0
        self._generation = 0
        self.dropped_turns = 0
        self.dropped_packets = 0
        self.processed_turns = 0

    @property
    def status(self) -> QueueStatus:
        return QueueStatus(
            packet_depth=self.packet_queue.qsize(),
            packet_capacity=self.packet_queue.maxsize,
            turn_depth=self.turn_queue.qsize(),
            turn_capacity=self.turn_queue.maxsize,
            playback_depth=self.playback.queue_depth,
            dropped_turns=self.dropped_turns,
            processed_turns=self.processed_turns,
            dropped_packets=self.dropped_packets,
        )

    async def start(self) -> None:
        if self._started:
            return
        self._loop = asyncio.get_running_loop()
        self._closing = False
        self._next_sequence = 0
        await asyncio.to_thread(self.asr.load)
        await asyncio.to_thread(self.asr.warmup)
        self.on_diagnostic("warmup_ready", {"component": "ASR", "provider": self.asr.name})
        await asyncio.to_thread(self.llm.load)
        await asyncio.to_thread(self.llm.warmup)
        self.on_diagnostic("warmup_ready", {"component": "LLM", "provider": self.llm.name})
        if self.tts_enabled:
            await asyncio.to_thread(self.tts.load)
            self.on_diagnostic("warmup_ready", {"component": "TTS", "provider": self.tts.name})
            await self.playback.start()
        self.adapter.on_audio(self.accept_packet)
        self._audio_worker = asyncio.create_task(
            self._audio_loop(), name="discordtalk-audio-router"
        )
        self._workers = [
            asyncio.create_task(self._turn_worker(), name=f"discordtalk-turn-{index}")
            for index in range(self.max_concurrent_turns)
        ]
        self._response_worker = asyncio.create_task(
            self._response_loop(), name="discordtalk-response-order"
        )
        self._started = True

    def accept_packet(self, packet: DiscordAudioPacket) -> None:
        """Receive an already-consent-filtered packet on the asyncio event loop."""
        if not self._started:
            packet.pcm16 = b""
            return
        try:
            self.packet_queue.put_nowait(packet)
        except asyncio.QueueFull:
            packet.pcm16 = b""
            self.dropped_packets += 1
            self.on_diagnostic(
                "packet_dropped",
                {"reason": "queue_full", "queue_capacity": self.packet_queue.maxsize},
            )

    async def _audio_loop(self) -> None:
        while True:
            packet = await self.packet_queue.get()
            try:
                if packet is None:
                    return
                if (
                    not self.adapter.consent.transcription_active
                    or not self.adapter.consent.is_user_allowed(packet.user_id)
                ):
                    packet.pcm16 = b""
                    continue
                try:
                    utterance = await asyncio.to_thread(self.router.feed, packet)
                finally:
                    packet.pcm16 = b""
                if utterance is not None:
                    if self._closing or not self.adapter.consent.is_user_allowed(packet.user_id):
                        utterance.clear_audio()
                    else:
                        self._enqueue_utterance(utterance, packet)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one malformed packet must not stop receive
                self.on_diagnostic("audio_route_error", {"error_type": type(exc).__name__})
            finally:
                self.packet_queue.task_done()

    def _enqueue_utterance(
        self, utterance: AudioUtterance, packet: DiscordAudioPacket | None = None
    ) -> None:
        try:
            sequence = self._next_sequence
            vad_finalized_at = monotonic()
            vad_config = getattr(getattr(self.router, "vad_factory", None), "config", None)
            endpoint_ms = max(0, int(getattr(vad_config, "silence_ms", 0) or 0))
            # The VAD final arrives only after its required silence. Estimate the
            # human-perceived speech end by subtracting that configured endpoint delay.
            speech_ended_at = vad_finalized_at - (endpoint_ms / 1000.0)
            self.turn_queue.put_nowait(
                _QueuedTurn(
                    sequence,
                    utterance,
                    utterance.started_at,
                    speech_ended_at,
                    endpoint_ms,
                )
            )
            self._next_sequence += 1
            self.on_diagnostic(
                "vad_end",
                {
                    "user_id": packet.user_id if packet is not None else utterance.speaker.user_id,
                    "sequence": sequence,
                    "duration_ms": round(utterance.duration_s * 1000),
                    "endpoint_delay_ms": endpoint_ms,
                },
            )
            self.on_diagnostic(
                "turn_queued",
                {
                    "user_id": packet.user_id if packet is not None else utterance.speaker.user_id,
                    "guild_id": packet.guild_id if packet is not None else utterance.speaker.guild_id,
                    "channel_id": (
                        packet.channel_id if packet is not None else utterance.speaker.channel_id
                    ),
                    "duration_ms": round(utterance.duration_s * 1000),
                    "queue_depth": self.turn_queue.qsize(),
                },
            )
            self.on_diagnostic(
                "asr_queued",
                {
                    "user_id": packet.user_id if packet is not None else utterance.speaker.user_id,
                    "asr_queue_depth": self.turn_queue.qsize(),
                },
            )
        except asyncio.QueueFull:
            utterance.clear_audio()
            self.dropped_turns += 1
            self.on_diagnostic(
                "turn_dropped",
                {"reason": "queue_full", "queue_capacity": self.turn_queue.maxsize},
            )

    async def _turn_worker(self) -> None:
        while True:
            queued = await self.turn_queue.get()
            try:
                if queued is None:
                    return
                await self._transcribe_turn(queued)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one turn must not kill the bot
                self.on_diagnostic("turn_error", {"error_type": type(exc).__name__})
            finally:
                if queued is not None:
                    queued.utterance.clear_audio()
                self.turn_queue.task_done()

    async def _transcribe_turn(self, queued: _QueuedTurn) -> None:
        started = monotonic()
        self.on_diagnostic(
            "asr_started",
            {
                "user_id": queued.utterance.speaker.user_id,
                "sequence": queued.sequence,
                "turn_queue_depth": self.turn_queue.qsize(),
            },
        )
        try:
            transcript = await asyncio.to_thread(self.asr.transcribe, queued.utterance)
            latency_ms = round((monotonic() - started) * 1000)
            self.on_diagnostic(
                "asr_completed",
                {
                    "user_id": queued.utterance.speaker.user_id,
                    "sequence": queued.sequence,
                    "asr_latency_ms": latency_ms,
                    "speech_end_to_asr_ms": round(
                        (monotonic() - queued.speech_ended_at) * 1000
                    ),
                    "turn_queue_depth": self.turn_queue.qsize(),
                },
            )
            assistant_was_speaking = self.playback.is_busy
            if self.turn_manager.is_immediate_barge_in(
                transcript,
                assistant_speaking=assistant_was_speaking,
            ):
                await self._cancel_active_response(
                    reason="spoken_barge_in",
                    user_id=transcript.speaker.user_id,
                )
            result = _TranscribedTurn(
                sequence=queued.sequence,
                transcript=transcript,
                latency_ms=latency_ms,
                speech_started_at=queued.speech_started_at,
                speech_ended_at=queued.speech_ended_at,
                endpoint_delay_ms=queued.endpoint_delay_ms,
                assistant_was_speaking=assistant_was_speaking,
            )
        except Exception as exc:  # noqa: BLE001 - preserve FIFO after a failed ASR call
            result = _TranscribedTurn(
                sequence=queued.sequence,
                transcript=None,
                latency_ms=round((monotonic() - started) * 1000),
                speech_started_at=queued.speech_started_at,
                speech_ended_at=queued.speech_ended_at,
                endpoint_delay_ms=queued.endpoint_delay_ms,
                error_type=type(exc).__name__,
            )
        finally:
            if self.privacy.delete_buffers_after_asr or not self.privacy.store_raw_audio:
                queued.utterance.clear_audio()
        await self._transcribed.put(result)

    async def _response_loop(self) -> None:
        next_sequence = 0
        pending: dict[int, _TranscribedTurn] = {}
        while True:
            completed = await self._transcribed.get()
            try:
                pending[completed.sequence] = completed
                while next_sequence in pending:
                    ordered = pending.pop(next_sequence)
                    next_sequence += 1
                    if self._closing:
                        continue
                    if ordered.error_type is not None or ordered.transcript is None:
                        self.on_diagnostic(
                            "asr_error", {"error_type": ordered.error_type or "unknown"}
                        )
                        continue
                    self._response_idle.clear()
                    try:
                        await self._respond_to_transcript(
                            ordered.transcript,
                            ordered.latency_ms,
                            speech_ended_at=ordered.speech_ended_at,
                            endpoint_delay_ms=ordered.endpoint_delay_ms,
                            assistant_was_speaking=ordered.assistant_was_speaking,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - preserve FIFO after provider failure
                        self.on_diagnostic(
                            "response_error", {"error_type": type(exc).__name__}
                        )
                    finally:
                        self._response_idle.set()
            finally:
                self._transcribed.task_done()

    async def _process_turn(self, utterance: AudioUtterance) -> None:
        """Test/helper path that runs one turn through the ordered response logic."""
        speech_ended_at = monotonic()
        started = monotonic()
        try:
            transcript = await asyncio.to_thread(self.asr.transcribe, utterance)
        finally:
            if self.privacy.delete_buffers_after_asr or not self.privacy.store_raw_audio:
                utterance.clear_audio()
        asr_latency_ms = round((monotonic() - started) * 1000)
        self.on_diagnostic(
            "asr_completed",
            {
                "user_id": transcript.speaker.user_id,
                "asr_latency_ms": asr_latency_ms,
                "speech_end_to_asr_ms": round((monotonic() - speech_ended_at) * 1000),
            },
        )
        await self._respond_to_transcript(
            transcript,
            asr_latency_ms,
            speech_ended_at=speech_ended_at,
        )

    async def _schedule_transcript_post(
        self,
        transcript: Transcript,
        *,
        speech_ended_at: float,
        sequence: int | None,
        decision: TurnDecision | None = None,
    ) -> asyncio.Task[None] | None:
        if (
            not self.post_transcripts
            or self.transcript_publisher is None
            or not self.adapter.consent.transcription_active
            or not transcript.text.strip()
            or (
                decision is not None
                and not should_publish_transcript(self.transcript_mode.value, decision)
            )
        ):
            return None
        transcript_id = transcript.utterance_id.strip()
        if transcript_id in self._recent_transcript_id_set:
            self.on_diagnostic(
                "transcript_post_skipped",
                {
                    "user_id": transcript.speaker.user_id,
                    "sequence": sequence,
                    "reason": "duplicate_utterance",
                },
            )
            return None
        if len(self._recent_transcript_ids) >= self._transcript_dedupe_capacity:
            expired = self._recent_transcript_ids.popleft()
            self._recent_transcript_id_set.discard(expired)
        self._recent_transcript_ids.append(transcript_id)
        self._recent_transcript_id_set.add(transcript_id)
        task = asyncio.create_task(
            self._post_transcript(
                transcript,
                speech_ended_at=speech_ended_at,
                sequence=sequence,
            ),
            name=f"discordtalk-transcript-{sequence if sequence is not None else 'direct'}",
        )
        self._transcript_tasks.add(task)
        task.add_done_callback(self._transcript_tasks.discard)
        # Let the Discord send task issue its request before LLM work begins without
        # occupying an ASR worker with synchronous I/O.
        await asyncio.sleep(0)
        return task

    async def _post_transcript(
        self,
        transcript: Transcript,
        *,
        speech_ended_at: float,
        sequence: int | None,
    ) -> None:
        posting_started = monotonic()
        self.on_diagnostic(
            "transcript_post_started",
            {
                "user_id": transcript.speaker.user_id,
                "sequence": sequence,
                "speech_end_to_post_start_ms": round(
                    (posting_started - speech_ended_at) * 1000
                ),
            },
        )
        try:
            async with self._delivery_lock:
                channel_id = await self.transcript_publisher(transcript)  # type: ignore[misc]
            posted_at = monotonic()
            self.on_diagnostic(
                "transcript_posted",
                {
                    "user_id": transcript.speaker.user_id,
                    "sequence": sequence,
                    "channel_id": channel_id,
                    "transcript_post_latency_ms": round((posted_at - posting_started) * 1000),
                    "speech_end_to_transcript_posted_ms": round(
                        (posted_at - speech_ended_at) * 1000
                    ),
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - Discord send failure must not stop the response
            self.on_diagnostic(
                "transcript_post_failed",
                {
                    "user_id": transcript.speaker.user_id,
                    "sequence": sequence,
                    "error_type": type(exc).__name__,
                    "transcript_post_latency_ms": round(
                        (monotonic() - posting_started) * 1000
                    ),
                },
            )

    async def _respond_to_transcript(
        self,
        transcript: Transcript,
        asr_latency_ms: int,
        *,
        speech_ended_at: float | None = None,
        endpoint_delay_ms: int = 0,
        assistant_was_speaking: bool = False,
    ) -> None:
        if self.debug_transcripts:
            self.on_diagnostic(
                "transcript_debug",
                {"user_id": transcript.speaker.user_id, "text": transcript.text},
            )
        decision_started = monotonic()
        decision = self.turn_manager.classify(
            transcript,
            assistant_speaking=assistant_was_speaking or self.playback.is_busy,
        )
        mode = self.policy.mode.value
        if mode == "manual":
            decision = TurnDecision(
                decision.relevance,
                decision.cleaned_text,
                False,
                "manual_mode",
                decision.meaningful,
            )
        elif mode == "always" and decision.meaningful and decision.cleaned_text:
            decision = TurnDecision(
                decision.relevance,
                decision.cleaned_text,
                True,
                "always_mode",
                True,
            )
        decision_latency_ms = round((monotonic() - decision_started) * 1000)
        self.on_diagnostic(
            "policy_decision",
            {
                "user_id": transcript.speaker.user_id,
                "action": "respond" if decision.should_respond else "ignore",
                "relevance": decision.relevance.value,
                "reason": decision.reason,
                "asr_latency_ms": asr_latency_ms,
                "decision_latency_ms": decision_latency_ms,
            },
        )
        self.on_diagnostic(
            (
                "wake_name_accepted"
                if decision.should_respond and decision.cleaned_text
                else "wake_name_rejected"
            ),
            {
                "user_id": transcript.speaker.user_id,
                "reason": decision.reason,
                "turn_queue_depth": self.turn_queue.qsize(),
            },
        )
        await self._schedule_transcript_post(
            transcript,
            speech_ended_at=speech_ended_at or monotonic(),
            sequence=None,
            decision=decision,
        )
        if decision.relevance is TurnRelevance.INTERRUPTION:
            await self._cancel_active_response(
                reason="spoken_interruption",
                user_id=transcript.speaker.user_id,
            )
            self.processed_turns += 1
            return
        if not decision.should_respond or not decision.cleaned_text:
            self.processed_turns += 1
            return
        self.on_diagnostic(
            "llm_queued",
            {
                "user_id": transcript.speaker.user_id,
                "turn_queue_depth": self.turn_queue.qsize(),
            },
        )
        metrics: dict[str, object] = {
            "speaker": transcript.speaker.display_name or transcript.speaker.user_id,
            "user_id": transcript.speaker.user_id,
            "asr_ms": asr_latency_ms,
            "decision_ms": decision_latency_ms,
            "vad_endpoint_ms": endpoint_delay_ms,
            "relevance": decision.relevance.value,
        }
        async with self._llm_lock:
            try:
                response = await self._generate_and_speak(
                    decision.cleaned_text,
                    speech_ended_at=speech_ended_at,
                    turn_metrics=metrics,
                    speaker_id=(
                        transcript.speaker.display_name or transcript.speaker.user_id
                    ),
                )
            except LLMGenerationCancelled:
                self.on_diagnostic(
                    "response_cancelled",
                    {"user_id": transcript.speaker.user_id, "reason": "newer_turn"},
                )
                self.processed_turns += 1
                return
        self.turn_manager.record_response(transcript.speaker.user_id, response)
        if self.post_ai_responses and response.strip():
            self._schedule_ai_response(response, generation=self._generation)
        self.processed_turns += 1

    async def _generate_and_speak(
        self,
        user_text: str,
        *,
        speech_ended_at: float | None = None,
        turn_metrics: dict[str, object] | None = None,
        speaker_id: str | None = None,
    ) -> str:
        loop = self._loop or asyncio.get_running_loop()
        chunker = SentenceChunker()
        self._generation += 1
        generation = self._generation
        response_id = self.playback.begin_response() if self.tts_enabled else 0
        first_token_at: float | None = None
        speech_enqueued = False
        metrics = turn_metrics if turn_metrics is not None else {}

        def emit(piece: str) -> None:
            nonlocal first_token_at, speech_enqueued
            if generation != self._generation or self._closing:
                raise LLMGenerationCancelled("Stream superseded by a newer Discord turn.")
            if piece and first_token_at is None:
                first_token_at = monotonic()
                metrics["llm_first_token_ms"] = round(
                    (first_token_at - llm_started) * 1000
                )
                fields: dict[str, object] = {
                    "llm_first_token_latency_ms": metrics["llm_first_token_ms"]
                }
                if speech_ended_at is not None:
                    fields["speech_end_to_llm_first_token_ms"] = round(
                        (first_token_at - speech_ended_at) * 1000
                    )
                loop.call_soon_threadsafe(self.on_diagnostic, "llm_first_token", fields)
            if not self.tts_enabled:
                return
            for sentence in chunker.feed(piece):
                first_in_response = not speech_enqueued
                if first_in_response:
                    metrics["first_sentence_ms"] = round(
                        (monotonic() - llm_started) * 1000
                    )
                speech_enqueued = True
                future = asyncio.run_coroutine_threadsafe(
                    self.playback.enqueue(
                        sentence,
                        response_id=response_id,
                        speech_ended_at=speech_ended_at,
                        llm_first_token_at=first_token_at,
                        first_in_response=first_in_response,
                        turn_metrics=metrics,
                    ),
                    loop,
                )
                future.result()

        try:
            llm_started = monotonic()
            self.on_diagnostic(
                "llm_started",
                {
                    "turn_queue_depth": self.turn_queue.qsize(),
                    "playback_queue_depth": self.playback.queue_depth,
                },
            )
            response = await asyncio.to_thread(
                self.conversation.generate,
                self.llm,
                user_text,
                stream=True,
                on_chunk=emit,
                speaker_id=speaker_id,
            )
            llm_completed_at = monotonic()
            completed_fields: dict[str, object] = {
                "llm_latency_ms": round((llm_completed_at - llm_started) * 1000)
            }
            metrics["llm_total_ms"] = completed_fields["llm_latency_ms"]
            if speech_ended_at is not None:
                completed_fields["speech_end_to_llm_completed_ms"] = round(
                    (llm_completed_at - speech_ended_at) * 1000
                )
            self.on_diagnostic("llm_completed", completed_fields)
            if self.tts_enabled:
                partial = chunker.flush()
                if partial:
                    if not speech_enqueued:
                        metrics["first_sentence_ms"] = round(
                            (monotonic() - llm_started) * 1000
                        )
                    await self.playback.enqueue(
                        partial,
                        response_id=response_id,
                        speech_ended_at=speech_ended_at,
                        llm_first_token_at=first_token_at,
                        first_in_response=not speech_enqueued,
                        turn_metrics=metrics,
                    )
                await self.playback.wait_until_idle()
            if generation != self._generation or self._closing:
                raise LLMGenerationCancelled("Response invalidated before completion.")
            if speech_ended_at is not None and "speech_end_to_playback_ms" not in metrics:
                metrics["speech_end_to_playback_ms"] = round(
                    (monotonic() - speech_ended_at) * 1000
                )
            self.on_diagnostic("turn_summary", metrics)
            return response
        except LLMGenerationCancelled:
            if self.tts_enabled:
                await self.playback.cancel()
            raise
        except Exception:
            if self.tts_enabled:
                await self.playback.cancel()
            raise

    async def _cancel_active_response(self, *, reason: str, user_id: str | None = None) -> None:
        self._generation += 1
        stale_posts = [
            task
            for task in (*self._transcript_tasks, *self._message_tasks)
            if not task.done() and task is not asyncio.current_task()
        ]
        for task in stale_posts:
            task.cancel()
        if stale_posts:
            await asyncio.gather(*stale_posts, return_exceptions=True)
        await self.playback.cancel()
        self.on_diagnostic(
            "spoken_response_cancelled",
            {"reason": reason, "user_id": user_id or "unknown"},
        )

    def _schedule_ai_response(self, response: str, *, generation: int) -> None:
        publish = getattr(self.transcript_publisher, "publish_assistant", None)
        if not callable(publish) or generation != self._generation:
            return

        async def post() -> None:
            try:
                async with self._delivery_lock:
                    if not self._closing:
                        await publish(response)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - text post must not break voice
                self.on_diagnostic(
                    "assistant_post_failed", {"error_type": type(exc).__name__}
                )

        task = asyncio.create_task(post(), name=f"discordtalk-assistant-{generation}")
        self._message_tasks.add(task)
        task.add_done_callback(self._message_tasks.discard)

    async def ignore_user(self, user_id: int) -> None:
        self.adapter.consent.ignore_user(user_id)
        await asyncio.to_thread(self.router.drop_user, user_id)

    def unignore_user(self, user_id: int) -> None:
        self.adapter.consent.unignore_user(user_id)

    async def stop_playback(self) -> None:
        await self._cancel_active_response(reason="slash_stop")

    async def manual_request(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Manual request cannot be empty.")
        async with self._llm_lock:
            response = await self._generate_and_speak(cleaned)
        if self.post_ai_responses and response.strip():
            self._schedule_ai_response(response, generation=self._generation)

    async def clear_history(self) -> None:
        async with self._llm_lock:
            self.conversation.clear()
            self.turn_manager.clear()

    async def clear_audio_buffers(self) -> None:
        await asyncio.to_thread(self.router.clear)

    async def close(self) -> None:
        self._closing = True
        self._generation += 1
        for task in tuple(self._transcript_tasks):
            task.cancel()
        if self._transcript_tasks:
            await asyncio.gather(*self._transcript_tasks, return_exceptions=True)
        self._transcript_tasks.clear()
        for task in tuple(self._message_tasks):
            task.cancel()
        if self._message_tasks:
            await asyncio.gather(*self._message_tasks, return_exceptions=True)
        self._message_tasks.clear()
        self._recent_transcript_ids.clear()
        self._recent_transcript_id_set.clear()
        self.turn_manager.clear()
        if not self._started:
            await asyncio.to_thread(self.router.clear)
            self.conversation.clear()
            return
        self.adapter.consent.deactivate(announce=False)
        if self.tts_enabled:
            await self.playback.cancel()
        while True:
            try:
                packet = self.packet_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            else:
                if packet is not None:
                    packet.pcm16 = b""
                self.packet_queue.task_done()
        audio_worker = self._audio_worker
        if audio_worker is not None:
            await self.packet_queue.put(None)
            await asyncio.gather(audio_worker, return_exceptions=True)
        self._audio_worker = None
        await asyncio.to_thread(self.router.clear)
        while True:
            try:
                item = self.turn_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            else:
                if item is not None:
                    item.utterance.clear_audio()
                self.turn_queue.task_done()
        for _worker in self._workers:
            await self.turn_queue.put(None)
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        await self._response_idle.wait()
        response_worker = self._response_worker
        if response_worker is not None:
            response_worker.cancel()
            await asyncio.gather(response_worker, return_exceptions=True)
        self._response_worker = None
        while True:
            try:
                self._transcribed.get_nowait()
            except asyncio.QueueEmpty:
                break
            else:
                self._transcribed.task_done()
        await self.playback.close()
        self.conversation.clear()
        await asyncio.to_thread(self.tts.unload)
        await asyncio.to_thread(self.llm.unload)
        await asyncio.to_thread(self.asr.unload)
        self._started = False
