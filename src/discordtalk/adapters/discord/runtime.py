"""Testable Discord voice session orchestration without Discord SDK imports."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from discordtalk.adapters.discord.adapter import DiscordAdapter, DiscordAudioPacket
from discordtalk.adapters.discord.audio import PerUserAudioRouter
from discordtalk.adapters.discord.playback import DiscordPlaybackController
from discordtalk.core.conversation.events import AudioUtterance, Transcript
from discordtalk.core.conversation.policy import DecisionAction, ResponsePolicy
from discordtalk.core.conversation.session import ConversationSession
from discordtalk.core.privacy.policy import PrivacyPolicy
from discordtalk.providers.asr.base import ASRProvider
from discordtalk.providers.llm.base import LLMProvider
from discordtalk.providers.tts.base import TTSProvider
from discordtalk.voice.playback import SentenceChunker

logger = logging.getLogger("discordtalk.discord")


def privacy_safe_log(event: str, fields: dict[str, object]) -> None:
    """Log identifiers, timings, and state only; never transcript or prompt content."""
    safe = " ".join(f"{key}={value}" for key, value in sorted(fields.items()))
    logger.info("event=%s %s", event, safe)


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


@dataclass(frozen=True, slots=True)
class _TranscribedTurn:
    sequence: int
    transcript: Transcript | None
    latency_ms: int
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
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._closing = False
        self._next_sequence = 0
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
        await asyncio.to_thread(self.llm.load)
        if self.tts_enabled:
            await asyncio.to_thread(self.tts.load)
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
            self.turn_queue.put_nowait(_QueuedTurn(sequence, utterance))
            self._next_sequence += 1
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
            result = _TranscribedTurn(
                sequence=queued.sequence,
                transcript=transcript,
                latency_ms=latency_ms,
            )
            self.on_diagnostic(
                "asr_completed",
                {
                    "user_id": queued.utterance.speaker.user_id,
                    "sequence": queued.sequence,
                    "asr_latency_ms": latency_ms,
                    "turn_queue_depth": self.turn_queue.qsize(),
                },
            )
        except Exception as exc:  # noqa: BLE001 - preserve FIFO after a failed ASR call
            result = _TranscribedTurn(
                sequence=queued.sequence,
                transcript=None,
                latency_ms=round((monotonic() - started) * 1000),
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
                        await self._respond_to_transcript(ordered.transcript, ordered.latency_ms)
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
        started = monotonic()
        try:
            transcript = await asyncio.to_thread(self.asr.transcribe, utterance)
        finally:
            if self.privacy.delete_buffers_after_asr or not self.privacy.store_raw_audio:
                utterance.clear_audio()
        await self._respond_to_transcript(
            transcript, round((monotonic() - started) * 1000)
        )

    async def _respond_to_transcript(self, transcript: Transcript, asr_latency_ms: int) -> None:
        if self.debug_transcripts:
            self.on_diagnostic(
                "transcript_debug",
                {"user_id": transcript.speaker.user_id, "text": transcript.text},
            )
        decision = self.policy.decide(transcript)
        self.on_diagnostic(
            "policy_decision",
            {
                "user_id": transcript.speaker.user_id,
                "action": decision.action.value,
                "reason": decision.reason,
                "asr_latency_ms": asr_latency_ms,
            },
        )
        self.on_diagnostic(
            (
                "wake_name_accepted"
                if decision.action is DecisionAction.RESPOND and decision.cleaned_text
                else "wake_name_rejected"
            ),
            {
                "user_id": transcript.speaker.user_id,
                "reason": decision.reason,
                "turn_queue_depth": self.turn_queue.qsize(),
            },
        )
        if decision.action is not DecisionAction.RESPOND or not decision.cleaned_text:
            self.processed_turns += 1
            return
        self.on_diagnostic(
            "llm_queued",
            {
                "user_id": transcript.speaker.user_id,
                "turn_queue_depth": self.turn_queue.qsize(),
            },
        )
        async with self._llm_lock:
            await self._generate_and_speak(decision.cleaned_text)
        self.processed_turns += 1

    async def _generate_and_speak(self, user_text: str) -> None:
        loop = self._loop or asyncio.get_running_loop()
        chunker = SentenceChunker()
        response_id = self.playback.begin_response() if self.tts_enabled else 0

        def emit(piece: str) -> None:
            if not self.tts_enabled:
                return
            for sentence in chunker.feed(piece):
                future = asyncio.run_coroutine_threadsafe(
                    self.playback.enqueue(sentence, response_id=response_id), loop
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
            await asyncio.to_thread(
                self.conversation.generate,
                self.llm,
                user_text,
                stream=True,
                on_chunk=emit,
            )
            self.on_diagnostic(
                "llm_completed", {"llm_latency_ms": round((monotonic() - llm_started) * 1000)}
            )
            if self.tts_enabled:
                partial = chunker.flush()
                if partial:
                    await self.playback.enqueue(partial, response_id=response_id)
                await self.playback.wait_until_idle()
        except Exception:
            if self.tts_enabled:
                await self.playback.cancel()
            raise

    async def ignore_user(self, user_id: int) -> None:
        self.adapter.consent.ignore_user(user_id)
        await asyncio.to_thread(self.router.drop_user, user_id)

    def unignore_user(self, user_id: int) -> None:
        self.adapter.consent.unignore_user(user_id)

    async def stop_playback(self) -> None:
        await self.playback.cancel()

    async def manual_request(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Manual request cannot be empty.")
        async with self._llm_lock:
            await self._generate_and_speak(cleaned)

    async def clear_history(self) -> None:
        async with self._llm_lock:
            self.conversation.clear()

    async def clear_audio_buffers(self) -> None:
        await asyncio.to_thread(self.router.clear)

    async def close(self) -> None:
        if not self._started:
            await asyncio.to_thread(self.router.clear)
            self.conversation.clear()
            return
        self.adapter.consent.deactivate(announce=False)
        self._closing = True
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
