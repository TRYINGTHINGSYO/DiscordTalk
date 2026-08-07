"""Sentence-aware, single-worker text-to-speech playback."""

from __future__ import annotations

import queue
import re
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse

from discordtalk.providers.tts.base import (
    TTSDeviceError,
    TTSEmptyAudioError,
    TTSError,
    TTSInterruptedError,
    TTSProvider,
)
from discordtalk.voice.io import AudioOutput

_MARKDOWN_LINK = re.compile(r"!?(?:\[([^\]]+)\])\(([^)]+)\)")
_BARE_URL = re.compile(r"https?://\S+")
_CODE_FENCE = re.compile(r"```(?:\w+)?|```")
_INLINE_CODE = re.compile(r"`([^`]+)`")
_MARKDOWN_MARKERS = re.compile(r"(?m)^\s{0,3}(?:#{1,6}|>|[-+*]|\d+[.)])\s+")
_EMPHASIS = re.compile(r"[*_~]+")


def text_for_speech(text: str) -> str:
    """Remove common Markdown constructs without losing their readable labels."""

    value = _CODE_FENCE.sub(" ", text)
    value = _INLINE_CODE.sub(r"\1", value)
    value = _MARKDOWN_LINK.sub(lambda match: match.group(1), value)
    value = _BARE_URL.sub(lambda match: urlparse(match.group()).netloc or "link", value)
    value = _MARKDOWN_MARKERS.sub("", value)
    value = _EMPHASIS.sub("", value)
    return " ".join(value.split()).strip()


class SentenceChunker:
    """Accumulate arbitrary LLM deltas and emit complete speakable sentences."""

    def __init__(self, *, min_clause_chars: int = 40, max_chars: int = 240) -> None:
        self.min_clause_chars = max(20, min_clause_chars)
        self.max_chars = max(self.min_clause_chars * 2, max_chars)
        self._buffer = ""

    @property
    def pending(self) -> str:
        return self._buffer

    def feed(self, piece: str) -> list[str]:
        if piece:
            self._buffer += piece
        ready: list[str] = []
        while self._buffer:
            end = self._sentence_end(self._buffer, self.min_clause_chars)
            if end is None and len(self._buffer) > self.max_chars:
                end = self._soft_boundary(self._buffer)
            if end is None:
                break
            sentence = text_for_speech(self._buffer[:end])
            self._buffer = self._buffer[end:].lstrip()
            if sentence:
                ready.append(sentence)
        return ready

    def flush(self) -> str | None:
        sentence = text_for_speech(self._buffer)
        self._buffer = ""
        return sentence or None

    @staticmethod
    def _sentence_end(value: str, min_clause_chars: int = 40) -> int | None:
        for index, char in enumerate(value):
            if char not in ".!?;:\n":
                continue
            if (
                char == "."
                and 0 < index < len(value) - 1
                and value[index - 1].isdigit()
                and value[index + 1].isdigit()
            ):
                continue
            end = index + 1
            while end < len(value) and value[end] in "\"')]}":
                end += 1
            if char in ";:" and end < min_clause_chars:
                continue
            if char == "\n" or end == len(value) or value[end].isspace():
                return end
        return None

    def _soft_boundary(self, value: str) -> int:
        window = value[: self.max_chars]
        for marker in ("; ", ": ", ", ", " "):
            index = window.rfind(marker)
            if index >= self.max_chars // 2:
                return index + (1 if marker != " " else 0)
        return self.max_chars


@dataclass(frozen=True, slots=True)
class PlaybackMetrics:
    time_to_first_audio_s: float | None
    total_playback_s: float | None
    chunks_played: int


_STOP = object()


class PlaybackController:
    """Bounded FIFO synthesis/playback queue with exactly one worker."""

    def __init__(
        self,
        *,
        provider: TTSProvider,
        output: AudioOutput,
        queue_size: int = 4,
    ) -> None:
        if queue_size < 1:
            raise ValueError("TTS queue size must be at least 1.")
        self.provider = provider
        self.output = output
        self._queue: queue.Queue[str | object] = queue.Queue(maxsize=queue_size)
        self._thread: threading.Thread | None = None
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._error: TTSError | None = None
        self._started = False
        self._response_started_at: float | None = None
        self._first_audio_at: float | None = None
        self._completed_at: float | None = None
        self._chunks_played = 0

    @property
    def started(self) -> bool:
        return self._started

    def start(self) -> None:
        if self._started:
            return
        try:
            self.provider.load()
            self.output.start()
        except TTSError:
            self.provider.unload()
            raise
        except Exception as exc:
            self.provider.unload()
            raise TTSDeviceError(f"Could not initialize speaker output: {exc}") from exc
        self._cancelled.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._worker,
            name="discordtalk-tts",
            daemon=True,
        )
        self._started = True
        self._thread.start()

    def begin_response(self) -> None:
        self._cancelled.clear()
        self._error = None
        self._response_started_at = time.perf_counter()
        self._first_audio_at = None
        self._completed_at = None
        self._chunks_played = 0

    def enqueue(self, text: str) -> bool:
        spoken = text_for_speech(text)
        if not spoken or self._cancelled.is_set():
            return False
        if not self._started:
            raise TTSError("Playback controller is not started.")
        while not self._cancelled.is_set():
            try:
                self._queue.put(spoken, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def wait_until_idle(self) -> PlaybackMetrics:
        if self._started:
            self._queue.join()
        self._completed_at = time.perf_counter()
        if self._error is not None:
            error = self._error
            self._error = None
            raise error
        return self.metrics

    @property
    def metrics(self) -> PlaybackMetrics:
        first = None
        total = None
        if self._response_started_at is not None and self._first_audio_at is not None:
            first = self._first_audio_at - self._response_started_at
        if self._response_started_at is not None and self._completed_at is not None:
            total = self._completed_at - self._response_started_at
        return PlaybackMetrics(first, total, self._chunks_played)

    def clear_queue(self) -> int:
        cleared = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            else:
                if item is not _STOP:
                    cleared += 1
                self._queue.task_done()
        return cleared

    def cancel(self) -> int:
        self._cancelled.set()
        cleared = self.clear_queue()
        try:
            self.provider.cancel()
            self.output.interrupt()
        except Exception as exc:  # noqa: BLE001 - interruption is best effort
            with self._lock:
                self._error = TTSInterruptedError(f"Could not interrupt playback: {exc}")
        return cleared

    def stop(self, *, cancel: bool = False) -> None:
        if not self._started:
            return
        if cancel:
            self.cancel()
        else:
            self._queue.join()
        self._queue.put(_STOP)
        thread = self._thread
        if thread is not None:
            thread.join(timeout=10.0)
        try:
            self.output.stop()
        finally:
            self.provider.unload()
            self.clear_queue()
            self._thread = None
            self._started = False

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                if self._cancelled.is_set():
                    continue
                assert isinstance(item, str)
                audio = self.provider.synthesize(item)
                if not audio.pcm16_mono:
                    raise TTSEmptyAudioError(
                        f"{self.provider.name} returned empty audio for a speech chunk."
                    )
                if self._cancelled.is_set():
                    audio.pcm16_mono = b""
                    continue
                if self._first_audio_at is None:
                    self._first_audio_at = time.perf_counter()
                try:
                    self.output.play(audio.pcm16_mono, audio.sample_rate)
                    self._chunks_played += 1
                finally:
                    # Do not retain generated speech after playback.
                    audio.pcm16_mono = b""
            except TTSError as exc:
                with self._lock:
                    self._error = self._error or exc
                self._cancelled.set()
                self.clear_queue()
            except Exception as exc:  # noqa: BLE001 - normalize provider/audio failures
                with self._lock:
                    self._error = self._error or TTSDeviceError(f"TTS playback failed: {exc}")
                self._cancelled.set()
                self.clear_queue()
            finally:
                self._queue.task_done()
