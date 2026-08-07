"""Bounded, memory-only conversation state and turn orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from discordtalk.core.conversation.events import ChatMessage, Transcript
from discordtalk.core.conversation.policy import (
    DecisionAction,
    ResponseDecision,
    ResponsePolicy,
)
from discordtalk.providers.llm.base import LLMEmptyResponseError, LLMProvider

ChunkSink = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class TurnResult:
    decision: ResponseDecision
    reply: str | None = None


class ConversationSession:
    """Keep only a bounded set of recent turns in process memory."""

    def __init__(self, *, system_prompt: str = "", max_messages: int = 12) -> None:
        if max_messages < 2:
            raise ValueError("Conversation history max_messages must be at least 2.")
        self.system_prompt = system_prompt.strip()
        self.max_messages = max_messages
        self._history: list[ChatMessage] = []
        self._closed = False

    @property
    def history(self) -> list[ChatMessage]:
        """Return a snapshot of user/assistant history (the system message is separate)."""
        return list(self._history)

    @property
    def messages(self) -> list[ChatMessage]:
        messages: list[ChatMessage] = []
        if self.system_prompt:
            messages.append(ChatMessage(role="system", content=self.system_prompt))
        messages.extend(self._history)
        return messages

    def _trimmed(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        trimmed = list(messages[-self.max_messages :])
        while trimmed and trimmed[0].role == "assistant":
            trimmed.pop(0)
        return trimmed

    def request_messages(
        self, user_text: str, *, speaker_id: str | None = None
    ) -> list[ChatMessage]:
        if self._closed:
            raise RuntimeError("Conversation session is closed.")
        user_message = ChatMessage(
            role="user", content=user_text.strip(), speaker_id=speaker_id
        )
        recent = self._trimmed([*self._history, user_message])
        messages: list[ChatMessage] = []
        if self.system_prompt:
            messages.append(ChatMessage(role="system", content=self.system_prompt))
        messages.extend(recent)
        return messages

    def generate(
        self,
        provider: LLMProvider,
        user_text: str,
        *,
        stream: bool = True,
        on_chunk: ChunkSink | None = None,
        speaker_id: str | None = None,
    ) -> str:
        cleaned = user_text.strip()
        if not cleaned:
            raise LLMEmptyResponseError("The request was empty after removing the wake name.")
        request = self.request_messages(cleaned, speaker_id=speaker_id)
        if stream:
            pieces: list[str] = []
            for chunk in provider.stream(request):
                if chunk.text:
                    pieces.append(chunk.text)
                    if on_chunk is not None:
                        on_chunk(chunk.text)
            reply = "".join(pieces).strip()
        else:
            reply = provider.chat(request).strip()
            if reply and on_chunk is not None:
                on_chunk(reply)
        if not reply:
            raise LLMEmptyResponseError("Local LLM server generated an empty response.")
        self._history.extend(
            [
                ChatMessage(role="user", content=cleaned, speaker_id=speaker_id),
                ChatMessage(role="assistant", content=reply),
            ]
        )
        self._history = self._trimmed(self._history)
        return reply

    def clear(self) -> None:
        """Forget all user and assistant turns while retaining the configured persona."""
        self._history.clear()

    def close(self) -> None:
        self.clear()
        self._closed = True


def respond_to_transcript(
    *,
    transcript: Transcript,
    policy: ResponsePolicy,
    session: ConversationSession,
    provider: LLMProvider,
    decision: ResponseDecision | None = None,
    stream: bool = True,
    on_chunk: ChunkSink | None = None,
) -> TurnResult:
    """Apply activation policy before making any provider call."""
    decision = decision or policy.decide(transcript)
    if decision.action is not DecisionAction.RESPOND or not decision.cleaned_text.strip():
        return TurnResult(decision=decision)
    reply = session.generate(
        provider,
        decision.cleaned_text,
        stream=stream,
        on_chunk=on_chunk,
        speaker_id=transcript.speaker.display_name or transcript.speaker.user_id,
    )
    return TurnResult(decision=decision, reply=reply)
