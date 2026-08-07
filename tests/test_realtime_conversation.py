from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from discordtalk.adapters.discord.dave_compat import DAVEOpusDecryptor
from discordtalk.adapters.discord.transcripts import (
    DiscordTranscriptPublisher,
    TranscriptDisplay,
    format_assistant_message,
)
from discordtalk.adapters.discord.turns import (
    ConversationalTurnManager,
    TurnRelevance,
    is_meaningful_transcript,
    should_publish_transcript,
)
from discordtalk.core.config.settings import Settings
from discordtalk.core.conversation.events import SpeakerRef, Transcript
from discordtalk.voice.playback import SentenceChunker


def transcript(text: str, *, user_id: str = "1", name: str = "Sample User", uid: str = "u"):
    return Transcript(
        utterance_id=uid,
        speaker=SpeakerRef(user_id=user_id, display_name=name, source="discord"),
        text=text,
    )


def manager(**kwargs) -> ConversationalTurnManager:
    return ConversationalTurnManager(wake_names=["Avalin"], **kwargs)


def test_direct_address_and_follow_up_from_same_speaker() -> None:
    turns = manager(active_seconds=30)
    direct = turns.classify(transcript("Avalin, who made Minecraft?"), now=10)
    turns.record_response("1", "Markus Persson.", now=11)
    follow_up = turns.classify(transcript("When?", uid="u2"), now=12)

    assert direct.relevance is TurnRelevance.DIRECT_TO_AVALIN
    assert direct.cleaned_text == "who made Minecraft?"
    assert direct.should_respond
    assert follow_up.relevance is TurnRelevance.FOLLOW_UP_TO_AVALIN
    assert follow_up.should_respond
    assert turns.timeline[-2].responded


def test_unrelated_conversation_and_other_speaker_do_not_hijack_session() -> None:
    turns = manager()
    turns.classify(transcript("Avalin, explain that."), now=10)
    other = turns.classify(
        transcript("Dude that game was crazy.", user_id="2", name="Alex"),
        now=12,
    )
    same_speaker_statement = turns.classify(
        transcript("That game was crazy.", uid="u3"),
        now=13,
    )

    assert other.relevance is TurnRelevance.GENERAL_CONVERSATION
    assert not other.should_respond
    assert same_speaker_statement.relevance is TurnRelevance.GENERAL_CONVERSATION


def test_two_direct_speakers_keep_independent_follow_up_windows() -> None:
    turns = manager()
    turns.classify(transcript("Avalin, question one?", user_id="1"), now=10)
    turns.classify(
        transcript("Avalin, question two?", user_id="2", name="Alex", uid="u2"),
        now=11,
    )
    first_follow_up = turns.classify(transcript("Why?", user_id="1", uid="u3"), now=12)
    second_follow_up = turns.classify(
        transcript("When?", user_id="2", name="Alex", uid="u4"),
        now=13,
    )
    assert first_follow_up.relevance is TurnRelevance.FOLLOW_UP_TO_AVALIN
    assert second_follow_up.relevance is TurnRelevance.FOLLOW_UP_TO_AVALIN


def test_active_conversation_timeout_requires_name_again() -> None:
    turns = manager(active_seconds=5)
    turns.classify(transcript("Avalin, who made Minecraft?"), now=10)
    expired = turns.classify(transcript("When?", uid="u2"), now=16)
    assert expired.relevance is TurnRelevance.BACKGROUND
    assert not expired.should_respond


def test_interruption_and_correction_are_low_latency_state_transitions() -> None:
    turns = manager()
    turns.classify(transcript("Avalin, what is the population of Texas?"), now=10)
    stop = turns.classify(transcript("stop", uid="u2"), assistant_speaking=True, now=11)
    correction = turns.classify(
        transcript("No, I meant Arkansas.", uid="u3"),
        assistant_speaking=True,
        now=12,
    )

    assert stop.relevance is TurnRelevance.INTERRUPTION
    assert not stop.should_respond
    assert correction.relevance is TurnRelevance.FOLLOW_UP_TO_AVALIN
    assert correction.should_respond


def test_immediate_barge_in_recognizes_direct_request_while_speaking() -> None:
    turns = manager()
    assert turns.is_immediate_barge_in(
        transcript("Avalin, wait and tell me something else."),
        assistant_speaking=True,
    )


def test_timeline_is_bounded_and_memory_only() -> None:
    turns = manager(timeline_size=3)
    for index in range(8):
        turns.classify(transcript(f"background words {index}", uid=str(index)), now=index)
    assert len(turns.timeline) == 3
    assert not hasattr(turns, "path")
    turns.clear()
    assert not turns.timeline


def test_filler_and_obvious_hallucination_filtering() -> None:
    assert not is_meaningful_transcript("um")
    assert not is_meaningful_transcript("Thank you for watching")
    assert not is_meaningful_transcript("hello hello hello")
    assert is_meaningful_transcript("When?", active_follow_up=True)


def test_transcript_modes_off_smart_and_all() -> None:
    turns = manager()
    direct = turns.classify(transcript("Avalin, hello"), now=1)
    ignored = turns.classify(
        transcript("We are playing Minecraft.", user_id="2", uid="u2"),
        now=2,
    )
    assert not should_publish_transcript("off", direct)
    assert should_publish_transcript("smart", direct)
    assert not should_publish_transcript("smart", ignored)
    assert should_publish_transcript("all", ignored)


def test_clause_chunking_streams_without_tiny_semicolon_chunks() -> None:
    chunker = SentenceChunker(min_clause_chars=20, max_chars=80)
    assert chunker.feed("Yes; ") == []
    assert chunker.feed("the useful answer starts here; and continues") == [
        "Yes; the useful answer starts here;"
    ]
    assert chunker.flush() == "and continues"


@dataclass
class FakeMessage:
    content: str
    edits: list[str] = field(default_factory=list)

    async def edit(self, *, content: str) -> None:
        self.content = content
        self.edits.append(content)


@dataclass
class FakeChannel:
    id: int = 9
    guild: object = field(default_factory=lambda: type("Guild", (), {"id": 7})())
    sent: list[FakeMessage] = field(default_factory=list)

    async def send(self, content: str) -> FakeMessage:
        message = FakeMessage(content)
        self.sent.append(message)
        return message


class FakeClient:
    def __init__(self, channel: FakeChannel) -> None:
        self.channel = channel

    def get_channel(self, channel_id: int):
        return self.channel if channel_id == self.channel.id else None


def test_rolling_transcript_and_final_ai_response_use_one_message() -> None:
    async def scenario() -> None:
        channel = FakeChannel()
        publisher = DiscordTranscriptPublisher(
            client=FakeClient(channel),
            guild_id=7,
            configured_channel_id=9,
            display=TranscriptDisplay.ROLLING,
        )
        await publisher(transcript("Avalin, hello"))
        await publisher.publish_assistant("Hello there.")
        assert len(channel.sent) == 1
        assert len(channel.sent[0].edits) == 1
        assert "Sample User" in channel.sent[0].content
        assert "Avalin" in channel.sent[0].content

    asyncio.run(scenario())


def test_assistant_message_is_final_compact_and_mention_safe() -> None:
    message = format_assistant_message("Hello @everyone, **welcome**")
    assert message is not None
    assert "@\u200beveryone" in message
    assert "\\*\\*welcome\\*\\*" in message


def test_realtime_configuration_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.effective_discord_transcript_mode == "smart"
    assert settings.discord_transcript_display == "messages"
    assert settings.discord_post_ai_responses
    assert settings.avalin_active_conversation_seconds == 30
    assert settings.discordtalk_vad_silence_ms == 400
    assert settings.discordtalk_vad_min_speech_ms == 180
    assert settings.discordtalk_max_utterance_s == 30


def test_transport_crypto_errors_are_counted_without_payload_diagnostics() -> None:
    CryptoError = type("CryptoError", (Exception,), {})
    diagnostics: list[tuple[str, dict[str, object]]] = []

    def fail(_packet):
        raise CryptoError("secret payload must not escape")

    decrypt = DAVEOpusDecryptor(
        voice_client=object(),
        transport_decrypt=fail,
        media_type=object(),
        opus_silence=b"silence",
        crypto_error_threshold=3,
        on_diagnostic=lambda event, fields: diagnostics.append((event, fields)),
    )
    packet = type("Packet", (), {"ssrc": 42})()
    assert decrypt(packet) == b"silence"
    assert decrypt(packet) == b"silence"
    assert decrypt(packet) == b"silence"
    assert diagnostics[-1][1]["threshold_reached"] is True
    assert all("payload" not in str(fields).lower() for _event, fields in diagnostics)
