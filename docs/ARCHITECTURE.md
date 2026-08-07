# DiscordTalk Architecture

DiscordTalk is a **framework** for local voice assistants and voice-platform bots.

- **Product / repo:** DiscordTalk  
- **Package:** `discordtalk`  
- **Default persona:** Avalin (`config/persona.yaml`) — swap freely without renaming the framework  

Two frontends share one pipeline today:

1. **Local voice client** — microphone → ASR → LLM → TTS → speakers  
2. **Discord voice bot** — per-user Discord audio → same pipeline → Discord playback

## Framework layers

```text
DiscordTalk
├── Core            conversation engine, events, policy, pipeline, privacy, plugins
├── Voice           capture, resampling, turn collection, local listen loop
├── Providers       ASR / LLM / TTS / VAD backends
├── Adapters        Discord, terminal (future: Twitch, VRChat, TeamSpeak, …)
└── Plugins         extension registry (memory, tools, … — not shipped yet)
```

## Pipeline (local, milestones 1-3)

```text
Microphone (sounddevice, mono PCM16 @ 48 kHz)
        ↓
Resample → 16 kHz float32
        ↓
Silero VAD (silence / min-speech / max-utterance)
        ↓
In-memory PCM buffer (never written to disk)
        ↓
faster-whisper transcription
        ↓
Clear audio buffer immediately
        ↓
Low-latency relevance state machine (direct/follow-up/general/background/interruption)
        ↓
Bounded in-memory timeline + LLM history (system + recent turns)
        ↓
OpenAI-compatible local LLM (streamed deltas)
        ↓
Sentence/clause boundary accumulator + Markdown cleanup
        ↓
Bounded FIFO → one Kokoro synthesis/playback worker
        ↓
Local speakers (sounddevice, serialized and interruptible)
```

## Package layout

| Path | Role |
|------|------|
| `apps/local_client/` | Desktop mic entry (`--mic`, `--list-devices`, `--dry-run`) |
| `apps/discord_bot/` | Live Discord voice bot, slash commands, and offline config CLI |
| `src/discordtalk/core/` | Config, conversation, pipeline, privacy |
| `src/discordtalk/voice/` | Resample, turn collector, mic loop, sounddevice I/O |
| `src/discordtalk/providers/` | `asr`, `llm`, `tts`, `vad` |
| `src/discordtalk/adapters/` | `discord`, `terminal` |
| `src/discordtalk/plugins/` | `Plugin` ABC + registry |
| `config/persona.yaml` | Default Avalin persona |
| `config/prompts.yaml` | Shared system-prompt behavior |
| `scripts/check_environment.py` | Host prerequisite checker |

## Design rules

### Local audio (milestone 1)

- Capture mono PCM via `sounddevice`
- Resample 48 kHz → 16 kHz for VAD/ASR
- One in-memory turn buffer; deleted after transcription
- Reject turns shorter than `DISCORDTALK_VAD_MIN_SPEECH_MS`
- Force-end turns at `DISCORDTALK_MAX_UTTERANCE_S`

### Wake-name by default

`DISCORDTALK_RESPONSE_MODE=wake_name` — the persona only answers when addressed ("Avalin, ..."). Modes: `manual`, `wake_name`, `conversation`, `always` (testing only).

The matched wake name is removed before request construction. A wake name with no remaining
request is ignored with `empty_after_wake_name`, so no LLM call is made.

### Local LLM (milestone 2)

`OpenAICompatibleLLM` sends Chat Completions requests and consumes SSE streaming chunks. The same
provider supports Ollama, LM Studio, llama.cpp server, and KoboldCpp when each exposes an
OpenAI-compatible `/v1` API. Provider aliases resolve to the same implementation; the recommended
setting is `DISCORDTALK_LLM_PROVIDER=openai-compatible`.

`ConversationSession` owns the active system prompt and recent user/assistant turns. The system
prompt is composed from `config/persona.yaml` and `config/prompts.yaml`. Turn history is bounded by
`DISCORDTALK_LLM_HISTORY_MAX_MESSAGES`, never serialized, cleared explicitly by the CLI at exit,
and can be cleared during the active session with `--clear-history`.

Streaming remains exposed as `Iterator[LLMChunk]`. Terminal output and the sentence accumulator
consume the same deltas, while `ConversationSession` commits the complete assistant text after the
stream finishes.

### Local TTS (milestone 3)

`KokoroTTS` uses the official `kokoro==0.9.4` package with `hexgrad/Kokoro-82M`, 24 kHz mono
output, and `af_heart` by default. `SentenceChunker` emits completed sentences and sufficiently
long semicolon/colon clauses during LLM
generation, strips common Markdown, and flushes the last partial sentence. `PlaybackController`
owns a bounded queue and exactly one worker, so synthesis and blocking `sounddevice` playback never
overlap. It exposes `cancel()` and `clear_queue()` for future barge-in.

The complete assistant response is still accumulated by the conversation session; speech chunking
does not alter history. Generated PCM exists only in an `AudioChunk`, is cleared after playback,
and is never written to disk. Wake-name rejection occurs before the TTS controller is started.

Provider selection is explicit: `kokoro` is real speech, `tone_stub` is the opt-in test beep, and
`disabled` is a no-op. `--no-tts` bypasses provider loading and calls entirely.

### Privacy-first

- Raw audio storage: **off**
- Transcript logging: **off**
- Auto-activation: **off**
- Guild restriction required; optional channel allowlist narrows Discord joins
- Activation announcement required
- Temporary buffers deleted after ASR
- Conversation history exists only in memory and is cleared on application exit
- Generated speech remains memory-only and PCM buffers are cleared after playback

### Plugins

```python
from discordtalk.plugins import Plugin, register_plugin, PluginManager

class MyPlugin(Plugin):
    name = "example"
    async def run(self, **kwargs):
        ...
```

No stock plugins yet — registry only.

## Discord isolation

`discord-ext-voice-recv` stays behind `DiscordVoiceGateway`; `gateway.py` and its small
`dave_compat.py` bridge are the only modules coupled to the experimental extension or `discord.py`.
discord.py negotiates DAVE media encryption; the compatibility bridge DAVE-decrypts each sender's
transport-decrypted Opus frame before the older receive extension invokes libopus. Isolated Opus
errors drop one packet; repeated errors reset only that SSRC's decoder, while persistent errors stop
the receive sink so the watchdog can restart it with bounded backoff. Receive callbacks return to
the asyncio loop with `call_soon_threadsafe`, and all higher layers are tested with fake gateways.
`/join` establishes
the voice connection without receiving. `/activate` attaches the in-memory receive sink;
`/deactivate`, channel moves, and `/leave` stop it. Reconnect recovery reattaches the sink only when
listening consent is still active.

Every slash-command handler acknowledges its interaction before validation or provider work, then
edits the deferred original response. An already-acknowledged interaction uses a follow-up instead.
The command service serializes join/move/activate/deactivate/leave and records its session channel
only after the gateway connection and runtime startup both succeed; `/voice-status` reports gateway,
voice-client, and command-session channel state separately so divergence is visible.

```text
per-user decoded PCM (48 kHz stereo)
        -> bot/self/consent/ignore/channel filters (before buffering)
        -> downmix + resample (16 kHz mono)
        -> one shared Silero weight load + independent stream state/TurnCollector per user
        -> bounded finalized-turn FIFO (visible drop-newest diagnostic)
        -> small ASR worker pool
        -> relevance state machine + bounded timeline (same-speaker follow-ups for 30 s)
        -> one LLM lock + bounded in-memory history per active voice channel
        -> sentence/clause chunker -> one bounded TTS/playback worker
        -> Kokoro 24 kHz mono PCM -> memory-backed 48 kHz stereo Discord AudioSource
```

The receive watchdog checks the sink, packet-router thread, and voice-connection state instead of
elapsed time since the last packet. A naturally silent channel therefore remains healthy. Repeated
recovery attempts use bounded exponential backoff and rebuild only the receive sink after persistent
decode failures. discord.py is the sole owner of voice transport reconnects. A `4006` invalid voice
session takes its non-resumed handshake path; once the new voice transport is ready, DiscordTalk
destroys the obsolete reader and attaches a new generation of the in-memory sink. Resume-capable
disconnects preserve the existing reader and DAVE session. A per-guild OS lock prevents two bot
processes from creating independent voice sessions with the same identity. Leaving clears each partial
user buffer, queued turn, playback item, and conversation turn. The SDK-neutral command service
requires the configured guild and the caller's voice-channel membership. A non-empty channel list
adds strict channel filtering; an empty list permits any channel in that guild. `/join` uses the
gateway's native move operation when the caller changes channels, while deactivating listening and
restarting the memory-only session so queued audio, playback, and conversation history do not cross
the channel boundary.

## Real-time turn ownership

The response worker preserves finalized-turn FIFO ordering, while per-user VAD and ASR remain
independent. A direct request starts a bounded active conversation for that speaker; clear questions
and corrections from that same speaker can follow without repeating the wake name. Other speakers
must address Avalin and ordinary human conversation does not enter LLM history. Every response has
a generation ID. Spoken stop phrases, new direct requests, and active-speaker corrections invalidate
the old generation, clear queued speech, stop current Discord playback, and cause the HTTP stream to
close at its next chunk. Kokoro inference cannot be interrupted inside its native call, so its result
is discarded if its generation became stale.

The LLM request is synchronous HTTP executed in a worker thread, but its SSE deltas are consumed as
they arrive. Completed clauses enter a bounded asyncio playback queue; Kokoro synthesis and Discord
playback therefore overlap later LLM generation. A mutable, per-turn in-memory timing record follows
the first speech item and produces one summary after completion. No transcript, prompt, PCM, token,
or encryption key is included in that normal summary.

Session startup loads faster-whisper and Kokoro off the event loop. Faster-whisper then consumes a
250 ms in-memory silence inference to prime its lazy execution path; no audio or transcript is
retained. For a loopback Ollama endpoint, the provider sends one empty native `/api/generate`
request with `keep_alive=10m`; it creates no conversation turn or audio and has a 15-second request
bound. Other OpenAI-compatible servers skip that vendor-specific warmup.

## Implementation milestones

1. Local microphone → Silero VAD → faster-whisper (**done**)
2. Transcription → OpenAI-compatible local LLM response (**done**)
3. Ollama → local Kokoro TTS playback (**done**)
4. Discord receive + per-user buffering + ASR/LLM/TTS + consent/recovery (**done**)
5. Microphone barge-in and preemptible active inference
6. Further provider/platform adapters

## Latency target

| Stage | Budget |
|-------|--------|
| Turn detection | ~0.4 s by default |
| Transcription | 0.2-0.8 s |
| LLM first sentence | 0.5-1.5 s |
| TTS first audio | 0.2-1.5 s after first complete sentence (hardware dependent) |
| **Perceived response** | **~1.4-4.0 s** |
