# Avalin Architecture

Avalin is a **local-first** voice assistant with two frontends sharing one pipeline:

1. **Local voice chatbot** — microphone → ASR → LLM → TTS → speakers  
2. **Discord voice bot** — per-user Discord audio → same pipeline → Discord playback  

This repository started as an architecture scaffold. **Milestone 1 (local mic → VAD → ASR) is implemented.** Discord receive is still placeholder-only.

## Pipeline

```text
Microphone (sounddevice, mono PCM16 @ 48 kHz)
        ↓
Resample → 16 kHz float32
        ↓
Silero VAD (per turn; silence / min-speech / max-utterance)
        ↓
In-memory PCM buffer (never written to disk)
        ↓
faster-whisper transcription
        ↓
Clear audio buffer immediately
        ↓
Wake-name policy
        ↓
LLM → TTS  (stub in mic mode for now; real providers next)
        ↓
Local speakers
```

## Package layout

| Path | Role |
|------|------|
| `apps/local_client/` | Local mic/speaker entry point (`--mic`, `--list-devices`, `--dry-run`) |
| `apps/discord_bot/` | Discord bot entry point (scaffold) |
| `src/voicebot/audio/` | Resample, turn collector, mic loop, sounddevice I/O |
| `src/voicebot/vad/` | VAD providers (`silero`, `energy_stub`) |
| `src/voicebot/asr/` | ASR providers (`faster_whisper`, `echo_stub`) + CUDA/CPU resolve |
| `src/voicebot/llm/` | LLM provider interface (Ollama / llama.cpp) |
| `src/voicebot/tts/` | TTS provider interface (Kokoro / Qwen) |
| `src/voicebot/conversation/` | Events + wake-name policy |
| `src/voicebot/discord/` | Discord adapter + receive watchdog |
| `src/voicebot/privacy/` | Consent, storage policy, self-hearing guard |
| `src/voicebot/pipeline/` | Bounded ASR/LLM/TTS worker queues |
| `config/persona.yaml` | Name, wake words, system prompt |
| `scripts/check_environment.py` | Host prerequisite checker |

## Design rules

### Local audio (milestone 1)

- Capture mono PCM via `sounddevice`
- Resample 48 kHz → 16 kHz for VAD/ASR
- One in-memory turn buffer; deleted after transcription
- Reject turns shorter than `VOICEBOT_VAD_MIN_SPEECH_MS`
- Force-end turns at `VOICEBOT_MAX_UTTERANCE_S`

### Per-user audio (Discord later)

Never mix Discord speakers into one track before transcription. Each `user_id` gets its own buffer + VAD state.

### Wake-name by default

`VOICEBOT_RESPONSE_MODE=wake_name` - Avalin only answers when addressed ("Avalin, ..."). Other modes: `manual`, `conversation`, `always` (testing only).

### Privacy-first

Defaults:

- Raw audio storage: **off**
- Transcript logging: **off**
- Auto-activation: **off**
- Channel allowlist: **required** for Discord join
- Activation announcement: **required**
- Temporary buffers deleted after ASR

### Self-hearing

Ignore the bot's own user id, mark playback state, optionally suppress early echo, and cancel TTS on intentional user interrupt.

### GPU budgeting

- ASR: CUDA `float16` when available, else CPU `int8`
- VAD (Silero): CPU via torch is fine
- One worker each for ASR, LLM, and TTS with bounded queues (full pipeline workers next)

## Discord isolation

`discord-ext-voice-recv` is experimental. All receive logic sits behind `DiscordVoiceGateway` with a `VoiceRecvWatchdog` for stalled sinks and reconnect. **Not started yet.**

## Implementation milestones

1. Local microphone → Silero VAD → faster-whisper transcription **(done)**
2. Transcription → Ollama response
3. Ollama response → local TTS playback
4. Discord joins and plays a test sound
5. Discord receives one user's audio
6. Per-user VAD and transcription on Discord
7. Wake-name response policy in live Discord path
8. Streamed Discord TTS
9. Interruptions, consent commands, recovery, server settings

## Latency target (first usable version)

| Stage | Budget |
|-------|--------|
| Turn detection | 0.5-0.9 s |
| Transcription | 0.2-0.8 s |
| LLM first sentence | 0.5-1.5 s |
| TTS first audio | 0.2-0.8 s |
| **Perceived response** | **~1.4-4.0 s** |

Stream LLM and TTS so the first sentence can play while later sentences generate.
