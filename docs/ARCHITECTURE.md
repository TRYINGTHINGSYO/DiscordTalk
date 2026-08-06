# Avalin Architecture

Avalin is a **local-first** voice assistant with two frontends sharing one pipeline:

1. **Local voice chatbot** — microphone → ASR → LLM → TTS → speakers  
2. **Discord voice bot** — per-user Discord audio → same pipeline → Discord playback  

This repository is an architecture scaffold. Provider interfaces and privacy defaults are in place; full model wiring follows the milestone order below.

## Pipeline

```text
Discord voice or microphone
        ↓
Per-user audio buffering
        ↓
Resample 48 kHz → 16 kHz
        ↓
Voice activity detection (per user)
        ↓
Speech-to-text
        ↓
Conversation / wake-name policy
        ↓
Local LLM (streamed)
        ↓
Text-to-speech (sentence-streamed)
        ↓
Discord voice or local speakers
```

## Package layout

| Path | Role |
|------|------|
| `apps/local_client/` | Local mic/speaker entry point |
| `apps/discord_bot/` | Discord bot entry point |
| `src/voicebot/audio/` | Resample, buffers, mic/speaker I/O |
| `src/voicebot/vad/` | VAD provider interface (Silero) |
| `src/voicebot/asr/` | ASR provider interface (faster-whisper) |
| `src/voicebot/llm/` | LLM provider interface (Ollama / llama.cpp) |
| `src/voicebot/tts/` | TTS provider interface (Kokoro / Qwen) |
| `src/voicebot/conversation/` | Events + wake-name policy |
| `src/voicebot/discord/` | Discord adapter + receive watchdog |
| `src/voicebot/privacy/` | Consent, storage policy, self-hearing guard |
| `src/voicebot/pipeline/` | Bounded ASR/LLM/TTS worker queues |
| `config/persona.yaml` | Name, wake words, system prompt |
| `scripts/check_environment.py` | Host prerequisite checker |

## Design rules

### Per-user audio

Never mix Discord speakers into one track before transcription. Each `user_id` gets its own buffer + VAD state.

### Wake-name by default

`VOICEBOT_RESPONSE_MODE=wake_name` — Avalin only answers when addressed (“Avalin, …”). Other modes: `manual`, `conversation`, `always` (testing only).

### Privacy-first

Defaults:

- Raw audio storage: **off**
- Transcript logging: **off**
- Auto-activation: **off**
- Channel allowlist: **required** for Discord join
- Activation announcement: **required**
- Temporary buffers deleted after ASR

### Self-hearing

Ignore the bot’s own user id, mark playback state, optionally suppress early echo, and cancel TTS on intentional user interrupt.

### GPU budgeting

One worker each for ASR, LLM, and TTS with bounded queues. Prefer:

- GPU: LLM (+ optionally faster-whisper)
- CPU / light GPU: Silero VAD, Kokoro TTS

## Discord isolation

`discord-ext-voice-recv` is experimental. All receive logic sits behind `DiscordVoiceGateway` with a `VoiceRecvWatchdog` for stalled sinks and reconnect.

## Implementation milestones

1. Local microphone → transcription  
2. Transcription → Ollama response  
3. Ollama response → local TTS playback  
4. Discord joins and plays a test sound  
5. Discord receives one user’s audio  
6. Per-user VAD and transcription  
7. Wake-name response policy (scaffold done — integrate into live path)  
8. Streamed Discord TTS  
9. Interruptions, consent commands, recovery, server settings  

## Latency target (first usable version)

| Stage | Budget |
|-------|--------|
| Turn detection | 0.5–0.9 s |
| Transcription | 0.2–0.8 s |
| LLM first sentence | 0.5–1.5 s |
| TTS first audio | 0.2–0.8 s |
| **Perceived response** | **~1.4–4.0 s** |

Stream LLM and TTS so the first sentence can play while later sentences generate.
