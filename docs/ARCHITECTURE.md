# DiscordTalk Architecture

DiscordTalk is a **framework** for local voice assistants and voice-platform bots.

- **Product / repo:** DiscordTalk  
- **Package:** `discordtalk`  
- **Default persona:** Avalin (`config/persona.yaml`) — swap freely without renaming the framework  

Two frontends share one pipeline today:

1. **Local voice client** — microphone → ASR → LLM → TTS → speakers  
2. **Discord voice bot** — per-user Discord audio → same pipeline → Discord playback (adapter scaffolded)

## Framework layers

```text
DiscordTalk
├── Core            conversation engine, events, policy, pipeline, privacy, plugins
├── Voice           capture, resampling, turn collection, local listen loop
├── Providers       ASR / LLM / TTS / VAD backends
├── Adapters        Discord, terminal (future: Twitch, VRChat, TeamSpeak, …)
└── Plugins         extension registry (memory, tools, … — not shipped yet)
```

## Pipeline (local, milestone 1)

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
Wake-name policy (default persona: Avalin)
        ↓
LLM → TTS  (stub in mic mode for now)
        ↓
Local speakers
```

## Package layout

| Path | Role |
|------|------|
| `apps/local_client/` | Desktop mic entry (`--mic`, `--list-devices`, `--dry-run`) |
| `apps/discord_bot/` | Discord bot entry (scaffold) |
| `src/discordtalk/core/` | Config, conversation, pipeline, privacy |
| `src/discordtalk/voice/` | Resample, turn collector, mic loop, sounddevice I/O |
| `src/discordtalk/providers/` | `asr`, `llm`, `tts`, `vad` |
| `src/discordtalk/adapters/` | `discord`, `terminal` |
| `src/discordtalk/plugins/` | `Plugin` ABC + registry |
| `config/persona.yaml` | Default Avalin persona |
| `config/prompts.yaml` | Reserved prompt fragments |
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

### Privacy-first

- Raw audio storage: **off**
- Transcript logging: **off**
- Auto-activation: **off**
- Channel allowlist required for Discord join
- Activation announcement required
- Temporary buffers deleted after ASR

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

`discord-ext-voice-recv` stays behind `DiscordVoiceGateway` with a receive watchdog. **Receive not started yet.**

## Implementation milestones

1. Local microphone → Silero VAD → faster-whisper (**done**)
2. Transcription → Ollama response
3. Ollama → local TTS playback
4. Discord joins and plays a test sound
5. Discord receives one user's audio
6. Per-user VAD and transcription on Discord
7. Wake-name policy in live Discord path
8. Streamed Discord TTS
9. Interruptions, consent commands, recovery, server settings

## Latency target

| Stage | Budget |
|-------|--------|
| Turn detection | 0.5-0.9 s |
| Transcription | 0.2-0.8 s |
| LLM first sentence | 0.5-1.5 s |
| TTS first audio | 0.2-0.8 s |
| **Perceived response** | **~1.4-4.0 s** |
