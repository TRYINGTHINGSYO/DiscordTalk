# DiscordTalk

Modular **local voice assistant** and **Discord voice-channel** framework.

- **Repository / product:** DiscordTalk  
- **Python package:** `discordtalk`  
- **Default persona:** Avalin (fully customizable via `config/persona.yaml`)  
- **CLI:** `discordtalk`, `discordtalk-local`, `discordtalk-discord`, `discordtalk-check`

Clone it, change the persona, and run your own assistant without renaming the codebase.

> Milestone 1 is implemented for the local path: microphone → Silero VAD → faster-whisper.  
> Discord voice receive is not wired yet. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Features

- Framework layout: `core/`, `voice/`, `providers/`, `adapters/`, `plugins/`
- Local mic capture with `sounddevice` (PortAudio)
- Silero VAD turn detection
- faster-whisper transcription (`distil-large-v3`, CUDA float16 with CPU fallback)
- Wake-name activation (**Avalin** by default)
- Swappable ASR / LLM / TTS / VAD providers
- Minimal plugin registry (extensions not shipped yet)
- Privacy-first defaults (no raw audio or transcript storage)

## Quick start (Windows)

### 1. Prerequisites

- Windows 10/11
- [Python 3.11+](https://www.python.org/downloads/) (check "Add to PATH")
- [Git](https://git-scm.com/)
- [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) on `PATH` (needed later for Discord audio)
- Working microphone (`sounddevice` wheels include PortAudio on Windows)
- NVIDIA drivers recommended for faster-whisper
- [Ollama](https://ollama.com/) when you move past stub LLM replies

### 2. Create a virtualenv and install

```powershell
cd C:\Users\Blake\source\discordtalk
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,local]"
```

### 3. Configure environment

```powershell
Copy-Item .env.example .env
```

Env vars use the `DISCORDTALK_*` prefix. Keep privacy flags `false` unless you knowingly opt in.

### 4. Check the environment

```powershell
python scripts\check_environment.py
# or: discordtalk-check
```

### 5. List microphones / dry-run mic mode

```powershell
python -m apps.local_client.main --list-devices
python -m apps.local_client.main --mic --dry-run
```

### 6. Live microphone → VAD → ASR

```powershell
python -m apps.local_client.main --mic
```

Useful flags:

```powershell
python -m apps.local_client.main --mic --device 1 --language auto --silence-ms 700 --max-utterance 15 --asr-model distil-large-v3
```

In mic mode DiscordTalk prints heard text, applies wake-name policy (Avalin), then uses **stub LLM + stub TTS** for the reply.

Ctrl+C stops cleanly.

Stub-only smoke test (no models):

```powershell
python -m apps.local_client.main --stub --text "Avalin, hello"
```

### 7. Discord bot (dry-run only for now)

```powershell
python -m apps.discord_bot.main --dry-run
```

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `DISCORDTALK_RESPONSE_MODE` | `wake_name` | When the persona may speak |
| `DISCORDTALK_WAKE_NAMES` | `Avalin,avalin` | Activation phrases |
| `DISCORDTALK_STORE_RAW_AUDIO` | `false` | Never store call audio by default |
| `DISCORDTALK_STORE_TRANSCRIPTS` | `false` | No transcript logs by default |
| `DISCORDTALK_DELETE_BUFFERS_AFTER_ASR` | `true` | Clear PCM after transcription |
| `DISCORDTALK_ASR_MODEL` | `distil-large-v3` | faster-whisper model |
| `DISCORDTALK_ASR_DEVICE` | `cuda` | `cuda` / `cpu` / `auto` |
| `DISCORDTALK_ASR_COMPUTE_TYPE` | `float16` | Falls back to `int8` on CPU |
| `DISCORDTALK_ASR_LANGUAGE` | `en` | Or `auto` |
| `DISCORDTALK_VAD_SILENCE_MS` | `700` | End-of-turn silence |
| `DISCORDTALK_VAD_MIN_SPEECH_MS` | `250` | Reject tiny noise fragments |
| `DISCORDTALK_MAX_UTTERANCE_S` | `20` | Hard turn cutoff |
| `DISCORDTALK_MIC_DEVICE` | _(empty)_ | Device index/name |

Persona: [`config/persona.yaml`](config/persona.yaml) (Avalin by default).

## Package layout

```text
discordtalk/
├── apps/
│   ├── discord_bot/main.py
│   └── local_client/main.py
├── src/discordtalk/
│   ├── core/           # config, conversation, pipeline, privacy
│   ├── voice/          # capture, mic loop, resampling
│   ├── providers/      # asr, llm, tts, vad
│   ├── adapters/       # discord, terminal (+ future platforms)
│   └── plugins/        # Plugin base + registry
├── config/
│   ├── persona.yaml
│   └── prompts.yaml
├── docs/
├── scripts/check_environment.py
└── tests/
```

## Provider / adapter map

| Concern | Location | Backends |
|---------|----------|----------|
| ASR | `providers.asr` | `faster_whisper`, `echo_stub` |
| LLM | `providers.llm` | `ollama`, `openai_compatible`, stubs |
| TTS | `providers.tts` | `kokoro`, `qwen3_tts`, `tone_stub` |
| VAD | `providers.vad` | `silero`, `energy_stub` |
| Discord | `adapters.discord` | placeholder gateway |
| Local I/O | `adapters.terminal` / `voice` | sounddevice |

## Tests

```powershell
pytest
```

## Milestone order

1. Local mic → Silero VAD → faster-whisper (**done**)
2. Transcription → Ollama
3. Ollama → local TTS
4. Discord join + test sound
5. Receive one user's audio
6. Per-user Discord VAD + transcription
7. Wake-name policy in live Discord path
8. Streamed Discord TTS
9. Interrupts, consent, recovery

## License

MIT (see `pyproject.toml`).
