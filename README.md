# Avalin

Local voice-to-voice chatbot and Discord voice-channel bot.

Avalin runs on your machine. It can talk through your mic/speakers, or join a Discord voice channel, hear **each speaker separately**, and answer only when addressed by name.

> This repo is an **architecture scaffold**: folder layout, privacy defaults, provider interfaces, policy logic, docs, and entry points. Model/Discord wiring follows the milestone list in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Features (designed)

- Local STT → LLM → TTS loop
- Discord per-user audio receive (via `discord-ext-voice-recv`, isolated adapter)
- Silero VAD turn detection per speaker
- Wake-name activation (**“Avalin”** by default)
- Modular providers: faster-whisper, Ollama/llama.cpp, Kokoro/Qwen TTS, Silero VAD
- Privacy-first defaults (no raw audio or transcript storage)

## Quick start (Windows)

### 1. Prerequisites

- Windows 10/11
- [Python 3.11+](https://www.python.org/downloads/) (check “Add to PATH”)
- [Git](https://git-scm.com/)
- [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) on `PATH` (needed for Discord audio)
- [Ollama](https://ollama.com/) for the local LLM
- NVIDIA drivers if using CUDA ASR/LLM

Optional GPU note: for an RTX 50-class card, start with `float16` faster-whisper and an 8B Ollama model.

### 2. Create a virtualenv and install

```powershell
cd C:\Users\Blake\source\avalin
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
```

Optional extras when you start wiring real backends:

```powershell
pip install -e ".[asr,vad,tts-kokoro,discord]"
```

### 3. Configure environment

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

- Set `DISCORD_BOT_TOKEN` only when testing the Discord bot
- Keep privacy flags `false` unless you knowingly opt in
- Pull an Ollama model: `ollama pull qwen3:8b`

### 4. Check the environment

```powershell
python scripts\check_environment.py
```

### 5. Run the local client (stub smoke test)

No GPU models required:

```powershell
python -m apps.local_client.main --stub --text "Avalin, hello"
```

Wake-name gating: without “Avalin” in the text, the policy ignores the turn.

### 6. Run the Discord bot (dry-run)

```powershell
python -m apps.discord_bot.main --dry-run
```

Live Discord connect + voice-recv is **not** wired yet (milestones 4–5).

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `VOICEBOT_RESPONSE_MODE` | `wake_name` | When Avalin may speak |
| `VOICEBOT_WAKE_NAMES` | `Avalin,avalin` | Activation phrases |
| `VOICEBOT_STORE_RAW_AUDIO` | `false` | Never store call audio by default |
| `VOICEBOT_STORE_TRANSCRIPTS` | `false` | No transcript logs by default |
| `VOICEBOT_AUTO_ACTIVATE` | `false` | Require `/activate` |
| `VOICEBOT_ASR_PROVIDER` | `faster_whisper` | ASR backend key |
| `VOICEBOT_LLM_PROVIDER` | `ollama` | LLM backend key |
| `VOICEBOT_TTS_PROVIDER` | `kokoro` | TTS backend key |
| `VOICEBOT_VAD_PROVIDER` | `silero` | VAD backend key |

Persona / system prompt: [`config/persona.yaml`](config/persona.yaml).

## Provider swap map

| Concern | Interface | Registered backends |
|---------|-----------|---------------------|
| ASR | `ASRProvider` | `faster_whisper`, `echo_stub` |
| LLM | `LLMProvider` | `ollama`, `openai_compatible`, `llamacpp`, `lm_studio`, `echo_stub` |
| TTS | `TTSProvider` | `kokoro`, `qwen3_tts`, `tone_stub` |
| VAD | `VADProvider` | `silero`, `energy_stub` |
| Discord audio | `DiscordVoiceGateway` | `PlaceholderGateway` (real voice-recv next) |
| Local I/O | `AudioInput` / `AudioOutput` | `SoundDeviceMicrophone` / `SoundDeviceSpeaker` |

## Tests

```powershell
pytest
```

## Project layout

```text
avalin/
├── apps/
│   ├── discord_bot/main.py
│   └── local_client/main.py
├── src/voicebot/
│   ├── audio/
│   ├── asr/
│   ├── conversation/
│   ├── discord/
│   ├── llm/
│   ├── tts/
│   ├── vad/
│   ├── privacy/
│   ├── pipeline/
│   └── config/
├── config/persona.yaml
├── docs/
├── models/          # local weights (gitignored)
├── data/            # cache/logs/sessions (gitignored)
├── scripts/check_environment.py
├── tests/
├── .env.example
└── pyproject.toml
```

## Privacy

Avalin is designed for **explicit consent** in voice channels:

- No silent recording
- Activation announcement required
- `/ignore-me`, `/deactivate`, `/privacy` planned
- Temporary PCM buffers deleted after transcription by default

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/TOOL_RESEARCH.md`](docs/TOOL_RESEARCH.md).

## Milestone order

1. Local mic → transcription  
2. Transcription → Ollama  
3. Ollama → local TTS  
4. Discord join + test sound  
5. Receive one user’s audio  
6. Per-user VAD + transcription  
7. Wake-name policy in live path  
8. Streamed Discord TTS  
9. Interrupts, consent, recovery  

## License

MIT (see `pyproject.toml`). Add a full `LICENSE` file when you publish.
