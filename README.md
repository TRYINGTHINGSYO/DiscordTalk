# Avalin

Local voice-to-voice chatbot and Discord voice-channel bot.

Avalin runs on your machine. It can talk through your mic/speakers, or join a Discord voice channel, hear **each speaker separately**, and answer only when addressed by name.

> Milestone 1 is implemented for the local path: microphone → Silero VAD → faster-whisper.
> Discord voice receive is not wired yet. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Features

- Local mic capture with `sounddevice` (PortAudio)
- Silero VAD turn detection (configurable silence / min speech / max utterance)
- faster-whisper transcription (`distil-large-v3`, CUDA float16 with CPU fallback)
- Wake-name activation (**"Avalin"** by default)
- Modular providers for ASR / LLM / TTS / VAD
- Privacy-first defaults (no raw audio or transcript storage)

## Quick start (Windows)

### 1. Prerequisites

- Windows 10/11
- [Python 3.11+](https://www.python.org/downloads/) (check "Add to PATH")
- [Git](https://git-scm.com/)
- [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) on `PATH` (needed later for Discord audio)
- Working microphone (PortAudio comes with the `sounddevice` wheels on Windows)
- NVIDIA drivers + CUDA-capable GPU recommended for faster-whisper
- [Ollama](https://ollama.com/) when you move past stub LLM replies

### 2. Create a virtualenv and install

```powershell
cd C:\Users\Blake\source\avalin
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,local]"
```

`local` installs `faster-whisper` and `torch` (Silero VAD). First ASR/VAD run may download model weights.

Optional later extras:

```powershell
pip install -e ".[tts-kokoro,discord]"
```

### 3. Configure environment

```powershell
Copy-Item .env.example .env
```

Keep privacy flags `false` unless you knowingly opt in.

### 4. Check the environment

```powershell
python scripts\check_environment.py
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

In mic mode Avalin prints heard text, applies wake-name policy, then uses **stub LLM + stub TTS** for the reply (next milestones wire real Ollama/Kokoro).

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
| `VOICEBOT_RESPONSE_MODE` | `wake_name` | When Avalin may speak |
| `VOICEBOT_WAKE_NAMES` | `Avalin,avalin` | Activation phrases |
| `VOICEBOT_STORE_RAW_AUDIO` | `false` | Never store call audio by default |
| `VOICEBOT_STORE_TRANSCRIPTS` | `false` | No transcript logs by default |
| `VOICEBOT_DELETE_BUFFERS_AFTER_ASR` | `true` | Clear PCM after transcription |
| `VOICEBOT_ASR_MODEL` | `distil-large-v3` | faster-whisper model |
| `VOICEBOT_ASR_DEVICE` | `cuda` | `cuda` / `cpu` / `auto` |
| `VOICEBOT_ASR_COMPUTE_TYPE` | `float16` | Falls back to `int8` on CPU |
| `VOICEBOT_ASR_LANGUAGE` | `en` | Or `auto` |
| `VOICEBOT_VAD_SILENCE_MS` | `700` | End-of-turn silence |
| `VOICEBOT_VAD_MIN_SPEECH_MS` | `250` | Reject tiny noise fragments |
| `VOICEBOT_MAX_UTTERANCE_S` | `20` | Hard turn cutoff |
| `VOICEBOT_MIC_DEVICE` | _(empty)_ | Device index/name |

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

1. Local mic → Silero VAD → faster-whisper transcription (**done**)
2. Transcription → Ollama  
3. Ollama → local TTS  
4. Discord join + test sound  
5. Receive one user’s audio  
6. Per-user VAD + transcription on Discord  
7. Wake-name policy in live Discord path  
8. Streamed Discord TTS  
9. Interrupts, consent, recovery  

## License

MIT (see `pyproject.toml`). Add a full `LICENSE` file when you publish.
