# DiscordTalk

Modular **local voice assistant** and **Discord voice-channel** framework.

- **Repository / product:** DiscordTalk  
- **Python package:** `discordtalk`  
- **Default persona:** Avalin (fully customizable via `config/persona.yaml`)  
- **CLI:** `discordtalk`, `discordtalk-local`, `discordtalk-discord`, `discordtalk-check`

Clone it, change the persona, and run your own assistant without renaming the codebase.

> Milestones 1 and 2 are implemented for the local path: microphone → Silero VAD → faster-whisper → local OpenAI-compatible LLM.
> Discord voice receive is not wired yet. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Features

- Framework layout: `core/`, `voice/`, `providers/`, `adapters/`, `plugins/`
- Local mic capture with `sounddevice` (PortAudio)
- Silero VAD turn detection
- faster-whisper transcription (`distil-large-v3`, CUDA float16 with CPU fallback)
- Streamed local LLM replies through an OpenAI-compatible endpoint
- Ollama, LM Studio, llama.cpp server, and KoboldCpp endpoint support
- Bounded, memory-only conversation history with persona/system context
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
- [Ollama](https://ollama.com/) (recommended), LM Studio, llama.cpp server, or KoboldCpp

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

For Ollama on an RTX 5070 Ti, start with `qwen3:8b`:

```powershell
ollama pull qwen3:8b
ollama serve
```

Keep that terminal running. Ollama exposes the OpenAI-compatible API at
`http://127.0.0.1:11434/v1`.

### 4. Check the environment

```powershell
python scripts\check_environment.py
# or: discordtalk-check
# LLM reachability only (GET /v1/models, no chat request):
discordtalk-check --llm-only
```

### 5. Generate a real local AI reply

```powershell
python -m apps.local_client.main --text "Avalin, introduce yourself"
```

Replies stream to the terminal. `--no-stream` waits for the complete reply. TTS playback is
disabled by default, so local LLM testing is quiet.

### 6. List microphones / dry-run mic mode

```powershell
python -m apps.local_client.main --list-devices
python -m apps.local_client.main --mic --dry-run
```

### 7. Live microphone → VAD → ASR → local LLM

```powershell
python -m apps.local_client.main --mic
```

Useful flags:

```powershell
python -m apps.local_client.main --mic --device 1 --language auto --silence-ms 700 --max-utterance 15 --asr-model distil-large-v3
```

In mic mode DiscordTalk prints heard text, applies wake-name policy (Avalin), streams the local
LLM reply, and remains silent. The wake phrase is removed before the prompt is sent.

Ctrl+C stops cleanly.

Stub-only offline smoke test (no server, models, or audio playback):

```powershell
python -m apps.local_client.main --stub --text "Avalin, hello"
```

Explicitly test the tone stub only when wanted:

```powershell
python -m apps.local_client.main --stub --text "Avalin, hello" --stub-tts
python -m apps.local_client.main --mic --stub-tts
```

`--no-tts` always suppresses synthesis and playback, even when
`DISCORDTALK_TTS_ENABLED=true`. `--no-tts` and `--stub-tts` are mutually exclusive.

LLM CLI overrides:

```powershell
python -m apps.local_client.main --text "Avalin, hello" `
  --llm-base-url http://127.0.0.1:1234/v1 `
  --llm-model local-model `
  --llm-timeout 30 `
  --no-stream

python -m apps.local_client.main --clear-history
```

Conversation history contains only the system prompt and recent user/assistant messages in the
current process. `--clear-history` clears the active session; all turn history is cleared on exit.

### 8. Discord bot (dry-run only for now)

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
| `DISCORDTALK_LLM_PROVIDER` | `openai-compatible` | Local Chat Completions backend |
| `DISCORDTALK_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible API root |
| `DISCORDTALK_LLM_MODEL` | `qwen3:8b` | Model name sent to the server |
| `DISCORDTALK_LLM_API_KEY` | `local` | Bearer token (local servers often ignore it) |
| `DISCORDTALK_LLM_TIMEOUT_SECONDS` | `60` | Request/read timeout |
| `DISCORDTALK_LLM_TEMPERATURE` | `0.7` | Sampling temperature |
| `DISCORDTALK_LLM_MAX_TOKENS` | `300` | Maximum generated tokens |
| `DISCORDTALK_LLM_HISTORY_MAX_MESSAGES` | `12` | Recent user/assistant messages in memory |
| `DISCORDTALK_TTS_ENABLED` | `false` | Enable TTS loading, synthesis, and playback |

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
| LLM | `providers.llm` | `openai-compatible` (Ollama/LM Studio/llama.cpp/KoboldCpp), `echo_stub` |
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
2. Transcription → OpenAI-compatible local LLM (**done**)
3. Ollama → local TTS
4. Discord join + test sound
5. Receive one user's audio
6. Per-user Discord VAD + transcription
7. Wake-name policy in live Discord path
8. Streamed Discord TTS
9. Interrupts, consent, recovery

## Known limitations

- Real TTS is not implemented yet; the opt-in `--stub-tts` mode only plays a test tone.
- Discord voice receive is still scaffold-only.
- History is intentionally process-local, so separate `--text` invocations do not share turns.
- The health check verifies `GET /v1/models` reachability; it does not generate text or benchmark a model.

## License

MIT (see `pyproject.toml`).
