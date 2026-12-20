# DiscordTalk

[Windows setup](#quick-start-windows) · [Discord setup](docs/DISCORD_SETUP.md) · [Privacy](docs/PRIVACY.md) · [Architecture](docs/ARCHITECTURE.md)

Modular **local voice assistant** and **Discord voice-channel** framework.

- **Repository / product:** DiscordTalk  
- **Python package:** `discordtalk`  
- **Default persona:** Avalin (name, wake names, voice, and model in `config/assistant.json`)
- **CLI:** `discordtalk`, `discordtalk-local`, `discordtalk-discord`, `discordtalk-check`

Clone it, change the persona, and run your own assistant without renaming the codebase.

> Milestones 1–4 are implemented: the local pipeline also runs in guild-restricted Discord voice
> channels with explicit activation, per-user buffering, and in-memory Discord playback.

## Features

- Framework layout: `core/`, `voice/`, `providers/`, `adapters/`, `plugins/`
- Local mic capture with `sounddevice` (PortAudio)
- Silero VAD turn detection
- faster-whisper transcription (`distil-large-v3`, CUDA float16 with CPU fallback)
- Streamed local LLM replies through an OpenAI-compatible endpoint
- Sentence-aware streamed speech with local Kokoro 82M and `af_heart`
- Bounded, single-worker audio playback with cancellation and queue clearing
- Ollama, LM Studio, llama.cpp server, and KoboldCpp endpoint support
- Bounded, memory-only conversation history with persona/system context
- Wake-name activation (**Avalin** by default)
- Swappable ASR / LLM / TTS / VAD providers
- Minimal plugin registry (extensions not shipped yet)
- Privacy-first local handling (no raw audio or local transcript files)
- Optional near-real-time final transcript messages in the active Discord text channel
- Experimental per-user Discord receive isolated behind a replaceable gateway
- Slash commands for join/leave, consent, opt-out, status, stop, and history clearing

## Quick start (Windows)

### 1. Prerequisites

- Windows 10/11
- [Python 3.11 or 3.12](https://www.python.org/downloads/) for Kokoro 0.9.4
- [Git](https://git-scm.com/)
- [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) on `PATH` (needed later for Discord audio)
- Working microphone (`sounddevice` wheels include PortAudio on Windows)
- NVIDIA drivers recommended for faster-whisper
- [Ollama](https://ollama.com/) (recommended), LM Studio, llama.cpp server, or KoboldCpp

### 2. Create a virtualenv and install

Open PowerShell in the DiscordTalk folder, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,local,tts,discord]"
```

DiscordTalk's non-TTS paths still run on newer Python versions, but the official `kokoro==0.9.4`
package currently declares Python 3.10–3.12 support. Use Python 3.11 or 3.12 for real speech.

### 3. Configure environment

```powershell
Copy-Item .env.example .env
```

Env vars use the `DISCORDTALK_*` prefix. Keep privacy flags `false` unless you knowingly opt in.
Discord tokens and advanced settings stay in `.env`. For the normal choices, double-click
`configure-discordtalk.bat`, or edit `config/assistant.json` directly. The editor lists the Ollama
models currently installed on this computer and all supported Kokoro English voices.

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
# TTS import/model/voice/speaker check (loads the model but does not speak):
discordtalk-check --tts-only
# Discord imports/config/Opus check (never connects; token is redacted):
discordtalk-check --discord-only
```

### 5. Generate a real local AI reply

```powershell
python -m apps.local_client.main --text "Avalin, introduce yourself"
```

Replies stream to the terminal. Completed sentences are queued to Kokoro while later LLM text is
still arriving. Set `DISCORDTALK_TTS_ENABLED=true` (as shown in `.env.example`) or explicitly pass
`--tts-provider kokoro` to speak. `--no-stream` waits for the complete LLM reply.

List the supported English voices without loading the model:

```powershell
python -m apps.local_client.main --list-voices
```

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
LLM reply, and speaks sentence chunks when TTS is enabled. The wake phrase is removed before the
prompt is sent. Rejected or empty wake-name input never loads or calls TTS.

Ctrl+C stops cleanly.

Stub-only offline smoke test (no server, models, or audio playback):

```powershell
python -m apps.local_client.main --stub --text "Avalin, hello"
```

Force a quiet run even when the environment enables Kokoro:

```powershell
python -m apps.local_client.main --text "Avalin, hello" --no-tts
python -m apps.local_client.main --mic --no-tts
```

Explicitly test the tone stub only when wanted (this is the only path that beeps):

```powershell
python -m apps.local_client.main --stub --text "Avalin, hello" --stub-tts
python -m apps.local_client.main --mic --stub-tts
```

`--no-tts` always suppresses provider loading, synthesis, and playback, even when
`DISCORDTALK_TTS_ENABLED=true`. `--no-tts` and `--stub-tts` are mutually exclusive. `--stub`
also remains quiet unless `--stub-tts` is supplied.

TTS CLI overrides:

```powershell
python -m apps.local_client.main --text "Avalin, say hello." `
  --tts-provider kokoro `
  --tts-voice af_heart `
  --tts-speed 1.0 `
  --tts-device auto
```

`auto` uses CUDA when the installed PyTorch build sees a supported GPU, otherwise CPU. The model
outputs mono 24 kHz audio, which `sounddevice` plays through the configured Windows output device.
The CLI reports approximate time to first audio and total synthesis/playback time after a text run.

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

### 8. Discord voice bot

```powershell
# Validate provider selection and IDs without connecting (token optional):
python -m apps.discord_bot.main --dry-run

# Strict configuration check (requires token, but never connects):
discordtalk-discord --check-config

# Fast guild-scoped command sync, then exit:
discordtalk-discord --sync-commands --guild-id 123456789012345678

# Run the bot:
discordtalk-discord
```

Configure the bot and private test server first using
[`docs/DISCORD_SETUP.md`](docs/DISCORD_SETUP.md). A guild ID is required. Leave the channel
allowlist empty to permit any voice channel in that guild, or provide comma-separated IDs for
strict channel restriction. `/join` follows the caller between permitted channels and leaves
listening off after a move. Wait for `/join`'s completed response before using `/activate`.
All slash commands defer immediately and serialize voice-session transitions, so slow model/session
startup cannot expire the Discord interaction or expose partially initialized connection state.
It receives nothing until someone in the current voice channel uses
`/activate`, which posts a visible announcement and attaches the Discord receive sink. Use
`/ignore-me` for an in-memory per-user opt-out and `/unignore-me` to reverse it. `/deactivate`
stops the receive sink and new audio processing; `/leave` also clears PCM and the channel's bounded
conversation history.

Available commands: `/join`, `/leave`, `/activate`, `/deactivate`, `/status`, `/privacy`,
`/voice-status`, `/ignore-me`, `/unignore-me`, `/stop`, `/ask`, and `/clear-history`. `/ask
prompt:<text>` is always available while connected and speaks through Discord, making it the typed
diagnostic for Ollama → Kokoro → Discord playback. In optional `manual` response mode, voice
transcripts do not call the LLM, so `/ask` is the only response trigger.

Run the bot with `--voice-debug` for privacy-safe receive, decoder, VAD, queue, and playback
diagnostics. Transcript text, encoded/decoded audio, prompts, generated speech, and the token stay
excluded. `--debug-transcripts` is a separate explicit temporary opt-in and should only be used
with private host logs.

`DISCORD_TRANSCRIPT_MODE=smart` is the default: only meaningful direct Avalin requests,
same-speaker follow-ups, and spoken interruptions are posted. `off` posts nothing; `all` is the
debug mode for all meaningful finalized turns. Set `DISCORD_TRANSCRIPT_DISPLAY=rolling` to edit one
bounded recent-conversation message instead of creating one message per turn. Set
`DISCORDTALK_DISCORD_TRANSCRIPT_CHANNEL_ID` to a fixed text channel, or leave it empty to use the
channel where `/join` or `/activate` was issued. These messages are not local transcript files, but
they are Discord messages and follow that channel's server retention policy. With
`DISCORD_POST_AI_RESPONSES=true`, Avalin posts one final text answer; it never streams token spam.

After a wake-name request, the same speaker has a 30-second active-conversation window for clear
questions and corrections such as “When?” or “No, I meant Arkansas.” Other speakers and ordinary
human conversation remain ignored unless they address Avalin. While Avalin is speaking, “stop,”
“wait,” “hold on,” “shut up,” and “never mind” cancel current/queued playback; a new direct request
or same-speaker correction invalidates the old generation before it can play later. Run with
`--voice-debug` for detailed events. Normal INFO logging emits one privacy-safe timing summary per
answered turn; transcript and response text remain excluded unless `--debug-transcripts` is used.

On voice-session startup, faster-whisper and the selected Kokoro voice load before listening.
Faster-whisper also runs a 250 ms in-memory silence inference to prime lazy CUDA/CPU execution; no
audio or transcript is retained. Loopback Ollama receives an empty, non-chat warmup request with
`keep_alive=10m`; it produces no audio and adds nothing to history. That vendor-specific request has
a 15-second timeout.

Only one DiscordTalk process may connect to a configured guild at a time; a per-guild process lock
rejects duplicate launches before Discord login. discord.py exclusively owns voice WebSocket
reconnects. Close code `4006` means the voice session is no longer valid, so discord.py performs a
fresh voice handshake and DiscordTalk replaces the old receive sink after that handshake completes.
The receive watchdog repairs only the sink and never races discord.py by creating another voice
client. `/voice-status` exposes reconnect ownership, close code, voice/DAVE generations, and the
active voice-client count without secrets or media content.

Silero uses the supported `silero-vad==6.2.1` package. Its weights load once per bot process;
separate speakers receive independent streaming state cloned from that one in-memory model, and
completed turns reset state without reloading the model.

### 9. One-click Windows startup

With the existing `.venv-tts` Python 3.11 environment and `.env` configured, double-click
`start-discordtalk.bat`. The launcher uses its own folder as the repository root, checks the
environment, Discord dependencies/configuration, Kokoro, speaker output, Ollama, and the configured
local model, then starts the bot in the visible console. It starts `ollama serve` in a separate
**DiscordTalk - Ollama** window only when the local API is not already available; it never invokes
`pip`, creates or rebuilds an environment, or prints `.env` secrets.

To change the assistant's name, wake names, spoken voice, voice speed, or local Ollama model,
double-click `configure-discordtalk.bat`. It saves only non-secret choices to
`config/assistant.json`; restart DiscordTalk afterward. All launchers resolve paths from their own
folder, so the project can be cloned or moved without editing a machine-specific path.

For a diagnostic pass that does not connect the bot to Discord:

```powershell
.\start-discordtalk.ps1 -PreflightOnly
```

Double-click `stop-discordtalk.bat` to stop the bot and any Ollama server that this launcher itself
started. An Ollama server that was already running is left alone. To stop the bot while deliberately
leaving launcher-owned Ollama running, use:

```powershell
.\stop-discordtalk.ps1 -KeepOllama
```

The launcher records only process IDs, process start times, and its repository path under the
current user's local application-data folder. It never records tokens, prompts, transcripts, or
audio. If `.venv-tts` is missing or damaged, the launcher stops with a concise error instead of
silently selecting another Python installation. Environment repair or dependency updates remain an
explicit, one-time maintenance action and are never part of normal startup.

## Configuration

The easiest configuration file is [`config/assistant.json`](config/assistant.json):

```json
{
  "assistant": { "name": "Avalin", "wake_names": ["Avalin"] },
  "voice": { "enabled": true, "name": "af_heart", "speed": 1.0 },
  "model": { "name": "qwen3:8b" }
}
```

These JSON choices override the matching `.env` values. The model must appear in `ollama list`.
Keep secrets such as the Discord token in `.env`, never in `assistant.json`.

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
| `DISCORDTALK_VAD_SILENCE_MS` | `400` | End-of-turn silence |
| `DISCORDTALK_VAD_MIN_SPEECH_MS` | `180` | Reject tiny noise fragments |
| `DISCORDTALK_MAX_UTTERANCE_S` | `30` | Hard turn cutoff |
| `DISCORDTALK_MIC_DEVICE` | _(empty)_ | Device index/name |
| `DISCORDTALK_LLM_PROVIDER` | `openai-compatible` | Local Chat Completions backend |
| `DISCORDTALK_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible API root |
| `DISCORDTALK_LLM_MODEL` | `qwen3:8b` | Model name sent to the server |
| `DISCORDTALK_LLM_API_KEY` | `local` | Bearer token (local servers often ignore it) |
| `DISCORDTALK_LLM_TIMEOUT_SECONDS` | `60` | Request/read timeout |
| `DISCORDTALK_LLM_TEMPERATURE` | `0.7` | Sampling temperature |
| `DISCORDTALK_LLM_MAX_TOKENS` | `300` | Maximum generated tokens |
| `DISCORDTALK_LLM_REASONING_EFFORT` | `none` | Disable Qwen3 thinking latency for voice; empty/low/medium/high are available |
| `DISCORDTALK_LLM_HISTORY_MAX_MESSAGES` | `12` | Recent user/assistant messages in memory |
| `DISCORDTALK_TTS_ENABLED` | `false` in code; `true` in `.env.example` | Enable real TTS loading, synthesis, and playback |
| `DISCORDTALK_TTS_PROVIDER` | `kokoro` | `kokoro`, `tone_stub`, or `disabled` |
| `DISCORDTALK_TTS_VOICE` | `af_heart` | Kokoro English voice id |
| `DISCORDTALK_TTS_SPEED` | `1.0` | Kokoro speed (`0.5`–`2.0`) |
| `DISCORDTALK_TTS_DEVICE` | `auto` | `auto`, `cuda`, `cpu`, or `mps` |
| `DISCORDTALK_TTS_SAMPLE_RATE` | `24000` | Fixed Kokoro output rate |
| `DISCORDTALK_DISCORD_TOKEN` | _(empty)_ | Secret bot token; never logged |
| `DISCORDTALK_DISCORD_GUILD_ID` | _(empty)_ | Required private-server guild restriction and command scope |
| `DISCORDTALK_DISCORD_ALLOWED_CHANNEL_IDS` | _(empty)_ | Optional strict channel list; empty permits any voice channel in the configured guild |
| `DISCORDTALK_DISCORD_RECEIVE_ENABLED` | `true` | Enable the receive sink after join |
| `DISCORDTALK_DISCORD_MAX_CONCURRENT_TURNS` | `2` | Small ASR worker count |
| `DISCORDTALK_DISCORD_PACKET_QUEUE_SIZE` | `250` | Bounded decoded-packet ingress queue |
| `DISCORDTALK_DISCORD_TURN_QUEUE_SIZE` | `4` | Bounded finalized-turn FIFO; excess is dropped visibly |
| `DISCORDTALK_DISCORD_RESPONSE_MODE` | `wake_name` | Discord response policy |
| `DISCORDTALK_DISCORD_ANNOUNCE_LISTENING` | `true` | Post activation/deactivation notices |
| `DISCORDTALK_DISCORD_POST_TRANSCRIPTS` | `true` | Legacy master switch; false forces transcript mode off |
| `DISCORDTALK_DISCORD_TRANSCRIPT_CHANNEL_ID` | _(empty)_ | Fixed transcript text channel; empty uses the `/join` or `/activate` channel |
| `DISCORD_TRANSCRIPT_MODE` | `smart` | `off`, Avalin-relevant `smart`, or meaningful-turn debug `all` |
| `DISCORD_TRANSCRIPT_DISPLAY` | `messages` | Separate messages or one edited `rolling` message |
| `DISCORD_POST_AI_RESPONSES` | `true` | Post one final Avalin answer in text |
| `AVALIN_ACTIVE_CONVERSATION_SECONDS` | `30` | Same-speaker follow-up window |
| `AVALIN_REQUIRE_NAME_FOR_NEW_CONVERSATION` | `true` | Require Avalin's name to start a new exchange |
| `VOICE_CRYPTO_ERROR_THRESHOLD` | `10` | Consecutive receive crypto errors before sink recovery |
| `VOICE_RECOVERY_COOLDOWN_SECONDS` | `5` | Minimum spacing between receive recovery attempts |
| `DISCORD_VOICE_DEBUG` | `false` | Detailed privacy-safe voice diagnostics |
| `LOG_LEVEL` | `INFO` | Normal host log level |

Detailed persona prompt: [`config/persona.yaml`](config/persona.yaml). The `{assistant_name}` token
is filled from `config/assistant.json` at startup.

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
| TTS | `providers.tts` | `kokoro`, `tone_stub`, `disabled` (`qwen3_tts` is a placeholder) |
| VAD | `providers.vad` | `silero`, `energy_stub` |
| Discord | `adapters.discord` | `discord.py` + isolated `discord-ext-voice-recv` gateway |
| Local I/O | `adapters.terminal` / `voice` | sounddevice |

## Tests

```powershell
pytest
```

## Milestone order

1. Local mic → Silero VAD → faster-whisper (**done**)
2. Transcription → OpenAI-compatible local LLM (**done**)
3. Ollama → local Kokoro TTS (**done**)
4. Discord receive, per-user VAD/ASR, consent, wake policy, and streamed TTS (**done**)
5. Local-microphone barge-in and stronger native inference cancellation
6. Additional platform adapters and provider quality upgrades

## Known limitations

- Kokoro's official Python package currently excludes Python 3.13+; use Python 3.11/3.12.
- First load downloads the 82M model and selected voice from Hugging Face; offline first-run fails.
- Kokoro generation cannot yet be canceled mid-inference, but current/queued playback can be stopped.
- Sentence splitting is conservative and strips common Markdown, not every possible markup construct.
- Discord spoken barge-in is implemented; local-microphone barge-in is not.
- Discord receive uses an alpha extension with no upstream stability guarantee; it is isolated so
  it can be replaced and includes a receive-state watchdog.
- One bot process currently owns one active Discord voice-channel session at a time.
- Live Discord receive has been exercised, but a controlled before/after latency benchmark has not
  been captured; do not infer benchmark values from unit tests.
- Streamed LLM generation is canceled at the next received chunk. Active faster-whisper and Kokoro
  native inference calls are not preemptible; stale results/audio are discarded afterward.
- History is intentionally process-local, so separate `--text` invocations do not share turns.
- Health checks do not generate text or spoken audio and are not latency benchmarks.

## Contributing

Identify the affected provider or adapter and include a minimal reproduction. Run `pytest` and separate local checks from live channel tests. Use synthetic audio and remove tokens, channel identifiers and transcripts.

## License

MIT (see `pyproject.toml`).
