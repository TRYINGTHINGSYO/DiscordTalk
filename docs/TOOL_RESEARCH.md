# Tool research notes

Reference notes for DiscordTalk's recommended stack (default persona: Avalin). Prefer upstream docs when versions change.

## Discord audio

- **discord.py** + **discord-ext-voice-recv** + **PyNaCl** + **FFmpeg**
- `discord-ext-voice-recv` provides an `AudioSink` for **per-user** receive streams (critical vs mixed audio).
- Treat the extension as experimental: isolate behind `DiscordVoiceGateway`, add reconnect + receive watchdog.
- Upstream: https://github.com/imayhaveborkedit/discord-ext-voice-recv

## VAD

- **Silero VAD** — small, CPU-fast, 8/16 kHz, speech vs silence/noise.
- One VAD state machine per Discord user.
- Finalize a turn after ~500–900 ms silence (`DISCORDTALK_VAD_SILENCE_MS=700` default).
- Upstream: https://github.com/snakers4/silero-vad

## ASR

Primary:

- **faster-whisper** + **distil-large-v3**
- RTX 5070 Ti (16 GB) starting point:

```env
DISCORDTALK_ASR_MODEL=distil-large-v3
DISCORDTALK_ASR_DEVICE=cuda
DISCORDTALK_ASR_COMPUTE_TYPE=float16
```

Later benchmarks:

- `whisper-large-v3-turbo` (multilingual)
- NVIDIA Parakeet / Nemotron streaming ASR
- Qwen3-ASR
- Cohere Transcribe (larger; Apache-2.0)
- CrisperWhisper (timestamp precision)

Upstream: https://github.com/SYSTRAN/faster-whisper

## LLM

Primary: **Ollama** REST API (`qwen3:8b` default) for easy model swaps.

```env
DISCORDTALK_LLM_BASE_URL=http://127.0.0.1:11434
DISCORDTALK_LLM_MODEL=qwen3:8b
DISCORDTALK_LLM_PROVIDER=ollama
```

Swap via `LLMProvider`:

- `openai_compatible` / `llamacpp` / `lm_studio` → OpenAI chat completions
- Target ~7B–9B quantized instruct for voice latency

llama.cpp `llama-server` is the stronger long-term local deploy option once stable.

## TTS

Primary (speed first): **Kokoro 82M**

Later quality upgrades:

- Qwen3-TTS CustomVoice (style control, multilingual)
- Zonos 2 (expressive cloning — heavier)
- MOSS-TTS Nano/Realtime (CPU-friendly realtime)

Rule: prove Discord playback + sentence streaming + interrupts on a fast voice before chasing fidelity.

## Response policy

| Mode | Behavior |
|------|----------|
| `manual` | Slash-command gated |
| `wake_name` | Respond when the persona (default **Avalin**) is addressed |
| `conversation` | Stay active after opt-in |
| `always` | Testing only |

## Related projects (reference only)

Discord-VC-LLM, discospeech, and similar demos prove feasibility. Do not copy wholesale — many are demo-grade or cloud-API dependent.

## Consent commands (planned)

```text
/join /leave /activate /deactivate /privacy /ignore-me /status
```
