# Tool research notes

Reference notes for DiscordTalk's recommended stack (default persona: Avalin). Prefer upstream docs when versions change.

## Discord audio

- **discord.py 2.x** + **discord-ext-voice-recv 0.5.2a179** + **PyNaCl** + **FFmpeg**
- `discord-ext-voice-recv` provides an `AudioSink` for **per-user** receive streams (critical vs mixed audio).
- Treat the extension as experimental: isolate behind `DiscordVoiceGateway`, add reconnect + receive watchdog.
- The selected receive build declares `discord.py[voice]>=2.5`; DiscordTalk pins the alpha receive
  build exactly and constrains `discord.py>=2.5,<3` to avoid silently crossing unstable APIs.
- Decoded sink PCM is 48 kHz stereo. Each user's stream is independently converted to 16 kHz mono
  before VAD/ASR. Playback uses a memory-backed PCM `AudioSource`, so it creates no temp files or
  FFmpeg subprocess; the checker still detects FFmpeg for future encoded-media paths.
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

Primary: **Ollama** through its OpenAI-compatible API (`qwen3:8b` default) for easy model swaps.

```env
DISCORDTALK_LLM_BASE_URL=http://127.0.0.1:11434/v1
DISCORDTALK_LLM_MODEL=qwen3:8b
DISCORDTALK_LLM_PROVIDER=openai-compatible
DISCORDTALK_LLM_API_KEY=local
```

Swap via `LLMProvider`:

- `openai-compatible` (recommended) plus aliases `ollama`, `llamacpp`, `lm_studio`, and
  `koboldcpp` → OpenAI Chat Completions
- Target ~7B–9B quantized instruct for voice latency

llama.cpp `llama-server` is the stronger long-term local deploy option once stable.

Health checks use `GET /v1/models`, never a full chat request. Chat failures are separated into
connection, timeout, missing-model, invalid-response, and empty-response errors. Streaming uses
OpenAI-style SSE `data:` chunks and accumulates the final assistant turn in memory.

## TTS

Primary (speed first): **Hexgrad Kokoro 82M**, using the official Python distribution
`kokoro==0.9.4` and model repository `hexgrad/Kokoro-82M`.

- Upstream package/model: https://huggingface.co/hexgrad/Kokoro-82M
- Upstream implementation: https://github.com/hexgrad/kokoro
- Output: 24 kHz mono audio
- Default voice: `af_heart` (American English, upstream grade A)
- Device: `auto` selects CUDA through PyTorch when available, otherwise CPU
- Compatibility: package metadata currently requires Python >=3.10,<3.13
- Integration: `KPipeline(lang_code="a", device=...)`, sentence-sized calls at speed `1.0`
- Privacy: PCM is converted directly in memory and never passed through a WAV file

The local stream feeds a bounded FIFO serviced by one synthesis/playback worker. This prevents
overlapping speech while allowing the LLM to continue producing later sentences. Playback and the
queue can be canceled; Kokoro model inference itself is not yet preemptible.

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

## Consent commands (implemented)

```text
/join /leave /activate /deactivate /privacy /ignore-me /unignore-me /status /stop /clear-history /ask
```
