# Tool research notes

Reference notes for DiscordTalk's recommended stack (default persona: Avalin). Prefer upstream docs when versions change.

## Discord audio

- **discord.py 2.7.1+** + **discord-ext-voice-recv 0.5.2a179** + **davey** + **PyNaCl**
  + **FFmpeg**
- `discord-ext-voice-recv` provides an `AudioSink` for **per-user** receive streams (critical vs mixed audio).
- Treat the extension as experimental: isolate behind `DiscordVoiceGateway`, add reconnect + receive watchdog.
- DiscordTalk requires `discord.py>=2.7.1,<3` for Discord's DAVE media-encryption session. The
  selected receive extension predates DAVE, so the isolated gateway removes the DAVE layer after
  RTP transport decryption and before Opus decoding. The alpha receive build remains pinned exactly.
- Discord's voice close-code table defines `4006` as “session no longer valid”; its voice connection
  guide requires returning to the full Connecting flow when Resume fails. discord.py 2.7.1 already
  treats `4006` as a non-resumed reconnect, so DiscordTalk must not run a competing transport
  reconnect. The local watchdog owns receive-sink recovery only.
- Discord's voice guide says channel moves can reuse an endpoint while issuing a new token and that
  the previous voice session cannot be reused. Sink generations are therefore rebuilt after a
  non-resumed transport handshake, including moves, while true voice Resume preserves DAVE state.
- The extension's `opus` “packets were lost being flushed” warning is emitted by its per-SSRC
  jitter/decoder buffer when sequence gaps remain at flush time. Occasional UDP loss is expected;
  DiscordTalk aggregates it over 30 seconds and keeps the stream alive. Persistent decoder failures
  still use reset/restart thresholds.
- The extension's reader catches PyNaCl `CryptoError` during RTP transport decryption before Opus.
  Its own DEBUG detail includes packet bytes and the voice secret key, so DiscordTalk always rejects
  that detail and aggregates the safe count. Ten consecutive errors request one receive-sink rebuild,
  with a five-second cooldown. discord.py remains the sole voice-WebSocket reconnect owner; sustained
  errors after a fresh sink/handshake remain an upstream compatibility or network diagnostic.
- Decoded sink PCM is 48 kHz stereo. Each user's stream is independently converted to 16 kHz mono
  before VAD/ASR. Playback uses a memory-backed PCM `AudioSource`, so it creates no temp files or
  FFmpeg subprocess; the checker still detects FFmpeg for future encoded-media paths.
- Upstream: https://github.com/imayhaveborkedit/discord-ext-voice-recv
- DAVE support in discord.py: https://github.com/Rapptz/discord.py
- Discord voice connections and DAVE: https://docs.discord.com/developers/topics/voice-connections
- Discord voice close codes: https://docs.discord.com/developers/topics/opcodes-and-status-codes

## VAD

- **silero-vad 6.2.1** — small, CPU-fast, 8/16 kHz, speech vs silence/noise.
- The packaged TorchScript weights load once per provider pool. Each Discord user gets an
  independent cloned streaming model because Silero stores recurrent state on the model object;
  turn completion calls `reset_states()` without another model or hub load.
- Finalize a turn after 400 ms silence by default, reject speech shorter than 180 ms, and force a
  turn at 30 seconds. These are operator-configurable and intentionally avoid multi-second endpoint
  latency; very long mid-sentence pauses can still create two turns.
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
OpenAI-style SSE `data:` chunks and accumulates the final assistant turn in memory. Ollama's
OpenAI-compatible endpoint supports `reasoning_effort`; DiscordTalk defaults it to `none` for Qwen3
voice turns so hidden reasoning does not delay the first speakable token. Set it empty or to `low`,
`medium`, or `high` when deliberate reasoning is more important than voice latency.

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

Kokoro's English pipeline primarily uses Misaki G2P. A fallback eSpeak/phonemizer path can emit
`words count mismatch` when orthographic and phoneme word alignment differs; phonemizer's own
implementation still returns the phonemized text in ignore mode. DiscordTalk suppresses only that
exact known alignment warning at normal log level, leaving every other phonemizer/Kokoro warning
visible. If pronunciation quality is wrong, reproduce with the exact text and treat it as a G2P
quality issue rather than globally muting warnings.

Later quality upgrades:

- Qwen3-TTS CustomVoice (style control, multilingual)
- Zonos 2 (expressive cloning — heavier)
- MOSS-TTS Nano/Realtime (CPU-friendly realtime)

Rule: prove Discord playback + sentence streaming + interrupts on a fast voice before chasing fidelity.

## Response policy

| Mode | Behavior |
|------|----------|
| `manual` | Voice responses disabled; typed `/ask` diagnostic remains available |
| `wake_name` | Respond when the persona (default **Avalin**) is addressed |
| `conversation` | Stay active after opt-in |
| `always` | Testing only |

## Related projects (reference only)

Discord-VC-LLM, discospeech, and similar demos prove feasibility. Do not copy wholesale — many are demo-grade or cloud-API dependent.

## Consent commands (implemented)

```text
/join /leave /activate /deactivate /privacy /ignore-me /unignore-me /status /voice-status /stop /clear-history /ask
```
