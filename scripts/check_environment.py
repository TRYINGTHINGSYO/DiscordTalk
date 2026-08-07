#!/usr/bin/env python3
"""Check Avalin host prerequisites on Windows / local machines."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _ok(msg: str) -> None:
    print(f"  [OK]  {msg}")


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_python() -> bool:
    major, minor = sys.version_info[:2]
    if (major, minor) >= (3, 11):
        _ok(f"Python {major}.{minor}")
        return True
    _fail(f"Python {major}.{minor} - need 3.11+")
    return False


def check_ffmpeg() -> bool:
    path = shutil.which("ffmpeg")
    if path:
        _ok(f"ffmpeg at {path}")
        return True
    _warn("ffmpeg not found on PATH (required for Discord audio encode/decode)")
    return False


def check_discord(*, require_token: bool = True) -> bool:
    """Validate Discord voice configuration and imports without making a connection."""
    good = True
    try:
        from discordtalk.core.config import get_settings

        settings = get_settings()
        token_configured = bool(settings.discord_token)
        if token_configured:
            _ok("Discord token configured (redacted; value not displayed)")
        elif require_token:
            _fail("DISCORDTALK_DISCORD_TOKEN is not configured")
            good = False
        else:
            _warn("Discord token not configured (value not displayed)")
        try:
            guild_id = settings.configured_discord_guild_id
            if guild_id is None:
                _fail("DISCORDTALK_DISCORD_GUILD_ID is required for private-server mode")
                good = False
            else:
                _ok(f"Discord guild ID parses ({guild_id})")
        except ValueError:
            _fail("DISCORDTALK_DISCORD_GUILD_ID must be an integer")
            good = False
        try:
            channels = settings.discord_allowed_channel_ids
            if channels:
                _ok(f"Discord voice allowlist parses ({len(channels)} channel(s))")
            else:
                _ok("Discord voice allowlist disabled (configured guild channels are allowed)")
        except ValueError:
            _fail("DISCORDTALK_DISCORD_ALLOWED_CHANNEL_IDS must contain integers")
            good = False
        try:
            transcript_channel_id = settings.discord_transcript_channel_id
            mode = settings.effective_discord_transcript_mode
            if mode not in {"off", "smart", "all"}:
                _fail("DISCORD_TRANSCRIPT_MODE must be off, smart, or all")
                good = False
            elif mode != "off":
                destination = transcript_channel_id or "the /activate session text channel"
                _ok(
                    f"Discord transcript mode={mode}, display="
                    f"{settings.discord_transcript_display} ({destination})"
                )
            else:
                _ok("Discord transcript posting disabled")
            if settings.discord_post_ai_responses:
                _ok("One final Avalin text response is enabled")
        except ValueError:
            _fail("DISCORDTALK_DISCORD_TRANSCRIPT_CHANNEL_ID must be an integer")
            good = False
    except Exception as exc:  # noqa: BLE001 - checker reports malformed config safely
        _fail(f"Discord configuration failed ({type(exc).__name__})")
        return False

    try:
        import discord
        from discord.ext import voice_recv  # noqa: F401

        discord_version = importlib.metadata.version("discord.py")
        recv_version = importlib.metadata.version("discord-ext-voice-recv")
        davey_version = importlib.metadata.version("davey")
        _ok(f"discord.py {discord_version}")
        _ok(f"discord-ext-voice-recv {recv_version} (experimental adapter isolated)")
        _ok(f"davey {davey_version} (Discord DAVE media encryption)")
        try:
            _encoder = discord.opus.Encoder()
            _ok("Discord Opus encoder available")
            _decoder = discord.opus.Decoder()
            _ok("Discord Opus decoder available")
        except Exception as exc:  # noqa: BLE001 - native library availability varies
            _fail(f"Discord Opus encoder unavailable ({type(exc).__name__})")
            good = False
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        _fail(f'Discord voice packages unavailable ({exc}); install -e ".[discord]"')
        good = False

    if _has_module("nacl"):
        try:
            _ok(f"PyNaCl {importlib.metadata.version('PyNaCl')}")
        except importlib.metadata.PackageNotFoundError:
            _ok("PyNaCl import available")
    else:
        _fail("PyNaCl is not installed")
        good = False

    if not check_ffmpeg():
        _warn("In-memory PCM playback does not invoke FFmpeg, but FFmpeg is recommended")
    _ok("Discord check completed without connecting to Discord")
    return good


def check_local_llm() -> bool:
    """Probe the configured models endpoint without generating a chat completion."""
    try:
        from discordtalk.core.config import get_settings
        from discordtalk.providers.llm import LLMConfig, create_llm

        settings = get_settings()
        provider = create_llm(
            settings.discordtalk_llm_provider,
            LLMConfig(
                base_url=settings.discordtalk_llm_base_url,
                model=settings.discordtalk_llm_model,
                api_key=settings.discordtalk_llm_api_key,
                timeout_seconds=min(settings.discordtalk_llm_timeout_seconds, 3.0),
                temperature=settings.discordtalk_llm_temperature,
                max_tokens=settings.discordtalk_llm_max_tokens,
            ),
        )
        provider.load()
        try:
            status = provider.check_health()
        finally:
            provider.unload()
        label = f"{settings.discordtalk_llm_provider} at {status.endpoint}: {status.detail}"
        if status.reachable:
            _ok(f"Local LLM reachable ({label})")
            return True
        _fail(f"Local LLM unavailable ({label})")
    except Exception as exc:  # noqa: BLE001 - checker must report configuration/import failures
        _fail(f"Local LLM health check failed ({exc})")
    return False


def check_local_tts() -> bool:
    """Load the configured TTS model/voice and validate output without speaking."""
    provider = None
    try:
        import sounddevice as sd

        from discordtalk.core.config import get_settings
        from discordtalk.providers.tts import TTSConfig, create_tts

        settings = get_settings()
        provider = create_tts(
            settings.discordtalk_tts_provider,
            TTSConfig(
                voice=settings.discordtalk_tts_voice,
                speed=settings.discordtalk_tts_speed,
                sample_rate=settings.discordtalk_tts_sample_rate,
                device=settings.discordtalk_tts_device,
                model="hexgrad/Kokoro-82M",
            ),
        )
        provider.validate_voice(settings.discordtalk_tts_voice)
        speaker_device = settings.discordtalk_speaker_device
        try:
            speaker_device = int(speaker_device) if speaker_device else None
        except ValueError:
            pass
        sd.check_output_settings(
            device=speaker_device,
            channels=1,
            dtype="float32",
            samplerate=settings.discordtalk_tts_sample_rate,
        )
        provider.load()
        status = provider.check_health()
        if not status.ready:
            _fail(f"Local TTS not ready ({status.detail})")
            return False
        _ok(
            f"Local TTS ready ({status.provider}, voice={status.voice or 'n/a'}, "
            f"device={status.device or 'n/a'}; no speech generated)"
        )
        _ok("Speaker output configuration available")
        return True
    except Exception as exc:  # noqa: BLE001 - checker reports import/config/device failures
        _fail(f"Local TTS health check failed ({exc})")
        return False
    finally:
        if provider is not None:
            provider.unload()


def check_cuda() -> None:
    try:
        from discordtalk.providers.asr.device import cuda_device_count, resolve_asr_device

        count = cuda_device_count()
        device, compute = resolve_asr_device(
            os.environ.get("DISCORDTALK_ASR_DEVICE", "cuda"),
            os.environ.get("DISCORDTALK_ASR_COMPUTE_TYPE", "float16"),
            cuda_count=count,
        )
        if count > 0:
            _ok(f"CUDA devices for ASR: {count} (resolved {device}/{compute})")
        else:
            _warn(f"No CUDA for ASR - will use {device}/{compute}")
    except Exception as exc:  # noqa: BLE001 - checker must survive optional CUDA failures
        _warn(f"ASR device probe failed ({exc})")

    if _has_module("torch"):
        import torch

        if torch.cuda.is_available():
            _ok(f"torch CUDA available - {torch.cuda.get_device_name(0)}")
        else:
            _warn("torch installed but CUDA not available (Silero still works on CPU)")
    else:
        _warn('torch not installed (needed for Silero VAD). pip install -e ".[local]"')


def check_portaudio() -> None:
    if not _has_module("sounddevice"):
        _warn("sounddevice not installed")
        return
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        inputs = [d for d in devices if int(d.get("max_input_channels", 0)) > 0]
        outputs = [d for d in devices if int(d.get("max_output_channels", 0)) > 0]
        _ok(
            f"sounddevice/PortAudio OK ({len(inputs)} input, {len(outputs)} output device(s))"
        )
    except Exception as exc:  # noqa: BLE001 - checker must survive PortAudio failures
        _warn(f"sounddevice/PortAudio probe failed ({exc})")


def check_optional_stack() -> None:
    modules = {
        "faster_whisper": "ASR (faster-whisper)",
        "torch": "Silero VAD (torch)",
        "silero_vad": "Silero VAD 6.2.1 model package",
        "discord": "Discord bot",
        "discord.ext.voice_recv": "Discord per-user voice receive extension",
        "nacl": "PyNaCl (Discord voice)",
        "sounddevice": "Local mic/speakers",
        "yaml": "Persona config",
        "pydantic": "Settings",
        "httpx": "OpenAI-compatible LLM client",
        "ctranslate2": "CTranslate2 (faster-whisper backend)",
        "kokoro": "Kokoro local TTS",
    }
    for mod, label in modules.items():
        if _has_module(mod):
            _ok(label)
        else:
            _warn(f"{label} - module '{mod}' not installed")


def check_privacy_defaults() -> bool:
    try:
        from discordtalk.core.config import get_settings

        settings = get_settings()
    except Exception as exc:  # noqa: BLE001 - checker reports malformed local configuration
        _fail(f"Could not load settings: {exc}")
        return False

    good = True
    if settings.discordtalk_store_raw_audio:
        _fail("DISCORDTALK_STORE_RAW_AUDIO is true - privacy default violated")
        good = False
    else:
        _ok("Raw audio storage disabled")

    if settings.discordtalk_store_transcripts:
        _warn("DISCORDTALK_STORE_TRANSCRIPTS is true")
    else:
        _ok("Transcript storage disabled")

    if not settings.discordtalk_delete_buffers_after_asr:
        _warn("DISCORDTALK_DELETE_BUFFERS_AFTER_ASR is false")
    else:
        _ok("Buffers deleted after ASR")

    if settings.discordtalk_response_mode.value != "wake_name":
        _warn(f"Response mode is {settings.discordtalk_response_mode.value} (default is wake_name)")
    else:
        _ok("Wake-name response mode")

    if "avalin" not in {n.lower() for n in settings.wake_names}:
        _warn(f"Wake names do not include Avalin: {settings.wake_names}")
    else:
        _ok(f"Wake names: {settings.wake_names}")

    return good


def check_paths() -> None:
    for rel in (
        "config/persona.yaml",
        "config/prompts.yaml",
        "docs/ARCHITECTURE.md",
        ".env.example",
        "apps/local_client/main.py",
        "apps/discord_bot/main.py",
        "src/discordtalk/voice/local_loop.py",
        "src/discordtalk/providers/asr/device.py",
        "src/discordtalk/providers/llm/providers.py",
        "src/discordtalk/providers/tts/providers.py",
        "src/discordtalk/voice/playback.py",
        "src/discordtalk/core/conversation/session.py",
        "src/discordtalk/plugins/base.py",
        "src/discordtalk/adapters/terminal/__init__.py",
    ):
        path = ROOT / rel
        if path.exists():
            _ok(rel)
        else:
            _fail(f"Missing {rel}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DiscordTalk environment checker")
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--llm-only",
        action="store_true",
        help="Only probe the configured local LLM models endpoint",
    )
    target.add_argument(
        "--tts-only",
        action="store_true",
        help="Only validate configured TTS, selected voice, and speaker output",
    )
    target.add_argument(
        "--discord-only",
        action="store_true",
        help="Validate Discord voice config/imports without connecting",
    )
    args = parser.parse_args(argv)

    print("DiscordTalk environment check")
    print(f"Project root: {ROOT}")
    print()

    if args.llm_only:
        return 0 if check_local_llm() else 1
    if args.tts_only:
        return 0 if check_local_tts() else 1
    if args.discord_only:
        return 0 if check_discord(require_token=True) else 1

    ok = check_python()
    print("\nToolchain")
    check_ffmpeg()
    check_portaudio()
    ok = check_local_llm() and ok
    ok = check_local_tts() and ok
    check_cuda()
    check_discord(require_token=False)

    print("\nPython packages")
    check_optional_stack()

    print("\nPrivacy / config")
    ok = check_privacy_defaults() and ok

    print("\nScaffold files")
    check_paths()

    print()
    if ok:
        print("Core checks passed (warnings may remain for optional deps).")
        return 0
    print("Some required checks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
