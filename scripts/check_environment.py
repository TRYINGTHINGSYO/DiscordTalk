#!/usr/bin/env python3
"""Check Avalin host prerequisites on Windows / local machines."""

from __future__ import annotations

import argparse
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


def check_ollama() -> bool:
    try:
        import httpx
    except ImportError:
        _warn("httpx not installed - skip Ollama probe (pip install -e .)")
        return False
    base = os.environ.get("DISCORDTALK_LLM_BASE_URL", "http://127.0.0.1:11434")
    try:
        response = httpx.get(f"{base.rstrip('/')}/api/tags", timeout=2.0)
        if response.status_code == 200:
            _ok(f"Ollama reachable at {base}")
            return True
        _warn(f"Ollama responded HTTP {response.status_code} at {base}")
    except Exception as exc:
        _warn(f"Ollama not reachable at {base} ({exc})")
    return False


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
    except Exception as exc:
        _warn(f"ASR device probe failed ({exc})")

    if _has_module("torch"):
        import torch

        if torch.cuda.is_available():
            _ok(f"torch CUDA available - {torch.cuda.get_device_name(0)}")
        else:
            _warn("torch installed but CUDA not available (Silero still works on CPU)")
    else:
        _warn("torch not installed (needed for Silero VAD). pip install -e \".[local]\"")


def check_portaudio() -> None:
    if not _has_module("sounddevice"):
        _warn("sounddevice not installed")
        return
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        inputs = [d for d in devices if int(d.get("max_input_channels", 0)) > 0]
        _ok(f"sounddevice/PortAudio OK ({len(inputs)} input device(s))")
    except Exception as exc:
        _warn(f"sounddevice/PortAudio probe failed ({exc})")


def check_optional_stack() -> None:
    modules = {
        "faster_whisper": "ASR (faster-whisper)",
        "torch": "Silero VAD (torch)",
        "discord": "Discord bot",
        "nacl": "PyNaCl (Discord voice)",
        "sounddevice": "Local mic/speakers",
        "yaml": "Persona config",
        "pydantic": "Settings",
        "ctranslate2": "CTranslate2 (faster-whisper backend)",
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
    except Exception as exc:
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
    parser.parse_args(argv)

    print("DiscordTalk environment check")
    print(f"Project root: {ROOT}")
    print()

    ok = check_python()
    print("\nToolchain")
    check_ffmpeg()
    check_portaudio()
    check_ollama()
    check_cuda()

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
