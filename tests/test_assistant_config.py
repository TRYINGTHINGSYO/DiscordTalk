from __future__ import annotations

import json
from pathlib import Path

import pytest

from discordtalk.adapters.discord.transcripts import format_assistant_message
from discordtalk.core.config import Settings, apply_assistant_config
from discordtalk.core.config import settings as settings_module
from discordtalk.core.privacy import ConsentState


def _write_config(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_json_overrides_identity_voice_and_local_model(tmp_path: Path) -> None:
    path = tmp_path / "assistant.json"
    _write_config(
        path,
        {
            "assistant": {"name": "Nova", "wake_names": ["Nova", "Hey Nova"]},
            "voice": {"enabled": True, "name": "bf_emma", "speed": 1.15},
            "model": {"name": "qwen2.5-coder:32b"},
        },
    )

    settings = apply_assistant_config(Settings(_env_file=None), path)

    assert settings.discordtalk_assistant_name == "Nova"
    assert settings.wake_names == ["Nova", "Hey Nova"]
    assert settings.discordtalk_tts_enabled is True
    assert settings.discordtalk_tts_voice == "bf_emma"
    assert settings.discordtalk_tts_speed == 1.15
    assert settings.discordtalk_llm_model == "qwen2.5-coder:32b"


def test_persona_uses_configured_name_and_wake_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona_path = tmp_path / "persona.yaml"
    persona_path.write_text(
        "name: Old\nwake_names: [Old]\nsystem_prompt: You are {assistant_name}.\n",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        discordtalk_assistant_name="Nova",
        discordtalk_wake_names="Nova,Hey Nova",
    )
    monkeypatch.setattr(settings_module, "get_settings", lambda: settings)

    persona = settings_module.load_persona(persona_path)

    assert persona["name"] == "Nova"
    assert persona["wake_names"] == ["Nova", "Hey Nova"]
    assert persona["system_prompt"] == "You are Nova."


def test_invalid_voice_speed_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "assistant.json"
    _write_config(path, {"voice": {"speed": 3.0}})

    with pytest.raises(ValueError, match="between 0.5 and 2.0"):
        apply_assistant_config(Settings(_env_file=None), path)


def test_custom_name_reaches_discord_messages() -> None:
    assert format_assistant_message("Hello", "Nova") == "**Nova:** Hello"
    consent = ConsentState(assistant_name="Nova")
    activation = consent.activate()
    assert activation is not None
    assert activation.startswith("Nova transcription")
    assert consent.deactivate() == "Nova transcription is now **inactive**."


def test_relative_project_paths_do_not_depend_on_current_directory() -> None:
    settings = Settings(_env_file=None, discordtalk_persona_path=Path("config/persona.yaml"))

    assert settings.discordtalk_persona_path == settings_module.PROJECT_ROOT / "config/persona.yaml"
