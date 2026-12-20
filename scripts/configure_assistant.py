"""Interactive editor for DiscordTalk's non-secret assistant settings."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "assistant.json"

KOKORO_ENGLISH_VOICES = (
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
)

DEFAULT_CONFIG = {
    "assistant": {"name": "Avalin", "wake_names": ["Avalin"]},
    "voice": {"enabled": True, "name": "af_heart", "speed": 1.0},
    "model": {"name": "qwen3:8b"},
}


def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        return json.loads(json.dumps(DEFAULT_CONFIG))
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a JSON object.")
    return data


def save_config(config: dict, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _models_from_api() -> list[str]:
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as response:
            data = json.load(response)
    except (OSError, URLError, TimeoutError, ValueError):
        return []
    models = data.get("models", []) if isinstance(data, dict) else []
    return [
        item["name"].strip()
        for item in models
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip()
    ]


def _models_from_cli() -> list[str]:
    executable = shutil.which("ollama")
    if executable is None:
        return []
    try:
        result = subprocess.run(
            [executable, "list"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    models: list[str] = []
    for line in result.stdout.splitlines()[1:]:
        fields = line.split()
        if fields:
            models.append(fields[0])
    return models


def installed_ollama_models() -> list[str]:
    """Return unique local model names without making a generation request."""
    return list(dict.fromkeys(_models_from_api() or _models_from_cli()))


def _prompt_text(label: str, current: str) -> str:
    value = input(f"{label} [{current}]: ").strip()
    return value or current


def _prompt_bool(label: str, current: bool) -> bool:
    default = "Y/n" if current else "y/N"
    while True:
        value = input(f"{label} [{default}]: ").strip().lower()
        if not value:
            return current
        if value in {"y", "yes"}:
            return True
        if value in {"n", "no"}:
            return False
        print("Enter Y or N.")


def _prompt_speed(current: float) -> float:
    while True:
        value = input(f"Voice speed, 0.5 to 2.0 [{current}]: ").strip()
        if not value:
            return current
        try:
            speed = float(value)
        except ValueError:
            print("Enter a number from 0.5 to 2.0.")
            continue
        if 0.5 <= speed <= 2.0:
            return speed
        print("Enter a number from 0.5 to 2.0.")


def _choose(label: str, options: list[str], current: str) -> str:
    if current and current not in options:
        options = [current, *options]
    if not options:
        print(f"No choices were detected; keeping {current!r}.")
        return current
    print(f"\n{label}:")
    for index, item in enumerate(options, start=1):
        marker = " (current)" if item == current else ""
        print(f"  {index:2}. {item}{marker}")
    default_index = options.index(current) + 1 if current in options else 1
    while True:
        value = input(f"Choose 1-{len(options)} [{default_index}]: ").strip()
        if not value:
            return options[default_index - 1]
        if value.isdigit() and 1 <= int(value) <= len(options):
            return options[int(value) - 1]
        print("Choose one of the numbered options.")


def configure() -> int:
    try:
        config = load_config()
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Could not load {CONFIG_PATH}: {exc}", file=sys.stderr)
        return 2

    assistant = config.setdefault("assistant", {})
    voice = config.setdefault("voice", {})
    model = config.setdefault("model", {})
    if not all(isinstance(section, dict) for section in (assistant, voice, model)):
        print("assistant, voice, and model must be JSON objects.", file=sys.stderr)
        return 2

    print("DiscordTalk settings")
    print(f"File: {CONFIG_PATH}")
    print("Press Enter to keep the current value.\n")

    current_name = str(assistant.get("name") or "Avalin")
    assistant_name = _prompt_text("Assistant name", current_name)
    current_wake_names = assistant.get("wake_names")
    if not isinstance(current_wake_names, list) or not current_wake_names:
        current_wake_names = [assistant_name]
    wake_text = _prompt_text(
        "Wake name(s), separated by commas",
        ", ".join(str(item) for item in current_wake_names),
    )
    wake_names = [item.strip() for item in wake_text.split(",") if item.strip()]

    models = installed_ollama_models()
    current_model = str(model.get("name") or "qwen3:8b")
    if not models:
        print("\nOllama was not reachable, so the current model will be kept.")
    selected_model = _choose("Locally installed Ollama models", models, current_model)

    current_voice = str(voice.get("name") or "af_heart")
    selected_voice = _choose("Kokoro English voices", list(KOKORO_ENGLISH_VOICES), current_voice)
    voice_enabled = _prompt_bool("Enable spoken replies", bool(voice.get("enabled", True)))
    voice_speed = _prompt_speed(float(voice.get("speed", 1.0)))

    assistant.update({"name": assistant_name, "wake_names": wake_names or [assistant_name]})
    voice.update({"enabled": voice_enabled, "name": selected_voice, "speed": voice_speed})
    model.update({"name": selected_model})
    try:
        save_config(config)
    except OSError as exc:
        print(f"Could not save {CONFIG_PATH}: {exc}", file=sys.stderr)
        return 2

    print("\nSaved. Restart DiscordTalk to apply the new settings.")
    return 0


def main() -> int:
    if "--list-models" in sys.argv:
        print("\n".join(installed_ollama_models()))
        return 0
    if "--list-voices" in sys.argv:
        print("\n".join(KOKORO_ENGLISH_VOICES))
        return 0
    return configure()


if __name__ == "__main__":
    raise SystemExit(main())
