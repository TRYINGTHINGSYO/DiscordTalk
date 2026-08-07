"""Application settings loaded from environment / .env (privacy-first defaults)."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ResponseMode(str, Enum):
    MANUAL = "manual"
    WAKE_NAME = "wake_name"
    CONVERSATION = "conversation"
    ALWAYS = "always"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Discord (DISCORDTALK_DISCORD_* is the supported Milestone 4 namespace)
    discord_bot_token: str = ""
    discord_guild_id: str = ""
    discordtalk_allowed_channel_ids: str = ""
    discordtalk_discord_token: str = ""
    discordtalk_discord_guild_id: str = ""
    discordtalk_discord_allowed_channel_ids: str = ""
    discordtalk_discord_command_prefix: str = "!"
    discordtalk_discord_auto_reconnect: bool = True
    discordtalk_discord_receive_enabled: bool = True
    discordtalk_discord_max_concurrent_turns: int = 2
    discordtalk_discord_packet_queue_size: int = 250
    discordtalk_discord_turn_queue_size: int = 4
    discordtalk_discord_response_mode: ResponseMode = ResponseMode.WAKE_NAME
    discordtalk_discord_announce_listening: bool = True
    discordtalk_discord_watchdog_timeout_seconds: float = 20.0
    discordtalk_discord_post_transcripts: bool = True
    discordtalk_discord_transcript_channel_id: str = ""

    # Real-time Discord conversation defaults. These intentionally use the
    # concise environment names documented for operators.
    discord_transcript_mode: str = "smart"
    discord_transcript_display: str = "messages"
    discord_post_ai_responses: bool = True
    avalin_active_conversation_seconds: float = 30.0
    avalin_require_name_for_new_conversation: bool = True
    voice_crypto_error_threshold: int = 10
    voice_recovery_cooldown_seconds: float = 5.0
    discord_voice_debug: bool = False
    log_level: str = "INFO"

    # Policy
    discordtalk_response_mode: ResponseMode = ResponseMode.WAKE_NAME
    discordtalk_wake_names: str = "Avalin,avalin"
    discordtalk_require_activation_announcement: bool = True
    discordtalk_auto_activate: bool = False

    # Privacy — locked down by default
    discordtalk_store_raw_audio: bool = False
    discordtalk_store_transcripts: bool = False
    discordtalk_delete_buffers_after_asr: bool = True
    discordtalk_ignore_self_audio: bool = True

    # Audio / VAD
    discordtalk_input_sample_rate: int = 48_000
    discordtalk_asr_sample_rate: int = 16_000
    discordtalk_vad_provider: str = "silero"
    discordtalk_vad_silence_ms: int = 400
    discordtalk_vad_speech_pad_ms: int = 120
    discordtalk_vad_min_speech_ms: int = 180
    discordtalk_vad_threshold: float = 0.5
    discordtalk_max_utterance_s: float = 30.0

    # ASR
    discordtalk_asr_provider: str = "faster_whisper"
    discordtalk_asr_model: str = "distil-large-v3"
    discordtalk_asr_device: str = "cuda"
    discordtalk_asr_compute_type: str = "float16"
    discordtalk_asr_language: str = "en"

    # LLM
    discordtalk_llm_provider: str = "openai-compatible"
    discordtalk_llm_base_url: str = "http://127.0.0.1:11434/v1"
    discordtalk_llm_model: str = "qwen3:8b"
    discordtalk_llm_api_key: str = "local"
    discordtalk_llm_timeout_seconds: float = 60.0
    discordtalk_llm_temperature: float = 0.7
    discordtalk_llm_max_tokens: int = 300
    discordtalk_llm_history_max_messages: int = 12
    discordtalk_llm_reasoning_effort: str = "none"

    # TTS
    discordtalk_tts_enabled: bool = False
    discordtalk_tts_provider: str = "kokoro"
    discordtalk_tts_voice: str = "af_heart"
    discordtalk_tts_speed: float = 1.0
    discordtalk_tts_sample_rate: int = 24_000
    discordtalk_tts_device: str = "auto"

    # Local devices
    discordtalk_mic_device: str | None = None
    discordtalk_speaker_device: str | None = None

    # Queues
    discordtalk_asr_queue_size: int = 4
    discordtalk_llm_queue_size: int = 2
    discordtalk_tts_queue_size: int = 4

    # Paths
    discordtalk_persona_path: Path = Path("config/persona.yaml")
    discordtalk_prompts_path: Path = Path("config/prompts.yaml")
    discordtalk_data_dir: Path = Path("data")
    discordtalk_models_dir: Path = Path("models")

    @field_validator(
        "discordtalk_store_raw_audio",
        "discordtalk_store_transcripts",
        "discordtalk_auto_activate",
        mode="before",
    )
    @classmethod
    def _coerce_bool_default_false(cls, value: object) -> object:
        if value is None or value == "":
            return False
        return value

    @property
    def wake_names(self) -> list[str]:
        return [n.strip() for n in self.discordtalk_wake_names.split(",") if n.strip()]

    @property
    def allowed_channel_ids(self) -> list[int]:
        if not self.discordtalk_allowed_channel_ids.strip():
            return []
        return [
            int(part.strip())
            for part in self.discordtalk_allowed_channel_ids.split(",")
            if part.strip()
        ]

    @property
    def discord_token(self) -> str:
        """Return the supported token, accepting the legacy scaffold name."""
        return self.discordtalk_discord_token or self.discord_bot_token

    @property
    def configured_discord_guild_id(self) -> int | None:
        value = (self.discordtalk_discord_guild_id or self.discord_guild_id).strip()
        return int(value) if value else None

    @property
    def discord_allowed_channel_ids(self) -> list[int]:
        value = self.discordtalk_discord_allowed_channel_ids.strip()
        if not value and "discordtalk_discord_allowed_channel_ids" not in self.model_fields_set:
            return self.allowed_channel_ids
        return [int(part.strip()) for part in value.split(",") if part.strip()]

    @property
    def discord_transcript_channel_id(self) -> int | None:
        value = self.discordtalk_discord_transcript_channel_id.strip()
        return int(value) if value else None

    @property
    def effective_discord_transcript_mode(self) -> str:
        if not self.discordtalk_discord_post_transcripts:
            return "off"
        return self.discord_transcript_mode.strip().lower() or "smart"

    @property
    def cache_dir(self) -> Path:
        return self.discordtalk_data_dir / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.discordtalk_data_dir / "logs"

    @property
    def sessions_dir(self) -> Path:
        return self.discordtalk_data_dir / "sessions"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_persona(path: Path | None = None) -> dict:
    persona_path = path or get_settings().discordtalk_persona_path
    return _load_yaml_mapping(persona_path, "Persona")


def load_prompts(path: Path | None = None) -> dict:
    prompts_path = path or get_settings().discordtalk_prompts_path
    return _load_yaml_mapping(prompts_path, "Prompts")


def load_system_prompt(
    persona_path: Path | None = None,
    prompts_path: Path | None = None,
) -> str:
    """Compose the active system prompt from persona and shared prompt configuration."""
    persona = load_persona(persona_path)
    prompts = load_prompts(prompts_path)
    parts: list[str] = []
    persona_prompt = persona.get("system_prompt")
    if isinstance(persona_prompt, str) and persona_prompt.strip():
        parts.append(persona_prompt.strip())
    shared_prompt = prompts.get("system_prompt")
    if isinstance(shared_prompt, str) and shared_prompt.strip():
        parts.append(shared_prompt.strip())
    fragments = prompts.get("system_prompt_fragments", [])
    if isinstance(fragments, list):
        parts.extend(
            fragment.strip()
            for fragment in fragments
            if isinstance(fragment, str) and fragment.strip()
        )
    if not parts:
        raise ValueError("No system prompt was found in persona.yaml or prompts.yaml.")
    return "\n\n".join(parts)


def _load_yaml_mapping(path: Path, label: str) -> dict:
    import yaml

    try:
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except OSError as exc:
        raise ValueError(f"Could not read {label.lower()} file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"{label} file must be a mapping: {path}")
    return data


def ensure_runtime_dirs(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    for directory in (cfg.cache_dir, cfg.logs_dir, cfg.sessions_dir):
        directory.mkdir(parents=True, exist_ok=True)
