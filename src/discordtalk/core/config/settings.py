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

    # Discord
    discord_bot_token: str = ""
    discord_guild_id: str = ""
    discordtalk_allowed_channel_ids: str = ""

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
    discordtalk_vad_silence_ms: int = 700
    discordtalk_vad_speech_pad_ms: int = 120
    discordtalk_vad_min_speech_ms: int = 250
    discordtalk_vad_threshold: float = 0.5
    discordtalk_max_utterance_s: float = 20.0

    # ASR
    discordtalk_asr_provider: str = "faster_whisper"
    discordtalk_asr_model: str = "distil-large-v3"
    discordtalk_asr_device: str = "cuda"
    discordtalk_asr_compute_type: str = "float16"
    discordtalk_asr_language: str = "en"

    # LLM
    discordtalk_llm_provider: str = "ollama"
    discordtalk_llm_base_url: str = "http://127.0.0.1:11434"
    discordtalk_llm_model: str = "qwen3:8b"
    discordtalk_llm_temperature: float = 0.7
    discordtalk_llm_max_tokens: int = 512

    # TTS
    discordtalk_tts_provider: str = "kokoro"
    discordtalk_tts_voice: str = "af_heart"
    discordtalk_tts_sample_rate: int = 24_000
    discordtalk_tts_device: str = "cpu"

    # Local devices
    discordtalk_mic_device: str | None = None
    discordtalk_speaker_device: str | None = None

    # Queues
    discordtalk_asr_queue_size: int = 4
    discordtalk_llm_queue_size: int = 2
    discordtalk_tts_queue_size: int = 4

    # Paths
    discordtalk_persona_path: Path = Path("config/persona.yaml")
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
    import yaml

    persona_path = path or get_settings().discordtalk_persona_path
    with persona_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Persona file must be a mapping: {persona_path}")
    return data


def ensure_runtime_dirs(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    for directory in (cfg.cache_dir, cfg.logs_dir, cfg.sessions_dir):
        directory.mkdir(parents=True, exist_ok=True)
