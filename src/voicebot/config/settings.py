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
    voicebot_allowed_channel_ids: str = ""

    # Policy
    voicebot_response_mode: ResponseMode = ResponseMode.WAKE_NAME
    voicebot_wake_names: str = "Avalin,avalin"
    voicebot_require_activation_announcement: bool = True
    voicebot_auto_activate: bool = False

    # Privacy — locked down by default
    voicebot_store_raw_audio: bool = False
    voicebot_store_transcripts: bool = False
    voicebot_delete_buffers_after_asr: bool = True
    voicebot_ignore_self_audio: bool = True

    # Audio / VAD
    voicebot_input_sample_rate: int = 48_000
    voicebot_asr_sample_rate: int = 16_000
    voicebot_vad_provider: str = "silero"
    voicebot_vad_silence_ms: int = 700
    voicebot_vad_speech_pad_ms: int = 120
    voicebot_vad_min_speech_ms: int = 250
    voicebot_vad_threshold: float = 0.5
    voicebot_max_utterance_s: float = 20.0

    # ASR
    voicebot_asr_provider: str = "faster_whisper"
    voicebot_asr_model: str = "distil-large-v3"
    voicebot_asr_device: str = "cuda"
    voicebot_asr_compute_type: str = "float16"
    voicebot_asr_language: str = "en"

    # LLM
    voicebot_llm_provider: str = "ollama"
    voicebot_llm_base_url: str = "http://127.0.0.1:11434"
    voicebot_llm_model: str = "qwen3:8b"
    voicebot_llm_temperature: float = 0.7
    voicebot_llm_max_tokens: int = 512

    # TTS
    voicebot_tts_provider: str = "kokoro"
    voicebot_tts_voice: str = "af_heart"
    voicebot_tts_sample_rate: int = 24_000
    voicebot_tts_device: str = "cpu"

    # Local devices
    voicebot_mic_device: str | None = None
    voicebot_speaker_device: str | None = None

    # Queues
    voicebot_asr_queue_size: int = 4
    voicebot_llm_queue_size: int = 2
    voicebot_tts_queue_size: int = 4

    # Paths
    voicebot_persona_path: Path = Path("config/persona.yaml")
    voicebot_data_dir: Path = Path("data")
    voicebot_models_dir: Path = Path("models")

    @field_validator(
        "voicebot_store_raw_audio",
        "voicebot_store_transcripts",
        "voicebot_auto_activate",
        mode="before",
    )
    @classmethod
    def _coerce_bool_default_false(cls, value: object) -> object:
        if value is None or value == "":
            return False
        return value

    @property
    def wake_names(self) -> list[str]:
        return [n.strip() for n in self.voicebot_wake_names.split(",") if n.strip()]

    @property
    def allowed_channel_ids(self) -> list[int]:
        if not self.voicebot_allowed_channel_ids.strip():
            return []
        return [
            int(part.strip())
            for part in self.voicebot_allowed_channel_ids.split(",")
            if part.strip()
        ]

    @property
    def cache_dir(self) -> Path:
        return self.voicebot_data_dir / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.voicebot_data_dir / "logs"

    @property
    def sessions_dir(self) -> Path:
        return self.voicebot_data_dir / "sessions"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_persona(path: Path | None = None) -> dict:
    import yaml

    persona_path = path or get_settings().voicebot_persona_path
    with persona_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Persona file must be a mapping: {persona_path}")
    return data


def ensure_runtime_dirs(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    for directory in (cfg.cache_dir, cfg.logs_dir, cfg.sessions_dir):
        directory.mkdir(parents=True, exist_ok=True)
