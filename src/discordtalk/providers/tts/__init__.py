from discordtalk.providers.tts import providers as _providers  # noqa: F401
from discordtalk.providers.tts.base import (
    AudioChunk,
    TTSConfig,
    TTSDependencyError,
    TTSDeviceError,
    TTSEmptyAudioError,
    TTSError,
    TTSHealth,
    TTSInterruptedError,
    TTSLoadError,
    TTSProvider,
    TTSVoiceError,
    create_tts,
    register_tts,
)

__all__ = [
    "AudioChunk",
    "TTSConfig",
    "TTSDependencyError",
    "TTSDeviceError",
    "TTSEmptyAudioError",
    "TTSError",
    "TTSHealth",
    "TTSInterruptedError",
    "TTSLoadError",
    "TTSProvider",
    "TTSVoiceError",
    "create_tts",
    "register_tts",
]
