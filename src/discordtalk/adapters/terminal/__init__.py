"""Local/terminal adapter helpers for the desktop microphone client."""

from discordtalk.voice import (
    LocalMicConfig,
    LocalMicSession,
    SoundDeviceMicrophone,
    SoundDeviceSpeaker,
    list_input_devices,
)

__all__ = [
    "LocalMicConfig",
    "LocalMicSession",
    "SoundDeviceMicrophone",
    "SoundDeviceSpeaker",
    "list_input_devices",
]
