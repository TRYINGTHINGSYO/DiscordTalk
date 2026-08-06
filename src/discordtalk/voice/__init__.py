"""Audio utilities: resampling, buffers, mic/speaker I/O, local listen loop."""

from discordtalk.voice.capture import TurnCollector
from discordtalk.voice.io import (
    AudioInput,
    AudioOutput,
    SoundDeviceMicrophone,
    SoundDeviceSpeaker,
    SpeakerBuffer,
    SpeakerBufferBank,
    f32_to_pcm16_bytes,
    pcm16_bytes_to_f32,
    resample_linear,
)
from discordtalk.voice.local_loop import LocalMicConfig, LocalMicSession

__all__ = [
    "AudioInput",
    "AudioOutput",
    "LocalMicConfig",
    "LocalMicSession",
    "SoundDeviceMicrophone",
    "SoundDeviceSpeaker",
    "SpeakerBuffer",
    "SpeakerBufferBank",
    "TurnCollector",
    "f32_to_pcm16_bytes",
    "pcm16_bytes_to_f32",
    "resample_linear",
    "list_input_devices",
]


def list_input_devices() -> list[dict]:
    """Return host input devices suitable for microphone selection."""
    import sounddevice as sd

    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    rows: list[dict] = []
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) <= 0:
            continue
        host = hostapis[int(device["hostapi"])]["name"]
        rows.append(
            {
                "index": index,
                "name": device["name"],
                "hostapi": host,
                "channels": int(device["max_input_channels"]),
                "default_samplerate": float(device.get("default_samplerate", 0.0)),
            }
        )
    return rows
