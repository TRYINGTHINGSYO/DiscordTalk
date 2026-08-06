"""Local microphone → VAD → ASR → (stub) LLM/TTS client."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parse_device(value: str | None) -> int | str | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return value


def build_local_stack(
    *,
    stub_asr: bool = False,
    stub_llm_tts: bool = True,
    asr_model: str | None = None,
    asr_language: str | None = None,
    mic_device: int | str | None = None,
    silence_ms: int | None = None,
    max_utterance_s: float | None = None,
    min_speech_ms: int | None = None,
):
    from discordtalk.providers.asr import create_asr
    from discordtalk.providers.asr.base import ASRConfig
    from discordtalk.providers.asr.device import resolve_asr_device
    from discordtalk.voice import SoundDeviceMicrophone, SoundDeviceSpeaker
    from discordtalk.core.config import ensure_runtime_dirs, get_settings, load_persona
    from discordtalk.core.conversation.policy import ResponsePolicy
    from discordtalk.providers.llm import create_llm
    from discordtalk.providers.llm.base import LLMConfig
    from discordtalk.core.privacy import PrivacyPolicy
    from discordtalk.providers.tts import create_tts
    from discordtalk.providers.tts.base import TTSConfig
    from discordtalk.providers.vad import create_vad
    from discordtalk.providers.vad.base import VADConfig

    settings = get_settings()
    ensure_runtime_dirs(settings)
    persona = load_persona(settings.discordtalk_persona_path)

    model = asr_model or settings.discordtalk_asr_model
    language = asr_language if asr_language is not None else settings.discordtalk_asr_language
    device = mic_device if mic_device is not None else _parse_device(settings.discordtalk_mic_device)
    silence = silence_ms if silence_ms is not None else settings.discordtalk_vad_silence_ms
    max_utt = max_utterance_s if max_utterance_s is not None else settings.discordtalk_max_utterance_s
    min_speech = min_speech_ms if min_speech_ms is not None else settings.discordtalk_vad_min_speech_ms

    asr_name = "echo_stub" if stub_asr else settings.discordtalk_asr_provider
    vad_name = "energy_stub" if stub_asr else settings.discordtalk_vad_provider
    llm_name = "echo_stub" if stub_llm_tts else settings.discordtalk_llm_provider
    tts_name = "tone_stub" if stub_llm_tts else settings.discordtalk_tts_provider

    resolved_device, resolved_compute = resolve_asr_device(
        settings.discordtalk_asr_device,
        settings.discordtalk_asr_compute_type,
    )

    asr = create_asr(
        asr_name,
        ASRConfig(
            model=model,
            device=settings.discordtalk_asr_device,
            compute_type=settings.discordtalk_asr_compute_type,
            language=language,
            sample_rate=settings.discordtalk_asr_sample_rate,
        ),
    )
    vad = create_vad(
        vad_name,
        VADConfig(
            sample_rate=settings.discordtalk_asr_sample_rate,
            silence_ms=silence,
            speech_pad_ms=settings.discordtalk_vad_speech_pad_ms,
            threshold=settings.discordtalk_vad_threshold,
            min_speech_ms=min_speech,
        ),
    )
    llm = create_llm(
        llm_name,
        LLMConfig(
            base_url=settings.discordtalk_llm_base_url,
            model=settings.discordtalk_llm_model,
            temperature=settings.discordtalk_llm_temperature,
            max_tokens=settings.discordtalk_llm_max_tokens,
            system_prompt=str(persona.get("system_prompt", "")).strip(),
        ),
    )
    tts = create_tts(
        tts_name,
        TTSConfig(
            voice=settings.discordtalk_tts_voice,
            sample_rate=settings.discordtalk_tts_sample_rate,
            device=settings.discordtalk_tts_device,
            model=settings.discordtalk_tts_provider,
        ),
    )

    speaker = SoundDeviceSpeaker(
        sample_rate=settings.discordtalk_tts_sample_rate,
        device=settings.discordtalk_speaker_device,
    )
    # 20 ms blocks at input rate
    block = max(1, int(settings.discordtalk_input_sample_rate * 0.02))
    mic = SoundDeviceMicrophone(
        sample_rate=settings.discordtalk_input_sample_rate,
        device=device,
        block_size=block,
    )

    policy = ResponsePolicy(
        mode=settings.discordtalk_response_mode,
        wake_names=settings.wake_names or list(persona.get("wake_names", ["Avalin"])),
    )
    privacy = PrivacyPolicy(
        store_raw_audio=settings.discordtalk_store_raw_audio,
        store_transcripts=settings.discordtalk_store_transcripts,
        delete_buffers_after_asr=settings.discordtalk_delete_buffers_after_asr,
        ignore_self_audio=settings.discordtalk_ignore_self_audio,
        require_activation_announcement=settings.discordtalk_require_activation_announcement,
        auto_activate=settings.discordtalk_auto_activate,
        allowed_channel_ids=settings.allowed_channel_ids,
    )

    meta = {
        "asr_model": model,
        "asr_language": language,
        "asr_device_requested": settings.discordtalk_asr_device,
        "asr_compute_requested": settings.discordtalk_asr_compute_type,
        "asr_device_resolved": resolved_device,
        "asr_compute_resolved": resolved_compute,
        "vad_provider": vad_name,
        "silence_ms": silence,
        "max_utterance_s": max_utt,
        "min_speech_ms": min_speech,
        "mic_device": device,
        "block_frames": block,
    }
    return settings, mic, speaker, asr, vad, llm, tts, policy, privacy, meta


def _print_devices() -> int:
    from discordtalk.voice import list_input_devices

    devices = list_input_devices()
    if not devices:
        print("No input devices found.")
        return 1
    print("Input devices:")
    for row in devices:
        print(
            f"  [{row['index']}] {row['name']} "
            f"({row['hostapi']}, ch={row['channels']}, "
            f"default_sr={row['default_samplerate']:.0f})"
        )
    return 0


def _run_mic_dry_run(meta: dict, settings) -> int:
    print("DiscordTalk local client - microphone dry-run (no capture, no model download)")
    print(f"  response_mode={settings.discordtalk_response_mode.value}")
    print(f"  wake_names={settings.wake_names}")
    print(f"  store_raw_audio={settings.discordtalk_store_raw_audio}")
    print(f"  store_transcripts={settings.discordtalk_store_transcripts}")
    print(f"  delete_buffers_after_asr={settings.discordtalk_delete_buffers_after_asr}")
    print(f"  asr_model={meta['asr_model']}")
    print(f"  asr_language={meta['asr_language']}")
    print(
        f"  asr_device={meta['asr_device_requested']} -> {meta['asr_device_resolved']} "
        f"({meta['asr_compute_requested']} -> {meta['asr_compute_resolved']})"
    )
    print(f"  vad={meta['vad_provider']} silence_ms={meta['silence_ms']}")
    print(f"  max_utterance_s={meta['max_utterance_s']} min_speech_ms={meta['min_speech_ms']}")
    print(f"  mic_device={meta['mic_device']!r} block_frames={meta['block_frames']}")
    print("Dry-run OK.")
    return 0


def _run_mic_session(
    *,
    settings,
    mic,
    speaker,
    asr,
    vad,
    llm,
    tts,
    policy,
    privacy,
    meta: dict,
) -> int:
    from discordtalk.voice.local_loop import LocalMicConfig, LocalMicSession

    print("DiscordTalk local client - microphone mode")
    print(f"  response_mode={settings.discordtalk_response_mode.value}")
    print(f"  wake_names={settings.wake_names}")
    print(f"  asr_model={meta['asr_model']}")
    print(
        f"  asr_device={meta['asr_device_requested']} -> resolved "
        f"{meta['asr_device_resolved']}/{meta['asr_compute_resolved']}"
    )
    print(f"  vad={meta['vad_provider']} silence_ms={meta['silence_ms']}")
    print(f"  store_raw_audio={settings.discordtalk_store_raw_audio} "
          f"store_transcripts={settings.discordtalk_store_transcripts}")
    print("Loading VAD + ASR (first run may download models)...")

    vad.load()
    asr.load()
    llm.load()
    tts.load()
    speaker.start()

    if hasattr(asr, "resolved_device") and asr.resolved_device:
        print(f"  ASR loaded on {asr.resolved_device} ({asr.resolved_compute_type})")

    def on_audio(chunk) -> None:
        if chunk.pcm16_mono:
            speaker.play(chunk.pcm16_mono, chunk.sample_rate)

    session = LocalMicSession(
        microphone=mic,
        vad=vad,
        asr=asr,
        policy=policy,
        llm=llm,
        tts=tts,
        privacy=privacy,
        config=LocalMicConfig(
            input_sample_rate=settings.discordtalk_input_sample_rate,
            asr_sample_rate=settings.discordtalk_asr_sample_rate,
            block_frames=meta["block_frames"],
            max_utterance_s=meta["max_utterance_s"],
            min_speech_ms=meta["min_speech_ms"],
        ),
        on_audio=on_audio,
    )

    def _handle_sigint(signum, frame) -> None:  # noqa: ARG001
        print("\nStopping DiscordTalk...")
        session.request_stop()

    previous = signal.signal(signal.SIGINT, _handle_sigint)
    print("DiscordTalk is listening (persona: Avalin). Say \"Avalin, ...\" to get a reply. Ctrl+C to stop.")
    try:
        session.run()
    finally:
        signal.signal(signal.SIGINT, previous)
        speaker.stop()
        tts.unload()
        llm.unload()
        asr.unload()
        vad.unload()
        mic.stop()
    print("Stopped.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DiscordTalk local voice client (default persona: Avalin)")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Use stub ASR/VAD/LLM/TTS (no model downloads)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Bypass microphone: inject a transcript and speak the reply",
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Capture microphone audio, run Silero VAD + faster-whisper",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --mic: print resolved config and exit (no mic, no downloads)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphone input devices and exit",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Input device index or name (see --list-devices)",
    )
    parser.add_argument(
        "--asr-model",
        type=str,
        default=None,
        help="faster-whisper model id (default: distil-large-v3)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="ASR language code, or 'auto' for detection",
    )
    parser.add_argument(
        "--silence-ms",
        type=int,
        default=None,
        help="Silence duration (ms) before a speech turn ends",
    )
    parser.add_argument(
        "--max-utterance",
        type=float,
        default=None,
        dest="max_utterance_s",
        help="Maximum utterance duration in seconds",
    )
    args = parser.parse_args(argv)

    try:
        if args.list_devices:
            return _print_devices()

        if args.mic:
            stack = build_local_stack(
                stub_asr=args.stub,
                stub_llm_tts=True,  # mic milestone: real ASR/VAD, stub LLM/TTS
                asr_model=args.asr_model,
                asr_language=args.language,
                mic_device=_parse_device(args.device),
                silence_ms=args.silence_ms,
                max_utterance_s=args.max_utterance_s,
            )
            settings, mic, speaker, asr, vad, llm, tts, policy, privacy, meta = stack
            if args.dry_run:
                return _run_mic_dry_run(meta, settings)
            return _run_mic_session(
                settings=settings,
                mic=mic,
                speaker=speaker,
                asr=asr,
                vad=vad,
                llm=llm,
                tts=tts,
                policy=policy,
                privacy=privacy,
                meta=meta,
            )

        # Text / stub path (policy + stub LLM/TTS)
        stack = build_local_stack(
            stub_asr=True,
            stub_llm_tts=True,
            asr_model=args.asr_model,
            asr_language=args.language,
            mic_device=_parse_device(args.device),
            silence_ms=args.silence_ms,
            max_utterance_s=args.max_utterance_s,
        )
        settings, mic, speaker, asr, vad, llm, tts, policy, privacy, meta = stack

        print("DiscordTalk local client")
        print(f"  mode={settings.discordtalk_response_mode.value}")
        print(f"  wake_names={settings.wake_names}")
        print(f"  store_raw_audio={settings.discordtalk_store_raw_audio}")
        print(f"  store_transcripts={settings.discordtalk_store_transcripts}")

        asr.load()
        llm.load()
        tts.load()
        speaker.start()

        try:
            if args.text is not None:
                from discordtalk.core.conversation.events import ChatMessage, SpeakerRef, Transcript
                from discordtalk.core.conversation.policy import DecisionAction

                transcript = Transcript(
                    utterance_id="local-text",
                    speaker=SpeakerRef(user_id="local", display_name="You", source="local_mic"),
                    text=args.text,
                )
                decision = policy.decide(transcript)
                if decision.action is not DecisionAction.RESPOND:
                    print("No response (wake-name / policy gated). Try: --text \"Avalin, hello\"")
                    return 0
                history = [
                    ChatMessage(
                        role="user",
                        content=decision.cleaned_text,
                        speaker_id="local",
                    )
                ]
                reply = llm.chat(history)
                audio = tts.synthesize(reply)
                if audio.pcm16_mono:
                    speaker.play(audio.pcm16_mono, audio.sample_rate)
                print("Played response.")
                return 0

            print(
                "Use --mic for live capture, or:\n"
                '  python -m apps.local_client.main --stub --text "Avalin, hello"\n'
                "  python -m apps.local_client.main --mic --dry-run"
            )
            return 0
        finally:
            speaker.stop()
            tts.unload()
            llm.unload()
            asr.unload()
            vad.unload()
            mic.stop()
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
