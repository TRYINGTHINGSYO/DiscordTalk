"""Local text or microphone client with real local LLM replies and stub TTS."""

from __future__ import annotations

import argparse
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
    stub_llm: bool = False,
    stub_tts: bool = True,
    asr_model: str | None = None,
    asr_language: str | None = None,
    mic_device: int | str | None = None,
    silence_ms: int | None = None,
    max_utterance_s: float | None = None,
    min_speech_ms: int | None = None,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_timeout: float | None = None,
):
    from discordtalk.core.config import (
        ensure_runtime_dirs,
        get_settings,
        load_persona,
        load_system_prompt,
    )
    from discordtalk.core.conversation.policy import ResponsePolicy
    from discordtalk.core.privacy import PrivacyPolicy
    from discordtalk.providers.asr import create_asr
    from discordtalk.providers.asr.base import ASRConfig
    from discordtalk.providers.asr.device import resolve_asr_device
    from discordtalk.providers.llm import create_llm
    from discordtalk.providers.llm.base import LLMConfig
    from discordtalk.providers.tts import create_tts
    from discordtalk.providers.tts.base import TTSConfig
    from discordtalk.providers.vad import create_vad
    from discordtalk.providers.vad.base import VADConfig
    from discordtalk.voice import SoundDeviceMicrophone, SoundDeviceSpeaker

    settings = get_settings()
    ensure_runtime_dirs(settings)
    persona = load_persona(settings.discordtalk_persona_path)
    system_prompt = load_system_prompt(
        settings.discordtalk_persona_path,
        settings.discordtalk_prompts_path,
    )

    model = asr_model or settings.discordtalk_asr_model
    language = asr_language if asr_language is not None else settings.discordtalk_asr_language
    device = (
        mic_device if mic_device is not None else _parse_device(settings.discordtalk_mic_device)
    )
    silence = silence_ms if silence_ms is not None else settings.discordtalk_vad_silence_ms
    max_utt = (
        max_utterance_s if max_utterance_s is not None else settings.discordtalk_max_utterance_s
    )
    min_speech = (
        min_speech_ms if min_speech_ms is not None else settings.discordtalk_vad_min_speech_ms
    )
    selected_llm_base_url = llm_base_url or settings.discordtalk_llm_base_url
    selected_llm_model = llm_model or settings.discordtalk_llm_model
    selected_llm_timeout = (
        llm_timeout if llm_timeout is not None else settings.discordtalk_llm_timeout_seconds
    )

    asr_name = "echo_stub" if stub_asr else settings.discordtalk_asr_provider
    vad_name = "energy_stub" if stub_asr else settings.discordtalk_vad_provider
    llm_name = "echo_stub" if stub_llm else settings.discordtalk_llm_provider
    tts_name = "tone_stub" if stub_tts else settings.discordtalk_tts_provider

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
            base_url=selected_llm_base_url,
            model=selected_llm_model,
            api_key=settings.discordtalk_llm_api_key,
            timeout_seconds=selected_llm_timeout,
            temperature=settings.discordtalk_llm_temperature,
            max_tokens=settings.discordtalk_llm_max_tokens,
            system_prompt=system_prompt,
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
        "llm_provider": llm_name,
        "llm_base_url": selected_llm_base_url,
        "llm_model": selected_llm_model,
        "llm_timeout": selected_llm_timeout,
        "history_max_messages": settings.discordtalk_llm_history_max_messages,
        "system_prompt": system_prompt,
        "tts_provider": tts_name,
    }
    return settings, mic, speaker, asr, vad, llm, tts, policy, privacy, meta


def _new_conversation(meta: dict):
    from discordtalk.core.conversation.session import ConversationSession

    return ConversationSession(
        system_prompt=meta["system_prompt"],
        max_messages=meta["history_max_messages"],
    )


def _resolve_tts_enabled(settings, *, no_tts: bool, stub_tts: bool) -> bool:
    if no_tts:
        return False
    if stub_tts:
        return True
    return bool(settings.discordtalk_tts_enabled)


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


def _run_mic_dry_run(meta: dict, settings, *, tts_enabled: bool) -> int:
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
    print(
        f"  llm={meta['llm_provider']} model={meta['llm_model']} "
        f"base_url={meta['llm_base_url']} timeout={meta['llm_timeout']}s"
    )
    print(f"  history_max_messages={meta['history_max_messages']} (memory-only)")
    print(f"  tts={meta['tts_provider']} enabled={tts_enabled}")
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
    stream_llm: bool,
    clear_history: bool,
    tts_enabled: bool,
) -> int:
    from discordtalk.voice.local_loop import LocalMicConfig, LocalMicSession

    conversation = _new_conversation(meta)
    if clear_history:
        conversation.clear()
        print("Conversation history cleared.")

    print("DiscordTalk local client - microphone mode")
    print(f"  response_mode={settings.discordtalk_response_mode.value}")
    print(f"  wake_names={settings.wake_names}")
    print(f"  asr_model={meta['asr_model']}")
    print(
        f"  asr_device={meta['asr_device_requested']} -> resolved "
        f"{meta['asr_device_resolved']}/{meta['asr_compute_resolved']}"
    )
    print(f"  vad={meta['vad_provider']} silence_ms={meta['silence_ms']}")
    print(f"  llm={meta['llm_provider']} model={meta['llm_model']} stream={stream_llm}")
    print(f"  tts={meta['tts_provider']} enabled={tts_enabled}")
    print(
        f"  store_raw_audio={settings.discordtalk_store_raw_audio} "
        f"store_transcripts={settings.discordtalk_store_transcripts}"
    )
    print("Loading VAD + ASR (first run may download models)...")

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
        on_audio=(
            (lambda chunk: speaker.play(chunk.pcm16_mono, chunk.sample_rate))
            if tts_enabled
            else None
        ),
        conversation=conversation,
        stream_llm=stream_llm,
        tts_enabled=tts_enabled,
    )

    try:
        vad.load()
        asr.load()
        llm.load()
        if tts_enabled:
            tts.load()
            speaker.start()
        if hasattr(asr, "resolved_device") and asr.resolved_device:
            print(f"  ASR loaded on {asr.resolved_device} ({asr.resolved_compute_type})")
        print(
            'DiscordTalk is listening (persona: Avalin). Say "Avalin, ..." to get a reply. '
            "Ctrl+C to stop."
        )
        session.run()
    except KeyboardInterrupt:
        print("\nStopping DiscordTalk...")
        session.request_stop()
    finally:
        conversation.close()
        if tts_enabled:
            speaker.stop()
            tts.unload()
        llm.unload()
        asr.unload()
        vad.unload()
        mic.stop()
    print("Stopped. Conversation history cleared.")
    return 0


def _run_text_turn(
    *,
    text: str | None,
    settings,
    speaker,
    llm,
    tts,
    policy,
    meta: dict,
    stream_llm: bool,
    clear_history: bool,
    offline_stub: bool,
    tts_enabled: bool,
) -> int:
    from discordtalk.core.conversation.events import SpeakerRef, Transcript
    from discordtalk.core.conversation.session import respond_to_transcript
    from discordtalk.providers.llm.base import LLMError

    conversation = _new_conversation(meta)
    if clear_history:
        conversation.clear()
        print("Conversation history cleared.")
    if text is None:
        conversation.close()
        print(
            "Use --mic for live capture, or:\n"
            '  python -m apps.local_client.main --text "Avalin, hello"\n'
            '  python -m apps.local_client.main --stub --text "Avalin, hello"\n'
            "  python -m apps.local_client.main --mic --dry-run"
        )
        return 0

    print("DiscordTalk local client")
    print(f"  mode={settings.discordtalk_response_mode.value}")
    print(f"  llm={meta['llm_provider']} model={meta['llm_model']} stream={stream_llm}")
    printed_reply = False

    def emit(piece: str) -> None:
        nonlocal printed_reply
        if not printed_reply:
            print("Avalin: ", end="", flush=True)
            printed_reply = True
        print(piece, end="", flush=True)

    try:
        llm.load()
        if tts_enabled:
            tts.load()
            speaker.start()
        transcript = Transcript(
            utterance_id="local-text",
            speaker=SpeakerRef(user_id="local", display_name="You", source="local_mic"),
            text=text,
        )
        try:
            result = respond_to_transcript(
                transcript=transcript,
                policy=policy,
                session=conversation,
                provider=llm,
                stream=stream_llm,
                on_chunk=emit,
            )
        except LLMError:
            if printed_reply:
                print()
            raise
        if printed_reply:
            print()
        if not result.reply:
            if result.decision.reason == "empty_after_wake_name":
                print(
                    "No response: say a request after the wake name, for example 'Avalin, hello'."
                )
            else:
                print('No response (wake-name / policy gated). Try: --text "Avalin, hello"')
            return 0

        if offline_stub and not tts_enabled:
            print("Offline stub dry-run OK.")
            return 0
        if not tts_enabled:
            return 0
        audio = tts.synthesize(result.reply)
        if audio.pcm16_mono:
            try:
                speaker.play(audio.pcm16_mono, audio.sample_rate)
                print("Played stub TTS response.")
            except Exception as exc:  # noqa: BLE001 - audio is not the milestone success condition
                print(f"Stub TTS playback skipped: {exc}")
        return 0
    finally:
        conversation.close()
        if tts_enabled:
            speaker.stop()
            tts.unload()
        llm.unload()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DiscordTalk local voice client (default persona: Avalin)"
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Use offline stub providers (no server, microphone, or model downloads in text mode)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Bypass microphone: inject a transcript and generate a reply",
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Capture microphone audio, run Silero VAD + faster-whisper + local LLM",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --mic: print resolved config and exit (no mic, downloads, or LLM request)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphone input devices and exit",
    )
    parser.add_argument("--device", type=str, default=None, help="Input device index or name")
    parser.add_argument("--asr-model", type=str, default=None, help="faster-whisper model id")
    parser.add_argument("--language", type=str, default=None, help="ASR language or 'auto'")
    parser.add_argument(
        "--silence-ms", type=int, default=None, help="Silence duration before a turn ends"
    )
    parser.add_argument(
        "--max-utterance",
        type=float,
        default=None,
        dest="max_utterance_s",
        help="Maximum utterance duration in seconds",
    )
    parser.add_argument("--llm-base-url", type=str, default=None, help="OpenAI-compatible API URL")
    parser.add_argument("--llm-model", type=str, default=None, help="Local LLM model id")
    parser.add_argument("--llm-timeout", type=float, default=None, help="LLM timeout in seconds")
    parser.add_argument("--no-stream", action="store_true", help="Wait for one complete LLM reply")
    tts_group = parser.add_mutually_exclusive_group()
    tts_group.add_argument(
        "--no-tts",
        action="store_true",
        help="Print the LLM reply without loading or calling TTS",
    )
    tts_group.add_argument(
        "--stub-tts",
        action="store_true",
        help="Explicitly play the tone stub after each LLM reply",
    )
    parser.add_argument(
        "--clear-history",
        action="store_true",
        help="Clear recent turns in the current in-memory session",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from discordtalk.providers.llm.base import LLMError

    args = _build_parser().parse_args(argv)
    try:
        if args.list_devices:
            return _print_devices()
        stack = build_local_stack(
            stub_asr=args.stub or not args.mic,
            stub_llm=args.stub,
            stub_tts=True,
            asr_model=args.asr_model,
            asr_language=args.language,
            mic_device=_parse_device(args.device),
            silence_ms=args.silence_ms,
            max_utterance_s=args.max_utterance_s,
            llm_base_url=args.llm_base_url,
            llm_model=args.llm_model,
            llm_timeout=args.llm_timeout,
        )
        settings, mic, speaker, asr, vad, llm, tts, policy, privacy, meta = stack
        tts_enabled = _resolve_tts_enabled(
            settings,
            no_tts=args.no_tts,
            stub_tts=args.stub_tts,
        )
        if args.mic:
            if args.dry_run:
                return _run_mic_dry_run(meta, settings, tts_enabled=tts_enabled)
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
                stream_llm=not args.no_stream,
                clear_history=args.clear_history,
                tts_enabled=tts_enabled,
            )
        return _run_text_turn(
            text=args.text,
            settings=settings,
            speaker=speaker,
            llm=llm,
            tts=tts,
            policy=policy,
            meta=meta,
            stream_llm=not args.no_stream,
            clear_history=args.clear_history,
            offline_stub=args.stub,
            tts_enabled=tts_enabled,
        )
    except KeyboardInterrupt:
        print("\nStopped. Conversation history cleared.")
        return 0
    except (KeyError, TypeError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
