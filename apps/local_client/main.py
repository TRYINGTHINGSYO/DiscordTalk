"""Local microphone → ASR → LLM → TTS → speakers client."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running without install: python -m apps.local_client.main
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_pipeline(*, stub: bool = False):
    from voicebot.asr import create_asr
    from voicebot.asr.base import ASRConfig
    from voicebot.audio import SoundDeviceMicrophone, SoundDeviceSpeaker
    from voicebot.config import ensure_runtime_dirs, get_settings, load_persona
    from voicebot.conversation.policy import ResponsePolicy
    from voicebot.llm import create_llm
    from voicebot.llm.base import LLMConfig
    from voicebot.pipeline import VoicePipeline
    from voicebot.privacy import PrivacyPolicy
    from voicebot.tts import create_tts
    from voicebot.tts.base import TTSConfig

    settings = get_settings()
    ensure_runtime_dirs(settings)
    persona = load_persona(settings.voicebot_persona_path)

    asr_name = "echo_stub" if stub else settings.voicebot_asr_provider
    llm_name = "echo_stub" if stub else settings.voicebot_llm_provider
    tts_name = "tone_stub" if stub else settings.voicebot_tts_provider

    asr = create_asr(
        asr_name,
        ASRConfig(
            model=settings.voicebot_asr_model,
            device=settings.voicebot_asr_device,
            compute_type=settings.voicebot_asr_compute_type,
            language=settings.voicebot_asr_language,
            sample_rate=settings.voicebot_asr_sample_rate,
        ),
    )
    llm = create_llm(
        llm_name,
        LLMConfig(
            base_url=settings.voicebot_llm_base_url,
            model=settings.voicebot_llm_model,
            temperature=settings.voicebot_llm_temperature,
            max_tokens=settings.voicebot_llm_max_tokens,
            system_prompt=str(persona.get("system_prompt", "")).strip(),
        ),
    )
    tts = create_tts(
        tts_name,
        TTSConfig(
            voice=settings.voicebot_tts_voice,
            sample_rate=settings.voicebot_tts_sample_rate,
            device=settings.voicebot_tts_device,
            model=settings.voicebot_tts_provider,
        ),
    )

    speaker = SoundDeviceSpeaker(
        sample_rate=settings.voicebot_tts_sample_rate,
        device=settings.voicebot_speaker_device,
    )
    mic = SoundDeviceMicrophone(
        sample_rate=settings.voicebot_input_sample_rate,
        device=settings.voicebot_mic_device,
    )

    policy = ResponsePolicy(
        mode=settings.voicebot_response_mode,
        wake_names=settings.wake_names or list(persona.get("wake_names", ["Avalin"])),
    )
    privacy = PrivacyPolicy(
        store_raw_audio=settings.voicebot_store_raw_audio,
        store_transcripts=settings.voicebot_store_transcripts,
        delete_buffers_after_asr=settings.voicebot_delete_buffers_after_asr,
        ignore_self_audio=settings.voicebot_ignore_self_audio,
        require_activation_announcement=settings.voicebot_require_activation_announcement,
        auto_activate=settings.voicebot_auto_activate,
        allowed_channel_ids=settings.allowed_channel_ids,
    )

    def on_audio(chunk) -> None:
        if chunk.pcm16_mono:
            speaker.play(chunk.pcm16_mono, chunk.sample_rate)

    pipeline = VoicePipeline(
        asr=asr,
        llm=llm,
        tts=tts,
        policy=policy,
        privacy=privacy,
        on_audio=on_audio,
    )
    return settings, mic, speaker, pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Avalin local voice chatbot")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Use echo/tone stubs (no GPU models) for smoke testing",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Bypass microphone: inject a transcript and speak the reply",
    )
    args = parser.parse_args(argv)

    settings, mic, speaker, pipeline = build_pipeline(stub=args.stub or args.text is not None)

    print("Avalin local client")
    print(f"  mode={settings.voicebot_response_mode.value}")
    print(f"  wake_names={settings.wake_names}")
    print(f"  store_raw_audio={settings.voicebot_store_raw_audio}")
    print(f"  store_transcripts={settings.voicebot_store_transcripts}")

    pipeline.asr.load()
    pipeline.llm.load()
    pipeline.tts.load()
    speaker.start()

    try:
        if args.text is not None:
            from voicebot.conversation.events import SpeakerRef, Transcript

            transcript = Transcript(
                utterance_id="local-text",
                speaker=SpeakerRef(user_id="local", display_name="You", source="local_mic"),
                text=args.text,
            )
            result = pipeline.handle_transcript_sync(transcript)
            if result is None:
                print("No response (wake-name / policy gated). Try: --text \"Avalin, hello\"")
            else:
                print("Played response.")
            return 0

        print(
            "Microphone loop is scaffolded but full VAD turn-taking is milestone 1.\n"
            "For now use: python -m apps.local_client.main --text \"Avalin, hello\" --stub"
        )
        return 0
    finally:
        speaker.stop()
        pipeline.tts.unload()
        pipeline.llm.unload()
        pipeline.asr.unload()
        mic.stop()


if __name__ == "__main__":
    raise SystemExit(main())
