"""Discord voice-channel bot entry point (scaffold)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_bot_context():
    from discordtalk.core.config import ensure_runtime_dirs, get_settings, load_persona
    from discordtalk.core.conversation.policy import ResponsePolicy
    from discordtalk.adapters.discord import PLANNED_COMMANDS, DiscordAdapter, PlaceholderGateway
    from discordtalk.core.privacy import ConsentState, PrivacyPolicy, SelfHearingGuard

    settings = get_settings()
    ensure_runtime_dirs(settings)
    persona = load_persona(settings.discordtalk_persona_path)

    consent = ConsentState(transcription_active=settings.discordtalk_auto_activate)
    adapter = DiscordAdapter(
        PlaceholderGateway(),
        consent=consent,
        self_guard=SelfHearingGuard(),
        allowed_channel_ids=settings.allowed_channel_ids,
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
    return settings, adapter, policy, privacy, PLANNED_COMMANDS


async def _async_main(*, dry_run: bool) -> int:
    settings, adapter, policy, privacy, commands = build_bot_context()

    print("DiscordTalk Discord bot")
    print(f"  response_mode={policy.mode.value}")
    print(f"  wake_names={policy.wake_names}")
    print(f"  allowed_channels={settings.allowed_channel_ids or '(none - set allowlist)'}")
    print(f"  store_raw_audio={privacy.store_raw_audio}")
    print(f"  store_transcripts={privacy.store_transcripts}")
    print(f"  auto_activate={privacy.auto_activate}")
    print("  planned slash commands:")
    for name, description in commands:
        print(f"    /{name} - {description}")

    if dry_run or not settings.discord_bot_token:
        if not settings.discord_bot_token:
            print("\nNo DISCORD_BOT_TOKEN set. Dry-run only.")
        print("Discord.py + voice-recv wiring is milestone 4-5.")
        return 0

    print(
        "\nToken present, but live discord.py client is not wired yet.\n"
        "See docs/ARCHITECTURE.md milestones 4–9."
    )
    _ = adapter
    await asyncio.sleep(0)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DiscordTalk Discord voice bot (default persona: Avalin)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print config and planned commands without connecting",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(dry_run=args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
