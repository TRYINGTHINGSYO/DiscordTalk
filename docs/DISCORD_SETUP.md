# Private Discord test-server setup

Milestone 4 uses `discord.py[voice]` with the experimental
`discord-ext-voice-recv==0.5.2a179` receive extension. Start in a private test server with members
who know when the bot is listening.

## 1. Create and invite the bot

1. Create an application and bot in the Discord Developer Portal.
2. Reset/copy the bot token into local `.env` as `DISCORDTALK_DISCORD_TOKEN`. Never paste it into
   source, chat, a command line, a screenshot, or Git.
3. In OAuth2 URL Generator, select `bot` and `applications.commands`.
4. Grant only `View Channels`, `Connect`, `Speak`, and `Use Voice Activity`. `Send Messages` is
   needed in the command channel for visible consent/status announcements.
5. Invite the bot to the private server. No Message Content intent is required.

The client enables only Discord's non-privileged guild and voice-state intents. Privileged
`Message Content`, `Server Members`, and `Presence` intents can remain disabled in the Developer
Portal.

Install FFmpeg on Windows from a build linked by <https://ffmpeg.org/download.html>, add its `bin`
directory to `PATH`, open a new terminal, and verify:

```powershell
ffmpeg -version
```

Enable Developer Mode in Discord, then copy the server ID and intended voice-channel ID(s):

```env
DISCORDTALK_DISCORD_GUILD_ID=123456789012345678
DISCORDTALK_DISCORD_ALLOWED_CHANNEL_IDS=234567890123456789
DISCORDTALK_DISCORD_RECEIVE_ENABLED=true
DISCORDTALK_DISCORD_RESPONSE_MODE=wake_name
DISCORDTALK_DISCORD_ANNOUNCE_LISTENING=true
DISCORDTALK_TTS_ENABLED=true
```

## 2. Install and validate

```powershell
cd C:\Users\Blake\source\discordtalk
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,local,tts,discord]"

discordtalk-check --discord-only
discordtalk-discord --dry-run
discordtalk-discord --check-config
```

These checks do not connect to Discord and display only whether a token exists, never its value.

## 3. Sync and run

Guild-scoped development commands appear faster than global commands:

```powershell
discordtalk-discord --sync-commands
discordtalk-discord
```

In Discord, join the allowlisted channel and run `/join`. The bot is connected but inactive. Run
`/activate`, confirm the visible announcement, then say “Avalin, introduce yourself.” Use `/status`
to view queue/health counters, `/stop` to cancel speech, and `/leave` to disconnect and clear the
session.

To test two speakers, have both talk at nearly the same time and address Avalin in separate turns.
The per-user buffers remain isolated, while completed turns enter a bounded FIFO. When the FIFO is
full, the newest turn is dropped and a privacy-safe `turn_dropped` diagnostic is emitted.

## Troubleshooting

- Missing slash commands: rerun `--sync-commands` with the configured guild ID and confirm the bot
  invite included `applications.commands`.
- Join denied: confirm the exact numeric voice channel ID is in the allowlist.
- No incoming audio: run `discordtalk-check --discord-only`, confirm PyNaCl and Opus, then inspect
  privacy-safe logs with `--verbose`. The watchdog restarts a stopped receive sink.
- No reply: listening must be active and the default policy requires “Avalin” in the transcript.
- No voice: set `DISCORDTALK_TTS_ENABLED=true`; ensure Ollama and Kokoro work locally first.
- First model use may download Silero, faster-whisper, and Kokoro resources.

The receive extension is alpha software. If a Discord protocol change breaks it, keep the rest of
the pipeline unchanged and replace only the isolated gateway adapter.

The implementation has passed mocked end-to-end voice-turn tests, but no live Discord server test
has been performed yet. The first live validation should use the private-server sequence above with
one consenting speaker, followed by `/deactivate` and `/leave`.
