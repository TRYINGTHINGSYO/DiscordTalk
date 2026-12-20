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

Enable Developer Mode in Discord, then copy the private server ID. Leave the channel list empty to
allow `/join` from any voice channel in that server:

```env
DISCORDTALK_DISCORD_GUILD_ID=123456789012345678
DISCORDTALK_DISCORD_ALLOWED_CHANNEL_IDS=
DISCORDTALK_DISCORD_RECEIVE_ENABLED=true
DISCORDTALK_DISCORD_RESPONSE_MODE=wake_name
DISCORDTALK_DISCORD_ANNOUNCE_LISTENING=true
DISCORDTALK_TTS_ENABLED=true
```

For strict channel restriction, provide one or more comma-separated voice-channel IDs:

```env
DISCORDTALK_DISCORD_ALLOWED_CHANNEL_IDS=111111111111111111,222222222222222222
```

## 2. Install and validate

Open PowerShell in the cloned DiscordTalk folder, then run:

```powershell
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

Commands are synced to the required private-server guild:

```powershell
discordtalk-discord --sync-commands
discordtalk-discord --voice-debug
```

In Discord, join a permitted voice channel and run `/join`. Wait for its completed response before
invoking `/activate`; commands acknowledge Discord immediately, but voice-session initialization
may still take several seconds on first model load. The bot is connected but inactive after join.
Run `/voice-status` to confirm the connection, then use `/ask say hello to everyone` to test the typed
Ollama → Kokoro → Discord playback path. `/ask` works in every response mode and never uses the host
PC speaker. Run `/activate`, confirm the visible announcement and active receive loop in
`/voice-status`, then say “Avalin, introduce yourself.” Use `/status` to view queue/health counters,
`/stop` to cancel speech, and `/leave` to disconnect and clear the session. If you move to another
permitted channel, run `/join` again; the bot follows with listening inactive and clears the prior
channel's queued audio, playback, and conversation history. Run `/activate` again to attach a fresh
receive sink in the new channel.

To test two speakers, have both talk at nearly the same time and address Avalin in separate turns.
The per-user buffers remain isolated, while completed turns enter a bounded FIFO. When the FIFO is
full, the newest turn is dropped and a privacy-safe `turn_dropped` diagnostic is emitted.

## Troubleshooting

- Missing slash commands: rerun `--sync-commands` with the configured guild ID and confirm the bot
  invite included `applications.commands`.
- Join denied: confirm the caller is in voice and the configured guild ID is correct. If a strict
  channel allowlist is present, confirm the current voice-channel ID is included.
- No incoming audio: run `discordtalk-check --discord-only`, confirm PyNaCl, davey, and both Opus
  encoder/decoder checks, then inspect
  `/voice-status` and privacy-safe host logs from `discordtalk-discord --voice-debug`. The watchdog
  restarts a stopped receive sink while listening is active. A healthy encrypted receive path logs
  `dave_decryption_active` once per speaker before decoded PCM packet diagnostics appear.
- An isolated `opus_decode_error` drops only that packet. Three sequential failures reset the
  affected sender's decoder; persistent failures stop and recover the receive sink with bounded
  backoff. `/voice-status` exposes aggregate packet, drop, decoder-error, turn, and Silero-load
  counters without audio or transcript content.
- Repeated voice close `4006`: Discord defines this as “session no longer valid.” Stop duplicate bot
  processes, then restart one instance. DiscordTalk prevents new duplicate launches, delegates the
  fresh voice handshake to discord.py, and reattaches receive only after the new transport is ready.
  `/voice-status` should show `voice_client_instance_count=1`, `reconnect_owner=discord.py`, an
  increasing `voice_session_generation`, and a new `receive_sink_generation` after recovery.
- No reply: listening must be active and the default policy requires “Avalin” in the transcript.
- No voice: set `DISCORDTALK_TTS_ENABLED=true`; ensure Ollama and Kokoro work locally first.
- Silero is installed as `silero-vad==6.2.1`; its packaged model loads once per process. The first
  faster-whisper and Kokoro use may download their model resources.

The receive extension is alpha software. If a Discord protocol change breaks it, keep the rest of
the pipeline unchanged and replace only the isolated gateway adapter.

Private-server testing has confirmed join, incoming per-user packets, DAVE/Opus decode, Silero VAD,
and finalized speech turns. Full voice-to-voice and long-running reconnect stability still require
the private-server sequence above, followed by `/deactivate` and `/leave`.

Transcript text is absent from normal logs. `--debug-transcripts` temporarily includes it in private
host logs for ASR troubleshooting; never share those logs, and disable the flag after diagnosis.
