# DiscordTalk privacy and consent

DiscordTalk's Discord voice path is opt-in for each connected session. Joining a channel does not
start transcription. A user in the same permitted voice channel must run `/activate`; by default
the bot posts a visible listening announcement and attaches the Discord receive sink. `/deactivate`
stops the sink, stops new processing, and clears all partial user audio buffers.

## Data lifecycle

- Bot, self, ignored-user, and inactive-session packets are rejected before any VAD or audio buffer
  sees them. When strict channel allowlisting is enabled, excluded-channel packets are also rejected
  before buffering.
- Each user has a separate in-memory PCM buffer. Finalized audio is cleared immediately after ASR,
  including failed or rejected turns.
- Transcripts are passed directly to the relevance policy and are never written to local files or
  included in normal operational logs. `DISCORD_TRANSCRIPT_MODE=smart` posts only meaningful Avalin
  interactions; `all` posts all meaningful finalized turns and `off` posts none. Messages go to the
  configured Discord text channel (or the `/join`/`/activate` channel) and follow Discord server
  retention. `DISCORD_POST_AI_RESPONSES=true` likewise posts one final Avalin reply. Disable both
  settings when Discord-side message retention is not desired.
- Recent user/assistant turns and relevance metadata live only in bounded in-memory structures for
  the current voice
  channel. `/clear-history`, a `/join` move, `/leave`, and process shutdown clear them.
- Kokoro PCM remains in memory, is serialized through one playback worker, and is cleared after
  playback or cancellation.
- The ignore list exists only for the current process. `/ignore-me` also discards any partial audio
  already buffered for that user; `/unignore-me` opts back in.

Host logs may contain event names, numeric user/guild/channel identifiers, queue depths, durations,
latencies, provider state, and exception type names. They must not contain bot tokens, transcript
text, prompts, generated replies, PCM, or secrets. Transcript debug logging is absent by default.

The explicit `--debug-transcripts` CLI flag is the sole exception: it temporarily adds ASR transcript
text to private host logs for diagnosis. It is off by default, never affects audio persistence, and
must not be used when logs could be shared.

DiscordTalk is not an audio recorder: it creates no audio files, transcript files, or database
rows. Optional transcript posting intentionally sends final transcript text to Discord as channel
messages. Server administrators should tell members whether that feature is enabled and comply
with the laws and Discord rules applicable to their community.
