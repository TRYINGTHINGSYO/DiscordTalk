"""DiscordTalk plugin system (extension points for tools, memory, automation)."""

from discordtalk.plugins.base import (
    Plugin,
    PluginManager,
    get_plugin,
    list_plugins,
    register_plugin,
)

__all__ = [
    "Plugin",
    "PluginManager",
    "get_plugin",
    "list_plugins",
    "register_plugin",
]
