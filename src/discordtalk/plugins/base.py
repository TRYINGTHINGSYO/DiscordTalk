"""Minimal plugin interface and registry for DiscordTalk extensions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class Plugin(ABC):
    """Base class for DiscordTalk plugins (memory, tools, automation, …)."""

    name: str = "plugin"

    async def setup(self, app: Any = None) -> None:
        """Called once when the plugin is loaded into an application."""

    async def teardown(self) -> None:
        """Called when the plugin is unloaded."""

    @abstractmethod
    async def run(self, **kwargs: Any) -> Any:
        """Execute the plugin's primary action."""


PluginFactory = Callable[[], Plugin]
_REGISTRY: dict[str, PluginFactory] = {}


def register_plugin(name: str, factory: PluginFactory) -> None:
    _REGISTRY[name] = factory


def get_plugin(name: str) -> Plugin:
    try:
        factory = _REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY)) or "(none registered)"
        raise KeyError(f"Unknown plugin '{name}'. Known: {known}") from exc
    return factory()


def list_plugins() -> list[str]:
    return sorted(_REGISTRY)


class PluginManager:
    """Loads and runs registered plugins. No plugins ship by default yet."""

    def __init__(self) -> None:
        self._loaded: dict[str, Plugin] = {}

    async def load(self, name: str, app: Any = None) -> Plugin:
        plugin = get_plugin(name)
        await plugin.setup(app)
        self._loaded[name] = plugin
        return plugin

    async def unload(self, name: str) -> None:
        plugin = self._loaded.pop(name, None)
        if plugin is not None:
            await plugin.teardown()

    async def unload_all(self) -> None:
        for name in list(self._loaded):
            await self.unload(name)

    def get(self, name: str) -> Plugin | None:
        return self._loaded.get(name)
