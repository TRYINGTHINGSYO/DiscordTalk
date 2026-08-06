"""Tests for the DiscordTalk plugin registry."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from discordtalk.plugins import Plugin, PluginManager, get_plugin, list_plugins, register_plugin
from discordtalk.plugins import base as plugin_base


class _EchoPlugin(Plugin):
    name = "echo_test"

    async def run(self, **kwargs: Any) -> Any:
        return kwargs.get("text", "")


@pytest.fixture(autouse=True)
def _clean_registry():
    plugin_base._REGISTRY.clear()
    yield
    plugin_base._REGISTRY.clear()


def test_register_and_run_plugin() -> None:
    register_plugin("echo_test", _EchoPlugin)
    assert "echo_test" in list_plugins()
    plugin = get_plugin("echo_test")
    assert asyncio.run(plugin.run(text="hi")) == "hi"


def test_plugin_manager_load_unload() -> None:
    register_plugin("echo_test", _EchoPlugin)
    manager = PluginManager()

    async def _exercise() -> None:
        loaded = await manager.load("echo_test")
        assert manager.get("echo_test") is loaded
        await manager.unload("echo_test")
        assert manager.get("echo_test") is None

    asyncio.run(_exercise())


def test_unknown_plugin_raises() -> None:
    with pytest.raises(KeyError):
        get_plugin("missing")
