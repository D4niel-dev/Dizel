"""Loading a checkpoint must make the local model the one answering.

The bug this guards: `load_model` loaded local weights but left
`api_router.provider` on Ollama, so the model chip kept saying Ollama while a
local file was selected. The picker compensated; any other caller did not.
"""

from __future__ import annotations

import json
import os
import time
from unittest import mock

import pytest

from api.services import chat_service
from dizel_core.config_manager import ConfigManager


class FakeManager:
    active_provider_slug = "ollama"

    def __init__(self):
        self.reloads = 0
        self.loaded = []

    def reload_provider(self):
        self.reloads += 1
        self.active_provider_slug = "local"

    def load_model(self, path, device=None, on_progress=None):
        self.loaded.append(path)
        if on_progress:
            on_progress("built")


@pytest.fixture()
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DIZEL_CONFIG_DIR", str(tmp_path))
    (tmp_path / "settings.json").write_text(
        json.dumps({"api_router": {"provider": "ollama", "model": "lfm3-omni:latest"}}),
        encoding="utf-8",
    )
    return tmp_path


def test_loading_a_checkpoint_switches_the_provider_to_local(config_dir, monkeypatch):
    manager = FakeManager()
    monkeypatch.setattr(
        chat_service.ChatService, "get_manager", classmethod(lambda cls: manager)
    )

    chat_service.ChatService.start_load("checkpoints/Dizel-1.5-SFT.gguf")
    for _ in range(50):
        if manager.loaded:
            break
        time.sleep(0.02)

    router = ConfigManager.load()["api_router"]
    assert router["provider"] == "local"
    assert router["model"] == ""
    assert manager.reloads == 1
    assert manager.loaded == ["checkpoints/Dizel-1.5-SFT.gguf"]
