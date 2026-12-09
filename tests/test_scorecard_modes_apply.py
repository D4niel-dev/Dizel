"""A mode scorecard must actually send that mode's settings.

Recording "planning" on a card while sending the neutral prompt made every mode
measure the same thing — the cards looked different only because they ran
different cases. These tests read the request the model received.
"""

from __future__ import annotations

import os
import time

import pytest

from api.services.chat_service import ChatService
from api.services.scorecard_service import ScorecardService
from dizel_core import scorecards
from evaluation import suite


class CapturingManager:
    """Stands in for ChatManager and records the evaluation request."""

    is_ready = True
    is_generating = False
    active_provider_slug = "local"
    active_api_model = ""
    system_prompt = "base prompt"
    mode_prompt = ""
    _active_model = "Dizel"
    _active_profile = None
    _active_mode = ""
    _active_thinking_effort = ""

    def __init__(self, checkpoint):
        self.checkpoint_path = checkpoint
        self.requests = []

    def get_history(self):
        return []

    def load_history(self, history):
        pass

    def send_message(self, prompt, attachments, on_token, on_done, on_error, **kwargs):
        self.requests.append(kwargs.get("eval_overrides") or {})
        on_done("ok")


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DIZEL_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(scorecards, "SCORECARDS_DIR", str(tmp_path / "scorecards"))
    return tmp_path


def _run(monkeypatch, tmp_path, mode):
    checkpoint = tmp_path / "Dizel-1.5-SFT.gguf"
    checkpoint.write_bytes(b"weights")
    manager = CapturingManager(str(checkpoint))
    monkeypatch.setattr(
        ChatService, "get_manager", classmethod(lambda cls: manager)
    )
    ScorecardService.reset()
    started = ScorecardService.start(mode=mode)
    assert started["started"], started
    for _ in range(400):
        state = ScorecardService.state()
        if not state["running"]:
            break
        time.sleep(0.02)
    assert state["error"] is None, state["error"]
    card = scorecards.load(scorecards.variant_key(str(checkpoint), mode))
    return manager, card


@pytest.mark.parametrize("mode", sorted(suite.MODE_PROFILES))
def test_each_mode_sends_its_own_profile(mode, monkeypatch, data_dir):
    manager, card = _run(monkeypatch, data_dir, mode)

    assert manager.requests, "no generation request was made"
    sent = manager.requests[0]
    prompt = sent["system_prompt"]

    # The neutral protocol line is still there; the mode clause rides with it.
    assert "You are a helpful assistant" in prompt

    cfg = suite.MODE_PROFILES[mode]
    if mode == "fast":
        assert "Mode: Fast" in prompt
    elif mode == "turbo":
        assert "Turbo" in prompt
    elif mode == "ultrafast":
        assert "Ultrafast" in prompt
    elif mode == "coding":
        assert "Coding" in prompt
    elif mode == "planning":
        assert "Planning" in prompt
    elif mode == "thinking-deep":
        assert "Thinking" in prompt

    # The card records exactly what was sent.
    assert card["eval_settings"]["mode"] == cfg["mode"]
    assert card["eval_settings"]["effort"] == cfg["effort"]
    assert card["eval_settings"]["system_prompt"] == prompt
    assert card["eval_settings"]["max_tokens"] == sent["max_tokens"]


def test_modes_do_not_all_send_the_same_prompt(monkeypatch, data_dir):
    prompts = {}
    for mode in ("fast", "coding", "planning", "thinking-deep"):
        manager, _card = _run(monkeypatch, data_dir, mode)
        prompts[mode] = manager.requests[0]["system_prompt"]

    assert len(set(prompts.values())) == len(prompts), prompts


def test_ultrafast_spends_a_larger_reply_budget_than_fast(monkeypatch, data_dir):
    fast_manager, _ = _run(monkeypatch, data_dir, "fast")
    ultra_manager, _ = _run(monkeypatch, data_dir, "ultrafast")

    fast_budget = fast_manager.requests[0]["max_tokens"]
    ultra_budget = ultra_manager.requests[0]["max_tokens"]
    assert ultra_budget > fast_budget


def test_thinking_deep_asks_for_more_reasoning_than_coding(monkeypatch, data_dir):
    deep_manager, _ = _run(monkeypatch, data_dir, "thinking-deep")
    coding_manager, _ = _run(monkeypatch, data_dir, "coding")

    deep_prompt = deep_manager.requests[0]["system_prompt"]
    coding_prompt = coding_manager.requests[0]["system_prompt"]
    assert "decompose" in deep_prompt.lower() or "think" in deep_prompt.lower()
    assert deep_prompt != coding_prompt
