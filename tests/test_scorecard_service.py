"""The in-app scorecard job: runs the core suite on the loaded model only."""

from __future__ import annotations

import threading
import time

import pytest

from api.services.scorecard_service import (
    EVAL_MAX_TOKENS,
    EVAL_SAMPLING,
    EVAL_SYSTEM_PROMPT,
    ScorecardService,
)
from dizel_core import scorecards


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(scorecards, "SCORECARDS_DIR", str(tmp_path / "scorecards"))
    ScorecardService.reset()
    yield
    ScorecardService.reset()


def checkpoint(tmp_path):
    path = tmp_path / "Dizel-1.5-SFT.gguf"
    path.write_bytes(b"weights")
    return str(path)


class FakeManager:
    is_ready = True
    is_generating = False
    active_provider_slug = "local"
    system_prompt = "keep me"

    def __init__(self, path):
        self.checkpoint_path = path
        self.history = [{"role": "user", "content": "keep"}]
        self.eval_calls = []

    def get_history(self):
        return list(self.history)

    def load_history(self, messages):
        self.history = list(messages)

    def send_message(
        self, user_text, attachments, on_token, on_done, on_error, *args, **kwargs
    ):
        if kwargs.get("eval_overrides") is not None:
            self.eval_calls.append(kwargs["eval_overrides"])
        on_token("ok")
        on_done("ok")


class SlowManager(FakeManager):
    def send_message(
        self, user_text, attachments, on_token, on_done, on_error, *args, **kwargs
    ):
        def worker():
            time.sleep(0.05)
            on_done("ok")

        threading.Thread(target=worker, daemon=True).start()


def run_to_completion(timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = ScorecardService.state()
        if not state["running"]:
            return state
        time.sleep(0.02)
    raise AssertionError("scorecard run did not finish")


def test_run_scores_the_loaded_model_and_keeps_chat_untouched(tmp_path, monkeypatch):
    from api.services.chat_service import ChatService

    manager = FakeManager(checkpoint(tmp_path))
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))

    started = ScorecardService.start()
    assert started["started"] is True
    # One local model cannot answer two prompts at once.
    assert started["workers"] == 1
    state = run_to_completion()

    assert state["error"] is None
    assert state["done"] == state["total"] > 15
    assert state["scorecard"]["total"] == state["total"]
    assert scorecards.load(manager.checkpoint_path) is not None
    assert manager.history == [{"role": "user", "content": "keep"}]
    assert manager.system_prompt == "keep me"


def test_local_cases_use_the_pinned_protocol(tmp_path, monkeypatch):
    """Every case runs with the same prompt, sampling, and no transcript."""
    from api.services.chat_service import ChatService

    manager = FakeManager(checkpoint(tmp_path))
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))

    assert ScorecardService.start()["started"] is True
    state = run_to_completion()
    assert state["error"] is None

    assert len(manager.eval_calls) == state["total"]
    first = manager.eval_calls[0]
    assert first["system_prompt"] == EVAL_SYSTEM_PROMPT
    assert first["sampling"] == EVAL_SAMPLING
    assert first["max_tokens"] == EVAL_MAX_TOKENS

    card = scorecards.load(manager.checkpoint_path)
    assert card["suite_version"] == 4
    assert card["eval_settings"]["protocol"] == "core-v4"
    assert card["eval_settings"]["temperature"] == 0.2
    # Outputs are stored so a failing case can be inspected.
    assert card["cases"]
    assert card["cases"][0]["actual"] == "ok"
    # Scoring never writes to (or clears) the user's transcript.
    assert manager.history == [{"role": "user", "content": "keep"}]


def test_provider_models_are_scored_under_a_provider_key(tmp_path, monkeypatch):
    from api.services.chat_service import ChatService

    manager = FakeManager(checkpoint(tmp_path))
    manager.active_provider_slug = "openai"
    manager.active_api_model = "gpt-4o"
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))
    # Keep the test offline: the real handler would call the API 161 times.
    monkeypatch.setattr(
        ScorecardService,
        "_provider_handler",
        lambda slug, model, mode="", overrides=None: (
            lambda prompt: f"answer for {prompt}"
        ),
    )

    result = ScorecardService.start(workers=8)

    assert result["started"] is True
    assert result["workers"] == 8
    key = scorecards.provider_key("openai", "gpt-4o")
    assert result["target"] == key
    state = run_to_completion()
    assert state["error"] is None
    assert scorecards.load(key) is not None
    assert state["scorecard"]["total"] == state["total"]


def test_provider_without_a_model_is_refused(tmp_path, monkeypatch):
    from api.services.chat_service import ChatService

    manager = FakeManager(checkpoint(tmp_path))
    manager.active_provider_slug = "openai"
    manager.active_api_model = ""
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))

    result = ScorecardService.start()

    assert result["started"] is False
    assert "model" in result["error"].lower()


def test_missing_checkpoint_is_refused(monkeypatch):
    from api.services.chat_service import ChatService

    manager = FakeManager("")
    manager.checkpoint_path = ""
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))

    result = ScorecardService.start()

    assert result["started"] is False
    assert "checkpoint" in result["error"].lower()


def test_generating_manager_is_refused(tmp_path, monkeypatch):
    from api.services.chat_service import ChatService

    manager = FakeManager(checkpoint(tmp_path))
    manager.is_generating = True
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))

    result = ScorecardService.start()

    assert result["started"] is False
    assert "generat" in result["error"].lower()


def test_second_start_is_refused(tmp_path, monkeypatch):
    from api.services.chat_service import ChatService

    manager = SlowManager(checkpoint(tmp_path))
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))

    assert ScorecardService.start()["started"] is True
    second = ScorecardService.start()
    assert second["started"] is False
    assert "already" in second["error"].lower()

    run_to_completion()


def test_unknown_mode_is_refused(tmp_path, monkeypatch):
    from api.services.chat_service import ChatService

    manager = FakeManager(checkpoint(tmp_path))
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))

    result = ScorecardService.start(mode="not-a-mode")

    assert result["started"] is False
    assert "unknown evaluation mode" in result["error"].lower()


def test_mode_run_keeps_its_own_card_and_profile(tmp_path, monkeypatch):
    from api.services.chat_service import ChatService

    manager = FakeManager(checkpoint(tmp_path))
    monkeypatch.setattr(ChatService, "get_manager", classmethod(lambda cls: manager))
    monkeypatch.setattr(
        ScorecardService,
        "_provider_handler",
        lambda slug, model, mode="": (lambda prompt: f"answer for {prompt}"),
    )

    result = ScorecardService.start(mode="thinking-deep")
    assert result["started"] is True
    state = run_to_completion()
    assert state["error"] is None
    assert state["total"] == 6

    key = scorecards.variant_key(manager.checkpoint_path, "thinking-deep")
    card = scorecards.load(key)
    assert card is not None
    assert card["suite"] == "mode-thinking-deep"
    assert card["eval_settings"]["effort"] == "deep"
    assert scorecards.load(manager.checkpoint_path) is None
