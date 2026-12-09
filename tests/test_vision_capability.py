"""Vision capability comes from the provider when it can answer.

The paperclip is gated on `model_info.vision`. Before this, that flag was a regex
over the model name, so a vision model with an unfamiliar name was silently
blocked and a text model with a promising name was let through.
"""

from __future__ import annotations

import threading
import time
import unittest

from dizel_core import chat_manager, providers
from dizel_core.chat_manager import ChatManager
from dizel_core.providers import (
    OllamaProvider,
    probe_vision,
    resolve_vision,
    resolve_vision_state,
)


class _Response:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload


def _ollama(payload=None, status=200, error=None):
    """An OllamaProvider whose /api/show is stubbed."""
    provider = OllamaProvider("http://127.0.0.1:11434")

    def post(*_args, **_kwargs):
        if error is not None:
            raise error
        return _Response(payload, status)

    provider._session.post = post  # type: ignore[assignment]
    return provider


class ShowModelTests(unittest.TestCase):
    def test_reports_the_daemons_capabilities(self):
        provider = _ollama({"capabilities": ["completion", "vision"]})
        self.assertEqual(provider.show_model("llava"), ["completion", "vision"])

    def test_missing_capabilities_key_is_none(self):
        provider = _ollama({"model_info": {}})
        self.assertIsNone(provider.show_model("mystery"))

    def test_non_200_is_none(self):
        provider = _ollama({"capabilities": ["vision"]}, status=500)
        self.assertIsNone(provider.show_model("llava"))

    def test_unparseable_body_is_none(self):
        provider = OllamaProvider("http://127.0.0.1:11434")
        provider._session.post = lambda *a, **k: _Response(None)  # type: ignore[assignment]
        self.assertIsNone(provider.show_model("llava"))


class ProbeVisionTests(unittest.TestCase):
    def test_vision_wins_over_an_unfamiliar_name(self):
        # The regex has never heard of this model; the daemon has.
        provider = _ollama({"capabilities": ["completion", "vision"]})
        self.assertIs(probe_vision(provider, "some-custom-vlm"), True)

    def test_no_vision_wins_over_a_promising_name(self):
        # `llava` matches the regex, but this build cannot see.
        provider = _ollama({"capabilities": ["completion"]})
        self.assertIs(probe_vision(provider, "llava"), False)

    def test_connection_error_is_unknown_not_false(self):
        provider = _ollama(error=ConnectionError("daemon down"))
        self.assertIsNone(probe_vision(provider, "llava"))

    def test_provider_without_the_endpoint_is_unknown(self):
        self.assertIsNone(probe_vision(object(), "gpt-4o"))
        self.assertIsNone(probe_vision(None, "gpt-4o"))


class ResolveVisionTests(unittest.TestCase):
    def test_falls_back_to_the_name_heuristic(self):
        self.assertIs(resolve_vision("ollama", "llava", None), True)
        self.assertIs(resolve_vision("ollama", "qwen2.5:7b", None), False)

    def test_a_cached_answer_beats_the_heuristic(self):
        self.assertIs(resolve_vision("ollama", "llava", False), False)
        self.assertIs(resolve_vision("ollama", "qwen2.5:7b", True), True)


class ResolveVisionStateTests(unittest.TestCase):
    def test_confirmed_answer_wins(self):
        self.assertEqual(
            resolve_vision_state("custom", "unknown-model", cached=False),
            (False, "confirmed"),
        )
        self.assertEqual(
            resolve_vision_state("custom", "gpt-4o", cached=True),
            (True, "confirmed"),
        )

    def test_probing_keeps_heuristic_gate(self):
        self.assertEqual(
            resolve_vision_state("custom", "gpt-4o", probing=True),
            (True, "probing"),
        )

    def test_unknown_uses_heuristic(self):
        self.assertEqual(resolve_vision_state("custom", "gpt-4o"), (True, "heuristic"))
        self.assertEqual(resolve_vision_state("custom", "plain-model"), (False, "heuristic"))

    def test_compatibility_wrapper_remains_boolean(self):
        self.assertIs(resolve_vision("custom", "gpt-4o", cached=False), False)
        self.assertIs(resolve_vision("custom", "gpt-4o"), True)


def _bare_manager(model="gpt-4o"):
    manager = chat_manager.ChatManager.__new__(chat_manager.ChatManager)
    manager._provider_slug = "custom"
    manager._api_model = model
    manager._api_provider = object()
    manager._vision_flags = {}
    # model_info() reads the per-model metadata cache; a bare manager built
    # with __new__ must carry it or every probe path raises AttributeError.
    manager._model_meta = {}
    manager._vision_unknown = set()
    manager._vision_lock = threading.Lock()
    manager._vision_generation = 0
    manager._vision_inflight = None
    manager._vision_probe_seq = 0
    manager.VISION_PROBE_TIMEOUT = 0.05
    return manager


def _wait_for(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition did not become true")


def test_vision_probe_is_single_flight(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def probe(_provider, _model):
        calls.append(1)
        entered.set()
        release.wait(1)
        return {"vision": True}

    # The worker calls probe_model; probe_vision is one input to it now.
    monkeypatch.setattr(providers, "probe_model", probe)
    manager = _bare_manager()
    manager._start_vision_probe()
    manager._start_vision_probe()
    assert entered.wait(1)
    assert len(calls) == 1
    assert manager.model_info["vision_state"] == "probing"
    release.set()
    _wait_for(lambda: manager.model_info["vision_state"] == "confirmed")
    assert manager.model_info["vision"] is True
    manager._start_vision_probe()
    assert len(calls) == 1


def test_unknown_vision_answer_becomes_heuristic(monkeypatch):
    monkeypatch.setattr(providers, "probe_model", lambda _provider, _model: None)
    manager = _bare_manager()
    manager._start_vision_probe()
    _wait_for(lambda: manager.model_info["vision_state"] == "heuristic")
    assert manager.model_info["vision"] is True
    assert manager._vision_unknown == {("custom", "gpt-4o")}


def test_timed_out_vision_probe_falls_back_without_waiting_for_thread(monkeypatch):
    release = threading.Event()

    def probe(_provider, _model):
        release.wait(1)
        return {"vision": False}

    monkeypatch.setattr(providers, "probe_model", probe)
    manager = _bare_manager()
    started = time.monotonic()
    manager._start_vision_probe()
    assert time.monotonic() - started < 0.5
    _wait_for(lambda: manager.model_info["vision_state"] == "heuristic")
    assert manager.model_info["vision"] is True
    assert not release.is_set()
    release.set()


def test_stale_vision_completion_cannot_overwrite_new_model(monkeypatch):
    old_entered = threading.Event()
    old_release = threading.Event()

    def probe(_provider, model):
        if model == "gpt-4o":
            old_entered.set()
            old_release.wait(1)
            return {"vision": False}
        return {"vision": True}

    monkeypatch.setattr(providers, "probe_model", probe)
    manager = _bare_manager()
    manager._start_vision_probe()
    assert old_entered.wait(1)
    manager._api_model = "gpt-4.1"
    manager._vision_generation += 1
    manager._start_vision_probe()
    _wait_for(lambda: manager.model_info["vision_state"] == "confirmed")
    old_release.set()
    time.sleep(0.03)
    assert manager.model_info["vision"] is True
    assert manager._vision_flags[("custom", "gpt-4.1")] is True
    assert ("custom", "gpt-4o") not in manager._vision_flags


def test_local_provider_never_probes(monkeypatch):
    calls = []
    monkeypatch.setattr(
        providers, "probe_model", lambda provider, model: calls.append((provider, model))
    )
    manager = _bare_manager()
    manager._provider_slug = "local"
    manager._start_vision_probe()
    assert calls == []
    assert manager._vision_flags == {}


def test_ready_local_backend_reports_unsupported_vision(monkeypatch):
    class Backend:
        is_ready = True
        model_info = {"ctx_len": 4096}

    manager = _bare_manager()
    manager._provider_slug = "local"
    monkeypatch.setattr(manager, "_current_backend", lambda: Backend())
    assert manager.model_info == {
        "ctx_len": 4096,
        "vision": False,
        "vision_state": "unsupported",
    }


def test_status_reads_model_info_once(monkeypatch):
    from api.services.chat_service import ChatService

    class Manager:
        active_provider_slug = "custom"
        active_api_model = "gpt-4o"
        is_ready = True
        is_generating = False
        effective_ctx_len = 8192

        def __init__(self):
            self.reads = 0

        @property
        def model_info(self):
            self.reads += 1
            if self.reads == 1:
                return {"vision": True, "vision_state": "probing"}
            return {"vision": False, "vision_state": "confirmed"}

    manager = Manager()
    monkeypatch.setattr(ChatService, "get_manager", lambda: manager)
    monkeypatch.setattr(ChatService, "load_status", lambda: {"status": "idle"})
    status = ChatService.get_status()
    assert manager.reads == 1
    assert status["model_info"] == {
        "vision": True,
        "vision_state": "probing",
        "ctx_len": 8192,
        "ctx_assumed": True,
        "auto_output_tokens": 2048,
    }


if __name__ == "__main__":
    unittest.main()
