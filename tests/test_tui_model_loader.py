import threading
import time
from unittest import mock

import pytest

import dizel_core.config_manager as config_manager
from dizel_core.usage_manager import UsageManager
from inference.tui import app as app_module
from inference.tui.app import DizelCMDApp


class FakeTimer:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


class LoaderManager:
    def __init__(self, *, ready=False, checkpoint="", error=None):
        self.is_ready = ready
        self.is_generating = False
        self.checkpoint_path = checkpoint
        self.model_info = {"provider": "snapshot", "device": "cpu", "ctx_len": 2048}
        self.active_provider_slug = "local"
        self.active_api_model = ""
        self.effective_ctx_len = 2048
        self.error = error
        self.started = threading.Event()
        self.progress = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.load_calls = 0

    def load_model(self, checkpoint_path, device, on_progress):
        self.load_calls += 1
        self.started.set()
        on_progress("loading weights")
        self.progress.set()
        assert self.release.wait(5), "test did not release loader"
        self.finished.set()
        if self.error:
            raise RuntimeError(self.error)
        self.checkpoint_path = checkpoint_path
        self.is_ready = True

    def apply_profile(self, *args, **kwargs):
        pass

    def stop(self):
        pass


@pytest.fixture
def loader_app(tmp_path, monkeypatch):
    monkeypatch.setattr(config_manager, "_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config_manager, "SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.setattr(UsageManager, "load_state", lambda self: None)
    monkeypatch.setattr(UsageManager, "save_state", lambda self: None)
    monkeypatch.setattr(app_module, "_open_load_trace", lambda: None)
    monkeypatch.setattr(app_module, "_log_path", lambda name: str(tmp_path / name))
    manager = LoaderManager()
    app = DizelCMDApp(checkpoint="new.pt", preloaded=manager)
    timer = FakeTimer()
    app.refresh = lambda *args, **kwargs: None
    app._test_intervals = []
    app.set_interval = lambda interval, callback: (
        app._test_intervals.append((interval, callback)) or timer
    )
    app._log_system = mock.Mock()
    app._start_load_watchdog = lambda: setattr(app, "_load_watchdog_stop", threading.Event())
    return app, manager, timer


def drain_until_finished(app):
    for _ in range(200):
        app._poll_loader_events()
        if app._loader_events is None:
            return
        threading.Event().wait(0.01)
    raise AssertionError("loader events were not drained")


def test_background_loader_serializes_progress_and_refuses_second_load(loader_app):
    app, manager, timer = loader_app

    assert app._load_model_async("new.pt", "cpu") is True
    assert manager.started.wait(2)
    assert manager.progress.wait(2)
    assert app.generation_state == "LOADING"
    assert app._loader_events is not None
    assert (0.05, app._poll_loader_events) in app._test_intervals
    assert app._load_model_async("other.pt", "cpu") is False
    app._poll_loader_events()
    assert app._load_last == "loading weights"
    manager.release.set()
    drain_until_finished(app)

    assert manager.load_calls == 1
    assert app.generation_state == "IDLE"
    assert app._loader_events is None
    assert app._loader_timer is None
    assert app._load_watchdog_stop is None
    assert timer.stopped is True


def test_failed_load_restores_previous_checkpoint(loader_app):
    app, manager, timer = loader_app
    manager.is_ready = True
    manager.checkpoint_path = "old.pt"
    manager.error = "deterministic failure"

    assert app._load_model_async("broken.pt", "cpu") is True
    assert manager.started.wait(2)
    manager.release.set()
    drain_until_finished(app)

    assert app.generation_state == "IDLE"
    assert app._checkpoint == "old.pt"
    assert app.active_model == app_module.model_display_name("old.pt")
    assert manager.load_calls == 1
    assert timer.stopped is True


def test_watchdog_starts_named_thread_and_stops_on_cleanup(loader_app, monkeypatch):
    app, _, _ = loader_app
    threads = []

    class FakeThread:
        def __init__(self, *, target, daemon, name):
            self.target = target
            self.daemon = daemon
            self.name = name
            self.started = False
            threads.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(app_module.threading, "Thread", FakeThread)
    app._start_load_watchdog = DizelCMDApp._start_load_watchdog.__get__(
        app, DizelCMDApp
    )
    app._load_last_event_at = time.monotonic()
    app._start_load_watchdog()

    assert len(threads) == 1
    assert threads[0].name == "dizel-load-watchdog"
    assert threads[0].daemon is True
    assert threads[0].started is True
    stop = app._load_watchdog_stop
    app._stop_load_watchdog()
    assert stop.is_set()
    assert app._load_watchdog_stop is None


def test_auto_load_uses_existing_async_loader(loader_app, monkeypatch):
    app, _, _ = loader_app
    load = mock.Mock(return_value=True)
    monkeypatch.setattr(app, "_load_model_async", load)

    app._auto_load_model_impl()

    load.assert_called_once_with("new.pt", "cpu")
