"""Tools exercised for real: real files, real processes, real HTTP.

The unit tests around these tools use fakes, which is why a server command
could burn a 30s timeout in the Agent and leave the port held without any test
noticing. These tests start actual processes and fetch actual URLs.
"""

from __future__ import annotations

import os

import pytest

# These tests start real servers and terminal sessions. They are the point of
# the file locally, but a GitHub runner has no window server and the spawned
# shells outlive the test: the job sat in "Run test suite" for over an hour on
# 2026-12-09. Skip them in CI and keep them for a real machine.
pytestmark = pytest.mark.skipif(
    bool(os.environ.get("CI")),
    reason="starts real processes; run locally: pytest tests/test_tools_live.py",
)

import socket
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from dizel_core import preview, tools


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _fetch(url: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


class LiveToolTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name).resolve()
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(preview.stop_all)
        patch = mock.patch.object(tools, "_project_root", return_value=self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def _write(self, name: str, text: str):
        result = tools.execute(
            {"name": "write_file", "args": {"path": name, "content": text}},
            approve=lambda change: True,
        )
        target = self.root / name
        self.assertTrue(target.is_file(), result)
        return target

    # ── Files ───────────────────────────────────────────────────────────────
    def test_write_file_creates_a_real_file(self):
        target = self._write("index.html", "<h1>live</h1>")
        self.assertTrue(target.is_file())
        self.assertEqual(target.read_text(encoding="utf-8"), "<h1>live</h1>")

    # ── Static preview ──────────────────────────────────────────────────────
    def test_static_preview_serves_the_written_page(self):
        self._write("index.html", "<h1>hello from the test</h1>")

        state = preview.start_static(str(self.root))
        self.assertEqual(state["status"], "ready", state.get("error"))
        body = _fetch(state["url"])
        self.assertIn("hello from the test", body)

    # ── Command preview ─────────────────────────────────────────────────────
    def test_command_preview_keeps_a_server_alive_and_reachable(self):
        self._write("index.html", "<h1>served by a command</h1>")
        port = _free_port()

        state = preview.start_command(
            str(self.root), f"python -m http.server {port}", timeout=25
        )
        deadline = time.time() + 25
        while time.time() < deadline:
            state = preview.get(str(self.root)) or state
            if state.get("status") in ("ready", "failed"):
                break
            time.sleep(0.3)

        self.assertEqual(state["status"], "ready", state.get("error"))
        self.assertIn("served by a command", _fetch(state["url"]))

    def test_preview_failure_reports_the_command_output(self):
        state = preview.start_command(
            str(self.root),
            'python -c "import sys; sys.stderr.write(\'boom: missing module\\n\'); sys.exit(1)"',
            timeout=15,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            state = preview.get(str(self.root)) or state
            if state.get("status") in ("failed", "ready"):
                break
            time.sleep(0.25)

        self.assertEqual(state["status"], "failed")
        self.assertIn("exit 1", state["error"])
        self.assertIn("boom: missing module", state["error"])

    # ── run_command ─────────────────────────────────────────────────────────
    def test_run_command_runs_a_one_shot_command(self):
        result = tools.execute(
            {"name": "run_command", "args": {"command": 'python -c "print(6*7)"'}},
            approve=lambda change: True,
        )
        self.assertIn("42", result)

    def test_run_command_refuses_a_server_instead_of_burning_the_timeout(self):
        started = time.perf_counter()
        result = tools.execute(
            {
                "name": "run_command",
                "args": {"command": "python -m http.server 8000", "timeout": 30},
            },
            approve=lambda change: True,
        )
        elapsed = time.perf_counter() - started

        self.assertIn("preview", result.lower())
        self.assertIn("server", result.lower())
        self.assertNotIn("Timed out", result)
        # The whole point: no 30s wait, no half-dead process holding the port.
        self.assertLess(elapsed, 5.0)

    def test_build_commands_are_not_mistaken_for_servers(self):
        for command in ("npm run build", "vite build", "python -m pytest"):
            self.assertEqual(tools._server_command_hint(command), "", command)
        for command in ("npm run dev", "vite", "python -m http.server 8000", "uvicorn app:api"):
            self.assertIn("preview", tools._server_command_hint(command), command)
