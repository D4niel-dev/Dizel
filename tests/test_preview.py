"""Live previews are workspace-scoped, loopback-only, and genuinely served."""

from __future__ import annotations

import os

import pytest

# Starts a real server / pty. A GitHub runner has no window server and the
# child outlives the test, which hung the job in "Run test suite" for over an
# hour. These run on a real machine: pytest tests/test_preview.py
pytestmark = pytest.mark.skipif(
    bool(os.environ.get("CI")),
    reason="starts real processes; run locally",
)

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi import HTTPException

from api.routes.agent import PreviewStart, get_preview, start_preview, stop_preview
from dizel_core import preview, tools


@pytest.fixture(autouse=True)
def _clean_previews():
    preview.reset()
    yield
    preview.reset()


def _get(url: str) -> tuple[int, str, dict[str, str]]:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.read().decode("utf-8"), dict(response.headers)


def test_suggestions_find_pages_and_project_commands(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Home</h1>", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.html").write_text("<h1>Guide</h1>", encoding="utf-8")
    (tmp_path / "404.html").write_text("<h1>Missing</h1>", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.html").write_text("no", encoding="utf-8")
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "hidden.html").write_text("no", encoding="utf-8")
    (tmp_path / "package.json").write_text(
        json.dumps({"scripts": {"dev": "vite", "build": "vite build", "test": "vitest"}}),
        encoding="utf-8",
    )

    result = preview.suggestions(str(tmp_path))

    paths = [row["path"] for row in result["files"]]
    assert paths[0] == "index.html"
    assert "docs/guide.html" in paths
    assert "404.html" not in paths
    assert all("node_modules" not in path and ".cache" not in path for path in paths)
    assert result["commands"][0] == {"name": "dev", "command": "npm run dev"}
    assert [row["name"] for row in result["commands"]][:2] == ["dev", "build"]


def test_static_preview_serves_the_page_and_assets(tmp_path):
    page = tmp_path / "index.html"
    page.write_text(
        '<link rel="stylesheet" href="style.css"><h1>Preview works</h1>',
        encoding="utf-8",
    )
    (tmp_path / "style.css").write_text("h1 { color: tomato; }", encoding="utf-8")

    state = preview.start_static(str(tmp_path))

    assert state["status"] == "ready"
    assert state["mode"] == "static"
    assert state["url"].startswith("http://127.0.0.1:")
    status, body, headers = _get(state["url"])
    assert status == 200
    assert "Preview works" in body
    assert headers.get("Cache-Control") == "no-store, max-age=0"
    assert headers.get("X-Content-Type-Options") == "nosniff"

    status, css, _ = _get(state["url"].rsplit("/", 1)[0] + "/style.css")
    assert status == 200
    assert "tomato" in css


def test_static_preview_can_open_one_page_and_hides_directory_listings(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Root</h1>", encoding="utf-8")
    (tmp_path / "gallery").mkdir()
    (tmp_path / "gallery" / "one.html").write_text("<h1>One</h1>", encoding="utf-8")

    state = preview.start_static(str(tmp_path), "gallery/one.html")
    assert state["target"] == "gallery/one.html"
    _, body, _ = _get(state["url"])
    assert "One" in body

    # A folder is never turned into a browsable index of the disk.
    with pytest.raises(urllib.error.HTTPError) as error:
        _get(state["url"].rsplit("/", 1)[0] + "/gallery/")
    assert error.value.code == 404


def test_static_preview_never_serves_hidden_files(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Root</h1>", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=secret", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]", encoding="utf-8")

    state = preview.start_static(str(tmp_path))
    base = state["url"].rsplit("/", 1)[0]
    for path in ("/.env", "/.git/config"):
        with pytest.raises(urllib.error.HTTPError) as error:
            _get(base + path)
        assert error.value.code == 404


def test_static_preview_refuses_targets_outside_the_workspace(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Root</h1>", encoding="utf-8")
    outside = tmp_path.parent / "outside.html"
    outside.write_text("<h1>Nope</h1>", encoding="utf-8")

    with pytest.raises(ValueError, match="inside the workspace"):
        preview.start_static(str(tmp_path), str(outside))
    assert preview.get(str(tmp_path)) is None


def test_stop_releases_the_static_preview(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Root</h1>", encoding="utf-8")
    state = preview.start_static(str(tmp_path))

    assert preview.stop(str(tmp_path)) is True
    assert preview.get(str(tmp_path)) is None
    with pytest.raises((urllib.error.URLError, ConnectionError, OSError)):
        _get(state["url"])


def _server_script(tmp_path: Path) -> Path:
    script = tmp_path / "serve.py"
    script.write_text(
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.send_header(\"Content-Type\", \"text/plain; charset=utf-8\")\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b\"command preview ready\")\n"
        "    def log_message(self, *args):\n"
        "        pass\n"
        "server = HTTPServer((\"127.0.0.1\", 0), H)\n"
        "print(f\"Serving http://127.0.0.1:{server.server_port}/\", flush=True)\n"
        "server.serve_forever()\n",
        encoding="utf-8",
    )
    return script


def _wait_ready(workspace: str, seconds: float = 20.0) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state = preview.get(workspace)
        if state and state["status"] in ("ready", "failed"):
            return state
        time.sleep(0.1)
    raise AssertionError("preview did not settle")


def test_command_preview_stays_up_until_stopped(tmp_path):
    script = _server_script(tmp_path)
    command = "& " + subprocess.list2cmdline([sys.executable, "-u", str(script)])

    started = preview.start_command(str(tmp_path), command, timeout=20)
    assert started["status"] == "starting"
    state = _wait_ready(str(tmp_path))
    assert state["status"] == "ready", state
    assert state["mode"] == "command"
    assert state["url"].startswith("http://127.0.0.1:")

    _, body, _ = _get(state["url"])
    assert body == "command preview ready"
    assert "Serving" in state["output"]

    assert preview.stop(str(tmp_path)) is True
    assert preview.get(str(tmp_path)) is None


def test_command_preview_reports_a_command_that_exits(tmp_path):
    command = "& " + subprocess.list2cmdline(
        [sys.executable, "-c", "print('no server here', flush=True)"]
    )
    preview.start_command(str(tmp_path), command, timeout=8)

    state = _wait_ready(str(tmp_path))
    assert state["status"] == "failed"
    assert "exited" in state["error"].lower()
    assert "no server here" in state["output"]


def test_preview_tool_serves_static_without_approval(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Tool preview</h1>", encoding="utf-8")
    tools.set_project_root(str(tmp_path))
    try:
        result = tools._preview(target="index.html")
    finally:
        tools.clear_project_root()

    assert "[preview] Live at http://127.0.0.1:" in result
    assert "index.html" in result
    assert preview.get(str(tmp_path))["status"] == "ready"


def test_preview_tool_asks_before_a_command(tmp_path):
    tools.set_project_root(str(tmp_path))
    seen = []
    try:
        result = tools._preview(
            command="echo should-not-run",
            approve=lambda change: seen.append(change) or False,
        )
    finally:
        tools.clear_project_root()

    assert result == "[preview] Preview cancelled."
    assert len(seen) == 1
    assert seen[0].tool == "preview"
    assert seen[0].source == "preview"
    assert seen[0].command == "echo should-not-run"
    assert preview.get(str(tmp_path)) is None


def test_preview_routes_start_serve_and_stop(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Route preview</h1>", encoding="utf-8")

    started = start_preview(PreviewStart(workspace=str(tmp_path), target="index.html"))
    state = started["preview"]
    assert state["status"] == "ready"
    assert get_preview(str(tmp_path))["preview"]["id"] == state["id"]
    _, body, _ = _get(state["url"])
    assert "Route preview" in body

    assert stop_preview(PreviewStart(workspace=str(tmp_path)))["stopped"] is True
    assert get_preview(str(tmp_path))["preview"] is None

    with pytest.raises(HTTPException) as error:
        start_preview(PreviewStart(workspace=str(tmp_path), target="missing.html"))
    assert error.value.status_code == 400

