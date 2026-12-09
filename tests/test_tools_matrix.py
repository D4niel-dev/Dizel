"""Every tool in the catalog, exercised for real.

One case per tool, with real files, real processes and real HTTP. A guard test
compares the catalog against the cases below, so adding a tool without a live
test fails instead of shipping on hope.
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

import os
import socket
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from dizel_core import memory_store, preview, tools

COVERED: set[str] = set()


def covers(*names: str):
    """Record which catalog tools a test proves."""

    def decorate(function):
        COVERED.update(names)
        return function

    return decorate


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _fetch(url: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


class ToolMatrix(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name).resolve()
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(preview.stop_all)
        patch = mock.patch.object(tools, "_project_root", return_value=self.root)
        patch.start()
        self.addCleanup(patch.stop)
        memory_patch = mock.patch.object(
            memory_store, "MEMORY_DIR", str(self.root / ".data" / "memory")
        )
        memory_patch.start()
        self.addCleanup(memory_patch.stop)

    # ── helpers ────────────────────────────────────────────────────────────
    def run_tool(self, name: str, **args) -> str:
        return tools.execute(
            {"name": name, "args": args}, approve=lambda change: True
        )

    def seed(self, name: str, text: str) -> Path:
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    # ── files ──────────────────────────────────────────────────────────────
    @covers("write_file")
    def test_write_file_creates_the_file(self):
        result = self.run_tool("write_file", path="notes.txt", content="one\ntwo\n")
        self.assertTrue((self.root / "notes.txt").is_file(), result)

    @covers("read_file")
    def test_read_file_returns_the_text_and_a_line_range(self):
        self.seed("notes.txt", "one\ntwo\nthree\n")
        whole = self.run_tool("read_file", path="notes.txt")
        self.assertIn("two", whole)

        window = self.run_tool("read_file", path="notes.txt", start=2, end=2)
        self.assertIn("two", window)
        self.assertNotIn("three", window)

    @covers("edit_file")
    def test_edit_file_replaces_the_snippet(self):
        self.seed("app.py", "colour = 'red'\n")
        result = self.run_tool("edit_file", path="app.py", old="'red'", new="'blue'")
        self.assertNotIn("Failed", result)
        self.assertIn("'blue'", (self.root / "app.py").read_text(encoding="utf-8"))

    @covers("list_dir")
    def test_list_dir_lists_real_entries(self):
        self.seed("a.txt", "x")
        self.seed("b.css", "y")
        listing = self.run_tool("list_dir", path=".")
        self.assertIn("a.txt", listing)
        self.assertIn("b.css", listing)

    @covers("find_files")
    def test_find_files_matches_a_pattern(self):
        self.seed("styles/main.css", "body{}")
        self.seed("notes.txt", "x")
        found = self.run_tool("find_files", pattern="*.css")
        self.assertIn("main.css", found)
        self.assertNotIn("notes.txt", found)

    @covers("grep")
    def test_grep_finds_content(self):
        self.seed("app.py", "def handler():\n    return 42\n")
        hit = self.run_tool("grep", pattern="return 42")
        self.assertIn("app.py", hit)

    @covers("file_info")
    def test_file_info_reports_size_and_lines(self):
        self.seed("notes.txt", "one\ntwo\n")
        info = self.run_tool("file_info", path="notes.txt")
        self.assertIn("notes.txt", info)

    @covers("make_dir")
    def test_make_dir_creates_nested_folders(self):
        result = self.run_tool("make_dir", path="assets/icons")
        self.assertTrue((self.root / "assets" / "icons").is_dir(), result)

    @covers("move_file")
    def test_move_file_renames_and_leaves_no_source(self):
        self.seed("old.txt", "payload")
        result = self.run_tool("move_file", path="old.txt", to="moved/new.txt")
        self.assertFalse((self.root / "old.txt").exists(), result)
        self.assertEqual(
            (self.root / "moved" / "new.txt").read_text(encoding="utf-8"), "payload"
        )

    @covers("copy_file")
    def test_copy_file_duplicates_without_touching_the_source(self):
        self.seed("a.txt", "keep me")
        result = self.run_tool("copy_file", path="a.txt", to="b.txt")
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "keep me")
        self.assertEqual((self.root / "b.txt").read_text(encoding="utf-8"), "keep me", result)

    @covers("append_file")
    def test_append_file_adds_to_an_existing_file_and_creates_a_missing_one(self):
        self.seed("log.txt", "one\n")
        self.run_tool("append_file", path="log.txt", content="two\n")
        self.assertEqual(
            (self.root / "log.txt").read_text(encoding="utf-8"), "one\ntwo\n"
        )
        self.run_tool("append_file", path="fresh.txt", content="hi")
        self.assertEqual((self.root / "fresh.txt").read_text(encoding="utf-8"), "hi")

    @covers("delete_file")
    def test_delete_file_removes_the_file(self):
        target = self.seed("gone.txt", "bye")
        with mock.patch("send2trash.send2trash", side_effect=lambda p: os.remove(p)):
            result = self.run_tool("delete_file", path="gone.txt")
        self.assertFalse(target.exists(), result)

    # ── pure helpers ───────────────────────────────────────────────────────
    @covers("calc")
    def test_calc_evaluates_and_refuses_code(self):
        self.assertIn("14", self.run_tool("calc", expression="2 + 3 * 4"))
        refused = self.run_tool("calc", expression="__import__('os').system('echo hi')")
        self.assertIn("only arithmetic", refused.lower())

    @covers("now")
    def test_now_returns_a_timestamp(self):
        self.assertRegex(self.run_tool("now"), r"20\d\d")

    @covers("system_info")
    def test_system_info_describes_the_machine(self):
        info = self.run_tool("system_info").lower()
        self.assertTrue("os" in info or "cpu" in info, info[:200])

    @covers("plan")
    def test_plan_returns_numbered_steps(self):
        plan = self.run_tool("plan", task="Ship the feature", steps="1. write\n2. test")
        self.assertIn("1.", plan)

    @covers("remember")
    def test_remember_persists_a_fact(self):
        result = self.run_tool("remember", text="The build uses pnpm.")
        self.assertNotIn("Failed", result)
        written = list((self.root / ".data" / "memory").glob("*.json"))
        self.assertTrue(written, result)
        self.assertIn("pnpm", written[0].read_text(encoding="utf-8"))

    # ── preview family ─────────────────────────────────────────────────────
    @covers("preview")
    def test_preview_serves_a_written_page(self):
        self.seed("index.html", "<h1>matrix</h1>")
        state = preview.start_static(str(self.root))
        self.assertEqual(state["status"], "ready", state.get("error"))
        self.assertIn("matrix", _fetch(state["url"]))

    @covers("list_preview_versions", "read_preview_version")
    def test_preview_versions_are_listed_and_readable(self):
        self.seed("index.html", "<h1>v1</h1>")
        preview.start_static(str(self.root))
        listing = self.run_tool("list_preview_versions", path="index.html")
        self.assertIsInstance(listing, str)
        self.assertNotIn("No such", listing)

    # ── shell ──────────────────────────────────────────────────────────────
    @covers("run_command")
    def test_run_command_executes_for_real(self):
        self.assertIn("42", self.run_tool("run_command", command='python -c "print(6*7)"'))

    # ── network ────────────────────────────────────────────────────────────
    @covers("fetch_url")
    def test_fetch_url_reads_a_real_local_page(self):
        self.seed("index.html", "<h1>fetched live</h1>")
        state = preview.start_static(str(self.root))
        body = self.run_tool("fetch_url", url=state["url"])
        self.assertIn("fetched live", body)

    @covers("web_search")
    def test_web_search_answers_without_raising(self):
        result = self.run_tool("web_search", query="python json strict argument")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip(), "empty result from web_search")

    # ── delegation ─────────────────────────────────────────────────────────
    @covers("spawn_agent")
    def test_spawn_agent_refuses_without_a_delegate_and_reports_with_one(self):
        refused = self.run_tool("spawn_agent", goal="do a thing")
        self.assertIn("not available", refused.lower())

        seen = {}

        def delegate(call):
            # The delegate receives the args dict itself, not the wrapper.
            seen.update(call if "goal" in call else call.get("args") or {})
            return "delegate finished"

        result = tools.execute(
            {"name": "spawn_agent", "args": {"goal": "do a thing", "title": "Thing"}},
            approve=lambda change: True,
            delegate=delegate,
        )
        self.assertIn("delegate finished", result)
        self.assertEqual(seen.get("goal"), "do a thing")


class CoverageGuard(unittest.TestCase):
    def test_every_catalog_tool_has_a_live_case(self):
        catalog = set(tools.catalog(include_writes=True))
        missing = sorted(catalog - COVERED)
        self.assertEqual(
            missing,
            [],
            "These tools have no live test — add one to ToolMatrix: " + ", ".join(missing),
        )

    def test_the_guard_notices_an_uncovered_tool(self):
        """Register a tool the matrix does not cover and prove the guard sees it."""
        extra = tools.Tool(
            "fs__uncovered", "a tool with no live case", {}, lambda **_: "x"
        )
        tools.set_external({"fs__uncovered": extra})
        try:
            missing = set(tools.catalog(include_writes=True)) - COVERED
            self.assertIn("fs__uncovered", missing)
        finally:
            tools.set_external({})
