"""Live TUI sub-agent delegation, rendered through the real transcript widgets."""

from __future__ import annotations

import asyncio
import copy
import unittest
from unittest import mock

from dizel_core.config_manager import ConfigManager
from dizel_core.usage_manager import UsageManager
from inference.tui.app import DizelCMDApp
from inference.tui.panels.workspace import WorkspacePanel
from inference.tui.rendering.subagent_block import SubagentLine


def _defaults():
    return copy.deepcopy(ConfigManager._DEFAULTS)


class FakeChild:
    def __init__(self) -> None:
        self.seen: dict = {}
        self.session = 0
        self.stopped = False

    def new_session(self) -> None:
        self.session += 1

    def send_with_tools(self, **kwargs) -> None:
        self.seen = kwargs
        kwargs["on_tool_start"]({"tool": "read_file", "detail": "read_file · app.py"})
        kwargs["on_done"]("The redirect drops the return path in the guard.")

    def stop_generation(self) -> None:
        self.stopped = True


class TuiSubagentTests(unittest.TestCase):
    def setUp(self):
        self._patches = [
            mock.patch.object(DizelCMDApp, "_auto_load_model", lambda self: None),
            mock.patch.object(DizelCMDApp, "_start_update_check", lambda self: None),
            mock.patch.object(DizelCMDApp, "_start_mcp", lambda self: None),
            mock.patch.object(ConfigManager, "load", classmethod(lambda cls: _defaults())),
            mock.patch.object(ConfigManager, "save", classmethod(lambda cls, s: None)),
            mock.patch.object(UsageManager, "load_state", lambda self: None),
            mock.patch.object(UsageManager, "save_state", lambda self: None),
            mock.patch(
                "inference.tui.bridge.session_bridge.list_sessions", return_value=[]
            ),
            mock.patch(
                "inference.tui.bridge.session_bridge.save_session", return_value=""
            ),
            mock.patch(
                "inference.tui.bridge.session_bridge.load_session", return_value=None
            ),
        ]
        for patcher in self._patches:
            patcher.start()
        self.addCleanup(self._stop_patches)

    def _stop_patches(self):
        for patcher in self._patches:
            patcher.stop()

    def _run(self, script):
        async def run():
            app = DizelCMDApp()
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause()
                await pilot.pause()
                return await script(app, pilot)

        return asyncio.run(run())

    def test_delegate_mounts_and_finishes_a_report(self):
        async def script(app, pilot):
            child = FakeChild()
            bridge = app.chat_bridge
            with mock.patch.object(bridge.manager, "fork", return_value=child):
                report = bridge._delegate_subagent(
                    {"goal": "Find the dropped redirect.", "title": "Trace the redirect"}
                )
            await pilot.pause()

            rows = list(app.query(SubagentLine))
            workspace = app.query_one(WorkspacePanel)
            return (
                report,
                child.session,
                child.seen.get("delegate"),
                child.seen.get("allow_command"),
                child.seen.get("tool_context"),
                rows,
                workspace,
            )

        report, session, delegate, allow_command, context, rows, workspace = self._run(script)
        self.assertEqual(session, 1)
        self.assertIsNone(delegate)
        self.assertFalse(allow_command)
        self.assertEqual(context, {"subagent": True})
        self.assertIn("[spawn_agent] Trace the redirect", report)
        self.assertIn("drops the return path", report)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.status, "done")
        self.assertEqual(row.tool_count, 1)
        self.assertEqual(row.detail, "")
        self.assertIn("drops the return path", row.result)
        self.assertTrue(workspace._subagent_rows)

    def test_clearing_fixtures_keeps_a_live_child_row(self):
        async def script(app, pilot):
            workspace = app.query_one(WorkspacePanel)
            workspace.add_debug_subagents("done")
            live = SubagentLine("tui-sub-live", "Live child", "Keep this row.")
            workspace.mount(live)
            workspace._subagent_rows[live.child_id] = live
            await pilot.pause()
            workspace.clear_debug_subagents()
            await pilot.pause()
            return [row.child_id for row in app.query(SubagentLine)]

        remaining = self._run(script)
        self.assertEqual(remaining, ["tui-sub-live"])

    def test_delegate_without_a_goal_returns_a_tool_error(self):
        async def script(app, pilot):
            report = app.chat_bridge._delegate_subagent({"title": "Empty"})
            await pilot.pause()
            return report, list(app.query(SubagentLine))

        report, rows = self._run(script)
        self.assertIn("A goal is required", report)
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
