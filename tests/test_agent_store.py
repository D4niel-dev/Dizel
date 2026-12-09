"""The Agent task store persists small JSON records, not transcripts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dizel_core import agent_store, tools


class AgentStoreTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.addCleanup(self._temp.cleanup)
        self.tasks = self.root / "agent"
        self.patch = patch.object(agent_store, "TASKS_DIR", self.tasks)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_create_update_list_delete(self):
        task = agent_store.create_task(
            "Audit the login flow and fix the redirect bug",
            workspace=str(self.root),
            autonomy="auto",
        )
        self.assertTrue(task["id"].startswith("agent_"))
        self.assertIn("Audit the login flow", task["title"])
        self.assertEqual(task["status"], "queued")
        self.assertEqual(task["autonomy"], "auto")
        self.assertTrue((self.tasks / f"{task['id']}.json").is_file())

        updated = agent_store.update_task(
            task["id"],
            {
                "status": "running",
                "session_id": "session_1",
                "plan": [{"text": "Read the router", "status": "active"}],
                "activity": [{"id": 1, "name": "read_file", "status": "done"}],
                "artifacts": [
                    {"path": "app.py", "action": "edit", "additions": 4, "deletions": 1}
                ],
                "result": "Fixed the redirect.",
            },
        )
        self.assertEqual(updated["status"], "running")
        self.assertEqual(updated["session_id"], "session_1")
        self.assertEqual(len(updated["plan"]), 1)
        self.assertEqual(updated["artifacts"][0]["path"], "app.py")

        rows = agent_store.list_tasks()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], task["id"])

        self.assertTrue(agent_store.delete_task(task["id"]))
        self.assertFalse(agent_store.delete_task(task["id"]))
        self.assertEqual(agent_store.list_tasks(), [])

    def test_rejects_empty_goal_and_bad_ids(self):
        with self.assertRaises(ValueError):
            agent_store.create_task("   ")
        self.assertIsNone(agent_store.get_task("../../etc/passwd"))
        self.assertFalse(agent_store.delete_task("../nope"))

    def test_plan_and_activity_are_capped(self):
        task = agent_store.create_task("Run a long job")
        plan = [
            {"text": f"Step {index}", "status": "pending"} for index in range(100)
        ]
        updated = agent_store.update_task(
            task["id"], {"plan": plan, "result": "x" * (agent_store.MAX_RESULT + 10)}
        )
        self.assertEqual(len(updated["plan"]), 30)
        self.assertEqual(len(updated["result"]), agent_store.MAX_RESULT)

    def test_workspace_switches_and_resets_tool_root(self):
        project = self.root / "project"
        project.mkdir()
        try:
            info = agent_store.resolve_workspace(str(project))
            self.assertEqual(Path(info["root"]), project.resolve())
            self.assertEqual(tools.project_root(), project.resolve())
            reset = agent_store.reset_workspace()
            self.assertEqual(Path(reset["root"]), Path.cwd().resolve())
        finally:
            tools.clear_project_root()

    def test_workspace_rejects_files_and_missing_folders(self):
        file_path = self.root / "note.txt"
        file_path.write_text("hi", encoding="utf-8")
        with self.assertRaises(ValueError):
            agent_store.resolve_workspace(str(file_path))
        with self.assertRaises(ValueError):
            agent_store.resolve_workspace(str(self.root / "missing"))

    def test_stored_json_never_contains_a_transcript(self):
        task = agent_store.create_task("Summarise the notes")
        payload = json.loads((self.tasks / f"{task['id']}.json").read_text(encoding="utf-8"))
        self.assertNotIn("messages", payload)
        self.assertEqual(payload["result"], "")


if __name__ == "__main__":
    unittest.main()
