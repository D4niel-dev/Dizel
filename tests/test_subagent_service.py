"""Model-delegated children are real tasks with a one-level depth limit."""

from __future__ import annotations

from unittest import mock

import pytest

from api.services.subagent_service import SubagentService
from dizel_core import subagents
from dizel_core import agent_store, tools
from dizel_core.tools import CommandChange


class FakeChild:
    def __init__(self):
        self.session_id = ""
        self.project_context = ""
        self.kwargs = None

    def send_with_tools(self, **kwargs):
        self.kwargs = kwargs
        call = {"name": "run_command", "args": {"command": "echo hi"}, "_gui_key": 1}
        kwargs["on_tool_start"](call)
        change = CommandChange(
            "run_command", "echo hi", ".", "powershell", 30, "term_test", "agent", "child"
        )
        assert kwargs["approve_tool"](change) is True
        kwargs["on_tool"](call, "[run_command] powershell · exit 0\nhi")
        kwargs["on_done"]("The child checked the workspace.")

    def get_history(self):
        return [{"role": "assistant", "content": "child report"}]

    def stop_generation(self):
        pass


class FakeParent:
    def __init__(self, child):
        self.child = child

    def fork(self):
        return self.child


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_store, "TASKS_DIR", tmp_path / "agent")
    # A spawn is only meaningful with tools on; the service now refuses
    # otherwise, because a child without tools reports success it never did.
    tools.set_enabled(True)
    subagents._active.clear()
    try:
        yield tmp_path
    finally:
        subagents._active.clear()
        tools.set_enabled(False)


def test_spawn_creates_child_and_emits_live_events(store, monkeypatch):
    parent_task = agent_store.create_task("Parent task", workspace=str(store))
    child = FakeChild()
    parent = FakeParent(child)
    events = []

    def approve(change, emit, tool_id, session_id):
        emit(
            {
                "type": "command",
                "id": "approval_1",
                "tool": "run_command",
                "command": "echo hi",
                "cwd": ".",
                "shell": "powershell",
                "timeout": 30,
                "session_id": "term_test",
            }
        )
        return True

    monkeypatch.setattr(
        "api.services.subagent_service.history_manager.new_session_id",
        lambda: "session_child_test",
    )
    with mock.patch(
        "api.services.session_service.SessionService.create_or_update_session",
        return_value=None,
    ) as save:
        result = SubagentService.spawn(
            {"goal": "Check the workspace", "title": "Workspace check"},
            parent_manager=parent,
            parent_task_id=parent_task["id"],
            workspace=str(store),
            autonomy="ask",
            emit=events.append,
            approve=approve,
        )

    assert "Workspace check finished" in result
    assert "The child checked the workspace." in result
    assert child.session_id == "session_child_test"
    assert child.kwargs["max_rounds"] == 6
    assert child.kwargs["delegate"] is None
    assert child.kwargs["allow_command"] is True
    assert child.kwargs["tool_context"]["subagent"] is True
    assert child.kwargs["tool_context"]["task_id"].startswith("agent_")

    tasks = agent_store.list_tasks()
    assert len(tasks) == 2
    child_task = next(task for task in tasks if task["id"] != parent_task["id"])
    assert child_task["parent_id"] == parent_task["id"]
    assert child_task["status"] == "done"
    assert child_task["result"] == "The child checked the workspace."
    assert child_task["activity"][-1]["status"] == "done"
    assert save.call_args.kwargs["session_id"] == "session_child_test"

    kinds = [(event.get("type"), event.get("phase"), event.get("status")) for event in events]
    assert ("subagent", "start", "running") in kinds
    assert ("subagent", "update", "waiting") in kinds
    assert ("command", None, "waiting") in kinds
    assert ("subagent", "done", "done") in kinds


def test_spawn_refuses_a_child_of_a_child(store):
    parent_task = agent_store.create_task("Parent task", workspace=str(store))
    child_task = agent_store.create_task(
        "Child task", workspace=str(store), parent_id=parent_task["id"]
    )

    def explode():
        raise AssertionError("fork must not run for a nested child")

    class NeverParent:
        fork = explode

    result = SubagentService.spawn(
        {"goal": "Too deep"},
        parent_manager=NeverParent(),
        parent_task_id=child_task["id"],
        workspace=str(store),
        autonomy="ask",
        emit=lambda event: None,
        approve=lambda *args: True,
    )

    assert "cannot start another sub-agent" in result
    assert len(agent_store.list_tasks()) == 2


def test_spawn_refuses_when_tools_are_disabled(store):
    tools.set_enabled(False)
    result = SubagentService.spawn(
        {"goal": "write something"},
        parent_manager=FakeParent(FakeChild()),
        parent_task_id="",
        workspace=str(store),
        autonomy="auto",
        emit=lambda payload: None,
        approve=lambda *args: True,
    )
    assert "tools are disabled" in result.lower()


class ClaimingChild(FakeChild):
    """A child whose report may not match what it actually did."""

    def __init__(self, report, mutate=False):
        super().__init__()
        self.report = report
        self.mutate = mutate

    def send_with_tools(self, **kwargs):
        if self.mutate:
            call = {"name": "write_file", "args": {"path": "hello.txt", "content": "hello"}}
            kwargs["on_tool_start"](call)
            kwargs["on_tool"](call, "[write_file] Created hello.txt (+1/-0)")
        kwargs["on_done"](self.report)

    def get_history(self):
        return []


def _spawn(parent):
    return SubagentService.spawn(
        {"goal": "create hello.txt"},
        parent_manager=parent,
        parent_task_id="",
        workspace=".",
        autonomy="auto",
        emit=lambda payload: None,
        approve=lambda *args: True,
    )


def test_a_claim_with_no_tool_call_fails_the_child(store):
    result = _spawn(
        FakeParent(ClaimingChild("I have created the file hello.txt with the content hello."))
    )
    assert "failed" in result.splitlines()[0].lower()
    assert "never called a tool" in result


def test_a_claim_backed_by_a_write_passes(store):
    result = _spawn(
        FakeParent(
            ClaimingChild("I created the file hello.txt with the content hello.", mutate=True)
        )
    )
    assert "finished" in result.splitlines()[0].lower()


def test_a_denial_is_not_a_claim(store):
    result = _spawn(
        FakeParent(
            ClaimingChild("I could not create the file because the folder is missing.")
        )
    )
    assert "finished" in result.splitlines()[0].lower()
