"""run_command is approval-gated and runs in the workspace's shared terminal."""

from __future__ import annotations

import os

import pytest

# Starts a real server / pty. A GitHub runner has no window server and the
# child outlives the test, which hung the job in "Run test suite" for over an
# hour. These run on a real machine: pytest tests/test_tools_run_command.py
pytestmark = pytest.mark.skipif(
    bool(os.environ.get("CI")),
    reason="starts real processes; run locally",
)

import pytest

from dizel_core import terminal, tools
from dizel_core.tools import CommandChange


@pytest.fixture(autouse=True)
def _workspace(tmp_path):
    terminal.reset()
    tools.set_project_root(tmp_path)
    try:
        yield tmp_path
    finally:
        terminal.reset()
        tools.clear_project_root()


def test_run_command_approves_then_returns_terminal_output(_workspace):
    changes = []

    def approve(change):
        changes.append(change)
        return True

    output = tools.execute(
        {"name": "run_command", "args": {"command": "echo terminal-tool"}},
        approve=approve,
        context={"task_id": "agent_tool_test"},
    )

    assert "[run_command]" in output
    assert "terminal-tool" in output
    assert len(changes) == 1
    change = changes[0]
    assert isinstance(change, CommandChange)
    assert change.command == "echo terminal-tool"
    assert change.session_id.startswith("term_")
    assert change.source == "agent"
    assert change.task_id == "agent_tool_test"

    session = terminal.ensure_session(str(_workspace))
    found = [row for row in session.runs() if row.command == "echo terminal-tool"]
    assert len(found) == 1
    assert found[0].source == "agent"
    assert found[0].task_id == "agent_tool_test"


def test_run_command_can_be_denied_without_starting_a_process(_workspace):
    output = tools.execute(
        {"name": "run_command", "args": {"command": "echo never"}},
        approve=lambda change: False,
    )

    assert "cancelled" in output.lower() or "denied" in output.lower()
    assert terminal.ensure_session(str(_workspace)).runs() == []


def test_run_command_refuses_an_outside_cwd(_workspace):
    output = tools.execute(
        {"name": "run_command", "args": {"command": "echo nope", "cwd": ".."}},
        approve=lambda change: True,
    )
    assert "outside the workspace" in output