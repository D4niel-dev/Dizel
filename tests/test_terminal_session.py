"""The shared terminal owns one workspace, one active run and capped output."""

from __future__ import annotations

import os

import pytest

# Starts a real server / pty. A GitHub runner has no window server and the
# child outlives the test, which hung the job in "Run test suite" for over an
# hour. These run on a real machine: pytest tests/test_terminal_session.py
pytestmark = pytest.mark.skipif(
    bool(os.environ.get("CI")),
    reason="starts real processes; run locally",
)

import sys

import pytest

from dizel_core import terminal


@pytest.fixture()
def session(tmp_path):
    terminal.reset()
    value = terminal.TerminalSession(tmp_path)
    yield value
    terminal.reset()


def test_run_records_workspace_source_and_output(session, tmp_path):
    run = session.run("echo terminal-ok", source="agent", task_id="agent_test", timeout=20)

    assert run.wait(20)
    assert run.status == "done"
    assert run.exit_code == 0
    assert "terminal-ok" in run.output()

    data = run.to_dict()
    assert data["source"] == "agent"
    assert data["task_id"] == "agent_test"
    assert data["cwd"] == "."

    snapshot = session.snapshot()
    assert snapshot["root"] == str(tmp_path.resolve())
    assert snapshot["active_run_id"] == ""
    assert [row["id"] for row in snapshot["runs"]] == [run.id]


def test_second_run_is_refused_while_one_is_active(session):
    first = session.run("Start-Sleep -Seconds 5" if sys.platform == "win32" else "sleep 5")
    assert first.wait(0.2) is False

    with pytest.raises(RuntimeError, match="busy"):
        session.run("echo nope")
    with pytest.raises(ValueError, match="Stop the running command"):
        session.set_shell("cmd" if sys.platform == "win32" else "bash")

    assert session.stop(first.id)
    assert first.wait(15)
    assert first.status == "stopped"


def test_clear_requires_idle_and_is_a_noop_on_empty_history(session):
    session.clear()  # an empty terminal is already clear

    run = session.run("Start-Sleep -Seconds 5" if sys.platform == "win32" else "sleep 5")
    with pytest.raises(RuntimeError, match="Stop the running command"):
        session.clear()
    session.stop(run.id)
    assert run.wait(15)

    session.clear()
    assert session.runs() == []
    assert session.snapshot()["runs"] == []


def test_cwd_must_stay_inside_the_workspace(session, tmp_path):
    outside = tmp_path.parent
    with pytest.raises(ValueError, match="outside the workspace"):
        session.run("echo nope", cwd=str(outside))
    with pytest.raises(ValueError, match="No such folder"):
        session.run("echo nope", cwd="missing-folder")

def test_stop_agent_runs_leaves_a_manual_command_alone(tmp_path):
    terminal.reset()
    session = terminal.ensure_session(str(tmp_path))
    sleep = "Start-Sleep -Seconds 5" if sys.platform == "win32" else "sleep 5"

    manual = session.run(sleep, source="user")
    assert manual.wait(0.2) is False
    terminal.stop_agent_runs()
    assert manual.wait(0.2) is False
    session.stop(manual.id)
    assert manual.wait(15)

    agent = session.run(sleep, source="agent", task_id="agent_stop_test")
    assert agent.wait(0.2) is False
    terminal.stop_agent_runs()
    assert agent.wait(15)
    assert agent.status == "stopped"
    terminal.reset()
