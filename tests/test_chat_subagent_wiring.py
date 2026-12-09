"""ChatService gives the real manager a delegate and the run's workspace."""

from __future__ import annotations

import asyncio
import json
from unittest import mock

import pytest

from api.services.chat_service import ChatService
from dizel_core import agent_store, config_manager


class FakeUsage:
    max_capacity = 1024
    usage = 0.0
    is_exhausted = False
    needs_compaction = False
    compaction_count = 0
    MAX_COMPACTIONS = 5
    COMPACTION_THRESHOLD = 84

    def set_capacity(self, value):
        pass

    def activate(self, provider, capacity=None):
        pass

    def charge_text(self, text):
        pass

    def charge_tool_calls(self, count):
        pass

    def time_until_reset(self):
        return "0m"


class DelegateManager:
    is_ready = True
    is_generating = False
    is_stopping = False
    effective_ctx_len = 1024
    active_provider_slug = "local"
    system_prompt = ""
    model_info = {}
    session_id = ""

    def __init__(self):
        self.saw = {}

    def new_session(self):
        pass

    def load_history(self, messages):
        pass

    def get_history(self):
        return []

    def count_tokens(self, text):
        return 0

    def stop_generation(self):
        pass

    def send_with_tools(
        self,
        user_text,
        attachments,
        on_token,
        on_done,
        on_error,
        on_tool=None,
        on_tool_start=None,
        approve_tool=None,
        on_thinking=None,
        continuation=False,
        display=None,
        verbosity=None,
        delegate=None,
        tool_context=None,
        allow_command=False,
    ):
        self.saw = {
            "delegate": delegate,
            "tool_context": tool_context,
            "allow_command": allow_command,
        }
        self.report = delegate({"goal": "trace the redirect"})
        on_done("parent done")


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_store, "TASKS_DIR", tmp_path / "agent")
    monkeypatch.setattr(config_manager, "_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config_manager, "SETTINGS_FILE", str(tmp_path / "settings.json"))
    ChatService._trusted_sessions.clear()
    yield tmp_path
    ChatService._trusted_sessions.clear()


def test_stream_wires_the_delegate_parent_task_and_workspace(isolated):
    parent = agent_store.create_task("Trace the auth bug", workspace=str(isolated))
    manager = DelegateManager()

    with mock.patch.object(ChatService, "get_manager", return_value=manager), mock.patch(
        "api.services.chat_service.get_usage_manager", return_value=FakeUsage()
    ), mock.patch(
        "api.services.session_service.SessionService.create_or_update_session",
        return_value=None,
    ), mock.patch(
        "api.services.subagent_service.SubagentService.spawn",
        return_value="[spawn_agent] child done",
    ) as spawn:
        async def collect():
            events = []
            async for frame in ChatService.stream_chat(
                "delegate this",
                agent_task_id=parent["id"],
                workspace=str(isolated),
            ):
                events.append(json.loads(frame["data"]))
            return events

        events = asyncio.run(collect())

    assert any(event["type"] == "done" for event in events)
    assert manager.report == "[spawn_agent] child done"
    assert manager.saw["allow_command"] is True
    assert manager.saw["tool_context"] == {
        "task_id": parent["id"],
        "workspace": str(isolated),
    }
    kwargs = spawn.call_args.kwargs
    assert kwargs["parent_task_id"] == parent["id"]
    assert kwargs["workspace"] == str(isolated)
    assert kwargs["parent_manager"] is manager
