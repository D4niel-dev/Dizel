"""Sub-agent orchestration for the chat/Agent tool loop.

The model asks for one focused piece of work with ``spawn_agent``. The spawn
lifecycle itself lives in :mod:`dizel_core.subagents` so the terminal can run
the same code; this module is the HTTP adapter: it creates the persistent task,
streams events to the client, and saves the child conversation.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

from dizel_core import agent_store, history_manager
from dizel_core.chat_manager import ChatManager
from dizel_core.subagents import (
    MAX_CHILDREN,
    SubagentOutcome,
    SubagentRequest,
    SubagentRunner,
    active_count,
    stop_all,
)

Emit = Callable[[Dict[str, Any]], None]
Approve = Callable[[object, Emit, int, str], bool]

CHILD_TIMEOUT = 600


class SubagentService:
    """One-level delegation with visible, persistent child runs."""

    @classmethod
    def active_count(cls) -> int:
        return active_count()

    @classmethod
    def stop_all(cls) -> None:
        """Stop every child a disconnected or stopped parent was waiting on."""
        stop_all()

    @classmethod
    def spawn(
        cls,
        args: Dict[str, Any],
        *,
        parent_manager: ChatManager,
        parent_task_id: str,
        workspace: str,
        autonomy: str,
        emit: Emit,
        approve: Approve,
    ) -> str:
        goal = str(args.get("goal") or "").strip()
        if not goal:
            return "[spawn_agent] A goal is required."
        # A child with no tools cannot change anything, and a small model will
        # still report success. Refuse instead of spawning a run that lies.
        from dizel_core import tools as tool_registry

        if not tool_registry.is_enabled():
            return (
                "[spawn_agent] Tools are disabled, so a sub-agent could not do any "
                "work — enable tools first."
            )
        if len(goal) > 20_000:
            return "[spawn_agent] That goal is too long."

        parent_id = str(parent_task_id or "").strip()
        parent = agent_store.get_task(parent_id) if parent_id else None
        if parent and parent.get("parent_id"):
            return "[spawn_agent] Sub-agents cannot start another sub-agent."
        if active_count() >= MAX_CHILDREN:
            return "[spawn_agent] Too many sub-agents are already running. Wait for one to finish."

        title = str(args.get("title") or "").strip()
        try:
            task = agent_store.create_task(
                goal=goal,
                title=title,
                workspace=str(workspace or "")[:4000],
                autonomy=autonomy if autonomy in agent_store.AUTONOMY else "ask",
                parent_id=parent_id,
            )
        except ValueError as error:
            return f"[spawn_agent] {error}"

        started_at = time.time()
        child_id = str(task["id"])
        child_title = str(task.get("title") or "Sub-agent")
        child_session = history_manager.new_session_id()
        parent_label = str(parent.get("title") if parent else "Chat")

        def on_start(request: SubagentRequest) -> tuple[str, str, str]:
            agent_store.update_task(
                child_id,
                {
                    "status": "running",
                    "session_id": child_session,
                    "activity": [
                        {
                            "id": 0,
                            "name": "spawn_agent",
                            "detail": f"Started from {parent_label}",
                            "status": "done",
                        }
                    ],
                },
            )
            emit(
                {
                    "type": "subagent",
                    "phase": "start",
                    "id": child_id,
                    "title": child_title,
                    "goal": goal,
                    "status": "running",
                    "started": started_at,
                }
            )
            return child_id, child_title, child_session

        def persist(patch: Dict[str, Any]) -> None:
            agent_store.update_task(child_id, patch)

        def save_session(child: Any) -> None:
            try:
                from api.services.session_service import SessionService

                SessionService.create_or_update_session(
                    child.get_history(),
                    session_id=child_session,
                    title=child_title,
                )
            except Exception as exc:
                print(f"[dizel-api] sub-agent session save failed: {exc}", flush=True)

        runner = SubagentRunner(
            parent_manager=parent_manager,
            emit=emit,
            approve=approve,
            allow_command=True,
            tool_context={
                "task_id": child_id,
                "parent_task_id": parent_id,
                "subagent": True,
                "workspace": workspace,
            },
            on_start=on_start,
            on_finish=save_session,
            persist=persist,
            timeout=CHILD_TIMEOUT,
            clear_project_context=True,
        )
        outcome = runner.run(
            SubagentRequest(
                goal=goal,
                title=title,
                workspace=workspace,
                autonomy=autonomy,
                parent_task_id=parent_id,
                parent_label=parent_label,
            )
        )
        cls._finish(outcome, task, started_at, emit)
        return cls._report(outcome)

    @staticmethod
    def _finish(
        outcome: SubagentOutcome,
        task: Dict[str, Any],
        started_at: float,
        emit: Emit,
    ) -> None:
        elapsed_ms = max(1, int((time.time() - started_at) * 1000))
        if outcome.ok:
            final_plan = [{**row, "status": "done"} for row in outcome.plan]
            patch = {
                "status": "done",
                "result": outcome.text,
                "error": "",
                "plan": final_plan,
                "activity": outcome.activity or task.get("activity", []),
                "elapsed_ms": elapsed_ms,
            }
        else:
            patch = {
                "status": "failed" if outcome.status != "stopped" else "stopped",
                "result": outcome.text,
                "error": outcome.error or "Sub-agent did not report a result.",
                "activity": outcome.activity or task.get("activity", []),
                "elapsed_ms": elapsed_ms,
            }
        try:
            agent_store.update_task(outcome.id, patch)
        except Exception:
            pass

        emit(
            {
                "type": "subagent",
                "phase": "done",
                "id": outcome.id,
                "title": outcome.title,
                "goal": outcome.goal,
                "status": outcome.status,
                "result": outcome.text[:6000],
                "error": outcome.error[:2000],
                "elapsed_ms": elapsed_ms,
                "tool_count": outcome.tool_count,
            }
        )

    @staticmethod
    def _report(outcome: SubagentOutcome) -> str:
        if outcome.ok:
            report = outcome.text or "(the sub-agent returned no report)"
            return (
                f"[spawn_agent] {outcome.title} finished.\n"
                f"Task: {outcome.id}\n\n{report[:12_000]}"
            )
        return (
            f"[spawn_agent] {outcome.title} {outcome.status}.\n"
            f"Task: {outcome.id}\n{outcome.error or outcome.text}\n"
            "The parent can continue without it; mention the failure plainly."
        )
