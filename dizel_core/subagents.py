"""One sub-agent implementation shared by every surface.

The model asks for one focused piece of work with ``spawn_agent``. This module
forks the paused parent into a clean child, runs it with the same tools and
approval channel, and reports progress through a single event shape. Surfaces
differ only in where those events go and whether a child task is persisted.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

Emit = Callable[[Dict[str, Any]], None]
Persist = Callable[[Dict[str, Any]], None]
Approve = Callable[[object, Emit, int, str], bool]
StartHook = Callable[["SubagentRequest"], Optional[Tuple[str, str, str]]]

MAX_CHILDREN = 3

# A child that reports "I created hello.txt" without ever calling a tool is
# lying — a small model does this often, and the parent has no way to tell.
# These are the calls that can actually change the workspace.
_MUTATING_TOOLS = {"write_file", "edit_file", "delete_file", "remember"}
_WRITE_SHELL = re.compile(
    r"(?:^|[^<])>{1,2}\s*\S|\b(?:tee|mkdir|rmdir|rm|mv|cp|touch|del)\b", re.IGNORECASE
)
_CLAIM = re.compile(
    r"\b(?:created|wrote|written|saved|updated|modified|added|deleted|removed|"
    r"renamed|edited|generated|overwrote)\b",
    re.IGNORECASE,
)
_DENIAL = re.compile(
    r"\b(?:could not|couldn't|cannot|can't|did not|didn't|was not able|wasn't able|"
    r"unable to|failed to|no files?|not created|not written)\b",
    re.IGNORECASE,
)
_FILEISH = re.compile(
    r"\b(?:files?|folders?|directories)\b|\b[\w-]+\.(?:txt|css|html?|js|jsx|ts|tsx|py|json|"
    r"md|ya?ml|toml|ini|cfg|sh|bat|ps1|sql|svg|png|jpg|webp|gguf|pt)\b",
    re.IGNORECASE,
)


def _mutated_workspace(call: Dict[str, Any]) -> bool:
    name = str(call.get("name") or "")
    if name in _MUTATING_TOOLS:
        return True
    if name == "run_command":
        command = str((call.get("args") or {}).get("command") or "")
        return bool(_WRITE_SHELL.search(command))
    return False


def claims_file_change(text: str) -> bool:
    """True when a reply says it changed a file, in a sentence that is not a denial."""
    for sentence in re.split(r"(?<=[.!?\n])\s+", str(text or "")):
        if _DENIAL.search(sentence):
            continue
        if _CLAIM.search(sentence) and _FILEISH.search(sentence):
            return True
    return False
CHILD_TIMEOUT = 600
MAX_GOAL = 20_000

_lock = threading.RLock()
_active: Dict[str, Any] = {}


def active_count() -> int:
    with _lock:
        return len(_active)


def stop_all() -> None:
    """Stop every child a disconnected or stopped parent was waiting on."""
    with _lock:
        managers = list(_active.values())
    for manager in managers:
        try:
            manager.stop_generation()
        except Exception:
            pass


@dataclass(frozen=True)
class SubagentRequest:
    goal: str
    title: str = ""
    workspace: str = ""
    autonomy: str = "ask"
    parent_task_id: str = ""
    parent_label: str = "Chat"


@dataclass
class SubagentOutcome:
    id: str
    title: str
    goal: str
    status: str
    text: str = ""
    error: str = ""
    elapsed_ms: int = 0
    tool_count: int = 0
    plan: list = field(default_factory=list)
    activity: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "done"


class SubagentRunner:
    """Runs one child to completion and reports through ``emit``.

    ``on_start`` may create a persistent task and return its id, title and
    session id; otherwise an ephemeral id is generated. ``persist`` receives
    patches for surfaces that keep a task record.
    """

    def __init__(
        self,
        *,
        parent_manager: Any,
        emit: Emit,
        approve: Approve,
        allow_command: bool = True,
        tool_context: Optional[Dict[str, Any]] = None,
        on_start: Optional[StartHook] = None,
        on_finish: Optional[Callable[[Any], None]] = None,
        prepare_child: Optional[Callable[[Any], None]] = None,
        persist: Optional[Persist] = None,
        timeout: int = CHILD_TIMEOUT,
        max_rounds: int = 6,
        clear_project_context: bool = False,
    ) -> None:
        self._parent = parent_manager
        self._emit = emit
        self._approve = approve
        self._allow_command = allow_command
        self._tool_context = dict(tool_context or {})
        self._on_start = on_start
        self._on_finish = on_finish
        self._prepare_child = prepare_child
        self._persist = persist
        self._timeout = timeout
        self._max_rounds = max_rounds
        self._clear_project_context = clear_project_context

    # ── public ────────────────────────────────────────────────────────
    def run(self, request: SubagentRequest) -> SubagentOutcome:
        goal = request.goal.strip()
        outcome = SubagentOutcome(id="", title="", goal=goal, status="failed")

        child_id, child_title, session_id = self._start(request)
        outcome.id = child_id
        outcome.title = child_title

        activity: list = []
        plan: list = []
        done = threading.Event()
        result = {"status": "running", "text": "", "error": ""}
        tool_keys = iter(range(1, 10_000))
        started = time.monotonic()

        def persist(patch: Dict[str, Any]) -> None:
            if self._persist is None:
                return
            try:
                self._persist(patch)
            except Exception:
                pass

        def emit_update(status: str, detail: str = "") -> None:
            payload: Dict[str, Any] = {
                "type": "subagent",
                "phase": "update",
                "id": child_id,
                "title": child_title,
                "status": status,
                "tool_count": len(activity),
            }
            if detail:
                payload["detail"] = detail[:180]
            self._emit(payload)

        def child_emit(event: Dict[str, Any]) -> None:
            payload = dict(event)
            payload["subagent_id"] = child_id
            payload["subagent_title"] = child_title
            kind = str(payload.get("type") or "")
            if kind in ("approval", "command", "plan"):
                persist({"status": "waiting"})
                if kind == "plan":
                    steps = [str(step) for step in (payload.get("steps") or [])]
                    plan[:] = [
                        {"id": index, "text": step, "status": "pending"}
                        for index, step in enumerate(steps, start=1)
                    ]
                    persist({"plan": plan})
                    detail = "Waiting for plan approval"
                elif kind == "command":
                    detail = (
                        "Waiting for command approval: "
                        f"{payload.get('command', '')}"
                    )
                else:
                    detail = (
                        f"Waiting for approval: {payload.get('tool', 'write')} "
                        f"{payload.get('path', '')}"
                    )
                emit_update("waiting", detail)
                self._emit({**payload, "status": "waiting"})
                return
            if kind == "notice":
                self._emit({**payload, "status": "running"})
                return
            self._emit(payload)

        def on_tool_start(call: Dict[str, Any]) -> None:
            if _mutated_workspace(call):
                result["_mutated"] = True
            key = next(tool_keys)
            detail = str(call.get("detail") or "")
            if not detail:
                try:
                    from dizel_core import tools as registry

                    detail = registry.display_detail(call)
                except Exception:
                    detail = str(call.get("name") or "")
            activity.append(
                {
                    "id": key,
                    "name": str(call.get("name") or "?"),
                    "detail": detail[:500],
                    "status": "running",
                }
            )
            persist({"status": "running", "activity": activity[-40:]})
            emit_update("running", detail)

        def on_tool(call: Dict[str, Any], tool_outcome: str) -> None:
            from dizel_core import tools as registry

            name = str(call.get("name") or "?")
            failed = registry.outcome_failed(name, tool_outcome)
            for row in reversed(activity):
                if row.get("name") == name and row.get("status") == "running":
                    row["status"] = "error" if failed else "done"
                    break
            persist({"activity": activity[-40:]})
            emit_update("running")

        def on_done(text: str) -> None:
            if done.is_set():
                return
            body = str(text or "")
            if not result.get("_mutated") and claims_file_change(body):
                result.update(
                    status="failed",
                    error=(
                        "The sub-agent reported changing files but never called a tool, "
                        "so nothing was written."
                    ),
                    text=body,
                )
                done.set()
                return
            result.update(status="done", text=body)
            done.set()

        def on_error(message: str) -> None:
            if done.is_set():
                return
            result.update(status="failed", error=str(message or ""))
            done.set()

        child = None
        try:
            child = self._parent.fork()
            child.session_id = session_id
            if self._clear_project_context:
                child.project_context = ""
            if self._prepare_child is not None:
                self._prepare_child(child)
            with _lock:
                _active[child_id] = child

            brief = (
                f"You are a sub-agent working inside the Dizel workspace.\n"
                f"Parent run: {request.parent_label}\n\n"
                f"Goal:\n{goal}\n\n"
                "Work only on this goal. Use the available tools and approvals. "
                "Do not ask the user to restate the goal. Finish with a concise "
                "report of what you did, what changed, and anything the parent "
                "still needs to know. If a step is blocked, report the blocker "
                "instead of guessing."
            )
            child.send_with_tools(
                user_text=brief,
                attachments=[],
                on_token=lambda _token: None,
                on_done=on_done,
                on_error=on_error,
                max_rounds=self._max_rounds,
                on_tool=on_tool,
                on_tool_start=on_tool_start,
                approve_tool=lambda change: self._approve(
                    change, child_emit, 1, session_id
                ),
                tool_context=self._tool_context,
                delegate=None,
                allow_command=self._allow_command,
            )
        except Exception as error:
            result.update(status="failed", error=str(error))
            done.set()

        if not done.wait(self._timeout):
            result.update(
                status="stopped",
                error=f"Sub-agent timed out after {self._timeout // 60} minutes.",
            )
            if child is not None:
                try:
                    child.stop_generation()
                except Exception:
                    pass
        with _lock:
            _active.pop(child_id, None)

        if child is not None and self._on_finish is not None:
            try:
                self._on_finish(child)
            except Exception:
                pass

        outcome.status = str(result.get("status") or "failed")
        outcome.text = str(result.get("text") or "").strip()
        outcome.error = str(result.get("error") or "").strip()
        outcome.elapsed_ms = max(1, int((time.monotonic() - started) * 1000))
        outcome.tool_count = len(activity)
        outcome.plan = plan
        outcome.activity = activity[-40:]
        return outcome

    # ── start hook ────────────────────────────────────────────────────
    def _start(self, request: SubagentRequest) -> Tuple[str, str, str]:
        if self._on_start is not None:
            created = self._on_start(request)
            if created:
                return created
        title = request.title.strip() or " ".join(request.goal.split())[:56].rstrip(" .,:;")
        if len(title) > 64:
            title = title[:63].rstrip() + "…"
        return f"sub-{uuid.uuid4().hex[:8]}", title or "Sub-agent", uuid.uuid4().hex
