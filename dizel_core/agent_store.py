"""Persistent task records for the desktop Agent surface.

A task is a small, human-readable JSON document: what was asked, where it ran,
the plan the model proposed, the tools it used, and what it produced. The
conversation itself stays in ``data/history``; this store is the task-level
projection the Agent tab reads, so a run can be reopened without replaying the
whole transcript.

Everything here is local. Nothing is uploaded, and the files are ordinary JSON
so they can be inspected or backed up by hand.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dizel_core import tools

TASKS_DIR = Path(__file__).resolve().parent.parent / "data" / "agent"

STATUSES = {
    "queued",
    "running",
    "waiting",
    "done",
    "failed",
    "stopped",
    "paused",
}
AUTONOMY = {"ask", "auto", "full"}
MAX_TITLE = 120
MAX_RESULT = 200_000
MAX_ACTIVITY = 80
_ID_RE = re.compile(r"^agent_[0-9A-Za-z_]{6,80}$")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _ensure_dir() -> Path:
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    return TASKS_DIR


def _clean_title(value: str, fallback: str) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        text = " ".join(str(fallback or "").split()).strip()
    if not text:
        return "Untitled task"
    # Prefer the first clause, not a paragraph, in the rail.
    for break_at in (". ", "? ", "! ", "\n", " — ", "; "):
        head = text.split(break_at, 1)[0].strip()
        if 8 <= len(head) <= MAX_TITLE:
            text = head
            break
    return text[:MAX_TITLE].rstrip(" ,.;:-") or "Untitled task"


def _path(task_id: str) -> Path:
    if not _ID_RE.match(str(task_id or "")):
        raise ValueError("Invalid task id.")
    return TASKS_DIR / f"{task_id}.json"


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _write(path: Path, data: Dict[str, Any]) -> None:
    _ensure_dir()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _task_id() -> str:
    return f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"


def _clean_dicts(value: Any, limit: int = MAX_ACTIVITY) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []
    rows: List[Dict[str, Any]] = []
    for item in value[:limit]:
        if not isinstance(item, dict):
            continue
        row: Dict[str, Any] = {}
        for key in (
            "id",
            "text",
            "status",
            "name",
            "detail",
            "path",
            "action",
            "additions",
            "deletions",
        ):
            if key in item:
                raw = item[key]
                if isinstance(raw, (int, float)):
                    row[key] = raw
                else:
                    row[key] = str(raw or "")[:4000]
        rows.append(row)
    return rows


def _clean_artifacts(value: Any) -> List[Dict[str, Any]]:
    rows = _clean_dicts(value, 200)
    return [
        row
        for row in rows
        if row.get("path") and row.get("action") in {"write", "edit", "delete"}
    ]


def create_task(
    goal: str,
    title: str = "",
    workspace: str = "",
    autonomy: str = "ask",
    parent_id: str = "",
) -> Dict[str, Any]:
    goal = str(goal or "").strip()
    if not goal:
        raise ValueError("A task needs a goal.")
    if autonomy not in AUTONOMY:
        autonomy = "ask"

    parent = str(parent_id or "").strip()
    if parent:
        parent_task = get_task(parent)
        if not parent_task:
            raise ValueError("That parent task no longer exists.")
        if parent_task.get("parent_id"):
            raise ValueError("Sub-agents can only be created from a top-level task.")

    task_id = _task_id()
    now = _now()
    task = {
        "id": task_id,
        "title": _clean_title(title, goal),
        "goal": goal[:20_000],
        "workspace": str(workspace or "").strip(),
        "autonomy": autonomy,
        "parent_id": parent,
        "status": "queued",
        "created": now,
        "updated": now,
        "session_id": "",
        "plan": [],
        "activity": [],
        "artifacts": [],
        "result": "",
        "error": "",
        "elapsed_ms": 0,
    }
    _write(_path(task_id), task)
    return task


def get_task(task_id: str) -> Optional[Dict[str, Any]]:
    try:
        path = _path(task_id)
    except ValueError:
        return None
    if not path.is_file():
        return None
    return _read(path)


def list_tasks(limit: int = 100) -> List[Dict[str, Any]]:
    _ensure_dir()
    rows: List[Dict[str, Any]] = []
    for path in TASKS_DIR.glob("agent_*.json"):
        task = _read(path)
        if task and _ID_RE.match(str(task.get("id", ""))):
            rows.append(task)
    rows.sort(key=lambda item: str(item.get("updated") or ""), reverse=True)
    return rows[: max(1, min(int(limit or 100), 500))]


def update_task(task_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    task = get_task(task_id)
    if not task or not isinstance(patch, dict):
        return None

    if "title" in patch:
        task["title"] = _clean_title(str(patch.get("title") or ""), task.get("goal", ""))
    if "goal" in patch:
        goal = str(patch.get("goal") or "").strip()
        if goal:
            task["goal"] = goal[:20_000]
    if "workspace" in patch:
        task["workspace"] = str(patch.get("workspace") or "")[:4000]
    if "autonomy" in patch and patch["autonomy"] in AUTONOMY:
        task["autonomy"] = patch["autonomy"]
    if "parent_id" in patch:
        parent = str(patch.get("parent_id") or "").strip()
        if not parent:
            task.pop("parent_id", None)
        elif parent != task.get("id"):
            task["parent_id"] = parent[:80]
    if "status" in patch and patch["status"] in STATUSES:
        task["status"] = patch["status"]
    if "session_id" in patch:
        task["session_id"] = str(patch.get("session_id") or "")[:120]
    if "plan" in patch:
        task["plan"] = _clean_dicts(patch.get("plan"), 30)
    if "activity" in patch:
        task["activity"] = _clean_dicts(patch.get("activity"))
    if "artifacts" in patch:
        task["artifacts"] = _clean_artifacts(patch.get("artifacts"))
    if "result" in patch:
        task["result"] = str(patch.get("result") or "")[:MAX_RESULT]
    if "error" in patch:
        task["error"] = str(patch.get("error") or "")[:4000]
    if "elapsed_ms" in patch:
        try:
            task["elapsed_ms"] = max(0, int(patch.get("elapsed_ms") or 0))
        except (TypeError, ValueError):
            pass

    task["updated"] = _now()
    _write(_path(task_id), task)
    return task


def delete_task(task_id: str) -> bool:
    try:
        path = _path(task_id)
    except ValueError:
        return False
    if not path.is_file():
        return False
    try:
        path.unlink()
        return True
    except OSError:
        return False


def resolve_workspace(path: str = "") -> Dict[str, Any]:
    """Point file tools at *path* and return the canonical workspace.

    An empty path restores the project directory the sidecar was launched in.
    The user picked this folder through the desktop dialog; it is not a remote
    or model-supplied path.
    """
    default = Path.cwd().resolve()
    raw = str(path or "").strip()
    target = Path(raw).expanduser() if raw else default
    try:
        target = target.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"No such folder: {raw or target}") from error
    if not target.is_dir():
        raise ValueError("The workspace must be a folder.")
    tools.set_project_root(target)
    return {
        "root": str(target),
        "default": str(default),
        "is_default": target == default,
    }


def current_workspace() -> Dict[str, Any]:
    root = tools.project_root()
    default = Path.cwd().resolve()
    return {
        "root": str(root),
        "default": str(default),
        "is_default": root == default,
    }


def reset_workspace() -> Dict[str, Any]:
    tools.clear_project_root()
    return current_workspace()
