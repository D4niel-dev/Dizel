"""HTTP surface for the Agent task workbench.

The conversation itself still runs through /api/chat; this router only owns the
task records and the workspace switch. Keeping them separate means a task can
survive a window reload, and the Agent tab can list past runs without loading
every transcript first.
"""

from __future__ import annotations

import json
import queue
from typing import Any, Dict

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from pathlib import Path as _Path

from dizel_core import agent_store, preview, preview_store, pty_session, terminal

router = APIRouter(prefix="/agent", tags=["agent"])


class TaskCreate(BaseModel):
    goal: str = ""
    title: str = ""
    workspace: str = ""
    autonomy: str = "ask"
    parent_id: str = ""


class WorkspaceRequest(BaseModel):
    path: str = ""


class TerminalOpen(BaseModel):
    workspace: str = ""
    shell: str = ""


class TerminalRunRequest(TerminalOpen):
    command: str = ""
    cwd: str = ""
    timeout: int = 120
    source: str = "user"


class PreviewStart(BaseModel):
    workspace: str = ""
    target: str = ""
    command: str = ""
    cwd: str = ""
    shell: str = ""
    timeout: int = 30


def _workspace(value: str) -> str:
    return str(value or "").strip() or str(agent_store.current_workspace()["root"])


@router.get("/tasks")
def list_tasks(limit: int = Query(100, ge=1, le=500)) -> Dict[str, Any]:
    return {"items": agent_store.list_tasks(limit=limit)}


@router.post("/tasks")
def create_task(req: TaskCreate) -> Dict[str, Any]:
    try:
        task = agent_store.create_task(
            goal=req.goal,
            title=req.title,
            workspace=req.workspace,
            autonomy=req.autonomy,
            parent_id=req.parent_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return task


@router.get("/tasks/{task_id}")
def get_task(task_id: str) -> Dict[str, Any]:
    task = agent_store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task


@router.patch("/tasks/{task_id}")
def update_task(task_id: str, patch: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    task = agent_store.update_task(task_id, patch)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task


@router.delete("/tasks/{task_id}")
def delete_task(task_id: str) -> Dict[str, Any]:
    if not agent_store.delete_task(task_id):
        raise HTTPException(status_code=404, detail="Task not found.")
    return {"status": "ok"}


# ── Shared Agent terminal ─────────────────────────────────────────────
# The Terminal tab and the model's run_command tool resolve this same session.
# It is workspace-bound; commands are approved before either surface can start one.


class PtyInput(BaseModel):
    workspace: str = ""
    data: str = ""


class PtyResize(BaseModel):
    workspace: str = ""
    cols: int = 120
    rows: int = 30


class PtyShell(BaseModel):
    workspace: str = ""
    shell: str = ""


def _pty_event(payload: Dict[str, Any]) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


@router.get("/pty/stream")
def pty_stream(workspace: str = Query("")):
    """Stream one workspace shell as SSE: a snapshot, then live output."""
    root = _workspace(workspace)
    try:
        session = pty_session.get(root)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    def generate():
        sub = session.subscribe()
        try:
            snapshot = session.snapshot()
            if snapshot:
                yield _pty_event({"type": "output", "data": snapshot})
            while True:
                try:
                    chunk = sub.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if chunk is None:
                    break
                yield _pty_event({"type": "output", "data": chunk})
        finally:
            session.unsubscribe(sub)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/pty/input")
def pty_input(req: PtyInput) -> Dict[str, bool]:
    session = pty_session.get(_workspace(req.workspace))
    session.write(req.data)
    return {"ok": True}


@router.post("/pty/resize")
def pty_resize(req: PtyResize) -> Dict[str, bool]:
    session = pty_session.get(_workspace(req.workspace))
    session.resize(req.cols, req.rows)
    return {"ok": True}


@router.post("/pty/shell")
def pty_shell(req: PtyShell) -> Dict[str, str]:
    session = pty_session.get(_workspace(req.workspace))
    session.restart(req.shell)
    return {"shell": session.shell}


@router.post("/pty/stop")
def pty_stop(req: PtyShell) -> Dict[str, bool]:
    pty_session.stop_all()
    return {"stopped": True}


@router.post("/terminal/session")
def open_terminal(req: TerminalOpen) -> Dict[str, Any]:
    try:
        session = terminal.ensure_session(_workspace(req.workspace), req.shell)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return session.snapshot()


@router.get("/terminal/session")
def get_terminal(
    workspace: str = Query(""),
    shell: str = Query(""),
) -> Dict[str, Any]:
    try:
        session = terminal.ensure_session(_workspace(workspace), shell)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return session.snapshot()


@router.post("/terminal/run")
def run_terminal(req: TerminalRunRequest) -> Dict[str, Any]:
    try:
        session = terminal.ensure_session(_workspace(req.workspace), req.shell)
        run = session.run(
            req.command,
            cwd=req.cwd,
            shell=req.shell,
            timeout=req.timeout,
            source="user" if req.source != "agent" else "agent",
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    # Give very fast commands a chance to finish before the first paint.
    run.wait(0.25)
    snapshot = session.snapshot()
    snapshot["run"] = run.to_dict()
    return snapshot


@router.get("/terminal/runs/{run_id}")
def get_terminal_run(run_id: str) -> Dict[str, Any]:
    session, run = terminal.find_run(run_id)
    if session is None or run is None:
        raise HTTPException(status_code=404, detail="Terminal run not found.")
    return {"session": session.snapshot(), "run": run.to_dict()}


@router.post("/terminal/runs/{run_id}/stop")
def stop_terminal_run(run_id: str) -> Dict[str, Any]:
    session, run = terminal.find_run(run_id)
    if session is None or run is None:
        raise HTTPException(status_code=404, detail="Terminal run not found.")
    stopped = session.stop(run_id)
    return {"stopped": stopped, "session": session.snapshot()}


@router.post("/terminal/clear")
def clear_terminal(req: TerminalOpen) -> Dict[str, Any]:
    try:
        session = terminal.ensure_session(_workspace(req.workspace), req.shell)
        session.clear()
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return session.snapshot()


# ── Live preview ──────────────────────────────────────────────────────
# A preview outlives a request: static pages get a loopback server, projects
# get a persistent process. Both are scoped to the workspace and stop on exit.


@router.get("/preview/suggestions")
def preview_suggestions(workspace: str = Query("")) -> Dict[str, Any]:
    try:
        return preview.suggestions(_workspace(workspace))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/preview")
def get_preview(workspace: str = Query("")) -> Dict[str, Any]:
    try:
        return {"preview": preview.get(_workspace(workspace))}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/preview/start")
def start_preview(req: PreviewStart) -> Dict[str, Any]:
    workspace = _workspace(req.workspace)
    try:
        state = (
            preview.start_command(
                workspace,
                req.command,
                cwd=req.cwd,
                shell=req.shell,
                timeout=req.timeout,
            )
            if req.command.strip()
            else preview.start_static(workspace, req.target)
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    # Each start is a revision of the page it opens, so the Code tab can walk
    # back through what was previewed before.
    if not req.command.strip() and req.target.strip():
        try:
            target = (_Path(workspace) / req.target).resolve()
            target.relative_to(_Path(workspace).resolve())
            if target.is_file() and target.stat().st_size <= 512_000:
                preview_store.snapshot(
                    workspace,
                    req.target.replace("\\", "/"),
                    target.read_text(encoding="utf-8", errors="replace"),
                )
        except Exception:
            pass
    return {"preview": state}


@router.get("/preview/versions")
def preview_versions(
    workspace: str = Query(""), path: str = Query("")
) -> Dict[str, Any]:
    root = _workspace(workspace)
    return {"items": preview_store.list_versions(root, path)}


@router.get("/preview/version")
def preview_version(
    workspace: str = Query(""), path: str = Query(""), id: str = Query("")
) -> Dict[str, Any]:
    record = preview_store.read_version(_workspace(workspace), path, id)
    if not record:
        raise HTTPException(status_code=404, detail="That version no longer exists.")
    return record


@router.post("/preview/stop")
def stop_preview(req: PreviewStart) -> Dict[str, Any]:
    try:
        stopped = preview.stop(_workspace(req.workspace))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"stopped": stopped}


@router.get("/workspace")
def get_workspace() -> Dict[str, Any]:
    return agent_store.current_workspace()


@router.post("/workspace")
def set_workspace(req: WorkspaceRequest) -> Dict[str, Any]:
    try:
        return agent_store.resolve_workspace(req.path)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.delete("/workspace")
def reset_workspace() -> Dict[str, Any]:
    return agent_store.reset_workspace()
