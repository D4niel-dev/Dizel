"""Workspace-bound terminal sessions shared by the Agent panel and its tools.

A session owns one workspace root, one selected shell and a short run history.
The user-facing Terminal tab and the model's ``run_command`` tool resolve the
same session for a workspace, so a command approved in chat is visible in the
terminal panel and runs under the same cwd/environment rules.

The class deliberately does not keep a persistent interactive shell. Each run
is a child process in the session, which makes timeouts and stops reliable;
the session carries the workspace, shell and output history that both surfaces
need to feel continuous.
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_COMMAND_CHARS = 4000
MAX_RUN_OUTPUT = 240_000
MAX_RUNS = 30
MAX_TIMEOUT = 300
DEFAULT_TIMEOUT = 120


def default_shell() -> str:
    return "powershell" if sys.platform == "win32" else "bash"


def normalize_shell(value: str = "") -> str:
    normalized = (value or "").strip().lower()
    if sys.platform == "win32":
        if normalized == "cmd":
            return "cmd"
        if normalized == "bash":
            return "bash"
        if normalized in ("", "powershell", "pwsh"):
            return "powershell"
        raise ValueError(f"Unsupported shell: {value}")
    if normalized in ("", "bash", "sh"):
        return "bash"
    raise ValueError(f"Unsupported shell: {value}")


def command_spec(shell: str, command: str) -> List[str]:
    """The fixed argv used for a shell; the command is a single argument."""
    normalized = normalize_shell(shell)
    if normalized == "cmd":
        return ["cmd.exe", "/d", "/s", "/c", command]
    if normalized == "powershell":
        return [
            "powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
            "-Command", command,
        ]
    return ["bash", "-lc", command]


def _now() -> float:
    return time.time()


@dataclass
class TerminalRun:
    id: str
    command: str
    cwd: str
    shell: str
    timeout: int
    source: str
    task_id: str = ""
    status: str = "running"  # running | done | failed | stopped | timed_out
    exit_code: Optional[int] = None
    created: float = field(default_factory=_now)
    ended: float = 0.0
    chunks: List[Dict[str, str]] = field(default_factory=list)
    error: str = ""
    _chars: int = 0
    _capped: bool = False
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _event: threading.Event = field(default_factory=threading.Event)

    def append(self, stream: str, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self._capped:
                return
            room = MAX_RUN_OUTPUT - self._chars
            if len(text) >= room:
                self._capped = True
                text = text[: max(0, room)]
            if text:
                self.chunks.append({"stream": stream, "text": text})
                self._chars += len(text)
            if self._capped:
                self.chunks.append({"stream": "system", "text": "\n[output limit reached]\n"})

    def finish(self, status: str, code: Optional[int], error: str = "") -> None:
        with self._lock:
            if self._event.is_set():
                return
            self.status = status
            self.exit_code = code
            self.error = error
            self.ended = _now()
            if status == "timed_out":
                self.append("system", "\n[timed out]\n")
            self._event.set()

    @property
    def finished(self) -> bool:
        return self._event.is_set()

    def output(self) -> str:
        with self._lock:
            return "".join(chunk["text"] for chunk in self.chunks)

    def wait(self, seconds: float = 0) -> bool:
        return self._event.wait(timeout=seconds if seconds > 0 else None)

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            chunks = [dict(chunk) for chunk in self.chunks]
            elapsed = ((self.ended or _now()) - self.created) * 1000
        return {
            "id": self.id,
            "command": self.command,
            "cwd": self.cwd,
            "shell": self.shell,
            "timeout": self.timeout,
            "source": self.source,
            "task_id": self.task_id,
            "status": self.status,
            "exit_code": self.exit_code,
            "created": self.created,
            "ended": self.ended,
            "elapsed_ms": max(0, int(elapsed)),
            "chunks": chunks,
            "output": "".join(chunk["text"] for chunk in chunks),
            "error": self.error,
        }


class TerminalSession:
    """One workspace terminal, shared by the panel and the model tool."""

    def __init__(self, root: Path, shell: str = ""):
        self.root = root.resolve()
        self.id = "term_" + hashlib.sha1(str(self.root).encode("utf-8")).hexdigest()[:12]
        self.shell = normalize_shell(shell or default_shell())
        self._lock = threading.RLock()
        self._idle = threading.Condition(self._lock)
        self._runs: List[TerminalRun] = []
        self._active: Optional[TerminalRun] = None
        self._processes: Dict[str, subprocess.Popen] = {}
        self._revision = 0

    def _bump(self) -> None:
        self._revision += 1

    def set_shell(self, shell: str) -> None:
        normalized = normalize_shell(shell)
        with self._lock:
            if self._active is not None:
                raise ValueError("Stop the running command before switching shells.")
            self.shell = normalized
            self._bump()

    def _relative_dir(self, raw: str = "") -> Path:
        target = Path(str(raw or ".").strip() or ".").expanduser()
        if not target.is_absolute():
            target = self.root / target
        try:
            target = target.resolve(strict=True)
        except OSError as error:
            raise ValueError(f"No such folder: {raw}") from error
        try:
            target.relative_to(self.root)
        except ValueError as error:
            raise ValueError("That folder is outside the workspace.") from error
        if not target.is_dir():
            raise ValueError("The working directory must be a folder.")
        return target

    def run(
        self,
        command: str,
        *,
        cwd: str = "",
        shell: str = "",
        timeout: int = DEFAULT_TIMEOUT,
        source: str = "user",
        task_id: str = "",
    ) -> TerminalRun:
        text = str(command or "").strip()
        if not text:
            raise ValueError("No command provided.")
        if len(text) > MAX_COMMAND_CHARS:
            raise ValueError(f"Command is too long ({len(text):,} chars).")
        try:
            seconds = max(1, min(MAX_TIMEOUT, int(timeout or DEFAULT_TIMEOUT)))
        except (TypeError, ValueError):
            seconds = DEFAULT_TIMEOUT
        target = self._relative_dir(cwd)
        chosen = normalize_shell(shell) if shell else self.shell
        relative = target.relative_to(self.root).as_posix() or "."

        with self._lock:
            if self._active is not None:
                raise RuntimeError("The Agent terminal is busy.")
            run = TerminalRun(
                id="run_" + uuid.uuid4().hex[:10],
                command=text,
                cwd=relative,
                shell=chosen,
                timeout=seconds,
                source=str(source or "user")[:24],
                task_id=str(task_id or "")[:80],
            )
            self._runs.append(run)
            if len(self._runs) > MAX_RUNS:
                self._runs = self._runs[-MAX_RUNS:]
            self._active = run
            self._bump()

        env = {key: value for key, value in os.environ.items() if key != "ELECTRON_RUN_AS_NODE"}
        env["PYTHONUNBUFFERED"] = "1"
        env["TERM"] = "dumb"
        try:
            creationflags = 0
            if sys.platform == "win32":
                creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            process = subprocess.Popen(
                command_spec(chosen, text),
                cwd=str(target),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                creationflags=creationflags,
            )
        except OSError as error:
            run.finish("failed", None, f"Failed to start {chosen}: {error}")
            run.append("stderr", f"Failed to start {chosen}: {error}\n")
            with self._lock:
                self._active = None
                self._bump()
                self._idle.notify_all()
            return run

        with self._lock:
            self._processes[run.id] = process
        readers = [
            threading.Thread(target=self._read, args=(run, process.stdout, "stdout"), daemon=True),
            threading.Thread(target=self._read, args=(run, process.stderr, "stderr"), daemon=True),
        ]
        for reader in readers:
            reader.start()
        threading.Thread(
            target=self._wait,
            args=(run, process, readers, seconds),
            daemon=True,
        ).start()
        return run

    @staticmethod
    def _read(run: TerminalRun, stream: Any, kind: str) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                if isinstance(chunk, bytes):
                    text = chunk.decode("utf-8", errors="replace")
                else:
                    text = str(chunk)
                run.append(kind, text)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _kill(self, process: subprocess.Popen) -> None:
        try:
            if sys.platform == "win32" and process.pid:
                subprocess.run(
                    ["taskkill", "/pid", str(process.pid), "/t", "/f"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                )
            elif process.pid:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:
                process.kill()
        except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:
                pass

    def _wait(
        self,
        run: TerminalRun,
        process: subprocess.Popen,
        readers: List[threading.Thread],
        seconds: int,
    ) -> None:
        timed_out = False
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill(process)
            try:
                code = process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                code = None
        except OSError:
            code = None
        for reader in readers:
            reader.join(timeout=3)
        if timed_out:
            status = "timed_out"
        elif run.status == "stopped":
            status = "stopped"
        else:
            status = "done" if code == 0 else "failed"
        run.finish(status, code)
        with self._lock:
            self._processes.pop(run.id, None)
            if self._active is run:
                self._active = None
            self._bump()
            self._idle.notify_all()

    def stop(self, run_id: str = "") -> bool:
        with self._lock:
            run = self._active
            if run is None or (run_id and run.id != run_id):
                return False
            run.status = "stopped"
            run.append("system", "\n[stopping]\n")
            process = self._processes.get(run.id)
        if process is not None:
            self._kill(process)
        return True

    def clear(self) -> None:
        with self._lock:
            if self._active is not None:
                raise RuntimeError("Stop the running command before clearing the terminal.")
            self._runs.clear()
            self._bump()

    def wait_idle(self, seconds: float = 0) -> bool:
        deadline = time.monotonic() + max(0.0, seconds)
        with self._idle:
            while self._active is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(timeout=min(remaining, 0.2))
            return True

    def runs(self) -> List[TerminalRun]:
        with self._lock:
            return list(self._runs)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            active = self._active.id if self._active else ""
            revision = self._revision
            runs = [run.to_dict() for run in self._runs]
        return {
            "id": self.id,
            "root": str(self.root),
            "shell": self.shell,
            "active_run_id": active,
            "revision": revision,
            "runs": runs,
        }


_REGISTRY_LOCK = threading.RLock()
_SESSIONS: Dict[str, TerminalSession] = {}


def _workspace(path: str) -> Path:
    raw = str(path or "").strip()
    if not raw:
        raise ValueError("A workspace is required.")
    try:
        target = Path(raw).expanduser().resolve(strict=True)
    except OSError as error:
        raise ValueError(f"No such folder: {raw}") from error
    if not target.is_dir():
        raise ValueError("The workspace must be a folder.")
    return target


def _key(path: Path) -> str:
    value = str(path)
    return value.casefold() if sys.platform == "win32" else value


def ensure_session(workspace: str, shell: str = "") -> TerminalSession:
    root = _workspace(workspace)
    key = _key(root)
    with _REGISTRY_LOCK:
        session = _SESSIONS.get(key)
        if session is None:
            session = TerminalSession(root, shell or default_shell())
            _SESSIONS[key] = session
        elif shell and normalize_shell(shell) != session.shell and not session.snapshot()["active_run_id"]:
            session.set_shell(shell)
        return session


def get_session(session_id: str) -> Optional[TerminalSession]:
    with _REGISTRY_LOCK:
        for session in _SESSIONS.values():
            if session.id == session_id:
                return session
    return None


def find_run(run_id: str) -> Tuple[Optional[TerminalSession], Optional[TerminalRun]]:
    with _REGISTRY_LOCK:
        sessions = list(_SESSIONS.values())
    for session in sessions:
        for run in session.runs():
            if run.id == run_id:
                return session, run
    return None, None


def stop_all() -> None:
    with _REGISTRY_LOCK:
        sessions = list(_SESSIONS.values())
    for session in sessions:
        run = session._active  # noqa: SLF001 - shutdown path
        if run is not None:
            session.stop(run.id)


def stop_agent_runs() -> None:
    """Stop model-started commands, never a command the user started by hand.

    Pressing Stop in chat must not leave a shell child running behind a tool
    call that is already cancelled. The manual terminal keeps its own run so a
    user command is not killed by an unrelated chat stop.
    """
    with _REGISTRY_LOCK:
        sessions = list(_SESSIONS.values())
    for session in sessions:
        run = session._active  # noqa: SLF001 - stop path
        if run is not None and run.source == "agent":
            session.stop(run.id)


def reset() -> None:
    """Drop in-memory sessions. Only for tests and app shutdown."""
    stop_all()
    with _REGISTRY_LOCK:
        _SESSIONS.clear()
