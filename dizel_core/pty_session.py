"""A persistent shell per workspace, streamed to the terminal panel.

The one-shot runner in ``terminal.py`` stays for the model's approved commands,
but a terminal has to behave like a terminal: a prompt you can type at, a cwd
that persists, Ctrl+C, colours. That needs a PTY, so this module owns one shell
process per workspace and fans its output out to whoever is watching.
"""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path
from typing import Dict, List, Optional

try:
    from winpty import PtyProcess
except Exception:  # pragma: no cover - reported when a session is requested
    PtyProcess = None  # type: ignore[assignment]

MAX_BUFFER = 200_000

_lock = threading.RLock()
_sessions: Dict[str, "PtySession"] = {}


def default_shell() -> str:
    if os.name == "nt":
        return "powershell.exe"
    return os.environ.get("SHELL") or "/bin/bash"


class PtySession:
    """One shell process, its scrollback, and its subscribers."""

    def __init__(self, root: Path, shell: str = "") -> None:
        self.root = Path(root).resolve()
        self.shell = shell or default_shell()
        self._lock = threading.RLock()
        self._subs: List[queue.Queue] = []
        self._buffer = ""
        self._closed = False
        self._proc = None
        self._reader: Optional[threading.Thread] = None
        self._start()

    # ── lifecycle ─────────────────────────────────────────────────────
    def _start(self) -> None:
        if PtyProcess is None:
            raise RuntimeError(
                "pywinpty is not installed, so no interactive shell is available."
            )
        self._proc = PtyProcess.spawn(
            self.shell, cwd=str(self.root), dimensions=(30, 120)
        )
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while True:
            try:
                chunk = self._proc.read(4096)
            except Exception:
                break
            if not chunk:
                continue
            with self._lock:
                self._buffer = (self._buffer + chunk)[-MAX_BUFFER:]
                subs = list(self._subs)
            for sub in subs:
                try:
                    sub.put_nowait(chunk)
                except queue.Full:
                    pass
        self._closed = True
        with self._lock:
            subs = list(self._subs)
        for sub in subs:
            try:
                sub.put_nowait(None)
            except queue.Full:
                pass

    def restart(self, shell: str = "") -> None:
        self.stop()
        if shell:
            self.shell = shell
        with self._lock:
            self._buffer = ""
        self._start()

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate(force=True)
            except Exception:
                pass

    # ── io ────────────────────────────────────────────────────────────
    def write(self, data: str) -> None:
        if self._proc is None or self._closed:
            return
        try:
            self._proc.write(data)
        except Exception:
            pass

    def resize(self, cols: int, rows: int) -> None:
        if self._proc is None:
            return
        try:
            self._proc.setwinsize(max(5, rows), max(20, cols))
        except Exception:
            pass

    def snapshot(self) -> str:
        with self._lock:
            return self._buffer

    def subscribe(self) -> queue.Queue:
        sub: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: queue.Queue) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)


def get(root: Path, shell: str = "") -> PtySession:
    key = str(Path(root).resolve())
    with _lock:
        session = _sessions.get(key)
        if session is None:
            session = PtySession(root, shell)
            _sessions[key] = session
        elif shell and shell != session.shell:
            session.restart(shell)
        return session


def stop_all() -> None:
    with _lock:
        sessions = list(_sessions.values())
        _sessions.clear()
    for session in sessions:
        session.stop()
