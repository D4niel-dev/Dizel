"""Live, local previews for Agent work.

A preview is deliberately separate from the shared terminal: a dev server has
to outlive the command that started it, while the terminal owns exactly one
foreground command at a time. Static pages are served by a tiny loopback HTTP
server; a project command is kept alive in its own process group and its local
URL is detected from its output.
"""

from __future__ import annotations

from . import preview_store

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

from .terminal import command_spec, normalize_shell

MAX_OUTPUT = 24_000
MAX_HTML = 24
INDEX_NAMES = ("index.html", "index.htm")
INDEX_PATHS = (
    "index.html",
    "index.htm",
    "public/index.html",
    "dist/index.html",
    "build/index.html",
    "src/index.html",
    "site/index.html",
)
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
LOCAL_URL = re.compile(
    r"https?://(?:localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0)(?::\d+)?(?:/[^\s<>]*)?",
    re.IGNORECASE,
)
LOCAL_HOST = re.compile(r"\b(?:localhost|127\.0\.0\.1):(\d{2,5})\b", re.IGNORECASE)
PORT_WORD = re.compile(r"\bport\s+(\d{2,5})\b", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _workspace(path: str) -> Path:
    raw = str(path or "").strip()
    if not raw:
        raise ValueError("A workspace is required.")
    try:
        root = Path(raw).expanduser().resolve(strict=True)
    except OSError as error:
        raise ValueError(f"No such folder: {raw}") from error
    if not root.is_dir():
        raise ValueError("The workspace must be a folder.")
    return root


def _key(path: Path) -> str:
    value = str(path)
    return value.casefold() if sys.platform == "win32" else value


def _inside(root: Path, raw: str) -> Path:
    value = str(raw or "").strip().strip(chr(34))
    target = Path(value).expanduser()
    if not target.is_absolute():
        target = root / target
    try:
        target = target.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"No such file or folder: {raw}") from error
    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError("Preview targets must stay inside the workspace.") from error
    return target


def _skip_part(part: str) -> bool:
    # Hidden folders are caches, tool state, or test fixtures. They are not
    # pages the user is working on, and listing them buried the real project.
    if part.startswith("."):
        return True
    return part in {
        "node_modules", "venv", "__pycache__", "coverage",
        "test-results", "playwright-report", "_site", "dist", "build",
    }


def _html_entries(root: Path) -> List[Dict[str, str]]:
    found: List[Path] = []
    seen: set[str] = set()
    for rel in INDEX_PATHS:
        candidate = root / rel
        if candidate.is_file():
            key = str(candidate).casefold()
            if key not in seen:
                seen.add(key)
                found.append(candidate)
    for base, dirs, files in os.walk(root):
        current = Path(base)
        try:
            depth = len(current.relative_to(root).parts)
        except ValueError:
            depth = 3
        if depth >= 3:
            dirs[:] = []
        dirs[:] = [name for name in dirs if not _skip_part(name)]
        for name in files:
            if not name.lower().endswith((".html", ".htm")):
                continue
            path = current / name
            key = str(path).casefold()
            if key in seen:
                continue
            seen.add(key)
            found.append(path)
            if len(found) >= MAX_HTML:
                break
        if len(found) >= MAX_HTML:
            break
    # A landing page beats an alphabetized 404. Prefer an index page, then a
    # shallow page, and never offer an error document as the place to start.
    error_pages = {"404.html", "500.html", "error.html"}
    found = [path for path in found if path.name.lower() not in error_pages]

    def rank(path: Path) -> tuple[int, int, str]:
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = path
        depth = max(0, len(relative.parts) - 1)
        is_index = 0 if path.name.lower() in ("index.html", "index.htm") else 1
        return (is_index, depth, relative.as_posix().casefold())

    found.sort(key=rank)
    rows = []
    for path in found[:MAX_HTML]:
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            continue
        rows.append({"path": rel, "name": path.name})
    return rows


def _package_commands(root: Path) -> List[Dict[str, str]]:
    manifest = root / "package.json"
    if not manifest.is_file():
        return []
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    scripts = data.get("scripts") if isinstance(data, dict) else None
    if not isinstance(scripts, dict):
        return []
    manager = "npm"
    if (root / "pnpm-lock.yaml").is_file():
        manager = "pnpm"
    elif (root / "yarn.lock").is_file():
        manager = "yarn"
    elif (root / "bun.lockb").is_file() or (root / "bun.lock").is_file():
        manager = "bun"
    order = ("dev", "start", "preview", "serve", "develop")
    names = [name for name in order if name in scripts]
    names += [name for name in scripts if name not in names][:4]
    rows = []
    for name in names[:8]:
        command = str(scripts.get(name) or "").strip()
        if not command:
            continue
        rows.append({"name": name, "command": f"{manager} run {name}"})
    return rows


def suggestions(workspace: str) -> Dict[str, Any]:
    root = _workspace(workspace)
    return {"files": _html_entries(root), "commands": _package_commands(root)}


def _normalize_url(raw: str) -> str:
    url = raw.strip().rstrip(".,;:)]}")
    url = url.replace("0.0.0.0", "127.0.0.1")
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "http://" + url
    return url


def _local_url_from(output: str) -> str:
    text = ANSI.sub("", output or "")
    match = LOCAL_URL.search(text)
    if match:
        return _normalize_url(match.group(0))
    match = LOCAL_HOST.search(text)
    if match:
        return f"http://127.0.0.1:{match.group(1)}/"
    match = PORT_WORD.search(text)
    if match:
        return f"http://127.0.0.1:{match.group(1)}/"
    return ""


def _reachable(url: str) -> bool:
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host not in {"localhost", "127.0.0.1", "::1"}:
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return False
    hosts = ["127.0.0.1", "::1"] if host == "localhost" else [host]
    for candidate in hosts:
        try:
            with socket.create_connection((candidate, port), timeout=0.7):
                return True
        except OSError:
            continue
    return False


_HIDDEN_TARGET = "__dizel_preview_hidden__"


class _Handler(SimpleHTTPRequestHandler):
    """Static previews never expose a directory listing or hidden files."""

    def translate_path(self, path: str) -> str:
        # A preview page runs in the same loopback origin as every asset under
        # the workspace. Hidden paths (.env, .git, caches) are not website
        # assets, so keep them off that origin even when someone asks directly.
        target = super().translate_path(path)
        try:
            relative = Path(target).relative_to(self.directory)
        except ValueError:
            return target
        if any(part.startswith(".") for part in relative.parts):
            return str(Path(self.directory) / _HIDDEN_TARGET)
        return target

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def list_directory(self, path: str):
        self.send_error(404, "No index.html in this preview")
        return None

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        clean = unquote(parsed.path)
        target = self.translate_path(clean)
        if Path(target).name == _HIDDEN_TARGET:
            self.send_error(404, "Not found")
            return
        leaf = clean.rstrip("/").rsplit("/", 1)[-1]
        if clean not in ("", "/") and not Path(target).exists() and "." not in leaf:
            self.path = "/index.html"
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        return


class PreviewSession:
    """One workspace preview, either a static page or a live command."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.id = "pv_" + hashlib.sha1(str(self.root).encode("utf-8")).hexdigest()[:12]
        self._lock = threading.RLock()
        self._reset()

    def _reset(self) -> None:
        self.mode = ""
        self.status = "stopped"
        self.url = ""
        self.target = ""
        self.command = ""
        self.entry = ""
        self.error = ""
        self.output = ""
        self.port = 0
        self.started = ""
        self._server: Optional[ThreadingHTTPServer] = None
        self._process: Optional[subprocess.Popen] = None
        self._stopping = False
        self._watch_stop: Optional[threading.Event] = None
        self._watch_thread: Optional[threading.Thread] = None

    def _stop_watch(self) -> None:
        stop = self._watch_stop
        self._watch_stop = None
        self._watch_thread = None
        if stop is not None:
            stop.set()

    def _start_watch(self, entry: Path, relative: str) -> None:
        """Snapshot the page whenever it is written while the preview is live.

        A dev server already reloads on save; this is the file-side twin of
        that, so the Code tab's history follows edits, not just restarts.
        """
        self._stop_watch()
        stop = threading.Event()
        self._watch_stop = stop

        def loop() -> None:
            last: Optional[str] = None
            try:
                last = entry.read_text(encoding="utf-8", errors="replace")
            except OSError:
                last = None
            while not stop.wait(0.8):
                try:
                    text = entry.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if text == last:
                    continue
                last = text
                try:
                    preview_store.snapshot(str(self.root), relative, text)
                except Exception:
                    pass

        self._watch_thread = threading.Thread(target=loop, daemon=True)
        self._watch_thread.start()

    def _append(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self.output = (self.output + text)[-MAX_OUTPUT:]

    def _fail(self, message: str) -> None:
        with self._lock:
            if self.status == "stopped":
                return
            self.status = "failed"
            self.error = message

    def start_static(self, target: str = "") -> Dict[str, Any]:
        try:
            if target:
                chosen = _inside(self.root, target)
                if chosen.is_dir():
                    entry = next((chosen / name for name in INDEX_NAMES if (chosen / name).is_file()), None)
                    if entry is None:
                        raise ValueError("That folder has no index.html to preview.")
                    base = chosen
                else:
                    if chosen.suffix.lower() not in (".html", ".htm"):
                        raise ValueError("Only HTML pages can be previewed this way.")
                    entry = chosen
                    base = chosen.parent
            else:
                entry = None
                base = self.root
                for rel in INDEX_PATHS:
                    candidate = self.root / rel
                    if candidate.is_file():
                        entry = candidate
                        base = candidate.parent
                        break
                if entry is None:
                    pages = _html_entries(self.root)
                    if not pages:
                        raise ValueError("No HTML page found. Run the project dev command instead.")
                    entry = self.root / pages[0]["path"]
                    base = entry.parent
        except ValueError as error:
            raise error

        self.stop()
        with self._lock:
            self._reset()
            self.mode = "static"
            self.status = "starting"
            self.started = _now_iso()
        try:
            handler = lambda *args, **kwargs: _Handler(  # noqa: E731
                *args, directory=str(base), **kwargs
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            server.daemon_threads = True
            port = int(server.server_address[1])
            threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
            ).start()
        except OSError as error:
            self._fail(f"Could not start the preview server: {error}")
            return self.snapshot()

        relative = entry.relative_to(base).as_posix()
        url_path = "/" if relative in INDEX_NAMES else "/" + relative
        with self._lock:
            self._server = server
            self.port = port
            self.url = f"http://127.0.0.1:{port}{url_path}"
            self.target = entry.relative_to(self.root).as_posix()
            self.entry = entry.name
            self.status = "ready"
        self._start_watch(entry, self.target)
        return self.snapshot()

    def start_command(
        self, command: str, cwd: str = "", shell: str = "", timeout: int = 30
    ) -> Dict[str, Any]:
        text = str(command or "").strip()
        if not text:
            raise ValueError("No command provided.")
        if len(text) > 4000:
            raise ValueError("That command is too long.")
        try:
            seconds = max(5, min(120, int(timeout or 30)))
        except (TypeError, ValueError):
            seconds = 30
        try:
            chosen_shell = normalize_shell(shell)
            workdir = _inside(self.root, cwd) if cwd else self.root
        except ValueError:
            raise
        if not workdir.is_dir():
            raise ValueError("The preview command needs a folder to run in.")

        self.stop()
        with self._lock:
            self._reset()
            self.mode = "command"
            self.status = "starting"
            self.command = text
            self.target = workdir.relative_to(self.root).as_posix() or "."
            self.started = _now_iso()

        env = {key: value for key, value in os.environ.items() if key != "ELECTRON_RUN_AS_NODE"}
        env["PYTHONUNBUFFERED"] = "1"
        env["TERM"] = "dumb"
        env["BROWSER"] = "none"
        try:
            creationflags = 0
            kwargs: Dict[str, Any] = {}
            if sys.platform == "win32":
                creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True
            process = subprocess.Popen(
                command_spec(chosen_shell, text),
                cwd=str(workdir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
                **kwargs,
            )
        except (OSError, ValueError) as error:
            self._fail(f"Could not start the preview command: {error}")
            return self.snapshot()

        with self._lock:
            self._process = process
        threading.Thread(target=self._read, args=(process.stdout,), daemon=True).start()
        threading.Thread(target=self._read, args=(process.stderr,), daemon=True).start()
        threading.Thread(target=self._watch, args=(process, seconds), daemon=True).start()
        return self.snapshot()

    def _read(self, stream: Any) -> None:
        if stream is None:
            return
        try:
            for line in stream:
                self._append(line)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _watch(self, process: subprocess.Popen, timeout: int) -> None:
        deadline = time.monotonic() + timeout
        found = ""
        while time.monotonic() < deadline:
            with self._lock:
                if self.status == "stopped":
                    return
                output = self.output
            if process.poll() is not None:
                self._fail(
                    f"The preview command exited before a local URL appeared "
                    f"(exit {process.returncode}).\n{self._tail()}"
                )
                return
            candidate = _local_url_from(output)
            if candidate and _reachable(candidate):
                found = candidate
                break
            time.sleep(0.35)
        if not found:
            self._kill(process)
            self._fail(
                "No local URL appeared. Start the server on localhost and try again.\n"
                + self._tail()
            )
            return
        with self._lock:
            if self.status == "stopped":
                return
            self.url = found
            parsed = urlparse(found)
            self.port = parsed.port or 0
            self.status = "ready"
            self.error = ""
        threading.Thread(target=self._monitor, args=(process,), daemon=True).start()

    def _tail(self, limit: int = 1200) -> str:
        """The end of the command's own output — the reason it failed.

        Without this the caller only saw "exit 1" and could not tell a port
        clash from a missing dependency, so the agent retried blind.
        """
        with self._lock:
            output = self.output or ""
        text = output.strip()
        if not text:
            return ""
        if "address already in use" in text.lower() or "only one usage of each socket" in text.lower():
            text += "\nThat port is already taken — stop the previous preview or use another port."
        return text[-limit:]

    def _monitor(self, process: subprocess.Popen) -> None:
        try:
            code = process.wait()
        except OSError:
            return
        with self._lock:
            if self.status == "stopped" or self._stopping:
                return
            if self.status == "ready":
                self.status = "failed"
                self.error = f"The preview server stopped (exit {code})."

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
                os.killpg(os.getpgid(process.pid), 9)
            else:
                process.kill()
        except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:
                pass

    def stop(self) -> bool:
        self._stop_watch()
        with self._lock:
            server = self._server
            process = self._process
            self._server = None
            self._process = None
            self._stopping = True
            active = self.status in ("starting", "ready")
            self.status = "stopped"
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        if process is not None:
            self._kill(process)
            try:
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        return active

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "root": str(self.root),
                "mode": self.mode,
                "status": self.status,
                "url": self.url,
                "target": self.target,
                "entry": self.entry,
                "command": self.command,
                "error": self.error,
                "output": self.output[-6000:],
                "port": self.port,
                "started": self.started,
            }


_REGISTRY_LOCK = threading.RLock()
_SESSIONS: Dict[str, PreviewSession] = {}


def _session(workspace: str) -> PreviewSession:
    root = _workspace(workspace)
    key = _key(root)
    with _REGISTRY_LOCK:
        session = _SESSIONS.get(key)
        if session is None:
            session = PreviewSession(root)
            _SESSIONS[key] = session
        return session


def start_static(workspace: str, target: str = "") -> Dict[str, Any]:
    return _session(workspace).start_static(target)


def start_command(
    workspace: str, command: str, cwd: str = "", shell: str = "", timeout: int = 30
) -> Dict[str, Any]:
    return _session(workspace).start_command(command, cwd=cwd, shell=shell, timeout=timeout)


def get(workspace: str) -> Optional[Dict[str, Any]]:
    root = _workspace(workspace)
    with _REGISTRY_LOCK:
        session = _SESSIONS.get(_key(root))
    if session is None:
        return None
    state = session.snapshot()
    return state if state.get("status") != "stopped" else None


def stop(workspace: str) -> bool:
    root = _workspace(workspace)
    key = _key(root)
    with _REGISTRY_LOCK:
        session = _SESSIONS.pop(key, None)
    return bool(session and session.stop())


def stop_all() -> None:
    with _REGISTRY_LOCK:
        sessions = list(_SESSIONS.values())
        _SESSIONS.clear()
    for session in sessions:
        session.stop()


def reset() -> None:
    stop_all()