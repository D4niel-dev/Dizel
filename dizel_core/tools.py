"""Tools the model can call.

Small local models have no native function calling, so the protocol is textual and
deliberately blunt — a tag the model can learn from one example:

    <tool name="read_file">{"path": "README.md", "start": 1, "end": 40}</tool>

The harness finds those, runs them, and feeds the result back for another round.

Design rules, all of which exist to keep a 1.6B model from making a mess:

* **Reviewed writes.** `write_file` and `edit_file` change files only after the
  calling surface shows a diff and the user approves it. `delete_file` moves a
  file to the recycle bin, but only after an explicit per-call approval — it is
  never auto-approved by any trust setting. `run_command` executes one shell
  command only after a per-call review. The sole exception is an Agent task the
  user explicitly starts in Full access: that skips the command prompt for that
  task's own run only, never globally.
* **Bounded.** Every tool caps its output. An unbounded result would blow the
  2,048-token window in one call and take the conversation with it.
* **Off by default.** The prompt block costs tokens on every request, so tools are
  opt-in per session (`set_enabled`).
"""

from __future__ import annotations

import ast
import difflib
import json
import math
import operator
import os
import re
import shutil
import stat
import time
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List
from urllib.parse import quote_plus

MAX_FILE_CHARS = 6000
MAX_ENTRIES = 60
MAX_MATCHES = 40
MAX_SCAN_FILES = 400
MAX_FETCH_CHARS = 3000
MAX_WRITE_CHARS = 120_000
MAX_DIFF_CHARS = 80_000
MAX_UI_RESULT_CHARS = 14_000
MAX_UI_CONTENT_CHARS = 20_000

BLOCKED_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".dll", ".exe", ".bin", ".pt", ".gguf", ".safetensors",
    ".zip", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".mp4", ".wav", ".pdf", ".model",
}
BLOCKED_PARTS = {"node_modules", ".git", "__pycache__", ".venv", "dist", ".next"}


# ── Session toggle ───────────────────────────────────────────────────────────
_ENABLED = False

# Small local models stall when handed a long tool menu: gemma4:e2b answers
# nothing at all at eight tools and works at six. Compact mode advertises the
# six the agent actually needs for a code task.
_CORE_TOOLS = ("read_file", "list_dir", "grep", "write_file", "edit_file", "plan")
# An Agent run trades the optional plan tool for the two it needs to verify its
# own work. Seven schemas is still comfortably short; eight stalled small local
# models, so `plan` gives way rather than simply adding to the menu.
_AGENT_CORE_TOOLS = (
    "read_file",
    "list_dir",
    "grep",
    "write_file",
    "edit_file",
    "run_command",
    "preview",
)


def set_enabled(value: bool) -> None:
    global _ENABLED
    _ENABLED = bool(value)


def compact_enabled() -> bool:
    """Whether the prompt should advertise only the core tools."""
    try:
        from .config_manager import ConfigManager

        return bool(ConfigManager.load().get("tools", {}).get("compact", False))
    except Exception:
        return False


def set_compact(enabled: bool) -> None:
    from .config_manager import ConfigManager

    cfg = ConfigManager.load()
    if not isinstance(cfg.get("tools"), dict):
        cfg["tools"] = {}
    cfg["tools"]["compact"] = bool(enabled)
    ConfigManager.save(cfg)


def is_enabled() -> bool:
    return _ENABLED


@dataclass(frozen=True)
class FileChange:
    """One reviewed file change; the approval modal renders this."""

    tool: str
    path: str
    action: str
    diff: str
    additions: int
    deletions: int


@dataclass(frozen=True)
class PlanChange:
    """One reviewed plan; the approval UI renders this."""

    task: str
    steps: tuple[str, ...]
    tool: str = "plan"


@dataclass(frozen=True)
class CommandChange:
    """One reviewed shell command; Full access is scoped to one Agent run."""

    tool: str
    command: str
    cwd: str
    shell: str
    timeout: int = 30
    session_id: str = ""
    source: str = "agent"
    task_id: str = ""


@dataclass
class Tool:
    name: str
    description: str
    args: Dict[str, str]
    run: Callable[..., str]
    requires_approval: bool = False
    approval_verb: str = "Write"

    def schema(self) -> str:
        args = ", ".join(f'"{k}": {v}' for k, v in self.args.items())
        return f'<tool name="{self.name}">{{{args}}}</tool>  — {self.description}'


_UI_META = threading.local()


def _ui_begin() -> None:
    _UI_META.current = {}


def _ui_record(**values: Any) -> None:
    meta = getattr(_UI_META, "current", None)
    if isinstance(meta, dict):
        meta.update({key: value for key, value in values.items() if value is not None})


def _ui_end() -> Dict[str, Any]:
    meta = getattr(_UI_META, "current", None)
    _UI_META.current = None
    return meta if isinstance(meta, dict) else {}


# ── Helpers ──────────────────────────────────────────────────────────────────
def _skip(path: Path) -> bool:
    if any(part in BLOCKED_PARTS for part in path.parts):
        return True
    return path.suffix.lower() in BLOCKED_SUFFIXES


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# ── Files ────────────────────────────────────────────────────────────────────
def _read_file(path: str, start: int = 1, end: int = 0) -> str:
    target = _anchor(path)
    if not target.exists():
        return f"No such file: {path}"
    if not target.is_file():
        return f"Not a file: {path}"
    if target.suffix.lower() in BLOCKED_SUFFIXES:
        return f"Refusing to read {target.suffix} files — binary or archive."
    try:
        text = _read_text(target)
    except OSError as error:
        return f"Could not read {path}: {error}"

    lines = text.splitlines()
    total = len(lines)
    # Ranges matter: a model reading a 900-line file wastes the whole window on
    # the first tool call and then cannot fit the answer.
    lo = max(1, int(start or 1))
    hi = int(end) if end else min(total, lo + 199)
    hi = max(lo, min(hi, total))
    chunk = "\n".join(lines[lo - 1 : hi])

    if len(chunk) > MAX_FILE_CHARS:
        chunk = chunk[:MAX_FILE_CHARS] + "\n[truncated]"
    header = f"{path} — lines {lo}-{hi} of {total}\n"
    return header + (chunk or "(empty)")


def _list_dir(path: str = ".", pattern: str = "") -> str:
    target = _anchor(path)
    if not target.exists():
        return f"No such directory: {path}"
    if not target.is_dir():
        return f"Not a directory: {path}"

    entries = [e for e in target.iterdir() if not _skip(e)]
    if pattern:
        needle = pattern.lower().replace("*", "")
        entries = [e for e in entries if needle in e.name.lower()]
    entries.sort(key=lambda p: (not p.is_dir(), p.name.lower()))

    rows = []
    for entry in entries[:MAX_ENTRIES]:
        if entry.is_dir():
            rows.append(f"  {entry.name}/")
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            rows.append(f"  {entry.name}  ({size:,} bytes)")
    if len(entries) > MAX_ENTRIES:
        rows.append(f"  … {len(entries) - MAX_ENTRIES} more")
    return "\n".join(rows) or "(empty directory)"


def _find_files(pattern: str = "*", path: str = ".") -> str:
    root = _anchor(path)
    if not root.exists():
        return f"No such directory: {path}"
    matches = []
    for candidate in root.rglob(pattern or "*"):
        if _skip(candidate) or not candidate.is_file():
            continue
        matches.append(candidate)
        if len(matches) >= MAX_MATCHES:
            break
    if not matches:
        return f"No files matching {pattern!r} under {path}."
    return "\n".join(f"  {m}" for m in matches)


def _grep(pattern: str, path: str = ".", glob: str = "*") -> str:
    root = _anchor(path)
    if not root.exists():
        return f"No such path: {path}"
    try:
        rx = re.compile(pattern)
    except re.error as error:
        return f"Bad pattern: {error}"

    targets = [root] if root.is_file() else [
        p for p in root.rglob(glob or "*") if p.is_file() and not _skip(p)
    ]
    hits: List[str] = []
    scanned = 0
    for file in targets[:MAX_SCAN_FILES]:
        scanned += 1
        try:
            for number, line in enumerate(_read_text(file).splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{file}:{number}: {line.strip()[:140]}")
                    if len(hits) >= MAX_MATCHES:
                        break
        except (OSError, UnicodeDecodeError):
            continue
        if len(hits) >= MAX_MATCHES:
            break

    if not hits:
        return f"No matches for {pattern!r} ({scanned} files scanned)."
    tail = "" if len(hits) < MAX_MATCHES else "\n[stopped at the match limit]"
    return "\n".join(hits) + tail


def _file_info(path: str) -> str:
    target = Path(path).expanduser()
    if not target.exists():
        return f"No such path: {path}"
    stat = target.stat()
    stamp = datetime.fromtimestamp(stat.st_mtime).strftime("%d %B %Y %H:%M")
    if target.is_dir():
        count = sum(1 for _ in target.iterdir())
        return f"{path}\ndirectory · {count} entries · modified {stamp}"
    try:
        lines = len(_read_text(target).splitlines())
    except (OSError, UnicodeDecodeError):
        lines = 0
    return f"{path}\n{stat.st_size:,} bytes · {lines:,} lines · modified {stamp}"


# ── Reviewed writes ──────────────────────────────────────────────────────────
# The Agent surface can point writes at a folder the user picked, instead of the
# directory the sidecar happened to start in. This is a deliberate, single-user
# override: the desktop calls set_project_root when a task starts and clears it
# when the user returns to Chat. Reads stay unrestricted either way.
_PROJECT_ROOT: Path | None = None
_PROJECT_ROOT_LOCK = threading.RLock()


def set_project_root(path: str | Path) -> Path:
    """Restrict reviewed writes to *path* and return the resolved folder."""
    target = Path(path).expanduser().resolve(strict=True)
    if not target.is_dir():
        raise ValueError("The project root must be a folder.")
    global _PROJECT_ROOT
    with _PROJECT_ROOT_LOCK:
        _PROJECT_ROOT = target
    return target


def clear_project_root() -> None:
    """Return reviewed writes to the sidecar's launch directory."""
    global _PROJECT_ROOT
    with _PROJECT_ROOT_LOCK:
        _PROJECT_ROOT = None


def project_root() -> Path:
    with _PROJECT_ROOT_LOCK:
        root = _PROJECT_ROOT
    return root or Path.cwd().resolve()


def _project_root() -> Path:
    return project_root()


def _anchor(raw: str) -> Path:
    """Resolve a tool path the way the user reads it.

    Relative paths belong to the task's workspace, not to whatever folder the
    sidecar happened to start in — otherwise an Agent run on another project
    reads this repo's README instead of the one it was pointed at. Absolute
    paths are still honoured as given.
    """
    value = str(raw or ".").strip().strip("\"'") or "."
    path = Path(value).expanduser()
    return path if path.is_absolute() else (_project_root() / path)


def _resolve_write(path: str) -> tuple[Path | None, str]:
    raw = str(path or "").strip().strip("\"'")
    if not raw:
        return None, "No path given."
    root = _project_root()
    target = Path(raw).expanduser()
    if not target.is_absolute():
        target = root / target
    try:
        target = target.resolve(strict=False)
    except OSError as error:
        return None, f"Invalid path: {error}"
    try:
        relative = target.relative_to(root)
    except ValueError:
        return None, "File changes are limited to the current project directory."
    if any(part in BLOCKED_PARTS for part in relative.parts):
        return None, "Refusing to write generated, binary, or VCS internals."
    if target.suffix.lower() in BLOCKED_SUFFIXES:
        return None, "Refusing to write binary or archive files."
    if target.exists() and not target.is_file():
        return None, "Not a regular file."
    return target, ""


def _read_for_edit(path: Path) -> tuple[str | None, str]:
    if not path.exists():
        return "", ""
    try:
        if path.stat().st_size > MAX_WRITE_CHARS:
            return None, "File is too large to edit safely."
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as handle:
            return handle.read(), ""
    except OSError as error:
        return None, f"Could not read file: {error}"


def _diff_change(before: str, after: str, display: str) -> tuple[str | None, int, int, str]:
    before_lines = before.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    after_lines = after.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{display}",
            tofile=f"b/{display}",
            lineterm="",
        )
    )
    diff = "\n".join(lines)
    additions = sum(
        1 for line in lines if line.startswith("+") and not line.startswith("+++")
    )
    deletions = sum(
        1 for line in lines if line.startswith("-") and not line.startswith("---")
    )
    if len(diff) > MAX_DIFF_CHARS:
        return None, additions, deletions, "Diff is too large to review safely."
    return diff, additions, deletions, ""


def _approved(
    change: FileChange | CommandChange,
    approve: Callable[[FileChange | CommandChange], bool] | None,
    verb: str = "Write",
) -> tuple[bool, str]:
    if approve is None:
        return False, f"{verb} refused: this surface cannot approve this action."
    try:
        if approve(change):
            return True, ""
    except Exception as error:
        return False, f"{verb} refused: approval failed ({error})."
    return False, f"{verb} cancelled."


def _atomic_write(target: Path, text: str) -> None:
    parent = target.parent
    if not parent.is_dir():
        raise OSError(f"Parent directory does not exist: {parent}")
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".dizel.tmp", dir=parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _folder_target(path: str) -> tuple:
    """Resolve a folder path under the project root (created later)."""
    raw = str(path or "").strip().strip("\"'")
    if not raw:
        return None, "No path given."
    root = _project_root()
    target = Path(raw).expanduser()
    if not target.is_absolute():
        target = root / target
    try:
        target = target.resolve(strict=False)
    except OSError as error:
        return None, f"Invalid path: {error}"
    try:
        relative = target.relative_to(root)
    except ValueError:
        return None, "File changes are limited to the current project directory."
    if any(part in BLOCKED_PARTS for part in relative.parts):
        return None, "Refusing to write generated, binary, or VCS internals."
    return target, ""


def _make_dir(path: str, approve=None) -> str:
    target, error = _folder_target(path)
    if target is None:
        return f"[make_dir] {error}"
    display = target.relative_to(_project_root()).as_posix() or "."
    if target.is_dir():
        return f"[make_dir] Already exists: {display}/"
    if target.exists():
        return f"[make_dir] Not a folder: {display}"
    change = FileChange("make_dir", display, "create", f"+ {display}/", 1, 0)
    _ui_record(action=change.action, diff=change.diff, additions=1, deletions=0)
    allowed, reason = _approved(change, approve)
    if not allowed:
        return f"[make_dir] {reason}"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as failure:
        return f"[make_dir] Failed: {failure}"
    return f"[make_dir] Created {display}/"


def _transfer_file(
    path: str, to: str, approve, *, move: bool
) -> str:
    """Shared body for move_file and copy_file."""
    name = "move_file" if move else "copy_file"
    source, error = _resolve_write(path)
    if source is None:
        return f"[{name}] {error}"
    if not source.is_file():
        return f"[{name}] No such file: {path}"
    destination, error = _resolve_write(to)
    if destination is None:
        return f"[{name}] {error}"
    root = _project_root()
    display = source.relative_to(root).as_posix()
    target_display = destination.relative_to(root).as_posix()
    if destination == source:
        return f"[{name}] Source and destination are the same file."
    if destination.exists():
        return f"[{name}] Destination exists: {target_display}"
    change = FileChange(
        name, f"{display} → {target_display}", "rename" if move else "copy",
        f"+ {target_display}", 1, 0,
    )
    _ui_record(action=change.action, diff=change.diff, additions=1, deletions=0)
    allowed, reason = _approved(change, approve)
    if not allowed:
        return f"[{name}] {reason}"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if move:
            shutil.move(str(source), str(destination))
        else:
            shutil.copy2(str(source), str(destination))
    except OSError as failure:
        return f"[{name}] Failed: {failure}"
    verb = "Moved" if move else "Copied"
    return f"[{name}] {verb} {display} → {target_display}"


def _move_file(path: str, to: str, approve=None) -> str:
    return _transfer_file(path, to, approve, move=True)


def _copy_file(path: str, to: str, approve=None) -> str:
    return _transfer_file(path, to, approve, move=False)


def _append_file(path: str, content: str, approve=None) -> str:
    target, error = _resolve_write(path)
    if target is None:
        return f"[append_file] {error}"
    addition = str(content or "")
    if not addition:
        return "[append_file] No content given."
    if len(addition) > MAX_WRITE_CHARS:
        return f"[append_file] Content is too large ({len(addition):,} chars)."
    root = _project_root()
    display = target.relative_to(root).as_posix()
    existing = ""
    if target.exists():
        try:
            existing = target.read_text(encoding="utf-8", errors="replace")
        except OSError as failure:
            return f"[append_file] Could not read {display}: {failure}"
    lines = addition.count("\n") + (0 if addition.endswith("\n") else 1)
    change = FileChange(
        "append_file", display, "append", "+ " + addition[:2000], lines, 0
    )
    _ui_record(action=change.action, diff=change.diff, additions=lines, deletions=0)
    allowed, reason = _approved(change, approve)
    if not allowed:
        return f"[append_file] {reason}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(target, existing + addition)
    except OSError as failure:
        return f"[append_file] Failed: {failure}"
    return f"[append_file] Appended {lines} line(s) to {display}"


def _write_file(
    path: str,
    content: str,
    approve: Callable[[FileChange], bool] | None = None,
) -> str:
    target, error = _resolve_write(path)
    if target is None:
        return f"[write_file] {error}"
    content = str(content or "")
    if len(content) > MAX_WRITE_CHARS:
        return f"[write_file] Content is too large ({len(content):,} chars)."

    display = target.relative_to(_project_root()).as_posix()
    existed = target.exists()
    before, read_error = _read_for_edit(target)
    if before is None:
        return f"[write_file] {read_error}"
    if existed and before == content:
        return f"[write_file] No change: {display}"

    diff, additions, deletions, diff_error = _diff_change(before, content, display)
    if diff is None:
        return f"[write_file] {diff_error}"
    change = FileChange(
        "write_file",
        display,
        "overwrite" if existed else "create",
        diff,
        additions,
        deletions,
    )
    _ui_record(
        action=change.action,
        diff=change.diff,
        additions=change.additions,
        deletions=change.deletions,
    )
    allowed, reason = _approved(change, approve)
    if not allowed:
        return f"[write_file] {reason}"
    try:
        _atomic_write(target, content)
    except OSError as write_error:
        return f"[write_file] Failed: {write_error}"
    verb = "Overwrote" if existed else "Created"
    return f"[write_file] {verb} {display} (+{additions}/-{deletions})"


def _edit_file(
    path: str,
    old: str,
    new: str,
    approve: Callable[[FileChange], bool] | None = None,
) -> str:
    target, error = _resolve_write(path)
    if target is None:
        return f"[edit_file] {error}"
    old = str(old or "")
    new = str(new or "")
    if not old:
        return "[edit_file] The old snippet is empty."
    if old == new:
        return "[edit_file] No change requested."
    if not target.exists():
        return f"[edit_file] No such file: {path}"

    before, read_error = _read_for_edit(target)
    if before is None:
        return f"[edit_file] {read_error}"

    old_normalized = old.replace("\r\n", "\n").replace("\r", "\n")
    new_normalized = new.replace("\r\n", "\n").replace("\r", "\n")
    if "\r\n" in before:
        old_match = old_normalized.replace("\n", "\r\n")
        replacement = new_normalized.replace("\n", "\r\n")
    else:
        old_match = old_normalized
        replacement = new_normalized

    first = before.find(old_match)
    if first < 0:
        return "[edit_file] Old snippet was not found; read the file again."
    if before.find(old_match, first + 1) >= 0:
        return "[edit_file] Old snippet occurs more than once; make it unique."
    after = before[:first] + replacement + before[first + len(old_match) :]

    display = target.relative_to(_project_root()).as_posix()
    diff, additions, deletions, diff_error = _diff_change(before, after, display)
    if diff is None:
        return f"[edit_file] {diff_error}"
    change = FileChange("edit_file", display, "edit", diff, additions, deletions)
    _ui_record(
        action=change.action,
        diff=change.diff,
        additions=change.additions,
        deletions=change.deletions,
    )
    allowed, reason = _approved(change, approve)
    if not allowed:
        return f"[edit_file] {reason}"
    try:
        _atomic_write(target, after)
    except OSError as write_error:
        return f"[edit_file] Failed: {write_error}"
    return f"[edit_file] Edited {display} (+{additions}/-{deletions})"


# ── Reviewed delete ──────────────────────────────────────────────────────────
def _resolve_delete(path: str) -> tuple[Path | None, str]:
    raw = str(path or "").strip().strip("\"'")
    if not raw:
        return None, "No path given."
    root = _project_root()
    target = Path(raw).expanduser()
    if not target.is_absolute():
        target = root / target
    try:
        target = target.resolve(strict=False)
    except OSError as error:
        return None, f"Invalid path: {error}"
    try:
        relative = target.relative_to(root)
    except ValueError:
        return None, "File changes are limited to the current project directory."
    if any(part in BLOCKED_PARTS for part in relative.parts):
        return None, "Refusing to delete VCS or generated internals."
    if not target.exists():
        return None, f"No such file: {raw}"
    if not target.is_file():
        return None, "Not a regular file."
    return target, ""


def _delete_file(
    path: str,
    approve: Callable[[FileChange], bool] | None = None,
) -> str:
    target, error = _resolve_delete(path)
    if target is None:
        return f"[delete_file] {error}"

    display = target.relative_to(_project_root()).as_posix()
    before, _read_error = _read_for_edit(target)
    if before is None:
        before = ""
    diff, _additions, deletions, _diff_error = _diff_change(before, "", display)
    # A removal diff of a binary is replacement-character noise; show none.
    if diff is None or target.suffix.lower() in BLOCKED_SUFFIXES:
        diff = ""
    change = FileChange("delete_file", display, "delete", diff, 0, deletions)
    _ui_record(action="delete", diff=diff, additions=0, deletions=deletions)
    # Delete is always a per-call decision; no trust tier may short-circuit it.
    allowed, reason = _approved(change, approve, verb="Delete")
    if not allowed:
        return f"[delete_file] {reason}"
    try:
        from send2trash import send2trash
    except ImportError:
        return "[delete_file] Failed: send2trash is not installed."
    try:
        send2trash(str(target))
    except Exception as error:
        return f"[delete_file] Failed: {error}"
    return f"[delete_file] Deleted {display} (recycle bin)"



# ── Commands ─────────────────────────────────────────────────────────────────
MAX_COMMAND_CHARS = 4000
MAX_COMMAND_OUTPUT = 8000


def _command_shell(shell: str, command: str) -> tuple[list[str] | None, str]:
    """A fixed shell invocation; the command is never interpreted by Python."""
    try:
        from .terminal import command_spec, normalize_shell

        name = normalize_shell(shell)
        return command_spec(name, command), name
    except ValueError:
        return None, ""


def _preview(
    target: str = "",
    command: str = "",
    cwd: str = "",
    timeout: int = 30,
    shell: str = "",
    approve: Callable[[CommandChange], bool] | None = None,
    context: dict | None = None,
) -> str:
    """Open a static page or keep a local dev server alive for the user."""
    text = str(command or "").strip()
    if len(text) > MAX_COMMAND_CHARS:
        return f"[preview] Command is too long ({len(text):,} chars)."

    from . import preview, terminal

    root = _project_root().resolve()
    try:
        seconds = max(5, min(120, int(timeout or 30)))
    except (TypeError, ValueError):
        seconds = 30

    if text:
        raw_cwd = str(cwd or "").strip()
        target_dir = (root / raw_cwd).resolve() if raw_cwd and not Path(raw_cwd).is_absolute() else (
            Path(raw_cwd).resolve() if raw_cwd else root
        )
        try:
            target_dir.relative_to(root)
        except ValueError:
            return "[preview] Refusing to run outside the workspace."
        if not target_dir.is_dir():
            return f"[preview] No such folder: {raw_cwd}"
        try:
            shell_name = terminal.normalize_shell(shell or terminal.default_shell())
        except ValueError as error:
            return f"[preview] {error}"
        relative_cwd = target_dir.relative_to(root).as_posix() or "."
        task_id = str((context or {}).get("task_id") or "")[:80]
        change = CommandChange(
            "preview",
            text,
            relative_cwd,
            shell_name,
            seconds,
            "",
            "preview",
            task_id,
        )
        allowed, reason = _approved(change, approve, verb="Preview")
        if not allowed:
            return f"[preview] {reason}"
        try:
            state = preview.start_command(
                str(root), text, cwd=relative_cwd, shell=shell_name, timeout=seconds
            )
        except ValueError as error:
            return f"[preview] {error}"
        deadline = time.monotonic() + seconds + 8
        while state.get("status") == "starting" and time.monotonic() < deadline:
            time.sleep(0.35)
            later = preview.get(str(root))
            if later is not None:
                state = later
    else:
        try:
            state = preview.start_static(str(root), target)
        except ValueError as error:
            return f"[preview] {error}"

    if state.get("status") != "ready":
        message = state.get("error") or "The preview did not become ready."
        return f"[preview] Failed: {message}"

    _ui_record(
        preview_url=state.get("url") or "",
        preview_kind=state.get("mode") or "static",
        preview_workspace=str(root),
        preview_target=state.get("target") or target,
        preview_id=state.get("id") or "",
    )
    label = state.get("entry") or state.get("target") or "local preview"
    return (
        f'[preview] Live at {state["url"]} — {label}. '
        "It is open in the workspace preview until the user stops it."
    )


# Commands that start a server and never return. The terminal runs one
# foreground command at a time, so these burn the whole timeout and then leave
# a half-dead process behind — which is exactly the loop an agent falls into.
_SERVER_PATTERNS = (
    r"\bhttp\.server\b",
    r"\bhttp-server\b",
    r"\bnpx\s+serve\b",
    r"\bpython3?\s+-m\s+http\.server\b",
    r"\buvicorn\b",
    r"\bgunicorn\b",
    r"\bflask\s+run\b",
    r"\brunserver\b",
    r"\bphp\s+-S\b",
    r"\bnpm\s+(?:run\s+)?(?:start|dev|serve)\b",
    r"\b(?:yarn|pnpm|bun)\s+(?:run\s+)?(?:start|dev|serve)\b",
    # `vite build` is a one-shot build; only the dev server blocks.
    r"\bvite\b(?!\s+build)",
    r"\bnext\s+dev\b",
    r"\bastro\s+dev\b",
    r"\bng\s+serve\b",
    r"\bdotnet\s+watch\b",
)
_SERVER_RE = re.compile("|".join(_SERVER_PATTERNS), re.IGNORECASE)


def _server_command_hint(text: str) -> str:
    """A preview suggestion when `text` looks like a long-running server."""
    if not _SERVER_RE.search(text):
        return ""
    return (
        "[run_command] That command starts a server and never exits, so it would "
        "block the terminal until the timeout and leave the port held.\n"
        f"Use the preview tool instead: {{\"name\": \"preview\", \"args\": "
        f"{{\"command\": {text!r}}}}}\n"
        "preview keeps it running in the background and returns the local URL."
    )


def _run_command(
    command: str,
    cwd: str = "",
    timeout: int = 30,
    shell: str = "",
    approve: Callable[[CommandChange], bool] | None = None,
    context: dict | None = None,
) -> str:
    """Run one approved shell command in the workspace's shared terminal."""
    text = str(command or "").strip()
    if not text:
        return "[run_command] No command provided."
    if len(text) > MAX_COMMAND_CHARS:
        return f"[run_command] Command is too long ({len(text):,} chars)."

    hint = _server_command_hint(text)
    if hint:
        return hint

    try:
        seconds = max(1, min(60, int(timeout or 30)))
    except (TypeError, ValueError):
        seconds = 30

    from . import terminal

    root = _project_root().resolve()
    raw_cwd = str(cwd or "").strip()
    target = (root / raw_cwd).resolve() if raw_cwd and not Path(raw_cwd).is_absolute() else (
        Path(raw_cwd).resolve() if raw_cwd else root
    )
    try:
        target.relative_to(root)
    except ValueError:
        return "[run_command] Refusing to run outside the workspace."
    if not target.is_dir():
        return f"[run_command] No such folder: {raw_cwd}"

    try:
        session = terminal.ensure_session(str(root), shell)
        shell_name = session.shell
        relative_cwd = target.relative_to(root).as_posix() or "."
    except ValueError as error:
        return f"[run_command] {error}"

    task_id = str((context or {}).get("task_id") or "")[:80]
    change = CommandChange(
        "run_command",
        text,
        relative_cwd,
        shell_name,
        seconds,
        session.id,
        "agent",
        task_id,
    )
    allowed, reason = _approved(change, approve, verb="Run")
    if not allowed:
        return f"[run_command] {reason}"

    if not session.wait_idle(2):
        return "[run_command] The Agent terminal is busy with another command."
    try:
        run = session.run(
            text,
            cwd=relative_cwd,
            shell=shell_name,
            timeout=seconds,
            source="agent",
            task_id=task_id,
        )
    except (OSError, RuntimeError, ValueError) as error:
        return f"[run_command] {error}"

    if not run.wait(seconds + 10):
        session.stop(run.id)
        run.wait(5)
    data = run.to_dict()
    output = str(data.get("output") or "").strip()
    if data.get("status") == "timed_out":
        return f"[run_command] Timed out after {seconds}s.\n{output}".rstrip()
    if len(output) > MAX_COMMAND_OUTPUT:
        output = output[:MAX_COMMAND_OUTPUT] + "\n[truncated]"
    label = "stopped" if data.get("status") == "stopped" else f"exit {data.get('exit_code')}"
    return f"[run_command] {shell_name} · {label}\n{output or '(no output)'}"


# ── Web ──────────────────────────────────────────────────────────────────────
def _web_search(query: str, max_results: int = 4) -> str:
    try:
        from core.tools.web_search import search_web
    except Exception as error:
        return f"Web search unavailable: {error}"
    try:
        # search_web returns formatted text (or "" on failure), not dicts.
        results = search_web(query, max_results=max_results)
    except Exception as error:
        return f"Search failed: {error}"
    return results.strip() if results else "No results."


def _fetch_url(url: str) -> str:
    if not url.lower().startswith(("http://", "https://")):
        return "Only http(s) URLs are allowed."
    try:
        import httpx
    except Exception as error:
        return f"httpx unavailable: {error}"
    try:
        response = httpx.get(url, timeout=12.0, follow_redirects=True)
        response.raise_for_status()
        html = response.text
    except Exception as error:
        return f"Fetch failed: {error}"

    # Strip what carries no meaning to the model, then collapse whitespace.
    html = re.sub(r"(?is)<(script|style|nav|footer)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&nbsp;?", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_FETCH_CHARS:
        text = text[:MAX_FETCH_CHARS] + "\n[truncated]"
    return text or "(no readable text)"


# ── Maths ────────────────────────────────────────────────────────────────────
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in _FUNCS:
            raise ValueError(f"{node.func.id} is not allowed")
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("only arithmetic is allowed")


def _calc(expression: str) -> str:
    # eval() would let the model reach the whole interpreter; an AST whitelist
    # gives it a calculator and nothing else.
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval(tree.body)
    except Exception as error:
        return f"Could not evaluate {expression!r}: {error}"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{expression} = {value}"


# ── Misc ─────────────────────────────────────────────────────────────────────
def _now() -> str:
    return datetime.now().strftime("%A, %d %B %Y — %H:%M")


def _system_info() -> str:
    import platform
    import shutil

    try:
        import psutil

        memory = psutil.virtual_memory()
        ram = f"{memory.used / 1e9:.1f} / {memory.total / 1e9:.1f} GB"
        cpu = f"{psutil.cpu_percent(interval=0.3):.0f}%"
    except Exception:
        ram, cpu = "unknown", "unknown"

    disk = shutil.disk_usage(Path.home())
    return (
        f"{platform.system()} {platform.release()} · Python {platform.python_version()}\n"
        f"cpu {cpu} · ram {ram}\n"
        f"disk {disk.free / 1e9:.0f} GB free of {disk.total / 1e9:.0f} GB"
    )


def _remember(
    text: str,
    approve: Callable[[FileChange], bool] | None = None,
) -> str:
    content = " ".join(str(text or "").split()).strip()
    if not content:
        return "[remember] Empty memory text."
    change = FileChange(
        "remember",
        "Project memory",
        "remember",
        f"+ {content}",
        1,
        0,
    )
    approved, note = _approved(change, approve, "Remember")
    if not approved:
        return f"[remember] {note}"
    from . import memory_store

    try:
        memory_store.add(content, project_root=_project_root(), source="model")
    except ValueError as error:
        return f"[remember] {error}"
    return f"[remember] Saved to project memory: {content[:120]}"


def _plan(task: str = "", steps: str = "", approve=None) -> str:
    # Models often send `steps` as a JSON array even though the schema says
    # string; a list used to collapse into one garbled step.
    if isinstance(steps, (list, tuple)):
        steps = "\n".join(str(item) for item in steps)
    parsed = []
    for line in str(steps or "").splitlines():
        text = _STEP_MARKER.sub("", line).strip()
        if not text:
            continue
        parsed.append(text[:200])
        if len(parsed) == 8:
            break
    if not parsed:
        return "[plan] A plan needs at least one step."

    title = " ".join(str(task or "").split())[:160] or "Untitled plan"
    change = PlanChange(title, tuple(parsed))
    if approve is None:
        return "[plan] Plan refused: this surface cannot approve it."
    try:
        approved = approve(change)
    except Exception as error:
        return f"[plan] Plan refused: approval failed ({error})."
    if not approved:
        return (
            "[plan] Plan discarded. Do not execute it; reply with a short note "
            "that the plan was not run."
        )

    numbered = "\n".join(
        f"{index}. {step}" for index, step in enumerate(parsed, start=1)
    )
    return (
        "[plan] Approved. Execute the plan now, one step at a time, using the "
        "available tools. Writes and edits still need approval.\n" + numbered
    )


def _preview_versions(path: str = "") -> str:
    """List the saved revisions of the page a live preview is showing."""
    from dizel_core import preview_store

    rel = str(path or "").strip().replace("\\", "/")
    if not rel:
        return "[list_preview_versions] A page path is required, e.g. docs/index.html."
    items = preview_store.list_versions(str(_project_root()), rel)
    if not items:
        return f"[list_preview_versions] No saved revisions for {rel}."
    lines = [f"[list_preview_versions] {rel} — {len(items)} revisions:"]
    for index, item in enumerate(items, start=1):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(item["saved"] / 1000))
        lines.append(
            f"- v{len(items) - index + 1} · {when} · {item['bytes']} bytes · id={item['id']}"
        )
    lines.append("Call read_preview_version with one of these ids.")
    return "\n".join(lines)


def _preview_version(path: str = "", id: str = "") -> str:
    """Read one saved revision, clipped to something a context can hold."""
    from dizel_core import preview_store

    rel = str(path or "").strip().replace("\\", "/")
    ident = str(id or "").strip()
    if not rel or not ident:
        return "[read_preview_version] Both path and id are required."
    record = preview_store.read_version(str(_project_root()), rel, ident)
    if not record:
        return f"[read_preview_version] No revision {ident} for {rel}."
    text = str(record.get("text") or "")
    clipped = text[:8000] + ("\n…" if len(text) > 8000 else "")
    return f"[read_preview_version] {rel} · {ident}\n\n{clipped}"


REGISTRY: Dict[str, Tool] = {
    tool.name: tool
    for tool in [
        Tool("read_file", "read a text file, optionally a line range",
             {"path": "string", "start": "int?", "end": "int?"}, _read_file),
        Tool("list_dir", "list a directory, optionally filtered",
             {"path": "string?", "pattern": "string?"}, _list_dir),
        Tool("find_files", "find files by name pattern",
             {"pattern": "string", "path": "string?"}, _find_files),
        Tool("grep", "search file contents for a regex",
             {"pattern": "string", "path": "string?", "glob": "string?"}, _grep),
        Tool("file_info", "size, line count and modified time of a path",
             {"path": "string"}, _file_info),
        Tool(
            "write_file",
            "create or overwrite a project file; the user reviews a diff and approves",
            {"path": "string", "content": "string"},
            _write_file,
            requires_approval=True,
        ),
        Tool(
            "edit_file",
            "replace one unique snippet in a project file; the user approves the diff",
            {"path": "string", "old": "string", "new": "string"},
            _edit_file,
            requires_approval=True,
        ),
        Tool(
            "make_dir",
            "create a folder in the project, including nested folders; the user approves it",
            {"path": "string"},
            _make_dir,
            requires_approval=True,
        ),
        Tool(
            "move_file",
            "move or rename a project file; the user approves it",
            {"path": "string", "to": "string"},
            _move_file,
            requires_approval=True,
        ),
        Tool(
            "copy_file",
            "copy a project file to a new path; the user approves it",
            {"path": "string", "to": "string"},
            _copy_file,
            requires_approval=True,
        ),
        Tool(
            "append_file",
            "append text to a project file, creating it when missing; the user approves it",
            {"path": "string", "content": "string"},
            _append_file,
            requires_approval=True,
        ),
        Tool(
            "delete_file",
            "delete a project file (moved to the recycle bin); the user must approve every deletion",
            {"path": "string"},
            _delete_file,
            requires_approval=True,
        ),
        Tool(
            "remember",
            "save a durable project memory fact; the user reviews and approves it",
            {"text": "string"},
            _remember,
            requires_approval=True,
        ),
        Tool(
            "run_command",
            "run one shell command in the workspace's Agent terminal; the user must approve every command",
            {"command": "string", "cwd": "string?", "timeout": "int?", "shell": "string?"},
            _run_command,
            requires_approval=True,
            approval_verb="Run",
        ),
        Tool(
            "preview",
            "open a live local preview of an HTML page, or run a local app, website, or any long-running program that serves localhost; it stays open until stopped and commands need approval",
            {"target": "string?", "command": "string?", "cwd": "string?", "timeout": "int?", "shell": "string?"},
            _preview,
            requires_approval=True,
            approval_verb="Preview",
        ),
        Tool(
            "list_preview_versions",
            "list the saved revisions of a workspace page's live preview",
            {"path": "string"},
            _preview_versions,
        ),
        Tool(
            "read_preview_version",
            "read one saved preview revision by id; call list_preview_versions first",
            {"path": "string", "id": "string"},
            _preview_version,
        ),
        Tool(
            "spawn_agent",
            "delegate a self-contained piece of work to a sub-agent; it runs in the same workspace and returns a report",
            {"goal": "string", "title": "string?"},
            lambda goal, title="": "[spawn_agent] Sub-agents are not available on this surface.",
        ),
        Tool(
            "plan",
            "propose a short numbered plan for a multi-step task; the user approves it before you act",
            {"task": "string?", "steps": "string"},
            _plan,
            requires_approval=True,
            approval_verb="Plan",
        ),
        Tool("web_search", "search the web and return the top results",
             {"query": "string"}, _web_search),
        Tool("fetch_url", "fetch a web page and return its text",
             {"url": "string"}, _fetch_url),
        Tool("calc", "evaluate an arithmetic expression",
             {"expression": "string"}, _calc),
        Tool("now", "the current local date and time", {}, _now),
        Tool("system_info", "os, cpu, memory and disk of this machine", {}, _system_info),
    ]
}

# Tools contributed by external runtimes (MCP). Kept separate so a session
# without MCP pays nothing and a config reload can drop them wholesale.
_EXTERNAL: Dict[str, "Tool"] = {}


def set_external(entries: Dict[str, "Tool"]) -> None:
    global _EXTERNAL
    _EXTERNAL = dict(entries or {})


def catalog(include_writes: bool = False) -> Dict[str, "Tool"]:
    merged = {
        name: tool
        for name, tool in REGISTRY.items()
        if include_writes or not tool.requires_approval
    }
    for name in sorted(_EXTERNAL):
        if name not in merged:
            merged[name] = _EXTERNAL[name]
    return merged


TOOL_PROMPT = """\
You can use tools. When you need one, reply with ONLY this and nothing else:

<tool name="NAME">{"arg": "value"}</tool>

Available tools:
{tools}

After a tool runs you will be given its output and asked to continue. Use a tool
only when the answer genuinely depends on it — for anything you already know, just
answer. Never guess a file's contents when you can read it.
You choose the tools and their order. Plan is optional: use it when a written
checklist would help you or the user asks for one; otherwise take the next
useful action.
Tool calls take precedence over formatting: when you call a tool, output only the
tool tag, with no markdown and no prose.
{delegate}{preview}{verify}"""

DELEGATE_GUIDANCE = """For a large, self-contained piece that can proceed independently, call
spawn_agent with a complete goal. It runs in the same workspace, waits for its
report, and then you continue. Do not use it for a quick lookup or for work you
need to see step by step.
"""

PREVIEW_GUIDANCE = """The preview tool is a live app surface, not a screenshot. Use it to run any local
program that serves a page at a localhost URL: a website, web app, dashboard,
game, notebook, documentation site, or internal tool. Pass target for an existing
HTML page, or command for a dev server or other long-running program. The preview
stays alive until the user stops it or another preview replaces it. Use run_command
instead for one-shot commands or programs that do not serve a localhost URL.
"""

VERIFY_GUIDANCE = """After changing code, verify it before you answer: use run_command
for the project's test, build or lint command (or a syntax check), then read the
exit code and output. If it failed, fix the exact error with edit_file and run it
again. Use preview for anything that needs a browser; if it does not become
ready, read the failure and correct it. Report what you ran and what it said —
never claim a check passed that you did not run.
"""

_CALL = re.compile(r"<tool\s+name=[\"']([\w_]+)[\"']\s*>(.*?)</tool>", re.DOTALL)
_STEP_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def _strip_fence(raw: str) -> str:
    """A model that wraps the JSON in a code fence still meant it as JSON."""
    text = raw.strip()
    if not text.startswith("```"):
        return text
    text = text.split("\n", 1)[1] if "\n" in text else text
    if text.rstrip().endswith("```"):
        text = text.rstrip()[:-3]
    return text.strip()


def _load_arguments(raw: str):
    """Parse call arguments the way models actually write them.

    The common failure is a multi-line string with real newlines instead of
    ``\n`` escapes — valid to a human, invalid JSON. ``strict=False`` accepts
    those control characters, which is the whole point here.
    """
    text = _strip_fence(raw)
    if not text:
        return {}, ""
    for loader in (json.loads, lambda value: json.loads(value, strict=False)):
        try:
            parsed = loader(text)
        except json.JSONDecodeError:
            continue
        return (parsed if isinstance(parsed, dict) else {}), ""
    try:
        json.loads(text, strict=False)
    except json.JSONDecodeError as error:
        truncated = text.count('"') % 2 == 1 or not text.rstrip().endswith("}")
        hint = (
            "the call looks truncated — send a smaller file or continue it with edit_file"
            if truncated
            else "escape newlines as \\n and quotes as \\\""
        )
        return None, f"{error.msg} at line {error.lineno} column {error.colno}; {hint}"
    return None, "arguments must be a JSON object"


_OPEN_CALL = re.compile(r"<tool\s+name=[\"']([\w_]+)[\"']\s*>")


def parse_calls(text: str) -> List[Dict[str, Any]]:
    """Every tool call in a reply, in order."""
    calls = []
    source = text or ""
    matches = list(_CALL.finditer(source))
    for match in matches:
        name = match.group(1)
        raw = match.group(2).strip()
        args, problem = _load_arguments(raw)
        if args is None:
            # A malformed call is worth surfacing, not silently dropping.
            calls.append(
                {
                    "name": name,
                    "args": {},
                    "error": f"could not parse arguments: {problem} (got: {raw[:80]!r})",
                }
            )
            continue
        calls.append({"name": name, "args": args})

    # A reply that stops mid-call produces no match at all. Without this the
    # model sees silence and repeats the same oversized write.
    covered = [(match.start(), match.end()) for match in matches]
    for opener in _OPEN_CALL.finditer(source):
        if any(start <= opener.start() < end for start, end in covered):
            continue
        calls.append(
            {
                "name": opener.group(1),
                "args": {},
                "error": (
                    "the call was cut off before </tool> — send a smaller payload "
                    "or write the file in two parts"
                ),
            }
        )
    return calls


def display_detail(call: Dict[str, Any]) -> str:
    """The one-line target shown by either surface's tool row."""
    name = str(call.get("name") or "?")
    args = call.get("args") or {}
    path = str(args.get("path") or "").strip()
    if name == "read_file" and path:
        start = args.get("start")
        end = args.get("end")
        if start or end:
            return f"{path}:{start or 1}-{end or '…'}"
        return path
    if name in ("list_dir", "file_info") and path:
        return path
    if name == "run_command":
        command = str(args.get("command") or "").strip().replace("\n", " ")
        return command[:120]
    if name == "preview":
        command = str(args.get("command") or "").strip().replace("\n", " ")
        return command[:120] or str(args.get("target") or "Detected page")
    if name == "find_files":
        return " ".join(
            part for part in (str(args.get("pattern") or "*"), path) if part
        )
    if name == "grep":
        return " ".join(
            part for part in (str(args.get("pattern") or ""), path or ".") if part
        )
    if name == "web_search":
        return str(args.get("query") or "")
    if name == "fetch_url":
        return str(args.get("url") or "")
    if name == "calc":
        return str(args.get("expression") or "")
    if name == "remember":
        return str(args.get("text") or "project memory")[:80]
    if name == "plan":
        raw = args.get("steps")
        if isinstance(raw, (list, tuple)):
            steps = [str(item) for item in raw if str(item).strip()]
        else:
            steps = [line for line in str(raw or "").splitlines() if line.strip()]
        return f"Plan · {min(len(steps), 8)} steps"
    if name == "list_preview_versions":
        return str(args.get("path") or "")
    if name == "read_preview_version":
        return f"{args.get('path', '')} · {args.get('id', '')}"
    if name == "spawn_agent":
        title = str(args.get("title") or "").strip()
        goal = str(args.get("goal") or "").strip().replace("\n", " ")
        return title or goal[:120] or "Sub-agent"
    if name in ("write_file", "edit_file", "delete_file"):
        return path
    return ", ".join(f"{key}={value}" for key, value in args.items())


def _clip_ui(value: Any, limit: int) -> tuple[str, bool]:
    text = str(value or "")
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + "\n…", True


def ui_payload(call: Dict[str, Any], outcome: str = "") -> Dict[str, Any]:
    """What the transcript needs to explain a tool call after it ran.

    The model receives the full outcome; a surface gets a bounded copy plus the
    fields its detail view knows how to render (path, query, written content,
    diff, sources).
    """
    name = str(call.get("name") or "?")
    args = call.get("args") or {}
    result, result_truncated = _clip_ui(outcome, MAX_UI_RESULT_CHARS)
    payload: Dict[str, Any] = {
        "name": name,
        "detail": display_detail(call),
        "result": result,
        "result_truncated": result_truncated,
    }

    path = str(args.get("path") or "").strip()
    if path:
        payload["path"] = path
    if name == "grep":
        payload["query"] = str(args.get("pattern") or "")
        payload["glob"] = str(args.get("glob") or "")
    elif name == "find_files":
        payload["query"] = str(args.get("pattern") or "")
    elif name == "web_search":
        query = str(args.get("query") or "").strip()
        payload["query"] = query
        if query:
            payload["search_url"] = f"https://duckduckgo.com/?q={quote_plus(query)}"
    elif name == "fetch_url":
        payload["url"] = str(args.get("url") or "")
    elif name == "plan":
        steps = []
        for line in str(args.get("steps") or "").splitlines():
            text = _STEP_MARKER.sub("", line).strip()
            if text:
                steps.append(text[:200])
            if len(steps) == 8:
                break
        payload["steps"] = steps
        payload["task"] = " ".join(str(args.get("task") or "").split())[:160]

    if name == "write_file":
        content, truncated = _clip_ui(args.get("content"), MAX_UI_CONTENT_CHARS)
        payload["content"] = content
        payload["content_truncated"] = truncated
    elif name == "edit_file":
        old, old_truncated = _clip_ui(args.get("old"), MAX_UI_CONTENT_CHARS)
        new, new_truncated = _clip_ui(args.get("new"), MAX_UI_CONTENT_CHARS)
        payload["old"] = old
        payload["new"] = new
        payload["replacement_truncated"] = old_truncated or new_truncated

    meta = call.get("_ui") or {}
    for key in (
        "action",
        "diff",
        "additions",
        "deletions",
        "preview_url",
        "preview_kind",
        "preview_workspace",
        "preview_target",
        "preview_id",
    ):
        if key not in meta:
            continue
        if key == "diff":
            diff, truncated = _clip_ui(meta[key], MAX_UI_RESULT_CHARS)
            payload["diff"] = diff
            payload["diff_truncated"] = truncated
        else:
            payload[key] = meta[key]

    return payload


def outcome_failed(name: str, outcome: str) -> bool:
    """Whether a tool's returned text represents a failed call for UI status."""
    text = (outcome or "").strip()
    prefix = f"[{name}] "
    if text.startswith(prefix):
        text = text[len(prefix) :]
    return text.startswith(
        (
            "No such",
            "Not a ",
            "Refusing",
            "Could not",
            "Bad pattern",
            "Fetch failed",
            "Search failed",
            "Only http",
            "Write cancelled",
            "Write refused",
            "Run cancelled",
            "Run refused",
            "Preview cancelled",
            "Preview refused",
            "No command provided",
            "Command is too long",
            "The Agent terminal is busy",
            "Timed out after",
            "Delete cancelled",
            "Delete refused",
            "Plan discarded",
            "Plan refused",
            "Failed:",
            "Old snippet",
            "File is too large",
            "Diff is too large",
            "File changes are limited",
            "Content is too large",
            "No path",
            "Invalid path",
            "Parent directory",
            "Already exists",
            "Destination exists",
            "No content",
            "Source and destination",
            "MCP call failed",
        )
    )


def execute(
    call: Dict[str, Any],
    approve: Callable[[FileChange | CommandChange], bool] | None = None,
    delegate: Callable[[Dict[str, Any]], str] | None = None,
    context: Dict[str, Any] | None = None,
) -> str:
    """Run one parsed call and return text to feed back to the model."""
    name = call.get("name", "")
    if call.get("error"):
        return f"[{name}] {call['error']}"
    tool = catalog(include_writes=True).get(name)
    if tool is None:
        available = ", ".join(sorted(catalog()))
        return f"[{name}] No such tool. Available: {available}."
    args = call.get("args", {})
    _ui_begin()
    try:
        if name == "spawn_agent":
            if delegate is None:
                outcome = "[spawn_agent] Sub-agents are not available on this surface."
            else:
                outcome = delegate(dict(args))
        elif tool.requires_approval:
            if approve is None:
                outcome = (
                    f"[{name}] {tool.approval_verb} refused: this surface cannot approve it."
                )
            elif name in ("run_command", "preview"):
                outcome = tool.run(**args, approve=approve, context=context or {})
            else:
                outcome = tool.run(**args, approve=approve)
        else:
            outcome = tool.run(**args)
    except TypeError as error:
        outcome = f"[{name}] Bad arguments: {error}"
    except Exception as error:
        outcome = f"[{name}] Failed: {error}"
    finally:
        meta = _ui_end()
        if meta:
            call["_ui"] = meta
    return outcome


_TOOL_BLOCK = re.compile(r"<tool\s+name\s*=\s*[\"']?[^>]*>.*?(?:</tool>|\Z)", re.S | re.I)
_TOOL_PARTIAL = re.compile(r"<tool\s+name\s*=.*\Z", re.S | re.I)


def strip_tool_calls(text: str) -> str:
    """Remove tool-call syntax from text meant for a human.

    The protocol asks the model to reply with only the tag, but the tag is not
    an answer. It used to stream straight into the transcript, so every tool
    turn showed `<tool name="list_dir">{...}</tool>` above the reply.
    """
    cleaned = _TOOL_BLOCK.sub("", text or "")
    cleaned = _TOOL_PARTIAL.sub("", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def prompt_block(
    allow_writes: bool = False,
    allow_delegate: bool = False,
    allow_command: bool = False,
) -> str:
    """The instructions to inject when tools are enabled.

    A surface must only advertise the tools it can actually complete: a TUI
    without a command dialog should not spend a round learning `run_command`
    is refused, and only the chat surface has a sub-agent delegate.
    """
    entries = [
        tool
        for tool in catalog(include_writes=allow_writes).values()
        if (allow_delegate or tool.name != "spawn_agent")
        and (allow_command or tool.name not in ("run_command", "preview"))
    ]
    if compact_enabled():
        keep = _AGENT_CORE_TOOLS if allow_command else _CORE_TOOLS
        entries = [tool for tool in entries if tool.name in keep]
    listing = "\n".join(f"  {tool.schema()}" for tool in entries)
    # Not str.format: the protocol example contains literal braces.
    return (
        TOOL_PROMPT.replace("{tools}", listing)
        .replace("{delegate}", DELEGATE_GUIDANCE if allow_delegate else "")
        .replace(
            "{preview}",
            PREVIEW_GUIDANCE if any(tool.name == "preview" for tool in entries) else "",
        )
        .replace("{verify}", VERIFY_GUIDANCE if allow_command else "")
    )
