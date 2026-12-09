"""Inline rows for a model-delegated sub-agent run, beside tool activity."""

from __future__ import annotations

import time

from rich.console import Group, RenderableType
from rich.padding import Padding
from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.widgets import Static

from inference.tui.settings_apply import chat_pref
from inference.tui.theme import (
    DANGER,
    SPINNER_FRAMES,
    TEXT,
    TEXT_2,
    TEXT_3,
    WARN,
)

_STATUS = {
    "running": "Running",
    "waiting": "Waiting for approval",
    "done": "Done",
    "failed": "Failed",
    "stopped": "Stopped",
}


def _preview(value: str, limit: int = 120) -> str:
    one = " ".join((value or "").split())
    if len(one) <= limit:
        return one
    return one[: limit - 1].rstrip() + "…"


def _duration(milliseconds: float) -> str:
    seconds = max(0.0, milliseconds / 1000)
    if seconds < 60:
        return f"{seconds:.1f}s" if seconds < 10 else f"{round(seconds)}s"
    return f"{int(seconds // 60)}m {round(seconds % 60)}s"


class SubagentBlock:
    """The collapsed status line and the optional inline report."""

    def __init__(
        self,
        title: str,
        goal: str,
        status: str = "running",
        *,
        detail: str = "",
        error: str = "",
        result: str = "",
        tool_count: int = 0,
        elapsed_ms: float = 0,
        frame: str | None = None,
        expanded: bool = False,
    ):
        self.title = title
        self.goal = goal
        self.status = status
        self.detail = detail
        self.error = error
        self.result = result
        self.tool_count = tool_count
        self.elapsed_ms = elapsed_ms
        self.frame = frame
        self.expanded = expanded

    def __rich__(self) -> RenderableType:
        status = self.status if self.status in _STATUS else "running"
        color = (
            DANGER
            if status == "failed"
            else WARN
            if status in ("running", "waiting")
            else TEXT_3
        )
        glyph = (
            self.frame or SPINNER_FRAMES[0]
            if status == "running"
            else "!"
            if status == "waiting"
            else "×"
            if status == "failed"
            else "■"
            if status == "stopped"
            else "✓"
        )
        # One line, like a tool call. The goal and report belong in the
        # drawer, not under every row.
        line = Text.assemble((f"{glyph} ", color))
        line.append(self.title or "Sub-agent", style=f"bold {TEXT}")
        note = self.error or self.detail or _preview(self.goal)
        if note:
            line.append("  " + _preview(note), style=DANGER if self.error else TEXT_3)
        if self.tool_count:
            line.append(
                f" · {self.tool_count} {'tool' if self.tool_count == 1 else 'tools'}",
                style=TEXT_3,
            )
        if self.elapsed_ms:
            line.append(f" · {_duration(self.elapsed_ms)}", style=TEXT_3)
        line.append("  ▾" if self.expanded else "  ▸", style=TEXT_3)
        rows: list[RenderableType] = [line]
        if self.expanded:
            if self.goal:
                rows.append(Padding(Text(self.goal, style=TEXT_2), (0, 0, 0, 2)))
            if self.result:
                rows.append(Padding(Text(self.result, style=TEXT_2), (0, 0, 0, 4)))
        return Group(*rows)


class SubagentLine(Static):
    """A live child-run card. Click or press enter to read its final report."""

    can_focus = True
    BINDINGS = [Binding("enter", "toggle", "Report", show=False)]

    def __init__(
        self,
        child_id: str,
        title: str,
        goal: str,
        status: str = "running",
        *,
        detail: str = "",
        tool_count: int = 0,
    ):
        super().__init__()
        self.add_class("subagent-line")
        self.child_id = child_id
        self.title = title
        self.goal = goal
        self.status = status
        self.detail = detail
        self.error = ""
        self.result = ""
        self.tool_count = tool_count
        self.elapsed_ms = 0.0
        self.expanded = False
        self._frame = 0
        self._started = time.monotonic()
        self._animate = True
        self._timer = None
        self._draw()

    def on_mount(self) -> None:
        self._draw()
        if self.status in ("running", "waiting"):
            self._animate = chat_pref(self.app, "animations", True)
            self._timer = self.set_interval(0.16 if self._animate else 0.6, self._tick)

    def on_unmount(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _draw(self) -> None:
        if self.status not in ("running", "waiting", "done", "failed", "stopped"):
            self.status = "running"
        self.update(
            SubagentBlock(
                self.title,
                self.goal,
                self.status,
                detail=self.detail,
                error=self.error,
                result=self.result,
                tool_count=self.tool_count,
                elapsed_ms=self.elapsed_ms,
                frame=SPINNER_FRAMES[self._frame]
                if self.status == "running" and self._animate
                else None,
                expanded=self.expanded,
            )
        )

    def _tick(self) -> None:
        if self._animate:
            self._frame = (self._frame + 1) % len(SPINNER_FRAMES)
        self.elapsed_ms = max(0.0, (time.monotonic() - self._started) * 1000)
        self._draw()

    def update_state(
        self,
        *,
        status: str | None = None,
        detail: str | None = None,
        tool_count: int | None = None,
    ) -> None:
        if status:
            self.status = status
        if detail is not None:
            self.detail = detail
        if tool_count is not None:
            self.tool_count = tool_count
        self._draw()

    def finish(
        self,
        status: str,
        *,
        result: str = "",
        error: str = "",
        detail: str = "",
        tool_count: int | None = None,
        elapsed_ms: float | None = None,
    ) -> None:
        self.status = status
        self.result = result or self.result
        self.error = error
        self.detail = detail
        if tool_count is not None:
            self.tool_count = tool_count
        self.elapsed_ms = (
            float(elapsed_ms)
            if elapsed_ms is not None
            else max(0.0, (time.monotonic() - self._started) * 1000)
        )
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self._draw()

    def output_text(self) -> str:
        return (self.result or self.error or self.detail or "").strip()

    def action_toggle(self) -> None:
        if not self.result:
            return
        self.expanded = not self.expanded
        self._draw()
        try:
            self.app.query_one("WorkspacePanel")._follow_if_pinned()
        except Exception:
            pass

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.action_toggle()