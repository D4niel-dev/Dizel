"""Debug fixture: mount sub-agent cards without a model run."""

from __future__ import annotations

from typing import Any

from inference.tui.commands.parser import CommandInvocation
from inference.tui.commands.registry import Command

HELP = """Mount sub-agent rows in the transcript.

  /sub                all four states
  /sub running        one live, spinning card
  /sub waiting        one card paused on approval
  /sub done           one card with an expandable report
  /sub failed         one failed card
  /sub clear          remove the fixture rows

Debug mode must be on (/debug on). Live child runs use the same widgets.
"""

ACTIONS = {"demo", "running", "waiting", "done", "failed"}


class SubCommand(Command):
    name = "sub"
    help_text = "Debug: mount sub-agent cards (demo | running | waiting | done | failed | clear)."
    category = "Debug"
    usage = "/sub [demo|running|waiting|done|failed|clear]"
    palette_hint = "/sub "
    examples = ["/sub", "/sub done", "/sub clear"]

    async def execute(self, app: Any, invocation: CommandInvocation) -> str:
        if not getattr(app, "debug_mode", False):
            app._log_system("Debug mode is off — run /debug on.", "error")
            return ""
        action = " ".join(invocation.args).strip().lower() or "demo"
        if action in ("help", "?"):
            app.show_debug_output("Sub-agent fixtures", HELP)
            return ""
        panel = app.query_one("WorkspacePanel")
        if action == "clear":
            panel.clear_debug_subagents()
            app._log_system("Cleared the sub-agent fixture rows.")
            return ""
        if action not in ACTIONS:
            app._log_system(
                "Usage: /sub [demo|running|waiting|done|failed|clear]", "error"
            )
            return ""
        panel.add_debug_subagents(action)
        return ""
