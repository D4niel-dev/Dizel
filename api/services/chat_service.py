"""
api/services/chat_service.py
────────────────────────────
Service wrapper around the desktop `ChatManager`.

The manager is the same object the PySide6 app uses — it owns conversation
history, provider routing, token budgeting and generation. This module only
adapts its callback-based API to HTTP: SSE for streaming, polling for model
load progress.
"""

import asyncio
import inspect
import itertools
import json
import os
import threading
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import HTTPException

from dizel_core import history_manager
from dizel_core.chat_manager import ChatManager
from model.naming import model_display_name

# Slash commands that touch the host machine. Disabled unless the operator
# explicitly opts in — the desktop app is trusted, an HTTP surface is not.
_SHELL_PREFIXES = ("/sh ", "/py ")
_ALLOW_SHELL = os.environ.get("DIZEL_ALLOW_SHELL", "").lower() in ("1", "true", "yes")

# The reply-length ladder. Anything else is ignored rather than trusted, so a
# bad client cannot invent a budget multiplier.
_VERBOSITIES = ("short", "normal", "detailed")


def _sse(payload: Dict[str, Any]) -> Dict[str, str]:
    """Shape one event for sse-starlette. Data must be a pre-serialised string."""
    return {"data": json.dumps(payload, ensure_ascii=False)}


class ChatService:
    """Thin HTTP adapter over a single shared ChatManager."""

    _manager: Optional[ChatManager] = None
    _manager_lock = threading.Lock()

    # File writes pause the tool thread until the GUI answers. The SSE stream
    # keeps running, so the approval event and later tool events can arrive.
    _approval_lock = threading.Lock()
    _approvals: Dict[str, Dict[str, Any]] = {}

    # Sessions granted "always this session" write trust. Guarded by the same
    # lock as _approvals; cleared per session by the revoke endpoint.
    _trusted_sessions: set[str] = set()

    # Model loading is slow enough (a 1.1 GB GGUF on CPU is 10–30s) that it
    # must not block the request. A polled status object keeps the UI honest.
    _load_lock = threading.Lock()
    _load_state: Dict[str, Any] = {
        "status": "idle",       # idle | loading | ready | error
        "message": "",
        "error": "",
        "checkpoint": "",
    }

    # ── manager ──────────────────────────────────────────────────────────

    @classmethod
    def get_manager(cls) -> ChatManager:
        """Lazily build the manager so importing the app stays cheap."""
        if cls._manager is None:
            with cls._manager_lock:
                if cls._manager is None:
                    cls._manager = ChatManager()
        return cls._manager

    # ── model lifecycle ──────────────────────────────────────────────────

    @staticmethod
    def _system_blocks(manager: Any) -> Dict[str, int]:
        """Token cost of each part of the composed system prompt.

        `system_content()` joins the base, mode clause, response-length clause and
        project rules. Counting only `system_prompt` used to miss all the others.
        """
        from dizel_core.token_budget import verbosity_clause

        return {
            "base": manager.count_tokens(manager.system_prompt or ""),
            "mode": manager.count_tokens(getattr(manager, "mode_prompt", "") or ""),
            "verbosity": manager.count_tokens(
                verbosity_clause(getattr(manager, "turn_verbosity", "normal"))
            ),
            "project": manager.count_tokens(
                getattr(manager, "project_context", "") or ""
            ),
        }

    @classmethod
    def context_usage(cls, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        What the context window actually contains.

        Counted on the server with the model's own tokenizer: the old client-side
        `chars / 4` estimate ignored the system prompt and attachments, and
        disagreed with the side that actually does the trimming.
        """
        manager = cls.get_manager()
        total = int(manager.effective_ctx_len)

        messages: List[Dict[str, Any]] = []
        if session_id:
            data = history_manager.load_session(session_id) or {}
            messages = data.get("messages", []) or []

        blocks = cls._system_blocks(manager)
        system = sum(blocks.values())
        conversation = sum(manager.count_tokens(m.get("content", "")) for m in messages)
        used = system + conversation
        reserved = int(getattr(manager, "last_budget", 0) or 0)

        return {
            "system": system,
            # Split out so the panel can show where the fixed cost goes. `system`
            # stays the sum, because the status bar and the TUI both read it.
            "system_blocks": blocks,
            "conversation": conversation,
            "reserved": reserved,
            "trimmed": int(getattr(manager, "last_trimmed", 0) or 0),
            "used": used,
            "total": total,
            "percent": min(100, round(used * 100 / total)) if total else 0,
            "exact": bool(manager.exact_counts),
            "task": getattr(manager, "last_task", ""),
        }

    @classmethod
    def compact_context(cls, session_id: Optional[str]) -> Dict[str, Any]:
        """Summarise a saved session on demand.

        The workbench's Compact button is an explicit request, so it must not
        wait for the next prompt to hit the automatic 84% gate. The current
        session is compacted in place so its in-memory history stays in sync;
        another session is edited on disk without disturbing the live one.
        """
        if not session_id:
            raise HTTPException(status_code=400, detail="Open a session first.")

        data = history_manager.load_session(session_id)
        if not data:
            raise HTTPException(status_code=404, detail="That session is no longer on disk.")

        messages: List[Dict[str, Any]] = data.get("messages", []) or []
        if len(messages) <= 4:
            return {
                "ok": False,
                "reason": "This session is already short enough to compact.",
                "usage": cls.context_usage(session_id),
            }

        manager = cls.get_manager()
        if getattr(manager, "is_generating", False):
            raise HTTPException(status_code=409, detail="Stop the reply before compacting context.")

        if getattr(manager, "session_id", None) == session_id:
            summary = manager.compact_context()
            compacted = manager.get_history()
        else:
            from dizel_core.context_trimmer import summarize_old_context

            summary = summarize_old_context(messages, max_messages=4)
            note = (
                f"[Compaction: {summary}]"
                if summary
                else "[Earlier conversation was compacted.]"
            )
            compacted = [{"role": "system", "content": note}] + messages[-4:]

        history_manager.save_session(
            compacted,
            session_id=session_id,
            title=data.get("title") or None,
        )

        usage = get_usage_manager()
        try:
            usage.activate(manager.active_provider_slug, int(manager.effective_ctx_len))
        except Exception:
            pass
        usage.run_compaction()

        return {
            "ok": True,
            "summary": summary,
            "usage": cls.context_usage(session_id),
        }

    @classmethod
    def start_load(cls, checkpoint_path: str, device: Optional[str] = None) -> Dict[str, Any]:
        """Kick off a background model load and return immediately."""
        with cls._load_lock:
            if cls._load_state["status"] == "loading":
                return dict(cls._load_state)
            cls._load_state = {
                "status": "loading",
                "message": "Starting…",
                "error": "",
                "checkpoint": checkpoint_path,
            }

        manager = cls.get_manager()

        # Loading a checkpoint means the local model answers from now on.
        # `load_model` used to leave api_router on the previous provider, so a
        # caller that did not also switch providers (the picker did, the
        # settings field did not) loaded local weights while Ollama kept
        # answering — the model chip said Ollama with a local file selected.
        if manager.active_provider_slug != "local":
            from dizel_core.config_manager import ConfigManager

            config = ConfigManager.load()
            router = config.setdefault("api_router", {})
            router["provider"] = "local"
            router["model"] = ""
            ConfigManager.save(config)
            manager.reload_provider()
            manager = cls.get_manager()

        def _progress(msg: str) -> None:
            with cls._load_lock:
                cls._load_state["message"] = msg

        def _run() -> None:
            try:
                manager.load_model(checkpoint_path, device=device, on_progress=_progress)
                with cls._load_lock:
                    cls._load_state.update(
                        status="ready",
                        message="Model ready",
                        error="",
                    )
            except Exception as exc:  # surfaced verbatim to the UI
                with cls._load_lock:
                    cls._load_state.update(status="error", error=str(exc))

        threading.Thread(target=_run, name="dizel-model-load", daemon=True).start()
        return dict(cls._load_state)

    @classmethod
    def load_status(cls) -> Dict[str, Any]:
        manager = cls.get_manager()
        if manager.active_provider_slug != "local":
            # A provider has no local checkpoint. The last local load's stage is
            # stale here, and painting "Building the Dizel model" over an API
            # provider is exactly the confusion this guards against.
            return {
                "status": "ready" if manager.is_ready else "idle",
                "message": "",
                "error": "",
                "checkpoint": "",
                "display_name": "",
                "is_ready": manager.is_ready,
            }
        with cls._load_lock:
            state = dict(cls._load_state)
        state["is_ready"] = cls.get_manager().is_ready
        checkpoint = state.get("checkpoint", "")
        # The loaded model's label follows the same naming setting as the
        # picker, or the chip and the list would disagree about the same file.
        from dizel_core.config_manager import ConfigManager

        detailed = bool(
            ConfigManager.load().get("model_labels", {}).get("show_details", False)
        )
        state["display_name"] = (
            model_display_name(checkpoint, detailed) if checkpoint else ""
        )
        return state

    @classmethod
    def switch_provider(cls) -> Dict[str, Any]:
        manager = cls.get_manager()
        manager.reload_provider()
        return {"status": "ok", "active_provider": manager.active_provider_slug}

    @classmethod
    def apply_profile(
        cls,
        model_name: str,
        mode_name: str,
        thinking_effort: str = "medium",
        speed: str = "fast",
    ) -> Dict[str, Any]:
        manager = cls.get_manager()
        manager.apply_profile(model_name, mode_name, thinking_effort, speed)
        return {
            "status": "ok",
            "profile": f"{model_name} / {mode_name} / {thinking_effort}",
            "speed": speed if mode_name == "Fast" else "fast",
            # Returned so the composer's mode change updates the settings screen
            # without a second round trip.
            "system_prompt": manager.system_prompt,
            "mode_prompt": manager.mode_prompt,
        }

    @classmethod
    def prompts(cls) -> Dict[str, Any]:
        """The user's base prompt and the active mode's clause, kept apart."""
        manager = cls.get_manager()
        return {
            "system_prompt": manager.system_prompt,
            "mode_prompt": manager.mode_prompt,
            "mode": getattr(manager, "_active_mode", ""),
            "thinking_effort": getattr(manager, "_active_thinking_effort", ""),
        }

    @classmethod
    def reload_settings(cls) -> Dict[str, Any]:
        """Re-read settings.json into the live manager after a Settings save."""
        manager = cls.get_manager()
        manager.reload_sampling()
        # Provider instances bake in their base URL at construction, so an
        # edited Ollama/custom URL only takes effect after a rebuild.
        manager.reload_provider()
        return {
            "status": "ok",
            "sampling": {
                "temperature": manager.temperature,
                "top_k": manager.top_k,
                "top_p": manager.top_p,
                "repetition_penalty": manager.repetition_penalty,
                "max_new_tokens": manager.max_new_tokens,
            },
        }

    @classmethod
    def get_status(cls) -> Dict[str, Any]:
        from dizel_core.token_budget import adaptive_output_budget

        manager = cls.get_manager()
        info = dict(manager.model_info or {})
        return {
            "is_ready": manager.is_ready,
            "is_generating": manager.is_generating,
            "provider": manager.active_provider_slug,
            "api_model": manager.active_api_model,
            "model_info": {
                **info,
                "ctx_len": manager.effective_ctx_len,
                "ctx_assumed": not info.get("ctx_len"),
                # What "auto" means for this model, so Settings can show it
                # instead of asking the reader to guess a number.
                "auto_output_tokens": adaptive_output_budget(
                    int(manager.effective_ctx_len or 0),
                    manager.active_provider_slug,
                ),
            },
            "load": cls.load_status(),
        }

    # ── generation ───────────────────────────────────────────────────────

    @classmethod
    def stop(cls) -> Dict[str, Any]:
        from api.services.subagent_service import SubagentService

        manager = cls.get_manager()
        manager.stop_generation()
        SubagentService.stop_all()
        try:
            from dizel_core import terminal

            terminal.stop_agent_runs()
        except Exception:
            pass
        cls.cancel_tool_approvals()
        return {"status": "stopping", "was_generating": manager.is_generating}

    @classmethod
    def _request_tool_approval(
        cls,
        change,
        emit,
        tool_id: int = 0,
        session_id: str = "",
        full_access: bool = False,
        auto_approve_writes: bool = False,
    ) -> bool:
        """Emit a diff and block the tool thread until the GUI answers."""
        from dizel_core import tool_trust
        from dizel_core.tools import CommandChange, PlanChange, _project_root

        if isinstance(change, PlanChange):
            return cls._request_plan_approval(change, emit)
        if isinstance(change, CommandChange):
            return cls._request_command_approval(
                change, emit, tool_id=tool_id, full_access=full_access
            )

        # An Agent task can pre-approve its own writes without leaving a
        # standing grant on the chat session. The synthetic key keeps the
        # root-bound and never-auto-delete rules in one shared policy.
        run_key = session_id or "__agent_run__"
        if auto_approve_writes and tool_trust.should_auto_approve(
            change,
            run_key,
            session_grants={run_key},
            persistent=False,
            root=_project_root(),
        ):
            emit(
                {
                    "type": "notice",
                    "text": f"Auto-approved {change.tool} {change.path} (task)",
                }
            )
            return True

        persistent = tool_trust.persistent_enabled()
        if tool_trust.should_auto_approve(
            change,
            session_id,
            session_grants=cls._trusted_sessions,
            persistent=persistent,
            root=_project_root(),
        ):
            tier = "persistent" if persistent else "session"
            emit(
                {
                    "type": "notice",
                    "text": f"Auto-approved {change.tool} {change.path} ({tier})",
                }
            )
            return True

        approval_id = uuid.uuid4().hex
        waiting = threading.Event()
        entry = {
            "event": waiting,
            "approved": False,
            "session_id": session_id,
            "tool": change.tool,
            "claimed": False,
        }
        with cls._approval_lock:
            cls._approvals[approval_id] = entry

        emit(
            {
                "type": "approval",
                "id": approval_id,
                "tool_id": tool_id,
                "tool": change.tool,
                "path": change.path,
                "action": change.action,
                "diff": change.diff,
                "additions": change.additions,
                "deletions": change.deletions,
            }
        )

        signalled = waiting.wait(300)
        with cls._approval_lock:
            entry = cls._approvals.pop(approval_id, entry)
            if not signalled or not entry.get("claimed"):
                # Timed out (or woke without a claimed decision): deny, and
                # claim it so a late resolve cannot flip the outcome.
                entry["claimed"] = True
                entry["approved"] = False
            return bool(entry.get("approved"))

    @classmethod
    def _request_command_approval(
        cls, change, emit, tool_id: int = 0, full_access: bool = False
    ) -> bool:
        """Emit a command and block until the GUI approves this exact run.

        Full access is an explicit, per-task choice. It skips the prompt for
        this run only, never as a standing grant for the session or the app.
        """
        if full_access:
            emit(
                {
                    "type": "notice",
                    "text": f"Full access: {change.command[:100]}",
                }
            )
            return True

        approval_id = uuid.uuid4().hex
        waiting = threading.Event()
        entry = {
            "event": waiting,
            "approved": False,
            "kind": "command",
            "claimed": False,
        }
        with cls._approval_lock:
            cls._approvals[approval_id] = entry

        emit(
            {
                "type": "command",
                "id": approval_id,
                "tool_id": tool_id,
                "tool": change.tool,
                "command": change.command,
                "cwd": change.cwd,
                "shell": change.shell,
                "timeout": change.timeout,
                "session_id": getattr(change, "session_id", ""),
                "source": getattr(change, "source", "agent"),
                "task_id": getattr(change, "task_id", ""),
            }
        )

        signalled = waiting.wait(300)
        with cls._approval_lock:
            entry = cls._approvals.pop(approval_id, entry)
            if not signalled or not entry.get("claimed"):
                entry["claimed"] = True
                entry["approved"] = False
            return bool(entry.get("approved"))

    @classmethod
    def _request_plan_approval(cls, change, emit) -> bool:
        """Emit the plan and block the tool thread until the GUI answers."""
        approval_id = uuid.uuid4().hex
        waiting = threading.Event()
        entry = {
            "event": waiting,
            "approved": False,
            "kind": "plan",
            "claimed": False,
        }
        with cls._approval_lock:
            cls._approvals[approval_id] = entry

        emit(
            {
                "type": "plan",
                "id": approval_id,
                "task": change.task,
                "steps": list(change.steps),
            }
        )

        signalled = waiting.wait(300)
        with cls._approval_lock:
            entry = cls._approvals.pop(approval_id, entry)
            if not signalled or not entry.get("claimed"):
                entry["claimed"] = True
                entry["approved"] = False
            return bool(entry.get("approved"))

    @classmethod
    def resolve_plan_approval(cls, approval_id: str, approved: bool) -> bool:
        with cls._approval_lock:
            entry = cls._approvals.get(approval_id)
            if entry is None or entry.get("claimed") or entry.get("kind") != "plan":
                return False
            entry["claimed"] = True
            entry["approved"] = bool(approved)
            entry["event"].set()
        return True

    @classmethod
    def resolve_tool_approval(cls, approval_id: str, decision: str) -> bool:
        from dizel_core import tool_trust

        with cls._approval_lock:
            entry = cls._approvals.get(approval_id)
            if entry is None or entry.get("claimed") or entry.get("kind") == "plan":
                return False
            entry["claimed"] = True
            # A delete gate must never grant standing write trust, even via a
            # crafted request: downgrade standing decisions to a single allow.
            if (
                decision in (tool_trust.ALWAYS_SESSION, tool_trust.ALWAYS_PERSISTENT)
                and entry.get("tool") not in tool_trust.WRITE_TOOLS
            ):
                decision = tool_trust.ALLOW_ONCE
            if decision == tool_trust.ALWAYS_SESSION:
                tool_trust.record_session_grant(
                    cls._trusted_sessions, entry.get("session_id", "")
                )
            if decision == tool_trust.ALWAYS_PERSISTENT:
                tool_trust.set_persistent(True)
            entry["approved"] = tool_trust.approved_for(decision)
            entry["event"].set()
        return True

    @classmethod
    def cancel_tool_approvals(cls) -> None:
        with cls._approval_lock:
            for entry in cls._approvals.values():
                if not entry.get("claimed"):
                    entry["claimed"] = True
                    entry["approved"] = False
                    entry["event"].set()

    @classmethod
    def trust_state(cls, session_id: Optional[str] = None) -> Dict[str, Any]:
        from dizel_core import tool_trust

        return {
            "persistent": tool_trust.persistent_enabled(),
            "session_trusted": bool(session_id) and session_id in cls._trusted_sessions,
        }

    @classmethod
    def grant_session_trust(cls, session_id: str) -> Dict[str, Any]:
        """Grant write trust for one live session, never for the whole app."""
        from dizel_core import tool_trust

        tool_trust.record_session_grant(cls._trusted_sessions, session_id)
        return cls.trust_state(session_id)

    @classmethod
    def revoke_session_trust(cls, session_id: str) -> None:
        with cls._approval_lock:
            cls._trusted_sessions.discard(session_id)

    @classmethod
    def clear_trusted_sessions(cls) -> None:
        with cls._approval_lock:
            cls._trusted_sessions.clear()

    @classmethod
    async def stream_chat(
        cls,
        user_text: str,
        session_id: Optional[str] = None,
        attachments: Optional[List[str]] = None,
        continuation: bool = False,
        display: Optional[Dict[str, Any]] = None,
        verbosity: Optional[str] = None,
        full_access: bool = False,
        auto_approve_writes: bool = False,
        agent_task_id: Optional[str] = None,
        workspace: Optional[str] = None,
        system_addendum: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, str], None]:
        """Stream one assistant turn as SSE events.

        Events: start | token | done | error
        """
        from api.services.scorecard_service import ScorecardService

        if ScorecardService.is_running():
            yield _sse(
                {
                    "type": "error",
                    "message": "A scorecard run is in progress. Wait for it to finish.",
                }
            )
            return

        manager = cls.get_manager()

        if not manager.is_ready:
            yield _sse({"type": "error", "message": "Model not loaded. Choose a checkpoint or provider in Settings."})
            return

        if manager.is_generating:
            if manager.is_stopping:
                # A stop was requested: give the provider socket a moment to
                # unwind so an immediate retry is not refused.
                for _ in range(40):
                    await asyncio.sleep(0.025)
                    if not manager.is_generating:
                        break
            if manager.is_generating:
                yield _sse({"type": "error", "message": "A response is already being generated."})
                return

        if not _ALLOW_SHELL and user_text.strip().startswith(_SHELL_PREFIXES):
            yield _sse({
                "type": "error",
                "message": "Shell and Python execution are disabled over the API. "
                           "Start the sidecar with DIZEL_ALLOW_SHELL=1 to enable.",
            })
            return

        # ── restore or start the session ─────────────────────────────────
        if session_id:
            from api.services.session_service import SessionService
            session = SessionService.get_session(session_id)
            if session and session.get("messages"):
                manager.load_history(session["messages"])
            manager.session_id = session_id
        else:
            from dizel_core.history_manager import new_session_id
            manager.new_session()
            session_id = new_session_id()
            manager.session_id = session_id

        yield _sse({"type": "start", "session_id": session_id})

        # ── bridge thread callbacks into asyncio ─────────────────────────
        loop = asyncio.get_running_loop()
        queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue()

        def _put(event: Dict[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                # The client disconnected and the loop is gone; the tool thread
                # should unwind rather than raise on a dead delivery channel.
                pass

        def on_token(token: str) -> None:
            _put({"type": "token", "text": token})

        def on_thinking(piece: str) -> None:
            # Reasoning models stream their working-out before the answer. It
            # goes on its own channel so the client can show it apart from the
            # reply instead of rendering it as one long preamble.
            _put({"type": "thinking", "text": piece})

        def on_done(full_text: str) -> None:
            try:
                from api.services.session_service import SessionService
                SessionService.create_or_update_session(manager.get_history(), session_id=session_id)
            except Exception as exc:
                print(f"[dizel-api] session save failed: {exc}", flush=True)
            # Record what this turn cost. Without this the 12-hour usage window
            # never moves — the TUI did it, the desktop path did not.
            try:
                # Fixed, generous rate rather than a real tokenizer count — the
                # window is a policy limit, not a prediction. See UsageManager.
                usage = get_usage_manager()
                usage.charge_text(user_text)
                usage.charge_text(full_text or "")
            except Exception as exc:
                print(f"[dizel-api] usage record failed: {exc}", flush=True)

            from dizel_core import tools as tool_registry

            _put(
                {
                    "type": "done",
                    # The bubble is replaced with this text, so tool syntax has
                    # to be gone here as well as in the token stream.
                    "text": (
                        tool_registry.strip_tool_calls(full_text)
                        if tool_registry.is_enabled()
                        else full_text
                    ),
                    "session_id": session_id,
                }
            )

        def on_error(message: str) -> None:
            # A failed turn is still a turn the user wrote. Saving only on
            # `done` meant an errored Agent run left no session behind at all.
            try:
                from api.services.session_service import SessionService

                SessionService.create_or_update_session(
                    manager.get_history(), session_id=session_id
                )
            except Exception as exc:
                print(f"[dizel-api] session save failed: {exc}", flush=True)
            _put(
                {
                    "type": "error",
                    "message": message,
                    "session_id": session_id or "",
                }
            )

        # ── Usage window gate ────────────────────────────────────────────
        # Ported from the v1.0.2 GUI: compact at the threshold, allow five per
        # window, then refuse. Done here rather than in the renderer so it holds
        # for every client and cannot be skipped.
        usage = get_usage_manager()
        usage.activate(manager.active_provider_slug, int(manager.effective_ctx_len))

        if usage.is_exhausted:
            note = (
                "**Usage window spent**\n\n"
                f"{int(usage.usage)} of {int(usage.max_capacity)} tokens used.\n\n"
                f"Resets in **{usage.time_until_reset()}**. Start a new chat, or wait "
                "for the window to reset."
            )
            yield _sse({"type": "done", "text": note, "session_id": session_id or ""})
            return

        if usage.needs_compaction:
            if not usage.can_compact():
                note = (
                    "**Context limit reached**\n\n"
                    f"This chat has already been compacted **{usage.MAX_COMPACTIONS}** "
                    "times in this window.\n\nStart a **new chat**, or wait for the "
                    "usage window to reset."
                )
                yield _sse({"type": "done", "text": note, "session_id": session_id or ""})
                return
            try:
                manager.compact_context()
                usage.run_compaction()
                yield _sse(
                    {
                        "type": "notice",
                        "text": (
                            f"Context compacted at {usage.COMPACTION_THRESHOLD}% — "
                            f"earlier turns were summarised. "
                            f"{usage.compaction_count}/{usage.MAX_COMPACTIONS} compactions used."
                        ),
                    }
                )
            except Exception as exc:
                print(f"[dizel-api] compaction failed: {exc}", flush=True)

        from dizel_core import agent_store, tools as tool_registry

        parent_task = agent_store.get_task(agent_task_id) if agent_task_id else None
        parent_task_id = str(parent_task.get("id") if parent_task else "")[:80]
        run_workspace = str(
            workspace or (parent_task or {}).get("workspace") or tool_registry.project_root()
        )
        autonomy = str((parent_task or {}).get("autonomy") or "ask")
        if full_access:
            autonomy = "full"
        elif auto_approve_writes and autonomy == "ask":
            autonomy = "auto"

        tool_keys = itertools.count(1)
        tool_key_context = threading.local()

        def on_tool_start(call: Dict[str, Any]) -> None:
            key = next(tool_keys)
            call["_gui_key"] = key
            tool_key_context.key = key
            _put(
                {
                    "type": "tool",
                    "phase": "start",
                    "id": key,
                    "name": str(call.get("name") or "?"),
                    "detail": tool_registry.display_detail(call),
                }
            )

        def child_approve(
            change: object,
            event_emit: Any,
            tool_id: int,
            child_session: str,
        ) -> bool:
            return cls._request_tool_approval(
                change,
                event_emit,
                tool_id=tool_id,
                session_id=child_session,
                full_access=full_access,
                auto_approve_writes=auto_approve_writes,
            )

        def delegate_to_subagent(args: Dict[str, Any]) -> str:
            from api.services.subagent_service import SubagentService

            return SubagentService.spawn(
                args,
                parent_manager=manager,
                parent_task_id=parent_task_id,
                workspace=run_workspace,
                autonomy=autonomy,
                emit=_put,
                approve=child_approve,
            )

        def on_tool(call: Dict[str, Any], outcome: str) -> None:
            try:
                get_usage_manager().charge_tool_calls(1)
            except Exception:
                pass
            name = str(call.get("name") or "?")
            key = int(call.get("_gui_key") or 0)
            payload = tool_registry.ui_payload(call, outcome)
            payload.update({"type": "tool", "id": key})
            if tool_registry.outcome_failed(name, outcome):
                first = (outcome or "").strip().splitlines()
                preview = first[0][:90] if first else "failed"
                prefix = f"[{name}] "
                if preview.startswith(prefix):
                    preview = preview[len(prefix) :]
                payload.update({"phase": "failed", "detail": preview})
            else:
                payload["phase"] = "done"
            _put(payload)

        def run_send() -> None:
            # send_with_tools only starts the generation thread and returns;
            # the turn ends when a terminal callback fires, so the sentinel
            # must trail it or it always beats the first token.
            def finish_done(full_text: str) -> None:
                try:
                    on_done(full_text)
                finally:
                    _put({"type": "__send_end__"})

            def finish_error(message: str) -> None:
                try:
                    on_error(message)
                finally:
                    _put({"type": "__send_end__"})

            # Only pass a length the client actually chose: an omitted kwarg
            # leaves the configured budget alone, and a manager without the
            # parameter (tests, older adapters) still works.
            send_kwargs: Dict[str, Any] = {
                "user_text": user_text,
                "attachments": attachments or [],
                "on_token": on_token,
                "on_done": finish_done,
                "on_error": finish_error,
                "on_tool": on_tool,
                "on_tool_start": on_tool_start,
                "approve_tool": lambda change: cls._request_tool_approval(
                    change,
                    _put,
                    getattr(tool_key_context, "key", 0),
                    session_id or "",
                    full_access,
                    auto_approve_writes,
                ),
                "on_thinking": on_thinking,
                "continuation": continuation,
                "display": display,
            }
            if verbosity in _VERBOSITIES:
                send_kwargs["verbosity"] = verbosity
            # Keep the old/fake managers (and transports without these hooks) on
            # their original call path; only the real ChatManager gets sub-agent
            # orchestration.
            try:
                parameters = inspect.signature(manager.send_with_tools).parameters
                can_delegate = "delegate" in parameters
            except (TypeError, ValueError):
                parameters = {}
                can_delegate = False
            if can_delegate:
                send_kwargs["delegate"] = delegate_to_subagent
                send_kwargs["allow_command"] = True
                send_kwargs["tool_context"] = {
                    "task_id": parent_task_id,
                    "workspace": run_workspace,
                }
            if "system_addendum" in parameters and (system_addendum or "").strip():
                send_kwargs["system_addendum"] = system_addendum.strip()
            # Ordinary Chat keeps the short three-round budget. An Agent task
            # is allowed to explore, make a change, test it, and fix it without
            # hitting a scripted early stop.
            if parent_task_id and "max_rounds" in parameters:
                send_kwargs["max_rounds"] = 12
            try:
                manager.send_with_tools(**send_kwargs)
            except Exception as exc:
                _put({"type": "error", "message": str(exc)})
                _put({"type": "__send_end__"})

        threading.Thread(
            target=run_send, name="dizel-chat-stream", daemon=True
        ).start()

        terminal = False
        try:
            # ── drain ────────────────────────────────────────────────────
            # The tool loop runs in its own thread so approval waits can emit
            # events while the write is still blocked. A hard ceiling stops a
            # wedged backend from holding the socket open forever.
            deadline = asyncio.get_running_loop().time() + 900
            while True:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    terminal = True
                    yield _sse({"type": "error", "message": "Generation timed out."})
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=min(timeout, 15))
                except asyncio.TimeoutError:
                    # Comment frame keeps proxies/browsers from dropping the stream.
                    yield {"comment": "keepalive"}
                    continue

                if event["type"] == "__send_end__":
                    if not terminal:
                        terminal = True
                        yield _sse(
                            {
                                "type": "error",
                                "message": "Generation ended without a reply.",
                            }
                        )
                    return

                yield _sse(event)
                if event["type"] in ("done", "error"):
                    terminal = True
                    return
        finally:
            # A client that hangs up mid-reply must not leave the generation
            # slot claimed; otherwise the next prompt (or new chat) is refused
            # with "already being generated" until the provider finishes.
            if not terminal:
                from api.services.subagent_service import SubagentService

                SubagentService.stop_all()
                try:
                    from dizel_core import terminal

                    terminal.stop_agent_runs()
                except Exception:
                    pass
                cls.cancel_tool_approvals()
                if manager.is_generating:
                    manager.stop_generation()


__all__ = ["ChatService"]


# ── Usage window ─────────────────────────────────────────────────────────
# The manager survived the rewrite; nothing exposed it. The old GUI showed a
# reset countdown and blocked sending once the 12-hour window was spent.
_usage_manager = None


def get_usage_manager():
    global _usage_manager
    if _usage_manager is None:
        from dizel_core.usage_manager import UsageManager

        _usage_manager = UsageManager()
    return _usage_manager


def usage_snapshot() -> Dict[str, Any]:
    usage = get_usage_manager()
    try:
        live = ChatService.get_manager()
        usage.activate(live.active_provider_slug, int(live.effective_ctx_len))
    except Exception:
        pass
    return {
        "provider": usage.active_provider,
        "used": int(usage.usage),
        "capacity": int(usage.max_capacity),
        "percent": usage.percentage,
        "exhausted": usage.is_exhausted,
        "resets_in": usage.time_until_reset(),
        "compactions_used": usage.compaction_count,
        "compactions_remaining": usage.compactions_remaining,
        "can_compact": usage.can_compact(),
    }
