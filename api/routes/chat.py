from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from api.services.chat_service import ChatService, usage_snapshot

router = APIRouter(prefix="/chat", tags=["chat"])


@router.get("/capabilities")
def capabilities(table: bool = False) -> Dict[str, Any]:
    """The shared manifest, so the GUI can show the same gaps the TUI does."""
    from dizel_core import capabilities as manifest

    rows = manifest.load()
    return {
        "items": [
            {"id": c.id, "name": c.name, "tui": c.tui, "gui": c.gui} for c in rows
        ],
        "table": manifest.summary() if table else None,
        "report": manifest.report(),
    }


class ToolsRequest(BaseModel):
    enabled: bool
    compact: bool | None = None


@router.get("/tools")
def tools_state() -> Dict[str, Any]:
    """Whether the model may call tools, and which ones exist."""
    from dizel_core import tools

    return {
        "enabled": tools.is_enabled(),
        "compact": tools.compact_enabled(),
        "available": sorted(tools.catalog(include_writes=True)),
    }


@router.post("/tools")
def tools_toggle(req: ToolsRequest) -> Dict[str, Any]:
    from dizel_core import tools

    tools.set_enabled(req.enabled)
    if req.compact is not None:
        tools.set_compact(req.compact)
    return {
        "enabled": tools.is_enabled(),
        "compact": tools.compact_enabled(),
        "available": sorted(tools.catalog(include_writes=True)),
    }


class ToolApprovalRequest(BaseModel):
    approval_id: str
    decision: str


class PlanApprovalRequest(BaseModel):
    approval_id: str
    approved: bool


@router.post("/tools/approve")
def tools_approve(req: ToolApprovalRequest) -> Dict[str, Any]:
    """Resolve one pending diff approval from the SSE tool loop."""
    from dizel_core import tool_trust

    if req.decision not in tool_trust.DECISIONS:
        raise HTTPException(status_code=400, detail="Unknown approval decision.")
    if not ChatService.resolve_tool_approval(req.approval_id, req.decision):
        raise HTTPException(status_code=404, detail="Approval request is no longer pending.")
    return {"status": "ok", "approved": tool_trust.approved_for(req.decision)}


@router.post("/tools/plan")
def tools_plan_approve(req: PlanApprovalRequest) -> Dict[str, Any]:
    """Resolve one pending plan approval from the SSE tool loop."""
    if not ChatService.resolve_plan_approval(req.approval_id, req.approved):
        raise HTTPException(status_code=404, detail="Approval request is no longer pending.")
    return {"status": "ok", "approved": bool(req.approved)}


class TrustUpdateRequest(BaseModel):
    persistent: bool


class TrustRevokeRequest(BaseModel):
    session_id: str


class TrustGrantRequest(BaseModel):
    session_id: str


@router.get("/tools/trust")
def tools_trust(session_id: Optional[str] = None) -> Dict[str, Any]:
    """Standing write trust: the persistent flag plus this session's grant."""
    return ChatService.trust_state(session_id)


@router.put("/tools/trust")
def tools_trust_update(req: TrustUpdateRequest) -> Dict[str, Any]:
    from dizel_core import tool_trust

    tool_trust.set_persistent(req.persistent)
    return ChatService.trust_state(None)


@router.post("/tools/trust/session")
def tools_trust_grant(req: TrustGrantRequest) -> Dict[str, Any]:
    """Grant standing writes for this session only (Agent auto-approve)."""
    if not req.session_id:
        raise HTTPException(status_code=400, detail="A session id is required.")
    return ChatService.grant_session_trust(req.session_id)


@router.post("/tools/trust/revoke-session")
def tools_trust_revoke(req: TrustRevokeRequest) -> Dict[str, Any]:
    ChatService.revoke_session_trust(req.session_id)
    return ChatService.trust_state(req.session_id)


class UsageDebugRequest(BaseModel):
    action: str
    value: Optional[float] = None


@router.post("/usage/debug")
def usage_debug(req: UsageDebugRequest) -> Dict[str, Any]:
    """Drive the usage window for testing. Debug-only surface."""
    from api.services.chat_service import get_usage_manager

    manager = get_usage_manager()
    action = req.action.strip().lower()
    if action == "fill":
        manager.force_percent(req.value if req.value is not None else 90)
    elif action == "exhaust":
        manager.force_usage(manager.max_capacity)
    elif action == "reset":
        manager.force_reset()
    elif action == "expire":
        manager.expire_window()
    else:
        return {"ok": False, "error": f"unknown action '{action}'"}
    return {"ok": True, **usage_snapshot()}


@router.get("/usage")
def usage() -> Dict[str, Any]:
    """The 12-hour usage window: what is spent, and when it resets."""
    return usage_snapshot()


@router.get("/context")
def context(session_id: Optional[str] = None) -> Dict[str, Any]:
    """Server-side context usage for the status bar."""
    return ChatService.context_usage(session_id)


class CompactRequest(BaseModel):
    session_id: Optional[str] = None


@router.post("/compact")
def compact(req: CompactRequest) -> Dict[str, Any]:
    """Compact one saved session at the reader's request."""
    return ChatService.compact_context(req.session_id)


class LoadModelRequest(BaseModel):
    checkpoint_path: str
    device: Optional[str] = None


class ProfileRequest(BaseModel):
    model_name: str
    mode_name: str
    thinking_effort: Optional[str] = None
    speed: Optional[str] = None


class ChatRequest(BaseModel):
    user_text: str
    session_id: Optional[str] = None
    attachments: Optional[List[str]] = None
    # True when the client is asking the model to keep writing the same answer.
    # The server then adds no user turn and appends to the last assistant message.
    continuation: bool = False
    # View-only metadata for the clients (attached skill chips). Persisted with
    # the user turn; never forwarded to a provider.
    display: Optional[Dict[str, Any]] = None
    # short | normal | detailed. Scales the reply's token budget; omitted means
    # the configured default (token_budget.verbosity) applies.
    verbosity: Optional[str] = None
    # Explicit Agent task choice: apply routine writes without a prompt for
    # this run only. Deletes still ask.
    auto_approve_writes: bool = False
    # Explicit Agent task choice: skip the per-command prompt for this run only.
    full_access: bool = False
    # Which Agent task this turn belongs to, so a model-created sub-agent can
    # become a child of that run and commands can be attributed to it.
    agent_task_id: Optional[str] = None
    # The task's workspace; empty falls back to the parent task or the sidecar cwd.
    workspace: Optional[str] = None
    # Private Agent context (workspace, attached prompt skills). Appended to
    # the system prompt for this turn only; never shown in the transcript.
    system_addendum: Optional[str] = None


class CompareRequest(BaseModel):
    user_text: str
    slug: str
    model: str
    system_prompt: Optional[str] = None
    max_tokens: int = 512


@router.post("/compare")
def compare(req: CompareRequest) -> Dict[str, Any]:
    """One reply from another model, for the Compare dialog. Nothing is stored."""
    from api.services.compare_service import CompareService

    return CompareService.compare(
        req.user_text,
        req.slug,
        req.model,
        req.system_prompt or "",
        req.max_tokens,
    )


@router.get("/status")
def get_status() -> Dict[str, Any]:
    """Model, provider and generation state."""
    return ChatService.get_status()


@router.post("/load_model")
def load_model(req: LoadModelRequest) -> Dict[str, Any]:
    """Start loading a checkpoint in the background. Poll /chat/load_status."""
    return ChatService.start_load(req.checkpoint_path, req.device)


@router.get("/load_status")
def load_status() -> Dict[str, Any]:
    """Progress of the current (or last) model load."""
    return ChatService.load_status()


@router.post("/switch_provider")
def switch_provider() -> Dict[str, Any]:
    """Re-read provider config from settings.json."""
    return ChatService.switch_provider()


@router.post("/apply_profile")
def apply_profile(req: ProfileRequest) -> Dict[str, Any]:
    """Apply a model variant + mode + Thinking effort profile."""
    return ChatService.apply_profile(
        req.model_name,
        req.mode_name,
        req.thinking_effort or "medium",
        req.speed or "fast",
    )


@router.get("/prompts")
def prompts() -> Dict[str, Any]:
    """The base system prompt and the active mode's clause, separately."""
    return ChatService.prompts()


@router.post("/reload_settings")
def reload_settings() -> Dict[str, Any]:
    """Push edited settings.json values into the running manager."""
    return ChatService.reload_settings()


@router.post("/stop")
def stop_generation() -> Dict[str, Any]:
    """Ask the backend to stop the in-flight generation."""
    return ChatService.stop()


@router.post("/stream")
async def stream_chat(req: ChatRequest) -> EventSourceResponse:
    """Stream one assistant turn as Server-Sent Events.

    Event payloads: {"type": "start"|"token"|"done"|"error", ...}
    """
    return EventSourceResponse(
        ChatService.stream_chat(
            req.user_text,
            req.session_id,
            req.attachments,
            req.continuation,
            req.display,
            req.verbosity,
            req.full_access,
            req.auto_approve_writes,
            req.agent_task_id,
            req.workspace,
            req.system_addendum,
        ),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
