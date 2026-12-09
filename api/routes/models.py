"""
api/routes/models.py
────────────────────
Discovery endpoints for the UI's model and mode pickers.
"""

import os
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Body, HTTPException

from dizel_core import scorecards
from model.naming import model_display_name

router = APIRouter(prefix="/models", tags=["models"])

_ROOT = Path(__file__).resolve().parents[2]
_CHECKPOINT_DIR = _ROOT / "checkpoints"
_SUFFIXES = {".gguf", ".pt", ".safetensors"}

# Mirrors token_budget._PROFILES; used only if the private table can't be read.
_FALLBACK_PROFILES: Dict[str, List[str]] = {
    "Dizel": ["Fast", "Planning", "Coding", "Thinking"],
    "Mila": ["Fast", "Planning", "Coding", "Thinking"],
}


def _label_details() -> bool:
    from dizel_core.config_manager import ConfigManager

    return bool(
        ConfigManager.load().get("model_labels", {}).get("show_details", False)
    )


@router.get("/")
def list_models() -> List[Dict[str, Any]]:
    """Every loadable checkpoint under checkpoints/, newest first."""
    detailed = _label_details()
    items: List[Dict[str, Any]] = []
    if _CHECKPOINT_DIR.exists():
        for path in _CHECKPOINT_DIR.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in _SUFFIXES:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            items.append(
                {
                    "name": path.name,
                    "stem": path.stem,
                    "display_name": model_display_name(path.name, detailed),
                    "path": str(path),
                    "size": stat.st_size,
                    "modified": int(stat.st_mtime),
                    "kind": path.suffix.lower().lstrip("."),
                }
            )
    items.sort(key=lambda item: item["modified"], reverse=True)
    return items


@router.get("/recent")
def recent_models() -> List[Dict[str, Any]]:
    """Checkpoints loaded most recently, newest first, shared by both clients."""
    from dizel_core import checkpoint_history

    detailed = _label_details()

    items: List[Dict[str, Any]] = []
    for path in checkpoint_history.recent():
        kind = Path(path).suffix.lower().lstrip(".")
        entry: Dict[str, Any] = {
            "name": os.path.basename(path),
            "stem": Path(path).stem,
            "display_name": model_display_name(path, detailed),
            "path": path,
            "kind": kind,
            "exists": False,
            "size": 0,
            "modified": 0,
        }
        try:
            stat = os.stat(path)
        except OSError:
            pass
        else:
            entry["exists"] = True
            entry["size"] = stat.st_size
            entry["modified"] = int(stat.st_mtime)
        card = scorecards.load(path) if entry["exists"] else None
        entry["scorecard"] = scorecards.summary(card) if card else None
        items.append(entry)
    return items


@router.get("/scorecard")
def get_scorecard(path: str) -> Dict[str, Any]:
    """The stored scorecard for one checkpoint, when it is still fresh."""
    card = scorecards.load(path)
    if not card:
        raise HTTPException(
            status_code=404, detail="No scorecard for this checkpoint (yet)."
        )
    return card


@router.get("/scorecards/all")
def all_scorecards() -> Dict[str, Any]:
    """Every stored card, keyed by its target — including mode variants."""
    import json

    out: Dict[str, Any] = {}
    try:
        names = os.listdir(scorecards.SCORECARDS_DIR)
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(
                os.path.join(scorecards.SCORECARDS_DIR, name), encoding="utf-8"
            ) as handle:
                card = json.load(handle)
        except (OSError, ValueError):
            continue
        target = str(card.get("path") or "")
        if target:
            out[target] = scorecards.summary(card)
    return out


@router.post("/scorecards")
def scorecards_bulk(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
    """Summaries for several targets at once — the switcher's badges.

    Provider models have no checkpoint file to iterate over, and one request per
    row would mean a dozen round trips just to open the menu.
    """
    paths = [str(item) for item in (body or {}).get("paths", [])][:300]
    out: Dict[str, Any] = {}
    for path in paths:
        card = scorecards.load(path)
        out[path] = scorecards.summary(card) if card else None
    return out


@router.get("/suites")
def evaluation_suites() -> Dict[str, Any]:
    """Live suite metadata: case counts and mode profiles read from disk.

    Callers must not hard-code a case count or a list of modes — the pinned
    core file set lives in ``evaluation.runner`` and the mode profiles live in
    ``evaluation.suite``; either can change with a suite-version bump.
    """
    from evaluation import suite as eval_suite
    from evaluation.runner import EvalRunner

    runner = EvalRunner()
    all_cases = runner.load_cases()
    modes = []
    for mode_id, profile in eval_suite.MODE_PROFILES.items():
        modes.append(
            {
                "id": mode_id,
                "label": profile["label"],
                "cases": len(runner.load_cases(mode=mode_id)),
                **profile,
            }
        )
    return {
        "core": {
            "cases": len(all_cases),
            "version": eval_suite.CORE_SUITE_VERSION,
        },
        "modes": modes,
    }


@router.get("/scorecard/current")
def current_scorecard() -> Dict[str, Any]:
    """The scorecard for whatever local checkpoint is loaded right now."""
    from api.services.chat_service import ChatService

    manager = ChatService.get_manager()
    path = str(getattr(manager, "checkpoint_path", "") or "")
    if not path:
        raise HTTPException(status_code=404, detail="No local checkpoint is loaded.")
    card = scorecards.load(path)
    if not card:
        raise HTTPException(
            status_code=404, detail="No scorecard for the loaded checkpoint yet."
        )
    return card


@router.post("/scorecard/run")
def run_scorecard(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
    """Evaluate the model in use — a local checkpoint or a provider model."""
    from api.services.scorecard_service import ScorecardService

    provider = str((body or {}).get("provider") or "")
    model = str((body or {}).get("model") or "")
    try:
        workers = int((body or {}).get("workers") or 0)
    except (TypeError, ValueError):
        workers = 0
    mode = str((body or {}).get("mode") or "")

    return ScorecardService.start(
        provider=provider, model=model, workers=workers, mode=mode
    )


@router.get("/scorecard/run")
def scorecard_run_status() -> Dict[str, Any]:
    """Progress of the current (or last) in-app evaluation."""
    from api.services.scorecard_service import ScorecardService

    return ScorecardService.state()


@router.get("/profiles")
def list_profiles() -> Dict[str, List[str]]:
    """Model variants and their available modes, for the composer pickers."""
    try:
        from dizel_core.token_budget import _PROFILES  # type: ignore[attr-defined]

        return {name: list(modes.keys()) for name, modes in _PROFILES.items()}
    except Exception:
        return _FALLBACK_PROFILES


@router.get("/info")
def model_info() -> Dict[str, Any]:
    """Static facts about the model family, for the Settings → Model tab."""
    try:
        from model import dizel_info as info
        from dizel_core.version import __version__

        return {
            "app_name": info.APP_NAME,
            "app_version": __version__,
            "model_name": info.MODEL_NAME,
            "version": info.VERSION,
            "model_size": info.MODEL_SIZE,
            "context_length": info.CONTEXT_LENGTH,
            "vocab_size": info.VOCAB_SIZE,
            "author": info.AUTHOR,
            "description": info.DESCRIPTION,
            "architecture": info.ARCHITECTURE,
            "num_layers": info.NUM_LAYERS,
            "num_heads": info.NUM_HEADS,
            "kv_heads": info.KV_HEADS,
            "hidden_dim": info.HIDDEN_DIM,
            "mlp_size": info.MLP_SIZE,
            "capabilities": sorted(info.CAPABILITIES),
            "training_data": info.TRAINING_DATA,
            "train_tokens": info.TRAIN_TOKENS,
            "train_steps": info.TRAIN_STEPS,
            "repository": info.REPOSITORY,
            "license": info.LICENSE,
            "build": info.BUILD,
        }
    except Exception as exc:
        return {"error": str(exc)}


@router.get("/defaults")
def defaults() -> Dict[str, Any]:
    """Where the app looks for checkpoints, plus the configured one."""
    from dizel_core.config_manager import ConfigManager

    config = ConfigManager.load()

    # Picking CUDA on a machine without it silently falls back to CPU, which
    # makes the header pill lie. Tell the UI whether the option is real.
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
    except Exception:
        cuda = False

    return {
        "directory": str(_CHECKPOINT_DIR),
        "exists": _CHECKPOINT_DIR.exists(),
        "configured": config.get("checkpoint", ""),
        "device": config.get("device", "cpu"),
        "cuda_available": cuda,
        "sampling": config.get("sampling", {}),
        "system_prompt": config.get("system_prompt", ""),
        "appearance": config.get("appearance", {}),
        "cwd": os.getcwd(),
    }
