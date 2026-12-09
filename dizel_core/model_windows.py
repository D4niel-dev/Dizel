"""Model context windows, detected per provider instead of assumed.

Dizel used to answer "how big is the window" from a per-provider table: 32k for
Ollama, 131k for OpenAI, and so on. That number was wrong for almost every BYOK
model — a 4k local model was treated as 32k and a 1M Gemini model as 1M even
when the account served 32k. Each provider is asked about the model in hand and
the answer is cached, so the context meter and the trimmer agree with reality.

Resolution order (see `provider_limits.resolve`):
    1. the user's explicit override
    2. a detected window for this provider + model
    3. the provider's conservative default
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Optional

_LOCK = threading.RLock()
_CACHE: Dict[str, int] = {}
_LOADED = False

# A detection is cheap but not free (Ollama's /api/show re-reads the manifest).
# Keep an answer for a day; a re-pull with a different num_ctx is rare.
_TTL_SECONDS = 24 * 60 * 60
_STAMP_KEY = "@saved"

MIN_WINDOW = 512
MAX_WINDOW = 2_000_000


def _path() -> str:
    from .config_manager import _DATA_DIR

    return os.path.join(_DATA_DIR, "model_windows.json")


def _key(slug: str, model: str) -> str:
    return f"{(slug or '').strip().lower()}::{(model or '').strip()}"


def _load() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    try:
        with open(_path(), "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return
    saved = payload.get(_STAMP_KEY)
    if not isinstance(saved, (int, float)) or time.time() - saved > _TTL_SECONDS:
        return
    for key, value in payload.items():
        if key == _STAMP_KEY:
            continue
        if isinstance(value, int) and MIN_WINDOW <= value <= MAX_WINDOW:
            _CACHE[key] = value


def _save() -> None:
    payload: Dict[str, Any] = dict(_CACHE)
    payload[_STAMP_KEY] = int(time.time())
    try:
        os.makedirs(os.path.dirname(_path()), exist_ok=True)
        with open(_path(), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=0, sort_keys=True)
    except OSError:
        pass


def sane(value: Any) -> Optional[int]:
    """A context number worth trusting, or None."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if MIN_WINDOW <= number <= MAX_WINDOW:
        return number
    return None


def get(slug: str, model: str) -> Optional[int]:
    with _LOCK:
        _load()
        return _CACHE.get(_key(slug, model))


def remember(slug: str, model: str, window: Any) -> Optional[int]:
    number = sane(window)
    if number is None or not model:
        return None
    with _LOCK:
        _load()
        if _CACHE.get(_key(slug, model)) == number:
            return number
        _CACHE[_key(slug, model)] = number
        _save()
    return number


def forget(slug: str, model: str = "") -> None:
    with _LOCK:
        _load()
        if model:
            _CACHE.pop(_key(slug, model), None)
        else:
            prefix = f"{(slug or '').strip().lower()}::"
            for key in [k for k in _CACHE if k.startswith(prefix)]:
                _CACHE.pop(key, None)
        _save()


def remember_many(slug: str, models: Any) -> None:
    """Persist every window a provider just reported."""
    for item in models or []:
        window = getattr(item, "context_length", 0) or 0
        model = getattr(item, "id", "") or ""
        if model and window:
            remember(slug, model, window)
