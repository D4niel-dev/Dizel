"""Context windows: what the model in hand can actually hold.

The per-provider table below is a last resort. Detection comes first — Ollama's
`/api/show` and an OpenAI-style `/models` row both report a real number — and a
small pattern table covers vendors whose catalogue omits it (Anthropic, Gemini
through the compat layer). An explicit user override still wins.
"""

from __future__ import annotations

from typing import Any

# Typical maximum context each provider serves. Conservative on purpose: a
# bigger number only hides truncation, it never prevents it.
DEFAULT_LIMITS = {
    "openai": 131_072,
    "groq": 131_072,
    "mistral": 131_072,
    "xai": 131_072,
    "cohere": 131_072,
    "azure": 131_072,
    "meta": 131_072,
    "anthropic": 200_000,
    "google": 1_048_576,
    "ai21": 262_144,
    "ollama": 32_768,
    "custom": 32_768,
}

# Vendors whose /models endpoint omits the window. Matched on a substring of the
# model id, longest pattern first, so "gpt-4o-mini" cannot win over "gpt-4o".
KNOWN_MODELS = {
    "claude": 200_000,
    "gemini-1.5-pro": 2_097_152,
    "gemini": 1_048_576,
    "gpt-4.1": 1_047_576,
    "gpt-4o": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-3.5": 16_385,
    "o1": 200_000,
    "o3": 200_000,
    "o4-mini": 200_000,
    "mistral-large": 131_072,
    "mixtral": 32_768,
    "command-r": 128_000,
    "grok": 131_072,
}

# 0 means "ask for the model's own window", which is what the picker shows. Set
# api_router.ollama_num_ctx to a number to cap it — Ollama allocates KV memory
# for whatever num_ctx a request carries, so a 262k model on a small machine
# may want a smaller ceiling.
OLLAMA_NUM_CTX_DEFAULT = 0

FALLBACK = 32_768
LOCAL_FALLBACK = 2_048
MIN_LIMIT = 512
KEY = "provider_limits"


def default_for(slug: str) -> int:
    return DEFAULT_LIMITS.get((slug or "").lower(), FALLBACK)


def known_for(model: str) -> int:
    """A window from the pattern table, or 0 when nothing matches."""
    name = (model or "").lower()
    if not name:
        return 0
    for pattern in sorted(KNOWN_MODELS, key=len, reverse=True):
        if pattern in name:
            return KNOWN_MODELS[pattern]
    return 0


def resolve(
    slug: str,
    model_ctx_len: int | None = None,
    overrides: Any = None,
    model: str = "",
) -> int:
    """The window to trust, in order: override, detected, known, default."""
    slug = (slug or "local").lower()
    if slug == "local":
        if model_ctx_len and int(model_ctx_len) > 0:
            return int(model_ctx_len)
        return LOCAL_FALLBACK

    if isinstance(overrides, dict):
        value = overrides.get(slug)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return max(value, MIN_LIMIT)

    if slug == "ollama":
        return _ollama_window(model, model_ctx_len, overrides)

    if model_ctx_len and int(model_ctx_len) > 0:
        return max(int(model_ctx_len), MIN_LIMIT)

    if model:
        from . import model_windows

        detected = model_windows.get(slug, model)
        if detected:
            return max(detected, MIN_LIMIT)
        known = known_for(model)
        if known:
            return known

    return default_for(slug)


def _ollama_window(model: str, detected: Any, overrides: Any) -> int:
    """What to ask the daemon for, and therefore what to report."""
    trained = 0
    if detected and int(detected) > 0:
        trained = int(detected)
    elif model:
        from . import model_windows

        trained = model_windows.get("ollama", model) or 0
    cap = OLLAMA_NUM_CTX_DEFAULT
    if isinstance(overrides, dict) and "ollama_num_ctx" in overrides:
        try:
            cap = int(overrides.get("ollama_num_ctx") or 0)
        except (TypeError, ValueError):
            cap = OLLAMA_NUM_CTX_DEFAULT
    if trained and cap > 0:
        return max(min(trained, cap), MIN_LIMIT)
    if trained:
        return max(trained, MIN_LIMIT)
    return default_for("ollama")


def get_override(api_router: Any, slug: str) -> int | None:
    if not isinstance(api_router, dict):
        return None
    overrides = api_router.get(KEY)
    if not isinstance(overrides, dict):
        return None
    value = overrides.get((slug or "").lower())
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def set_override(api_router: dict, slug: str, value: Any) -> None:
    """Store or clear one provider's override; 0/blank means 'use the default'."""
    slug = (slug or "").lower()
    overrides = api_router.get(KEY)
    if not isinstance(overrides, dict):
        overrides = {}
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    if number > 0:
        overrides[slug] = max(number, MIN_LIMIT)
    else:
        overrides.pop(slug, None)
    api_router[KEY] = overrides
