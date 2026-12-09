"""
model/registry.py — Model registry for Dizel model family.

Provides a central place to define and look up model configurations.
Supports multiple model variants (Dizel v1.1, v1.2, Mila, etc.)
so the UI and training scripts can reference models by name.

Usage:
    from model.registry import MODEL_REGISTRY, get_model_config

    cfg = get_model_config("dizel-v1.2")
    model = DizelLM(cfg)
"""

from dataclasses import dataclass, field
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ModelConfig, ModelConfigV15


@dataclass
class ModelEntry:
    """A registered model variant."""
    name: str                       # Display name (e.g., "Dizel v1.5")
    key: str                        # Lookup key (e.g., "dizel-v1.5")
    config: any                     # Architecture config (ModelConfig or ModelConfigV15)
    description: str = ""           # Human-readable summary
    author: str = "D4niel-dev"
    version: str = ""
    param_count: str = ""           # Approximate (e.g., "252M")
    is_default: bool = False        # Default model for the UI
    status: str = "available"       # "available", "coming_soon", "deprecated"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, ModelEntry] = {}


def register_model(entry: ModelEntry) -> None:
    """Add a model to the registry with validation."""
    cfg = entry.config
    if cfg.d_model % cfg.n_heads != 0:
        raise ValueError(
            f"Model '{entry.key}': d_model ({cfg.d_model}) must be divisible by "
            f"n_heads ({cfg.n_heads}). Got remainder {cfg.d_model % cfg.n_heads}."
        )
    MODEL_REGISTRY[entry.key] = entry


def get_model_config(key: str) -> ModelConfig:
    """Look up a ModelConfig by registry key."""
    if key not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise KeyError(f"Model '{key}' not found. Available: {available}")
    return MODEL_REGISTRY[key].config


def get_default_model() -> ModelEntry:
    """Return the default model entry."""
    for entry in MODEL_REGISTRY.values():
        if entry.is_default:
            return entry
    # Fallback: first registered
    return next(iter(MODEL_REGISTRY.values()))


def list_models() -> list:
    """Return all registered models as a list of ModelEntry."""
    return list(MODEL_REGISTRY.values())


# ---------------------------------------------------------------------------
# Built-in Models
# ---------------------------------------------------------------------------

# Dizel v1.1 (legacy, deprecated)
register_model(ModelEntry(
    name="Dizel v1.1",
    key="dizel-v1.1",
    config=ModelConfig(
        vocab_size=32000,
        context_length=2048,
        d_model=768,
        n_layers=12,
        n_heads=12,
        ffn_mult=4,
        dropout=0.05,
        weight_tying=True,
        bias=False,
        rope_base=10000.0,  # Not used — v1.1 used learned pos_emb
    ),
    description="The original 110.35M parameter model with learned positional embeddings.",
    version="v1.1.0",
    param_count="~110.35M",
    is_default=False,
    status="deprecated",
))

# Dizel v1.2.1 (current default)
register_model(ModelEntry(
    name="Dizel v1.2.1",
    key="dizel-v1.2",
    config=ModelConfig(
        vocab_size=32000,
        context_length=2048,
        d_model=896,
        n_layers=20,
        n_heads=16,
        ffn_mult=3.5,
        dropout=0.05,
        weight_tying=True,
        bias=False,
        rope_base=10000.0,
    ),
    description="~205.3M parameter model with RoPE, 2K context, and Code-First dataset mixing.",
    version="v1.2.1",
    param_count="~205.3M",
    is_default=False,
    status="available",
))

# Dizel v1.5 (current: SwiGLU + GQA + RMSNorm)
register_model(ModelEntry(
    name="Dizel v1.5",
    key="dizel-v1.5",
    config=ModelConfigV15(
        vocab_size=100000,
        context_length=2048,
        d_model=1024,
        n_layers=28,
        n_heads=16,
        kv_heads=8,
        head_dim=64,
        intermediate_size=3072,
        norm_type="rmsnorm",
        use_rope=True,
        rope_theta=10000.0,
        weight_tying=True,
        dropout=0.0,
    ),
    description="454.78M parameter model with SwiGLU, GQA (8 KV heads), RMSNorm, RoPE, 100K vocab.",
    version="v1.5.0",
    param_count="~454.8M",
    is_default=True,
    status="available",
))

# Mila v1.0 (sister model — conversational, warm, friendly)
register_model(ModelEntry(
    name="Mila",
    key="mila-v1.0-beta",
    config=ModelConfig(
        vocab_size=32000,
        context_length=1024,
        d_model=768,
        n_layers=12,
        n_heads=12,
        ffn_mult=4,
        dropout=0.05,
        weight_tying=True,
        bias=False,
        rope_base=10000.0,
    ),
    description="The ~110M conversational sister model. Warm, talkative, encouraging personality.",
    author="D4niel-dev",
    version="v1.0.0-Beta",
    param_count="~110M",
    is_default=False,
    status="coming_soon",
))

# Dizel v1.6 MoE family (Preview M1 435M, Flash 1.55B, Pro 1.63B)
try:
    from configs.v16_flash import PREVIEW_M1_435M_ARCH, ModelConfigV16Flash
    from configs.v16_pro import ModelConfigV16Pro

    register_model(ModelEntry(
        name="Dizel 1.6 Preview M1",
        key="dizel-v1.6-preview",
        config=ModelConfigV16Flash(**PREVIEW_M1_435M_ARCH),
        description="435.3M total / 293.7M active 4-expert top-2 dropless MoE (Qwen2.5 vocab).",
        version="v1.6.0-preview",
        param_count="~435.3M",
        is_default=False,
        status="coming_soon",
    ))
    register_model(ModelEntry(
        name="Dizel 1.6 Flash",
        key="dizel-v1.6-flash",
        config=ModelConfigV16Flash(),
        description="1.55B total / 760M active 10-expert top-4 dropless MoE (Qwen2.5 vocab).",
        version="v1.6.0-flash",
        param_count="~1.55B",
        is_default=False,
        status="coming_soon",
    ))
    register_model(ModelEntry(
        name="Dizel 1.6 Pro",
        key="dizel-v1.6-pro",
        config=ModelConfigV16Pro(),
        description="1.63B total / 973M active 8-expert top-4 dropless MoE (Qwen2.5 vocab).",
        version="v1.6.0-pro",
        param_count="~1.63B",
        is_default=False,
        status="coming_soon",
    ))
except Exception:
    pass


# ---------------------------------------------------------------------------
# Quick info
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Model Registry: {len(MODEL_REGISTRY)} models\n")
    for entry in list_models():
        default = " ★ DEFAULT" if entry.is_default else ""
        status = f" [{entry.status}]" if entry.status != "available" else ""
        print(f"  {entry.key:16s}  {entry.name:16s}  {entry.param_count:>8s}  ctx={entry.config.context_length}{default}{status}")
        print(f"                    {entry.description}")
        print()
