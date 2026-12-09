#!/usr/bin/env python3
"""
scripts/convert_to_gguf.py -- Convert a Dizel .pt checkpoint to GGUF format.

Supported model families
------------------------
* **Dizel v1.5 dense** (RMSNorm + GQA + SwiGLU + RoPE, 100K SentencePiece
  vocab) -> ``qwen2`` GGUF by default (separate Q/K/V/O, NeoX RoPE).
* **Dizel v1.2 legacy dense** (LayerNorm + MHA + fc1/fc2) via
  ``--config-key dizel-v1.2``.
* **Dizel v1.6 Flash-family sparse MoE** (dropless softmax top-k router,
  GQA, SwiGLU experts, Qwen2.5 BPE vocab, ChatML) -> GGUF ``llama`` arch
  with ``expert_count``/``expert_used_count``.  llama.cpp's llama-arch MoE
  branch applies softmax over *all* experts, selects top-k and renormalizes
  the chosen weights -- the exact Dizel routing in ``model/moe.py``.  Q/K
  projections are permuted from HF ``rotate_half`` order into llama.cpp's
  interleaved RoPE order (the same transform as llama.cpp's own converter).

The converter is adaptive:
  * the architecture is read from the checkpoint's embedded ``model_cfg``
    (``--config-key auto``, the default) so a 435M Preview checkpoint and a
    1.55B Flash checkpoint both convert without a flag;
  * MoE vs dense is detected from the state dict, and the GGUF arch, token
    mapping and metadata follow from that;
  * the tokenizer is detected (``tokenizer.json`` BPE vs SentencePiece
    ``.model``) and its special ids / chat template are read from the
    tokenizer config rather than hard-coded;
  * ``--verify`` round-trips the written GGUF back into the native model and
    compares logits against the checkpoint before you publish anything.

Usage:
    # v1.6 MoE preview (everything auto-detected)
    python scripts/convert_to_gguf.py \\
        --checkpoint checkpoints/dizel-1.6-preview-m1-sft-final.pt \\
        --output checkpoints/Dizel-1.6-Preview-f16.gguf --verify

    # v1.5 dense (same defaults as before)
    python scripts/convert_to_gguf.py \\
        --checkpoint checkpoints/dizel-v15-sft-best.pt \\
        --tokenizer tokenizer/dizel_v15.model \\
        --output checkpoints/Dizel.gguf --config-key dizel-v1.5

    # Metadata only (quick validation, no tensors)
    python scripts/convert_to_gguf.py \\
        --checkpoint checkpoints/dizel-v15-sft-best.pt --metadata-only

# ============================================================
# Colab usage:
# !pip install gguf sentencepiece torch protobuf
# !git clone https://github.com/your-dizel/dizel
# %cd dizel
# !python scripts/convert_to_gguf.py \\
#     --checkpoint "drive/MyDrive/dizel/checkpoints/dizel-v15-sft-best.pt" \\
#     --output "drive/MyDrive/dizel/Dizel.gguf"
# ============================================================
"""

import argparse
import importlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ===========================================================================
# CHAT TEMPLATES
# ===========================================================================
# Dizel v1.5 training format (see training/dataset.py): per-turn
# <|role|>content<|end|> markers, with </s> (EOS, token id 2) ending assistant
# turns.  Embedded as tokenizer.chat_template so llama-cpp-python's
# Jinja2ChatFormatter picks it up instead of falling back to llama-2.
DIZEL_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
)

# Dizel v1.6 training format (training/posttrain_data_v16.py + ChatML):
#   <|im_start|>role\ncontent<|im_end|>\n
# with a bare <|im_start|>assistant\n generation prefix.
DIZEL_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

# GGUF token types (gguf.TokenType).
TT_NORMAL = 1
TT_UNKNOWN = 2
TT_CONTROL = 3
TT_USER_DEFINED = 4
TT_UNUSED = 5
TT_BYTE = 6

# ===========================================================================
# SAFE IMPORTS WITH GRACEFUL FALLBACKS
# ===========================================================================

_REQUIREMENTS_HELP = """
Required packages:
    pip install gguf sentencepiece torch protobuf
"""


def _import(module_name, package_name=None, help_msg=""):
    """Import a module with a user-friendly error on failure."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        print("=" * 72)
        print(f"ERROR: The '{package_name or module_name}' package is required.")
        print("Install it with:")
        print(f"    pip install {package_name or module_name}")
        if help_msg:
            print(help_msg)
        print("=" * 72)
        sys.exit(1)


def _soft_import(module_name, package_name=None):
    """Import a module returning None on failure (no exit)."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


# ===========================================================================
# PROJECT ROOT / CONFIG RESOLUTION
# ===========================================================================

def _ensure_project_root():
    """Add the project root to sys.path so config/model imports work."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.path.dirname(script_dir), os.getcwd()]
    for root in candidates:
        if os.path.isfile(os.path.join(root, "config.py")) and root not in sys.path:
            sys.path.insert(0, root)
    for root in candidates:
        if os.path.isdir(os.path.join(root, "model")) and root not in sys.path:
            sys.path.insert(0, root)
    return os.path.dirname(script_dir) or os.getcwd()


def _project_root() -> str:
    return _ensure_project_root()


def _known_config_classes():
    """Every config class a Dizel checkpoint may embed.

    Keep in sync with the families this converter supports so
    ``torch.load(weights_only=True)`` can unpickle the embedded ``model_cfg``.
    """
    _ensure_project_root()
    classes = []
    for mod_name, attr_names in (
        ("config", ("ModelConfig", "ModelConfigV15", "TrainConfig", "TrainConfigV15")),
        ("configs.v16_flash", ("ModelConfigV16Flash", "TrainConfigV16Flash")),
        ("configs.v16_pro", ("ModelConfigV16Pro", "TrainConfigV16Pro")),
    ):
        try:
            mod = importlib.import_module(mod_name)
            for attr in attr_names:
                cls = getattr(mod, attr, None)
                if cls is not None:
                    classes.append(cls)
        except Exception:
            pass
    return classes


def load_model_config(config_key: str):
    """Load a config by registry key (legacy API; see ``resolve_model_config``)."""
    _ensure_project_root()
    from model.registry import get_model_config

    return get_model_config(config_key)


def _infer_head_dim(q_dim: int, kv_dim: int) -> int:
    """Pick the most standard head_dim dividing both q_dim and kv_dim."""
    for candidate in (64, 80, 128, 96, 48, 32, 16, 8):
        if q_dim % candidate == 0 and kv_dim % candidate == 0:
            n_q = q_dim // candidate
            n_kv = kv_dim // candidate
            if n_kv > 0 and n_q % n_kv == 0:
                return candidate
    import math
    g = math.gcd(q_dim, kv_dim)
    if g >= 2 and g % 2 == 0:
        return g
    return max(2, kv_dim)


def infer_config_from_state_dict(
    state_dict: dict,
    metadata: Optional[dict] = None,
    moe: Optional[dict] = None,
):
    """Reconstruct a matching Dizel config directly from tensor shapes.

    Used when a bare state_dict or safetensors export carries no embedded
    ``model_cfg`` (or custom dimensions not listed in the registry).
    """
    _ensure_project_root()
    meta = metadata or {}
    if moe is None:
        moe = detect_moe(state_dict)

    emb = state_dict.get("transformer.tok_emb.weight")
    if emb is None:
        raise ValueError(
            "Cannot infer model config: missing 'transformer.tok_emb.weight'."
        )
    vocab_size, d_model = int(emb.shape[0]), int(emb.shape[1])
    n_layers = extract_layer_count(state_dict)
    if n_layers <= 0:
        raise ValueError("Cannot infer model config: no transformer.blocks.* tensors.")

    q_w = state_dict.get("transformer.blocks.0.attn.q_proj.weight")
    k_w = state_dict.get("transformer.blocks.0.attn.k_proj.weight")
    if q_w is not None and k_w is not None:
        q_dim, kv_dim = int(q_w.shape[0]), int(k_w.shape[0])
    else:
        q_dim = kv_dim = d_model

    meta_hd = meta.get("head_dim")
    meta_nh = meta.get("n_heads")
    if meta_hd and q_dim % int(meta_hd) == 0 and kv_dim % int(meta_hd) == 0:
        head_dim = int(meta_hd)
    elif meta_nh and q_dim % int(meta_nh) == 0 and kv_dim % (q_dim // int(meta_nh)) == 0:
        head_dim = q_dim // int(meta_nh)
    else:
        head_dim = _infer_head_dim(q_dim, kv_dim)
    n_heads = q_dim // head_dim
    kv_heads = kv_dim // head_dim

    if moe:
        ffn_dim = int(moe["expert_ffn_dim"])
    else:
        gate_w = state_dict.get("transformer.blocks.0.mlp.gate_proj.weight")
        if gate_w is None:
            gate_w = state_dict.get("transformer.blocks.0.mlp.fc1.weight")
        ffn_dim = int(gate_w.shape[0]) if gate_w is not None else int(d_model * 3)

    context_length = int(meta.get("context_length") or 2048)
    rope_theta = float(meta.get("rope_theta") or 10000.0)
    norm_eps = float(meta.get("norm_eps") or 1e-6)

    lm_w = state_dict.get("lm_head.weight")
    weight_tying = lm_w is None or _tensors_identical(emb, lm_w)

    if moe:
        from configs.v16_flash import ModelConfigV16Flash

        n_exp = int(moe["num_experts"])
        default_top_k = 4 if n_exp >= 8 else min(2, n_exp)
        top_k = int(meta.get("top_k") or default_top_k)
        shared_ffn = int(moe.get("shared_expert_ffn_dim", 0) or 0)
        router_meta = meta.get("router") if isinstance(meta.get("router"), dict) else {}
        norm_topk = bool(router_meta.get("norm_topk_prob", shared_ffn == 0))
        alpha = float(router_meta.get("routing_unnorm_alpha", 0.0 if norm_topk else 1.0))
        return ModelConfigV16Flash(
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            intermediate_size=ffn_dim,
            num_experts=n_exp,
            top_k=top_k,
            shared_expert_intermediate_size=shared_ffn,
            norm_topk_prob=norm_topk,
            routing_unnorm_alpha=alpha,
            norm_type="rmsnorm",
            norm_eps=norm_eps,
            use_rope=True,
            rope_theta=rope_theta,
            weight_tying=weight_tying,
            dropout=0.0,
        )

    from config import ModelConfigV15

    return ModelConfigV15(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        intermediate_size=ffn_dim,
        norm_type="rmsnorm",
        norm_eps=norm_eps,
        use_rope=True,
        rope_theta=rope_theta,
        weight_tying=weight_tying,
        dropout=0.0,
    )


def _arch_signature(cfg) -> tuple:
    """Fields that must agree between an embedded config and a CLI override."""
    return (
        int(getattr(cfg, "vocab_size", 0)),
        int(getattr(cfg, "context_length", 0)),
        int(getattr(cfg, "d_model", 0)),
        int(getattr(cfg, "n_layers", 0)),
        int(getattr(cfg, "n_heads", 0)),
        int(getattr(cfg, "kv_heads", getattr(cfg, "n_heads", 0))),
        int(getattr(cfg, "head_dim", 0)),
        int(getattr(cfg, "intermediate_size", getattr(cfg, "ffn_dim", 0))),
        int(getattr(cfg, "num_experts", 1)),
        int(getattr(cfg, "top_k", 1)),
    )


def reconcile_config_with_weights(config, state_dict: dict, moe: Optional[dict]):
    """Validate config dimensions against actual tensors and patch minor drift."""
    import copy

    cfg = copy.deepcopy(config)
    emb = state_dict.get("transformer.tok_emb.weight")
    if emb is not None:
        v_rows, d_cols = int(emb.shape[0]), int(emb.shape[1])
        if int(cfg.vocab_size) != v_rows:
            print(f"NOTE: reconciling vocab_size {cfg.vocab_size} -> {v_rows} from tok_emb.")
            cfg.vocab_size = v_rows
        if int(cfg.d_model) != d_cols:
            print(f"NOTE: reconciling d_model {cfg.d_model} -> {d_cols} from tok_emb.")
            cfg.d_model = d_cols

    actual_layers = extract_layer_count(state_dict)
    if actual_layers > 0 and int(cfg.n_layers) != actual_layers:
        print(f"NOTE: reconciling n_layers {cfg.n_layers} -> {actual_layers} from blocks.")
        cfg.n_layers = actual_layers

    if moe:
        n_exp = int(moe["num_experts"])
        ffn = int(moe["expert_ffn_dim"])
        if int(getattr(cfg, "num_experts", 1)) != n_exp:
            print(f"NOTE: reconciling num_experts -> {n_exp} from router.")
            cfg.num_experts = n_exp
        if ffn > 0 and int(getattr(cfg, "intermediate_size", 0)) != ffn:
            print(f"NOTE: reconciling intermediate_size -> {ffn} from experts.")
            cfg.intermediate_size = ffn
        sh_ffn = int(moe.get("shared_expert_ffn_dim", 0) or 0)
        if hasattr(cfg, "shared_expert_intermediate_size") and int(
            getattr(cfg, "shared_expert_intermediate_size", 0) or 0
        ) != sh_ffn:
            print(
                f"NOTE: reconciling shared_expert_intermediate_size -> {sh_ffn} from weights."
            )
            cfg.shared_expert_intermediate_size = sh_ffn
    else:
        gate = state_dict.get("transformer.blocks.0.mlp.gate_proj.weight")
        if gate is not None and hasattr(cfg, "intermediate_size"):
            if int(cfg.intermediate_size) != int(gate.shape[0]):
                print(
                    f"NOTE: reconciling intermediate_size {cfg.intermediate_size} -> "
                    f"{int(gate.shape[0])} from gate_proj."
                )
                cfg.intermediate_size = int(gate.shape[0])

    q_w = state_dict.get("transformer.blocks.0.attn.q_proj.weight")
    k_w = state_dict.get("transformer.blocks.0.attn.k_proj.weight")
    if q_w is not None and k_w is not None:
        q_dim, kv_dim = int(q_w.shape[0]), int(k_w.shape[0])
        cfg_hd = int(getattr(cfg, "head_dim", cfg.d_model // max(int(cfg.n_heads), 1)))
        if int(cfg.n_heads) * cfg_hd != q_dim or int(getattr(cfg, "kv_heads", cfg.n_heads)) * cfg_hd != kv_dim:
            hd = _infer_head_dim(q_dim, kv_dim)
            print(
                f"NOTE: reconciling attention heads to n_heads={q_dim // hd}, "
                f"kv_heads={kv_dim // hd}, head_dim={hd} from Q/K projections."
            )
            cfg.n_heads = q_dim // hd
            if hasattr(cfg, "kv_heads"):
                cfg.kv_heads = kv_dim // hd
            if hasattr(cfg, "head_dim"):
                try:
                    cfg.head_dim = hd
                except AttributeError:
                    pass
    return cfg


def resolve_model_config(
    config_key: str,
    embedded_cfg,
    verbose: bool = False,
    state_dict: Optional[dict] = None,
    metadata: Optional[dict] = None,
    moe: Optional[dict] = None,
):
    """Choose the architecture that actually matches the weights.

    Priority in ``--config-key auto``:
      1. Embedded ``model_cfg`` from the checkpoint (exact training truth).
      2. Shape-inferred config from ``state_dict`` (works for bare state_dicts
         and safetensors of any width, depth, or expert count).
      3. Registry fallback ``dizel-v1.5``.
    """
    _ensure_project_root()

    explicit = config_key not in (None, "auto")
    cfg = None

    if not explicit:
        if embedded_cfg is not None:
            return embedded_cfg, "checkpoint model_cfg"
        if state_dict is not None:
            try:
                inferred = infer_config_from_state_dict(
                    state_dict, metadata=metadata, moe=moe
                )
                return inferred, "inferred from tensor shapes"
            except Exception as exc:
                if verbose:
                    print(f"  Shape inference skipped ({exc}); falling back to registry.")
        cfg = load_model_config("dizel-v1.5")
        return cfg, "registry fallback dizel-v1.5"

    if config_key in ("dizel-v1.6", "dizel-v1.6-flash", "dizel-v1.6-preview"):
        from configs.v16_flash import (
            PREVIEW_M1_435M_ARCH,
            ModelConfigV16Flash,
        )

        if config_key == "dizel-v1.6-preview":
            cfg = ModelConfigV16Flash(**PREVIEW_M1_435M_ARCH)
        else:
            cfg = ModelConfigV16Flash()
    elif config_key == "dizel-v1.6-pro":
        from configs.v16_pro import ModelConfigV16Pro

        cfg = ModelConfigV16Pro()
    else:
        cfg = load_model_config(config_key)

    if embedded_cfg is not None:
        if _arch_signature(embedded_cfg) == _arch_signature(cfg):
            return cfg, f"config-key {config_key}"
        print(
            "WARNING: --config-key "
            f"{config_key} does not match the checkpoint's embedded model_cfg "
            f"(checkpoint {_arch_signature(embedded_cfg)} vs requested "
            f"{_arch_signature(cfg)}). Using the checkpoint config."
        )
        return embedded_cfg, "checkpoint model_cfg (overrides --config-key)"

    return cfg, f"config-key {config_key}"


# ===========================================================================
# CHECKPOINT LOADING
# ===========================================================================

def _merge_lora_adapters(state_dict: dict, ckpt: dict = None,
                         lora_alpha=None, lora_r=None) -> dict:
    """Fold LoRALinear adapters into base weights for export.

    Distilled checkpoints are saved UNMERGED so state_dict keys are
    {prefix}.linear.weight + {prefix}.lora_A + {prefix}.lora_B. GGUF/safetensors
    need plain {prefix}.weight with W' = W + (B @ A) * (alpha / r).

    r is recovered from lora_A.shape[0]; alpha priority: ckpt metadata
    (lora_alpha/lora_r keys) > explicit args > convention alpha=2*r.
    """
    from model.lora_merge import fold_lora_adapters

    meta = ckpt if isinstance(ckpt, dict) else {}
    used_alpha = lora_alpha if lora_alpha is not None else meta.get("lora_alpha")
    used_r = lora_r if lora_r is not None else meta.get("lora_r")
    from_convention = used_alpha is None or used_r is None

    out, info = fold_lora_adapters(
        state_dict, lora_alpha=used_alpha, lora_r=used_r
    )
    adapters = info["adapters"]
    if adapters:
        src = ("checkpoint metadata" if not from_convention
               else ("CLI args" if (lora_alpha is not None and lora_r is not None)
                     else "convention alpha=2*r"))
        print(f"[lora] Folded {adapters} LoRA adapters into base weights "
              f"(alpha={info['alpha']}, r={info['r']}, "
              f"scaling={info['alpha']/info['r']:.3f}, source: {src})")
        if from_convention and (lora_alpha is None or lora_r is None):
            print("[lora] WARNING: lora_alpha/lora_r not embedded in the checkpoint "
                  "and not passed via CLI -- assumed the repo convention alpha=2*r. "
                  "If distillation used different values, re-run with "
                  "--lora-alpha/--lora-r.")
    return out


def _pick_embedded_config(ckpt) -> Optional[Any]:
    """Return the checkpoint's embedded architecture object, if any."""
    if not isinstance(ckpt, dict):
        cfg = getattr(ckpt, "cfg", None)
        return cfg if cfg is not None and hasattr(cfg, "d_model") else None
    for key in ("model_cfg", "config", "model_config"):
        cfg = ckpt.get(key)
        if cfg is not None and hasattr(cfg, "d_model"):
            return cfg
    model = ckpt.get("model")
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "d_model"):
        return cfg
    return None


def _strip_key_prefixes(key: str) -> str:
    """Strip torch.compile (``_orig_mod.``) and DDP (``module.``) prefixes."""
    changed = True
    while changed:
        changed = False
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def _normalize_state_dict_keys(state_dict: dict, verbose: bool = False) -> dict:
    """Normalize HF-style or legacy v1.2 keys into canonical Dizel keys.

    Supports:
      * Native Dizel v1.5 / v1.6 (``transformer.blocks.{i}.*``)
      * HuggingFace CausalLM layout (``model.layers.{i}.*``)
      * Legacy Dizel v1.2 fused ``attn.qkv.weight`` + ``attn.proj.weight`` + ``ln1``/``ln2``
    """
    cleaned = {}
    strip_count = 0
    for key, value in state_dict.items():
        new_key = _strip_key_prefixes(str(key))
        if new_key != key:
            strip_count += 1
        cleaned[new_key] = value
    if verbose and strip_count:
        print(f"    Stripped compile/DDP prefixes from {strip_count} keys")

    # HF Llama/Qwen2/Mixtral style -> Dizel canonical keys
    if any(k.startswith("model.layers.") for k in cleaned) and not any(
        k.startswith("transformer.blocks.") for k in cleaned
    ):
        hf_mapped = {}
        layer_re = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
        for k, v in cleaned.items():
            if k == "model.embed_tokens.weight":
                hf_mapped["transformer.tok_emb.weight"] = v
            elif k == "model.norm.weight":
                hf_mapped["transformer.ln_f.weight"] = v
            elif k == "lm_head.weight":
                hf_mapped["lm_head.weight"] = v
            else:
                m = layer_re.match(k)
                if not m:
                    hf_mapped[k] = v
                    continue
                idx, rest = m.group(1), m.group(2)
                p = f"transformer.blocks.{idx}."
                rest = (
                    rest.replace("input_layernorm.", "input_norm.")
                    .replace("post_attention_layernorm.", "post_attn_norm.")
                    .replace("self_attn.", "attn.")
                    .replace("block_sparse_moe.gate.", "mlp.router.")
                    .replace("block_sparse_moe.experts.", "mlp.experts.")
                    .replace("mlp.gate.weight", "mlp.router.weight")
                )
                # Mixtral w1/w2/w3 naming
                rest = (
                    rest.replace(".w1.weight", ".gate_proj.weight")
                    .replace(".w3.weight", ".up_proj.weight")
                    .replace(".w2.weight", ".down_proj.weight")
                )
                hf_mapped[p + rest] = v
        if verbose:
            print(f"    Normalized {len(hf_mapped)} HuggingFace-format keys")
        cleaned = hf_mapped

    # Legacy v1.2 fused QKV / proj / ln1 / ln2
    qkv_re = re.compile(r"^transformer\.blocks\.(\d+)\.attn\.qkv\.weight$")
    legacy_qkv = [k for k in cleaned if qkv_re.match(k)]
    if legacy_qkv:
        out = {}
        for k, v in cleaned.items():
            m = qkv_re.match(k)
            if m:
                idx = m.group(1)
                q, kk, vv = v.chunk(3, dim=0)
                out[f"transformer.blocks.{idx}.attn.q_proj.weight"] = q.contiguous()
                out[f"transformer.blocks.{idx}.attn.k_proj.weight"] = kk.contiguous()
                out[f"transformer.blocks.{idx}.attn.v_proj.weight"] = vv.contiguous()
                continue
            nk = (
                k.replace(".attn.proj.weight", ".attn.o_proj.weight")
                .replace(".ln1.weight", ".input_norm.weight")
                .replace(".ln2.weight", ".post_attn_norm.weight")
            )
            out[nk] = v
        if verbose:
            print(f"    Split {len(legacy_qkv)} legacy v1.2 fused QKV projections")
        cleaned = out

    return cleaned


def _load_safetensors_source(path: str, verbose: bool = False):
    """Load a single ``.safetensors`` file or a HuggingFace model directory."""
    st_mod = _import("safetensors.torch", "safetensors")
    load_file = st_mod.load_file

    embedded_cfg = None
    metadata: Dict[str, Any] = {}

    if os.path.isdir(path):
        cfg_json = os.path.join(path, "config.json")
        if os.path.isfile(cfg_json):
            try:
                with open(cfg_json, "r", encoding="utf-8") as fh:
                    raw_cfg = json.load(fh)
                for src_k, dst_k in (
                    ("max_position_embeddings", "context_length"),
                    ("rope_theta", "rope_theta"),
                    ("rms_norm_eps", "norm_eps"),
                    ("num_experts_per_tok", "top_k"),
                ):
                    if src_k in raw_cfg and raw_cfg[src_k] is not None:
                        metadata[dst_k] = raw_cfg[src_k]
            except Exception:
                pass
        index_path = os.path.join(path, "model.safetensors.index.json")
        single_path = os.path.join(path, "model.safetensors")
        if os.path.isfile(index_path):
            with open(index_path, "r", encoding="utf-8") as fh:
                index = json.load(fh)
            shard_files = sorted(set((index.get("weight_map") or {}).values()))
            state_dict = {}
            for shard in shard_files:
                state_dict.update(load_file(os.path.join(path, shard), device="cpu"))
            source_info = f"sharded safetensors ({len(shard_files)} shards)"
        elif os.path.isfile(single_path):
            state_dict = load_file(single_path, device="cpu")
            source_info = "safetensors directory"
        else:
            raise FileNotFoundError(
                f"No model.safetensors or model.safetensors.index.json found in {path}"
            )
    else:
        state_dict = load_file(path, device="cpu")
        source_info = "safetensors file"

    if verbose:
        print(f"    Format: {source_info} ({len(state_dict)} tensors)")
    return state_dict, source_info, embedded_cfg, metadata


def _torch_load_cpu(path: str, weights_only: bool):
    torch = _import("torch")
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location="cpu", weights_only=weights_only)


def load_checkpoint(checkpoint_path: str, verbose: bool = False,
                    lora_alpha=None, lora_r=None):
    """Load a Dizel checkpoint (``.pt``, ``.safetensors``, or HF directory).

    Returns ``(state_dict, source_info, embedded_config, metadata)``.

    Uses ``mmap=True`` when supported so multi-GB training checkpoints with
    optimizer states do not exhaust host RAM.
    """
    torch = _import("torch")

    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    if verbose:
        print(f"  Loading checkpoint: {checkpoint_path}")

    if os.path.isdir(checkpoint_path) or checkpoint_path.lower().endswith(".safetensors"):
        state_dict, source_info, embedded_cfg, metadata = _load_safetensors_source(
            checkpoint_path, verbose=verbose
        )
        cleaned = _normalize_state_dict_keys(state_dict, verbose=verbose)
        cleaned = _merge_lora_adapters(cleaned, ckpt=metadata,
                                       lora_alpha=lora_alpha, lora_r=lora_r)
        return cleaned, source_info, embedded_cfg, metadata

    # Allowlist every config class a known Dizel family may embed.
    try:
        classes = _known_config_classes()
        if classes:
            torch.serialization.add_safe_globals(classes)
    except Exception:
        pass

    try:
        ckpt = _torch_load_cpu(checkpoint_path, weights_only=True)
    except Exception as exc:
        message = str(exc)
        unpickler_failure = (
            "Unsupported global" in message
            or "WeightsUnpickler" in message
            or "weights_only" in message
        )
        if not unpickler_failure:
            raise
        print(
            "WARNING: the checkpoint embeds a class this build cannot allowlist "
            f"({message.splitlines()[0]}).\n"
            "         Re-loading with weights_only=False. Only do this for a "
            "checkpoint you trust."
        )
        ckpt = _torch_load_cpu(checkpoint_path, weights_only=False)

    embedded_cfg = _pick_embedded_config(ckpt)

    # -- Determine format and extract state_dict ---------------------------
    state_dict = None
    source_info = "unknown"
    metadata: Dict[str, Any] = {}

    if isinstance(ckpt, dict):
        metadata = {
            k: v for k, v in ckpt.items()
            if k not in ("model_state", "state_dict", "model", "model_cfg", "config", "optim_state")
            and isinstance(v, (int, float, str, bool))
        }

        if "model_state" in ckpt:
            state_dict = ckpt["model_state"]
            source_info = "training checkpoint"
            if verbose:
                step = ckpt.get("step", "?")
                vl = ckpt.get("val_loss", None)
                vl_str = f", val_loss={vl:.6f}" if isinstance(vl, (int, float)) else ""
                print(f"    Format: training checkpoint (step={step}{vl_str})")
        elif "model" in ckpt and hasattr(ckpt["model"], "state_dict"):
            state_dict = ckpt["model"].state_dict()
            source_info = "model object checkpoint"
            if verbose:
                print("    Format: model object checkpoint")
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
            source_info = "state_dict key export"
            if verbose:
                print("    Format: state_dict key export")
        else:
            sample_keys = list(ckpt.keys())
            if any(
                "transformer." in str(k) or "lm_head" in str(k) or "model.layers." in str(k)
                for k in sample_keys
            ):
                state_dict = ckpt
                source_info = "bare state_dict"
                if verbose:
                    print("    Format: bare state_dict")
            else:
                print(f"WARNING: Unknown dict format -- keys: {sample_keys[:8]}")
                print("  Attempting to treat as state_dict...")
                state_dict = ckpt
    else:
        if hasattr(ckpt, "state_dict"):
            state_dict = ckpt.state_dict()
            source_info = "torch.save(model) export"
            if verbose:
                print("    Format: torch.save(model, ...)")
        else:
            print(f"ERROR: Unexpected checkpoint type: {type(ckpt)}")
            sys.exit(1)

    if not isinstance(state_dict, dict):
        print(f"ERROR: state_dict is {type(state_dict)}, expected dict")
        sys.exit(1)

    cleaned = _normalize_state_dict_keys(state_dict, verbose=verbose)
    cleaned = _merge_lora_adapters(cleaned, ckpt=ckpt,
                                   lora_alpha=lora_alpha, lora_r=lora_r)

    return cleaned, source_info, embedded_cfg, metadata


# ===========================================================================
# ARCHITECTURE DETECTION
# ===========================================================================

def detect_moe(state_dict: dict) -> Optional[Dict[str, int]]:
    """Detect a Dizel sparse-MoE checkpoint from its router tensors."""
    router_re = re.compile(r"^transformer\.blocks\.(\d+)\.mlp\.router\.weight$")
    routers = {}
    for key in state_dict:
        m = router_re.match(key)
        if m:
            routers[int(m.group(1))] = state_dict[key]

    if not routers:
        return None

    experts = sorted(int(x) for x in {
        int(m.group(1))
        for key in state_dict
        for m in [re.match(
            r"^transformer\.blocks\.\d+\.mlp\.experts\.(\d+)\.",
            key,
        )]
        if m
    })
    n_experts = int(next(iter(routers.values())).shape[0])
    ffn_dim = int(
        next(
            (t.shape[0] for k, t in state_dict.items()
             if re.match(r"^transformer\.blocks\.0\.mlp\.experts\.0\.gate_proj\.weight$", k)),
            0,
        )
    )
    sh_gate = state_dict.get("transformer.blocks.0.mlp.shared_expert.gate_proj.weight")
    sh_inp = state_dict.get("transformer.blocks.0.mlp.shared_expert_gate.weight")
    shared_ffn_dim = int(sh_gate.shape[0]) if (sh_gate is not None and sh_inp is not None) else 0
    return {
        "num_experts": n_experts,
        "num_expert_indices": len(experts),
        "expert_ffn_dim": ffn_dim,
        "shared_expert_ffn_dim": shared_ffn_dim,
        "layers_with_router": len(routers),
    }


def resolve_compat_arch(requested: str, moe: Optional[dict], config=None) -> str:
    """Resolve ``--compat-arch`` into a concrete GGUF architecture."""
    requested = (requested or "auto").lower()
    has_shared = bool(moe and int(moe.get("shared_expert_ffn_dim", 0) or 0) > 0)
    if config is not None:
        norm_topk = bool(getattr(config, "norm_topk_prob", True))
        alpha = float(
            getattr(config, "routing_unnorm_alpha", 0.0 if norm_topk else 1.0)
        )
    else:
        norm_topk = not has_shared
        alpha = 0.0 if norm_topk else 1.0
    is_unnorm = (not norm_topk) or (alpha >= 1.0 - 1e-6)
    is_mid_transition = norm_topk and (1e-6 < alpha < 1.0 - 1e-6)

    if requested == "auto":
        if not moe:
            return "qwen2"
        if is_mid_transition:
            raise SystemExit(
                f"ERROR: checkpoint is mid-Stage-2 routing transition (alpha={alpha:.3f}). "
                "Finish ramping routing_unnorm_alpha -> 1.0 before exporting to GGUF."
            )
        if has_shared and is_unnorm:
            return "qwen2moe"
        if has_shared and not is_unnorm:
            raise SystemExit(
                "ERROR: checkpoint has a Stage-1 shared expert with normalized routing "
                "(norm_topk_prob=True, alpha=0.0). Complete Stage 2 (ramp alpha -> 1.0) "
                "to export natively as qwen2moe."
            )
        if not has_shared and is_unnorm:
            raise SystemExit(
                "ERROR: checkpoint has unnormalized routing without a gated shared expert, "
                "which matches neither llama MoE nor qwen2moe in llama.cpp."
            )
        return "llama"

    if requested == "qwen2" and moe:
        raise SystemExit(
            "ERROR: --compat-arch qwen2 cannot represent a sparse MoE "
            "checkpoint. Use --compat-arch auto instead."
        )
    if requested == "qwen2moe":
        if not moe:
            raise SystemExit("ERROR: --compat-arch qwen2moe requires a sparse MoE checkpoint.")
        if not has_shared:
            raise SystemExit(
                "ERROR: --compat-arch qwen2moe requires a gated shared expert "
                "(shared_expert + shared_expert_gate). Run Stage 1 expansion with --qwen2moe first."
            )
        if not is_unnorm:
            raise SystemExit(
                f"ERROR: qwen2moe in llama.cpp uses unnormalized top-k routing (alpha=1.0), "
                f"but this checkpoint has norm_topk_prob={norm_topk}, alpha={alpha:.3f}. "
                "Complete the Stage 2 alpha ramp (0 -> 1) before exporting as qwen2moe."
            )
        return "qwen2moe"
    if requested == "llama" and moe:
        if has_shared:
            raise SystemExit(
                "ERROR: --compat-arch llama does not support a gated shared expert. "
                "Use --compat-arch qwen2moe (or auto) instead."
            )
        if is_unnorm or is_mid_transition:
            raise SystemExit(
                "ERROR: --compat-arch llama requires normalized top-k routing (alpha=0.0)."
            )
    return requested


# ===========================================================================
# TOKENIZER LOADING
# ===========================================================================

@dataclass
class TokenizerBundle:
    """Everything needed to embed a tokenizer and its special ids in GGUF."""

    kind: str                       # "bpe" | "sentencepiece"
    tokens: List[str]
    types: List[int]
    merges: Optional[List[str]] = None
    scores: Optional[List[float]] = None
    pre: Optional[str] = None
    bos_id: Optional[int] = None
    eos_id: Optional[int] = None
    pad_id: Optional[int] = None
    unk_id: Optional[int] = None
    add_bos: Optional[bool] = None
    add_eos: Optional[bool] = None
    chat_template: Optional[str] = None
    source: str = ""

    def encode(self, text: str) -> List[int]:
        """Encode text for verification / sampling (best effort)."""
        if self.kind == "sentencepiece":
            sp = _soft_import("sentencepiece")
            if sp is None:
                raise RuntimeError("sentencepiece is required to encode")
            proc = sp.SentencePieceProcessor()
            proc.load(self.source)
            return list(proc.encode(text))
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The 'tokenizers' package is required to encode with a "
                "BPE tokenizer.json. pip install tokenizers"
            ) from exc
        path = self.source
        if os.path.isdir(path):
            path = os.path.join(path, "tokenizer.json")
        return list(Tokenizer.from_file(path).encode(text).ids)

    def decode(self, ids: List[int]) -> str:
        if self.kind == "sentencepiece":
            sp = _soft_import("sentencepiece")
            if sp is None:
                raise RuntimeError("sentencepiece is required to decode")
            proc = sp.SentencePieceProcessor()
            proc.load(self.source)
            return proc.decode(ids)
        text = "".join(self.tokens[i] for i in ids if 0 <= i < len(self.tokens))
        # Byte-level BPE stores tokens in the GPT-2 unicode alphabet.
        return _bytelevel_decode(text)


def _bytelevel_decode(text: str) -> str:
    """Reverse GPT-2's byte↔unicode alphabet mapping."""
    try:
        from tokenizers import Tokenizer  # noqa: F401
        from tokenizers import decoders
        # tokenizers' ByteLevel decoder needs a tokenizer object; the
        # mapping itself is simple enough to inline below.
    except Exception:
        pass
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = {chr(c): b for b, c in zip(bs, cs)}
    data = bytes(table.get(ch, 0) for ch in text)
    return data.decode("utf-8", errors="replace")


def extract_tokenizer_data(sp):
    """Extract tokens, scores and types from a SentencePieceProcessor."""
    protobuf = _soft_import("google.protobuf")

    if protobuf is not None:
        try:
            from sentencepiece import sentencepiece_model_pb2
            proto = sentencepiece_model_pb2.ModelProto()
            proto.ParseFromString(sp.serialized_model_proto())

            tokens, scores, types = [], [], []
            for piece in proto.pieces:
                tokens.append(piece.piece)
                scores.append(piece.score)
                # SP proto types map directly to GGUF TokenType:
                # NORMAL=1, UNKNOWN=2, CONTROL=3, USER_DEFINED=4, UNUSED=5, BYTE=6
                types.append(piece.type)
            return tokens, scores, types
        except Exception:
            pass

    tokens, scores, types = [], [], []
    for i in range(sp.vocab_size()):
        token = sp.id_to_piece(i)
        token_str = token if isinstance(token, str) else token.decode("utf-8", errors="replace")
        tokens.append(token_str)
        scores.append(sp.get_score(i))
        if sp.is_control(i):
            piece_type = TT_CONTROL
        elif sp.is_unknown(i):
            piece_type = TT_UNKNOWN
        elif token_str.startswith("<0x"):
            piece_type = TT_BYTE
        else:
            piece_type = TT_NORMAL
        types.append(piece_type)
    return tokens, scores, types


def _load_hf_bpe(tokenizer_path: str, target_vocab_size: Optional[int] = None,
                 verbose: bool = False) -> Optional[TokenizerBundle]:
    """Load a HuggingFace ``tokenizer.json`` (ByteLevel BPE) into a bundle."""
    path = tokenizer_path
    if os.path.isdir(path):
        path = os.path.join(path, "tokenizer.json")
    if not os.path.isfile(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    model = data.get("model", {})
    if str(model.get("type", "")).upper() != "BPE":
        print(f"WARNING: {path} is not a BPE tokenizer (type={model.get('type')!r})")
        return None

    id_to_token: Dict[int, str] = {
        int(idx): tok for tok, idx in model.get("vocab", {}).items()
    }
    token_types: Dict[int, int] = {}

    # added_tokens_decoder in tokenizer_config.json carries the special flag.
    config = {}
    cfg_path = os.path.join(os.path.dirname(path), "tokenizer_config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception as exc:
            print(f"WARNING: could not read {cfg_path}: {exc}")

    for tid_s, info in (config.get("added_tokens_decoder") or {}).items():
        tid = int(tid_s)
        content = info.get("content")
        if content is None:
            continue
        id_to_token[tid] = content
        token_types[tid] = TT_CONTROL if info.get("special") else TT_USER_DEFINED

    for info in data.get("added_tokens", []) or []:
        tid = int(info["id"])
        id_to_token.setdefault(tid, info["content"])
        token_types.setdefault(
            tid, TT_CONTROL if info.get("special") else TT_USER_DEFINED
        )

    merged_size = max(id_to_token) + 1 if id_to_token else 0
    vocab_size = max(merged_size, int(target_vocab_size or 0))
    tokens: List[str] = []
    types: List[int] = []
    for i in range(vocab_size):
        token = id_to_token.get(i)
        if token is None:
            tokens.append(f"[PAD{i}]")
            types.append(TT_UNUSED)
        else:
            tokens.append(token)
            types.append(token_types.get(i, TT_NORMAL))

    merges: List[str] = []
    for merge in model.get("merges", []) or []:
        merges.append(" ".join(merge) if isinstance(merge, (list, tuple)) else str(merge))

    token_to_id = {t: i for i, t in id_to_token.items()}

    def _resolve(token_name) -> Optional[int]:
        if token_name is None:
            return None
        return token_to_id.get(token_name)

    bos_id = _resolve(config.get("bos_token")) if config else None
    eos_id = _resolve(config.get("eos_token")) if config else None
    pad_id = _resolve(config.get("pad_token")) if config else None
    unk_id = _resolve(config.get("unk_token")) if config else None

    # Qwen2.5 has bos_token=null; llama.cpp still likes a usable bos id.
    if bos_id is None:
        bos_id = _resolve("<|endoftext|>")

    add_bos = config.get("add_bos_token") if config else None
    add_eos = config.get("add_eos_token") if config else None

    is_qwen = "<|im_start|>" in token_to_id and "<|im_end|>" in token_to_id
    pre = "qwen2" if is_qwen else "default"
    if eos_id is None and is_qwen:
        eos_id = token_to_id["<|im_end|>"]

    if verbose:
        print(f"  Loaded BPE tokenizer: {path}")
        print(f"    vocab entries: {len(id_to_token):,}  padded to: {vocab_size:,}")
        print(f"    merges: {len(merges):,}  pre: {pre}")
        print(f"    bos={bos_id} eos={eos_id} pad={pad_id} unk={unk_id} "
              f"add_bos={add_bos} add_eos={add_eos}")

    return TokenizerBundle(
        kind="bpe",
        tokens=tokens,
        types=types,
        merges=merges,
        pre=pre,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        unk_id=unk_id,
        add_bos=add_bos,
        add_eos=add_eos,
        chat_template=DIZEL_CHATML_TEMPLATE if is_qwen else None,
        source=path,
    )


def _load_sentencepiece(tokenizer_path: str, verbose: bool = False) -> Optional[TokenizerBundle]:
    sp_module = _soft_import("sentencepiece")
    if sp_module is None:
        print("WARNING: sentencepiece not installed. Tokenizer data will NOT be embedded.")
        return None
    if not os.path.isfile(tokenizer_path):
        print(f"WARNING: Tokenizer not found: {tokenizer_path}")
        return None
    if verbose:
        print(f"  Loading tokenizer: {tokenizer_path}")

    sp = sp_module.SentencePieceProcessor()
    sp.load(tokenizer_path)
    tokens, scores, types = extract_tokenizer_data(sp)

    def _id(method, fallback):
        try:
            value = int(getattr(sp, method)())
            return value if value >= 0 else fallback
        except Exception:
            return fallback

    return TokenizerBundle(
        kind="sentencepiece",
        tokens=tokens,
        types=types,
        scores=scores,
        bos_id=_id("bos_id", 1),
        eos_id=_id("eos_id", 2),
        unk_id=_id("unk_id", 3),
        chat_template=DIZEL_CHAT_TEMPLATE,
        source=tokenizer_path,
    )


def load_tokenizer(tokenizer_path: str, verbose: bool = False,
                   target_vocab_size: Optional[int] = None) -> Optional[TokenizerBundle]:
    """Load a tokenizer from a ``.model`` file, ``tokenizer.json`` or dir."""
    if not tokenizer_path:
        return None

    path = tokenizer_path
    if os.path.isdir(path):
        for name in ("tokenizer.json", "tokenizer.model", "dizel_v15.model", "spiece.model"):
            candidate = os.path.join(path, name)
            if os.path.isfile(candidate):
                path = candidate
                break

    if path.lower().endswith(".json"):
        return _load_hf_bpe(path, target_vocab_size=target_vocab_size, verbose=verbose)
    if os.path.isfile(path):
        return _load_sentencepiece(path, verbose=verbose)

    print(f"WARNING: Tokenizer not found: {tokenizer_path}")
    print("  The GGUF file will be written without embedded tokenizer data.")
    return None


def _probe_tokenizer_vocab_size(path: str) -> Optional[int]:
    """Quickly inspect a candidate tokenizer's vocab size without full loading."""
    target = path
    if os.path.isdir(target):
        for name in ("tokenizer.json", "tokenizer.model", "dizel_v15.model", "spiece.model"):
            cand = os.path.join(target, name)
            if os.path.isfile(cand):
                target = cand
                break
    if not os.path.isfile(target):
        return None
    if target.lower().endswith(".json"):
        try:
            with open(target, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            vocab = (data.get("model") or {}).get("vocab") or {}
            max_id = max((int(v) for v in vocab.values()), default=-1)
            for info in data.get("added_tokens") or []:
                max_id = max(max_id, int(info.get("id", -1)))
            return max_id + 1 if max_id >= 0 else None
        except Exception:
            return None
    sp_mod = _soft_import("sentencepiece")
    if sp_mod is None:
        return None
    try:
        sp = sp_mod.SentencePieceProcessor()
        sp.load(target)
        return int(sp.vocab_size())
    except Exception:
        return None


def _tokenizer_vocab_compatible(tok_vocab: Optional[int], model_vocab: int) -> bool:
    """Allow small padding gaps (e.g. Qwen2.5's 151,665 -> 151,936) while rejecting 100K vs 151K."""
    if tok_vocab is None or model_vocab <= 0:
        return True
    if tok_vocab == model_vocab:
        return True
    # BPE tokenizers are padded up to model_vocab; SentencePiece must match closely.
    if tok_vocab <= model_vocab and (model_vocab - tok_vocab) <= max(512, int(0.02 * model_vocab)):
        return True
    return False


def resolve_tokenizer_path(
    config,
    checkpoint_path: str,
    requested: Optional[str],
    metadata: Optional[dict] = None,
) -> Optional[str]:
    """Pick a tokenizer matching the checkpoint family when ``--tokenizer auto``."""
    if requested and requested.lower() != "auto":
        return requested

    root = _project_root()
    ckpt_dir = (
        os.path.abspath(checkpoint_path)
        if os.path.isdir(checkpoint_path)
        else os.path.dirname(os.path.abspath(checkpoint_path))
    )
    vocab = int(getattr(config, "vocab_size", 0))

    candidates: List[str] = []
    # 1. Checkpoint's own recorded tokenizer_name if it resolves locally.
    meta_tok = (metadata or {}).get("tokenizer_name")
    if isinstance(meta_tok, str) and meta_tok:
        if os.path.exists(meta_tok):
            candidates.append(meta_tok)
        rel_meta = os.path.join(root, meta_tok.lstrip("/\\"))
        if os.path.exists(rel_meta):
            candidates.append(rel_meta)
    # 2. Family-ordered candidates (prevents a stale checkpoints/tokenizer.model
    #    from hijacking a 151,936-vocab v1.6 checkpoint).
    if vocab >= 150000:
        candidates += [
            os.path.join(ckpt_dir, "tokenizer.json"),
            os.path.join(root, "tokenizer", "qwen2.5"),
            os.path.join(root, "tokenizer", "qwen2.5", "tokenizer.json"),
            os.path.join(ckpt_dir, "tokenizer.model"),
            os.path.join(root, "tokenizer", "dizel_v15.model"),
            os.path.join(root, "tokenizer.model"),
            os.path.join(root, "checkpoints", "tokenizer.model"),
        ]
    else:
        candidates += [
            os.path.join(ckpt_dir, "tokenizer.model"),
            os.path.join(ckpt_dir, "tokenizer.json"),
            os.path.join(root, "tokenizer", "dizel_v15.model"),
            os.path.join(root, "tokenizer.model"),
            os.path.join(root, "checkpoints", "tokenizer.model"),
            os.path.join(root, "tokenizer", "qwen2.5"),
            os.path.join(root, "tokenizer", "qwen2.5", "tokenizer.json"),
        ]

    seen = set()
    existing: List[str] = []
    for candidate in candidates:
        norm = os.path.normcase(os.path.abspath(candidate))
        if norm in seen or not os.path.exists(candidate):
            continue
        seen.add(norm)
        existing.append(candidate)

    for candidate in existing:
        tok_vocab = _probe_tokenizer_vocab_size(candidate)
        if _tokenizer_vocab_compatible(tok_vocab, vocab):
            return candidate

    return existing[0] if existing else None


# ===========================================================================
# TENSOR MAPPING
# ===========================================================================

def _tensors_identical(a, b) -> bool:
    """True if two tensors share storage or have identical shape and values."""
    torch = _import("torch")
    if a is b:
        return True
    if tuple(a.shape) != tuple(b.shape):
        return False
    try:
        if a.data_ptr() == b.data_ptr() and a.dtype == b.dtype:
            return True
    except Exception:
        pass
    return bool(torch.equal(a.detach().cpu(), b.detach().cpu()))


def _torch_dtype(dtype_str: str):
    torch = _import("torch")
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "q8_0": torch.float32,
    }.get(dtype_str, torch.float32)


def _ggml_dtype(dtype_str: str):
    gguf = _import("gguf")
    mapping = {
        "float32": gguf.GGMLQuantizationType.F32,
        "float16": gguf.GGMLQuantizationType.F16,
        "bfloat16": gguf.GGMLQuantizationType.BF16,
        "q8_0": gguf.GGMLQuantizationType.Q8_0,
    }
    if dtype_str not in mapping:
        print(f"WARNING: Unknown dtype '{dtype_str}', falling back to float32")
        return gguf.GGMLQuantizationType.F32
    return mapping[dtype_str]


def _gguf_file_type(dtype_str: str) -> int:
    """Return the exact GGUF ``general.file_type`` enum value."""
    gguf = _import("gguf")
    lft = getattr(gguf, "LlamaFileType", None)
    if lft is not None:
        mapping = {
            "float32": int(getattr(lft, "ALL_F32", 0)),
            "float16": int(getattr(lft, "MOSTLY_F16", 1)),
            "q8_0": int(getattr(lft, "MOSTLY_Q8_0", 7)),
            "bfloat16": int(getattr(lft, "MOSTLY_BF16", 32)),
        }
        return mapping.get(dtype_str, 0)
    return {"float32": 0, "float16": 1, "q8_0": 7, "bfloat16": 32}.get(dtype_str, 0)


def _torch_to_gguf_array(tensor, target_dtype_str: str):
    """Convert a torch tensor to ``(numpy_array, GGMLQuantizationType)``.

    Preserves BF16 bit patterns and supports direct in-Python Q8_0 quantization
    (falling back to F16 when a tensor's last dimension is not a multiple of 32).
    """
    gguf = _import("gguf")
    torch = _import("torch")

    if target_dtype_str == "q8_0":
        if tensor.ndim >= 2 and int(tensor.shape[-1]) % 32 == 0 and hasattr(gguf, "quants"):
            arr_f32 = tensor.detach().to(dtype=torch.float32).contiguous().cpu().numpy()
            q = gguf.quants.quantize(arr_f32, gguf.GGMLQuantizationType.Q8_0)
            return q, gguf.GGMLQuantizationType.Q8_0
        # Fallback for 1D or non-multiple-of-32 shapes: F16.
        arr_f16 = tensor.detach().to(dtype=torch.float16).contiguous().cpu().numpy()
        return arr_f16, gguf.GGMLQuantizationType.F16

    tensor = tensor.detach().to(dtype=_torch_dtype(target_dtype_str)).contiguous()
    if target_dtype_str == "bfloat16":
        return tensor.view(torch.uint16).cpu().numpy(), gguf.GGMLQuantizationType.BF16
    return tensor.cpu().numpy(), _ggml_dtype(target_dtype_str)


def _torch_to_numpy(tensor, target_dtype_str: str):
    """Backward-compatible wrapper returning only the numpy array."""
    arr, _ = _torch_to_gguf_array(tensor, target_dtype_str)
    return arr


def _gguf_tensor_to_torch(reader_tensor):
    """Decode any GGUF reader tensor (F32, F16, BF16, or quantized) to float32."""
    gguf = _import("gguf")
    np = _import("numpy")
    torch = _import("torch")

    ttype = reader_tensor.tensor_type
    data = reader_tensor.data
    if ttype in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        return torch.from_numpy(np.asarray(data).copy()).float()
    if ttype == gguf.GGMLQuantizationType.BF16:
        raw = np.ascontiguousarray(data)
        if raw.dtype == np.uint8:
            raw = raw.view(np.uint16)
        elif raw.dtype != np.uint16:
            raw = raw.astype(np.uint16)
        return torch.from_numpy(raw.copy()).view(torch.bfloat16).float()
    if hasattr(gguf, "quants"):
        deq = gguf.quants.dequantize(data, ttype)
        return torch.from_numpy(np.asarray(deq, dtype=np.float32).copy())
    return torch.from_numpy(np.asarray(data).copy()).float()


def _close_gguf_reader(reader) -> None:
    """Release numpy memmap handles held by GGUFReader (important on Windows)."""
    if reader is None:
        return
    try:
        mmap_obj = getattr(getattr(reader, "data", None), "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()
    except Exception:
        pass


def extract_layer_count(state_dict: dict) -> int:
    """Determine the number of transformer layers from state_dict keys."""
    n_layers = 0
    pattern = re.compile(r"transformer\.blocks\.(\d+)\.")
    for key in state_dict:
        m = pattern.match(key)
        if m:
            n_layers = max(n_layers, int(m.group(1)) + 1)
    return n_layers


def permute_rope_weights(weights, n_head: int, n_head_kv: Optional[int] = None):
    """HF ``rotate_half`` Q/K order -> llama.cpp interleaved RoPE order.

    Inverse is :func:`unpermute_rope_weights` (NOT this function: for
    ``head_dim > 4`` the transpose ``(2, D/2) -> (D/2, 2)`` is not an
    involution).
    """
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    if n_head <= 0 or weights.shape[0] % (n_head * 2) != 0:
        raise ValueError(
            f"Cannot permute tensor of shape {tuple(weights.shape)} for "
            f"{n_head} heads (head_dim must be even)"
        )
    return (
        weights.reshape(
            n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:]
        )
        .swapaxes(1, 2)
        .reshape(weights.shape)
        .contiguous()
    )


def unpermute_rope_weights(weights, n_head: int, n_head_kv: Optional[int] = None):
    """llama.cpp interleaved RoPE order -> HF ``rotate_half`` Q/K order."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    if n_head <= 0 or weights.shape[0] % (n_head * 2) != 0:
        raise ValueError(
            f"Cannot unpermute tensor of shape {tuple(weights.shape)} for "
            f"{n_head} heads (head_dim must be even)"
        )
    return (
        weights.reshape(
            n_head, weights.shape[0] // n_head // 2, 2, *weights.shape[1:]
        )
        .swapaxes(1, 2)
        .reshape(weights.shape)
        .contiguous()
    )


def map_dizel_to_gguf_tensors(
    state_dict,
    dtype_str: str,
    verbose: bool = False,
    compat_arch: str = "qwen2",
    n_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    n_heads_kv: Optional[int] = None,
    moe: Optional[dict] = None,
    tie_embeddings: str = "auto",
):
    """Map a Dizel state_dict to GGUF tensor names.

    Dense (v1.5/v1.2) layers map to separate q/k/v/o + SwiGLU gate/up/down.
    MoE (v1.6) layers keep the same attention/norm names and replace the
    dense MLP with:
        mlp.router.weight                -> ffn_gate_inp.weight  [E, d] (always F32)
        mlp.experts.{e}.gate_proj.weight -> ffn_gate_exps.weight [E, ffn, d]
        mlp.experts.{e}.up_proj.weight   -> ffn_up_exps.weight   [E, ffn, d]
        mlp.experts.{e}.down_proj.weight -> ffn_down_exps.weight [E, d, ffn]

    For ``compat_arch == "llama"`` the Q/K projections are permuted into
    llama.cpp's interleaved RoPE layout.  ``qwen2`` uses NeoX RoPE and keeps
    them as-is.  When ``tie_embeddings`` is ``"auto"`` (default) and
    ``lm_head.weight`` is identical to ``transformer.tok_emb.weight``, the
    duplicate ``output.weight`` tensor is omitted for llama/qwen2 GGUFs.
    """
    np = _import("numpy")
    torch = _import("torch")

    n_layers = extract_layer_count(state_dict)

    if moe is None:
        moe = detect_moe(state_dict)

    if n_layers == 0:
        print("WARNING: Could not detect any transformer blocks in state_dict keys.")

    tensors: List[Tuple[str, "np.ndarray", Any]] = []
    mapped_keys = set()

    def add_tensor(gguf_name, tensor, note="", force_f32=False):
        if force_f32:
            np_arr, out_dtype = _torch_to_gguf_array(tensor, "float32")
        else:
            np_arr, out_dtype = _torch_to_gguf_array(tensor, dtype_str)
        tensors.append((gguf_name, np_arr, out_dtype))
        if verbose:
            shape_str = "x".join(str(s) for s in tensor.shape)
            dtype_tag = f"({getattr(out_dtype, 'name', out_dtype)})"
            note_str = f"{note} {dtype_tag}".strip()
            print(f"  {gguf_name:30s} {shape_str:>17s}  {note_str}")

    def add(gguf_name, src_key, note="", force_f32=False):
        add_tensor(gguf_name, state_dict[src_key], note, force_f32)
        mapped_keys.add(src_key)

    do_permute = compat_arch == "llama"
    q_heads = int(n_heads or 0)
    kv_heads = int(n_heads_kv or n_heads or 0)

    # -------------------------------------------------------------------
    # Token embedding
    # -------------------------------------------------------------------
    emb_key = "transformer.tok_emb.weight"
    if emb_key in state_dict:
        add("token_embd.weight", emb_key)

    # -------------------------------------------------------------------
    # Per-layer blocks
    # -------------------------------------------------------------------
    n_experts = int(moe["num_experts"]) if moe else 0
    for i in range(n_layers):
        prefix = f"transformer.blocks.{i}."

        k = f"{prefix}input_norm.weight"
        if k in state_dict:
            add(f"blk.{i}.attn_norm.weight", k, force_f32=True)

        for src, dst in (
            ("attn.q_proj.weight", "attn_q.weight"),
            ("attn.k_proj.weight", "attn_k.weight"),
            ("attn.v_proj.weight", "attn_v.weight"),
            ("attn.o_proj.weight", "attn_output.weight"),
        ):
            key = f"{prefix}{src}"
            if key not in state_dict:
                continue
            tensor = state_dict[key]
            if do_permute and src == "attn.q_proj.weight" and q_heads:
                tensor = permute_rope_weights(tensor, q_heads, q_heads)
            elif do_permute and src == "attn.k_proj.weight" and q_heads:
                tensor = permute_rope_weights(tensor, q_heads, kv_heads)
            add_tensor(f"blk.{i}.{dst}", tensor)
            mapped_keys.add(key)

        k = f"{prefix}post_attn_norm.weight"
        if k in state_dict:
            add(f"blk.{i}.ffn_norm.weight", k, force_f32=True)

        if moe:
            # Routers stay F32 (matches model/moe.py and llama.cpp convention).
            router_key = f"{prefix}mlp.router.weight"
            add(f"blk.{i}.ffn_gate_inp.weight", router_key, note="router", force_f32=True)

            for src_name, gguf_name in (
                ("gate_proj", "ffn_gate_exps.weight"),
                ("up_proj", "ffn_up_exps.weight"),
                ("down_proj", "ffn_down_exps.weight"),
            ):
                expert_keys = [
                    f"{prefix}mlp.experts.{e}.{src_name}.weight"
                    for e in range(n_experts)
                ]
                missing = [key for key in expert_keys if key not in state_dict]
                if missing:
                    raise KeyError(
                        f"Missing expert tensors for block {i}: {missing[:3]}..."
                    )
                stacked = torch.stack(
                    [state_dict[key] for key in expert_keys], dim=0
                )
                add_tensor(f"blk.{i}.{gguf_name}", stacked, note=f"{n_experts} experts")
                mapped_keys.update(expert_keys)

            if int(moe.get("shared_expert_ffn_dim", 0) or 0) > 0:
                sh_gate_inp_key = f"{prefix}mlp.shared_expert_gate.weight"
                if sh_gate_inp_key in state_dict:
                    # llama.cpp qwen2moe expects 1D (d_model,) F32 for ffn_gate_inp_shexp.
                    sh_gate_t = state_dict[sh_gate_inp_key].reshape(-1)
                    add_tensor(
                        f"blk.{i}.ffn_gate_inp_shexp.weight",
                        sh_gate_t,
                        note="shared gate",
                        force_f32=True,
                    )
                    mapped_keys.add(sh_gate_inp_key)
                for src_name, gguf_name in (
                    ("gate_proj", "ffn_gate_shexp.weight"),
                    ("up_proj", "ffn_up_shexp.weight"),
                    ("down_proj", "ffn_down_shexp.weight"),
                ):
                    sh_key = f"{prefix}mlp.shared_expert.{src_name}.weight"
                    if sh_key in state_dict:
                        add(f"blk.{i}.{gguf_name}", sh_key, note="shared expert")
        else:
            for src, dst in (
                ("mlp.gate_proj.weight", "ffn_gate.weight"),
                ("mlp.up_proj.weight", "ffn_up.weight"),
                ("mlp.down_proj.weight", "ffn_down.weight"),
            ):
                k = f"{prefix}{src}"
                if k in state_dict:
                    add(f"blk.{i}.{dst}", k)

    # -------------------------------------------------------------------
    # Final norm and LM head (deduplicate tied output.weight when safe)
    # -------------------------------------------------------------------
    if "transformer.ln_f.weight" in state_dict:
        add("output_norm.weight", "transformer.ln_f.weight", force_f32=True)

    lm_key = "lm_head.weight"
    if lm_key in state_dict:
        is_tied = emb_key in state_dict and _tensors_identical(
            state_dict[emb_key], state_dict[lm_key]
        )
        omit_output = (
            (tie_embeddings == "yes" and is_tied)
            or (tie_embeddings == "auto" and is_tied and compat_arch in ("llama", "qwen2"))
        )
        if omit_output:
            mapped_keys.add(lm_key)
            if verbose:
                saved_mb = state_dict[lm_key].numel() * (
                    4 if dtype_str == "float32" else (1 if dtype_str == "q8_0" else 2)
                ) / 1024 / 1024
                print(
                    f"  output.weight                  (tied to token_embd.weight; "
                    f"saved ~{saved_mb:.1f} MB)"
                )
        else:
            add("output.weight", lm_key)

    # -------------------------------------------------------------------
    # Warn about unmapped keys (expected no-ops: dropout, RoPE buffers)
    # -------------------------------------------------------------------
    def _is_ignorable(key):
        return (
            key.startswith("transformer.emb_drop")
            or "inv_freq" in key
            or "cos_cache" in key
            or "sin_cache" in key
        )

    unmapped = [
        k for k in state_dict
        if k not in mapped_keys and not _is_ignorable(k)
    ]
    if unmapped:
        print(f"WARNING: {len(unmapped)} unmapped tensors: {unmapped[:8]}")
        if verbose:
            print(f"  Unmapped keys: {unmapped}")

    return tensors


# ===========================================================================
# GGUF WRITING
# ===========================================================================

def _resolve_model_name(requested: str, config, moe: Optional[dict], param_count: int) -> str:
    if requested and requested.lower() != "auto":
        return requested
    if param_count >= 1_000_000_000:
        size = f"{param_count / 1e9:.2f}B"
    else:
        size = f"{param_count / 1e6:.0f}M"
    if moe:
        n_exp = int(moe["num_experts"])
        d_model = int(getattr(config, "d_model", 0))
        if n_exp == 4 and d_model == 768:
            return f"Dizel 1.6 Preview ({size} MoE)"
        if n_exp == 10 and d_model == 1024:
            return f"Dizel 1.6 Flash ({size} MoE)"
        if d_model >= 1280:
            return f"Dizel 1.6 Pro ({size} MoE)"
        return f"Dizel 1.6 ({size} MoE)"
    vocab = int(getattr(config, "vocab_size", 0))
    if vocab >= 90000:
        return f"Dizel 1.5 ({size})"
    return f"Dizel ({size})"


def write_gguf_file(
    output_path: str,
    config,
    tensors,
    tokenizer: Optional[TokenizerBundle],
    dtype_str: str,
    metadata_only: bool = False,
    verbose: bool = False,
    compat_arch: str = "qwen2",
    vocab_size: Optional[int] = None,
    moe: Optional[dict] = None,
    name: str = "Dizel",
    chat_template_override: str = "auto",
    source_metadata: Optional[dict] = None,
):
    """Write a GGUF file with metadata, tokenizer data and weight tensors."""
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    gguf = _import("gguf")

    if verbose:
        print(f"\n  Writing GGUF: {output_path}")
        if metadata_only:
            print("    (metadata-only mode -- no weight tensors)")

    arch = "dizel" if compat_arch == "none" else compat_arch
    writer = gguf.GGUFWriter(str(output_path), arch)

    # -- General metadata -----------------------------------------------
    writer.add_string(gguf.Keys.General.NAME, name)
    description = "Dizel language model (GQA + SwiGLU + RMSNorm + RoPE)"
    if moe:
        description = (
            "Dizel sparse MoE language model (GQA + SwiGLU experts + RMSNorm + RoPE)"
        )
    writer.add_string(gguf.Keys.General.DESCRIPTION, description)
    writer.add_uint32(gguf.Keys.General.FILE_TYPE, _gguf_file_type(dtype_str))
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    if source_metadata:
        if source_metadata.get("step") is not None:
            writer.add_uint32("dizel.source_step", int(source_metadata["step"]))
        if source_metadata.get("phase"):
            writer.add_string("dizel.source_phase", str(source_metadata["phase"]))

    # -- Architecture hyper-parameters ----------------------------------
    prefix = "dizel" if compat_arch == "none" else compat_arch
    head_count_kv = int(getattr(config, "kv_heads", config.n_heads))
    head_dim = int(config.head_dim)
    ffn_dim = int(getattr(config, "intermediate_size", config.ffn_dim))
    rope_base = float(getattr(config, "rope_theta", getattr(config, "rope_base", 10000.0)))
    norm_eps = float(getattr(config, "norm_eps", 1e-5))
    resolved_vocab = int(vocab_size if vocab_size is not None else config.vocab_size)

    writer.add_uint32(f"{prefix}.context_length", int(config.context_length))
    writer.add_uint32(f"{prefix}.embedding_length", int(config.d_model))
    writer.add_uint32(f"{prefix}.block_count", int(config.n_layers))
    writer.add_uint32(f"{prefix}.attention.head_count", int(config.n_heads))
    writer.add_uint32(f"{prefix}.attention.head_count_kv", head_count_kv)
    writer.add_uint32(f"{prefix}.feed_forward_length", ffn_dim)
    writer.add_uint32(f"{prefix}.rope.dimension_count", head_dim)
    writer.add_float32(f"{prefix}.rope.freq_base", rope_base)
    writer.add_float32(f"{prefix}.attention.layer_norm_rms_epsilon", norm_eps)
    writer.add_vocab_size(resolved_vocab)

    if moe:
        n_experts = int(moe["num_experts"])
        n_used = int(getattr(config, "top_k", 0) or 0)
        if not 1 <= n_used <= n_experts:
            raise SystemExit(
                f"ERROR: invalid top_k={n_used} for {n_experts} experts "
                "(config must expose top_k)"
            )
        writer.add_uint32(f"{prefix}.expert_count", n_experts)
        writer.add_uint32(f"{prefix}.expert_used_count", n_used)
        writer.add_uint32(f"{prefix}.expert_feed_forward_length", ffn_dim)
        sh_ffn = int(moe.get("shared_expert_ffn_dim", 0) or 0)
        if sh_ffn > 0:
            writer.add_uint32(
                f"{prefix}.expert_shared_feed_forward_length", sh_ffn
            )

    # -- Tokenizer metadata ---------------------------------------------
    if tokenizer is not None:
        if tokenizer.kind == "bpe":
            # llama.cpp's vocab loader recognizes "gpt2" + "qwen2" pre-tokenizer.
            writer.add_tokenizer_model("gpt2")
            writer.add_tokenizer_pre(tokenizer.pre or "default")
            writer.add_token_list(tokenizer.tokens)
            writer.add_token_types(tokenizer.types)
            if tokenizer.merges:
                writer.add_token_merges(tokenizer.merges)
            if verbose:
                print(
                    f"    Embedded BPE tokenizer: {len(tokenizer.tokens):,} tokens, "
                    f"{len(tokenizer.merges or []) :,} merges, pre={tokenizer.pre}"
                )
        else:
            # llama.cpp accepts "llama" (SentencePiece) for llama/qwen2 GGUFs;
            # native dizel GGUFs keep the honest "sentencepiece" label.
            writer.add_tokenizer_model(
                "llama" if compat_arch in ("llama", "qwen2") else "sentencepiece"
            )
            writer.add_token_list(tokenizer.tokens)
            if tokenizer.scores is not None:
                writer.add_token_scores(tokenizer.scores)
            writer.add_token_types(tokenizer.types)
            if verbose:
                print(f"    Embedded {len(tokenizer.tokens):,} SentencePiece tokens")

        if tokenizer.bos_id is not None:
            writer.add_bos_token_id(int(tokenizer.bos_id))
        if tokenizer.eos_id is not None:
            writer.add_eos_token_id(int(tokenizer.eos_id))
        if tokenizer.pad_id is not None:
            writer.add_pad_token_id(int(tokenizer.pad_id))
        if tokenizer.unk_id is not None:
            writer.add_unk_token_id(int(tokenizer.unk_id))
        if tokenizer.add_bos is not None:
            writer.add_add_bos_token(bool(tokenizer.add_bos))
        if tokenizer.add_eos is not None:
            writer.add_add_eos_token(bool(tokenizer.add_eos))

        # Chat template: only for llama.cpp-loadable architectures.
        template_to_write = None
        if chat_template_override == "chatml":
            template_to_write = DIZEL_CHATML_TEMPLATE
        elif chat_template_override == "v15":
            template_to_write = DIZEL_CHAT_TEMPLATE
        elif chat_template_override == "auto":
            template_to_write = tokenizer.chat_template
        if compat_arch in ("llama", "qwen2", "qwen2moe") and template_to_write:
            writer.add_string("tokenizer.chat_template", template_to_write)
            if verbose:
                label = "ChatML" if template_to_write == DIZEL_CHATML_TEMPLATE else "Dizel v1.5"
                print(f"    Embedded tokenizer.chat_template ({label})")
    else:
        print("WARNING: Writing GGUF without tokenizer metadata.")

    # -- Tensor data ----------------------------------------------------
    if not metadata_only:
        for gguf_name, np_arr, raw_dtype in tensors:
            writer.add_tensor(gguf_name, np_arr, raw_dtype=raw_dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()

    if not metadata_only:
        if verbose:
            writer.write_tensors_to_file(progress=True)
        else:
            writer.write_tensors_to_file()

    writer.close()

    if verbose:
        file_size = os.path.getsize(output_path)
        print(f"    File written: {output_path}")
        print(f"    File size   : {file_size:,} bytes ({file_size / 1024 / 1024:.1f} MB)")


# ===========================================================================
# GGUF -> NATIVE STATE DICT (verification + inference)
# ===========================================================================

def read_gguf_state_dict(
    gguf_path: str,
    n_layers: int,
    moe: Optional[dict],
    n_heads: int,
    n_heads_kv: int,
    undo_permute: bool,
):
    """Read GGUF tensors back into Dizel ``transformer.*`` parameter names."""
    gguf = _import("gguf")
    torch = _import("torch")

    reader = gguf.GGUFReader(gguf_path)
    tensor_map = {
        t.name: _gguf_tensor_to_torch(t) for t in reader.tensors
    }

    state_dict = {}
    if "token_embd.weight" in tensor_map:
        state_dict["transformer.tok_emb.weight"] = tensor_map["token_embd.weight"]
    if "output_norm.weight" in tensor_map:
        state_dict["transformer.ln_f.weight"] = tensor_map["output_norm.weight"]
    if "output.weight" in tensor_map:
        state_dict["lm_head.weight"] = tensor_map["output.weight"]
    elif "token_embd.weight" in tensor_map:
        # Tied embeddings: restore lm_head.weight from token_embd.weight.
        state_dict["lm_head.weight"] = tensor_map["token_embd.weight"]

    n_experts = int(moe["num_experts"]) if moe else 0
    for i in range(n_layers):
        b = f"transformer.blocks.{i}."

        q = tensor_map.get(f"blk.{i}.attn_q.weight")
        k = tensor_map.get(f"blk.{i}.attn_k.weight")
        if undo_permute and q is not None:
            q = unpermute_rope_weights(q, n_heads, n_heads)
        if undo_permute and k is not None:
            k = unpermute_rope_weights(k, n_heads, n_heads_kv)

        blk_map = {
            f"blk.{i}.attn_norm.weight": f"{b}input_norm.weight",
            f"blk.{i}.ffn_norm.weight": f"{b}post_attn_norm.weight",
            f"blk.{i}.attn_output.weight": f"{b}attn.o_proj.weight",
            f"blk.{i}.attn_v.weight": f"{b}attn.v_proj.weight",
        }
        if q is not None:
            state_dict[f"{b}attn.q_proj.weight"] = q
        if k is not None:
            state_dict[f"{b}attn.k_proj.weight"] = k

        for gguf_name, native_name in blk_map.items():
            if gguf_name in tensor_map:
                state_dict[native_name] = tensor_map[gguf_name]

        if moe:
            if f"blk.{i}.ffn_gate_inp.weight" in tensor_map:
                state_dict[f"{b}mlp.router.weight"] = tensor_map[
                    f"blk.{i}.ffn_gate_inp.weight"
                ]
            for gguf_suffix, native in (
                ("ffn_gate_exps.weight", "gate_proj"),
                ("ffn_up_exps.weight", "up_proj"),
                ("ffn_down_exps.weight", "down_proj"),
            ):
                stacked = tensor_map.get(f"blk.{i}.{gguf_suffix}")
                if stacked is None:
                    continue
                for e in range(min(n_experts, stacked.shape[0])):
                    state_dict[f"{b}mlp.experts.{e}.{native}.weight"] = stacked[e]
            sh_gate_inp = tensor_map.get(f"blk.{i}.ffn_gate_inp_shexp.weight")
            if sh_gate_inp is not None:
                state_dict[f"{b}mlp.shared_expert_gate.weight"] = (
                    sh_gate_inp.reshape(1, -1)
                )
            for gguf_suffix, native in (
                ("ffn_gate_shexp.weight", "gate_proj"),
                ("ffn_up_shexp.weight", "up_proj"),
                ("ffn_down_shexp.weight", "down_proj"),
            ):
                sh_t = tensor_map.get(f"blk.{i}.{gguf_suffix}")
                if sh_t is not None:
                    state_dict[f"{b}mlp.shared_expert.{native}.weight"] = sh_t
        else:
            for gguf_name, native in (
                (f"blk.{i}.ffn_gate.weight", f"{b}mlp.gate_proj.weight"),
                (f"blk.{i}.ffn_up.weight", f"{b}mlp.up_proj.weight"),
                (f"blk.{i}.ffn_down.weight", f"{b}mlp.down_proj.weight"),
            ):
                if gguf_name in tensor_map:
                    state_dict[native] = tensor_map[gguf_name]

    return state_dict, reader


def _build_model(config, state_dict):
    torch = _import("torch")
    _ensure_project_root()
    from model.architecture import DizelLM

    model = DizelLM(config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, missing, unexpected


def verify_gguf(
    gguf_path: str,
    checkpoint_state: dict,
    config,
    compat_arch: str,
    moe: Optional[dict],
    tokenizer: Optional[TokenizerBundle] = None,
    prompt: str = "Hello",
    max_new_tokens: int = 8,
) -> bool:
    """Round-trip the GGUF through the native model and compare logits.

    This proves the tensor mapping *and* the RoPE layout: a wrong Q/K
    permutation or a mis-stacked expert shows up as a large logit delta.
    """
    torch = _import("torch")

    n_layers = int(config.n_layers)
    n_heads = int(config.n_heads)
    n_kv = int(getattr(config, "kv_heads", n_heads))
    undo_permute = compat_arch == "llama"

    print("\nVerifying GGUF against the native checkpoint...")
    native, missing, unexpected = _build_model(config, checkpoint_state)
    if missing:
        print(f"  WARNING: checkpoint is missing native keys: {missing[:5]}")
    if unexpected:
        print(f"  WARNING: checkpoint has unexpected keys: {unexpected[:5]}")

    gguf_state, reader = read_gguf_state_dict(
        gguf_path, n_layers, moe, n_heads, n_kv, undo_permute
    )
    _close_gguf_reader(reader)
    del reader
    restored, missing2, unexpected2 = _build_model(config, gguf_state)
    if missing2:
        print(f"  WARNING: GGUF is missing native keys: {missing2[:5]}")

    # Fixed token sequence, valid for both 100K and 151,936-row vocabularies.
    if int(config.vocab_size) >= 150000:
        ids = torch.tensor([[151644, 8948, 198, 9707, 151645]], dtype=torch.long)
    else:
        ids = torch.tensor([[1, 500, 500, 1000, 2]], dtype=torch.long)

    with torch.no_grad():
        native_logits, _ = native(ids)
        gguf_logits, _ = restored(ids)

    diff = (native_logits - gguf_logits).abs()
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    native_argmax = native_logits.argmax(dim=-1)
    gguf_argmax = gguf_logits.argmax(dim=-1)
    top1_agree = float((native_argmax == gguf_argmax).float().mean())

    cos = torch.nn.functional.cosine_similarity(
        native_logits.reshape(-1, native_logits.shape[-1]),
        gguf_logits.reshape(-1, gguf_logits.shape[-1]),
        dim=-1,
    ).mean()

    print(f"  logits max|Δ| : {max_abs:.6f}")
    print(f"  logits mean|Δ|: {mean_abs:.6f}")
    print(f"  top-1 agree   : {top1_agree * 100:.2f}%")
    print(f"  cosine        : {float(cos):.8f}")

    if tokenizer is not None:
        try:
            prompt_ids = tokenizer.encode(prompt)
            print(f"  prompt encode : {len(prompt_ids)} token(s) via {tokenizer.kind}")
        except Exception as exc:
            print(f"  prompt encode : skipped ({exc})")

    ok = max_abs < 1.0 and top1_agree >= 0.99 and float(cos) > 0.999
    if ok:
        print("  RESULT: PASS -- GGUF reproduces the native checkpoint logits.")
    else:
        print("  RESULT: FAIL -- do not publish this GGUF.")
    return ok


def verify_gguf_llamacpp(
    gguf_path: str,
    checkpoint_state: dict,
    config,
    dtype_str: str = "float16",
) -> Optional[bool]:
    """Load the GGUF in live ``llama_cpp.Llama`` and compare logits to PyTorch.

    Returns ``True``/``False`` when ``llama_cpp`` is installed, or ``None`` if
    ``llama_cpp`` is unavailable.
    """
    llama_cpp = _soft_import("llama_cpp")
    if llama_cpp is None:
        print("  [llama.cpp verify] skipped (llama-cpp-python not installed)")
        return None

    np = _import("numpy")
    torch = _import("torch")

    print("\nVerifying GGUF in live llama.cpp runtime...")
    native, _, _ = _build_model(config, checkpoint_state)
    if int(config.vocab_size) >= 150000:
        ids = [151644, 8948, 198, 9707, 151645]
    else:
        ids = [1, 500, 500, 1000, 2]

    with torch.no_grad():
        pt_logits = native(torch.tensor([ids], dtype=torch.long))[0][0].float().numpy()
    del native

    n_ctx = max(64, min(int(config.context_length), 512))
    llm = llama_cpp.Llama(
        model_path=str(gguf_path),
        n_ctx=n_ctx,
        logits_all=True,
        verbose=False,
    )
    try:
        llm.eval(ids)
        llama_logits = np.array(llm._scores[: len(ids)], dtype=np.float32)
    finally:
        if hasattr(llm, "close"):
            try:
                llm.close()
            except Exception:
                pass
        del llm

    diff = np.abs(pt_logits - llama_logits)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    top1_agree = float((pt_logits.argmax(-1) == llama_logits.argmax(-1)).mean())
    denom = np.linalg.norm(pt_logits, axis=-1) * np.linalg.norm(llama_logits, axis=-1)
    cos = float(np.mean(np.sum(pt_logits * llama_logits, axis=-1) / np.maximum(denom, 1e-12)))

    print(f"  llama.cpp max|Δ| : {max_abs:.6f}")
    print(f"  llama.cpp mean|Δ|: {mean_abs:.6f}")
    print(f"  llama.cpp top-1  : {top1_agree * 100:.2f}%")
    print(f"  llama.cpp cosine : {cos:.8f}")

    # Q8_0 has slightly larger quantization noise than F16/F32/BF16.
    cos_floor = 0.99 if dtype_str == "q8_0" else 0.999
    max_cap = 2.0 if dtype_str == "q8_0" else 1.0
    passed = max_abs < max_cap and cos > cos_floor
    print(
        f"  RESULT: {'PASS -- llama.cpp runtime matches PyTorch.' if passed else 'FAIL -- llama.cpp logits diverged!'}"
    )
    return passed


# ===========================================================================
# INFERENCE HELPER (reads a GGUF back into the native model)
# ===========================================================================

def run_inference_from_gguf(
    gguf_path: str,
    prompt_text: str,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
):
    """Load a GGUF, rebuild the native Dizel model, and generate.

    Verification helper: it reads the GGUF tensors back into native names,
    so a correct round-trip proves the conversion was lossless.
    """
    gguf = _import("gguf")
    torch = _import("torch")

    _ensure_project_root()
    from config import ModelConfigV15

    if not os.path.isfile(gguf_path):
        print(f"ERROR: GGUF file not found: {gguf_path}")
        return

    print(f"Loading GGUF: {gguf_path}")
    reader = gguf.GGUFReader(gguf_path)

    arch = "dizel"
    for key in reader.fields:
        if key == "general.architecture":
            try:
                arch = reader.get_field(key).contents()
                if isinstance(arch, bytes):
                    arch = arch.decode("utf-8")
                arch = str(arch).lower()
            except Exception:
                pass
            break
    print(f"  Detected architecture: {arch}")

    def _get_meta(key, default=0, as_float=False):
        for prefix in (f"{arch}.", "dizel."):
            try:
                fld = reader.get_field(prefix + key)
                if fld is not None:
                    return float(fld.contents()) if as_float else int(fld.contents())
            except Exception:
                pass
        return default

    d_model = _get_meta("embedding_length")
    n_layers = _get_meta("block_count")
    n_heads = _get_meta("attention.head_count")
    head_count_kv = _get_meta("attention.head_count_kv", default=0) or n_heads
    context_length = _get_meta("context_length")
    ffn_dim = _get_meta("feed_forward_length")
    head_dim = _get_meta("rope.dimension_count", default=0) or (d_model // max(n_heads, 1))
    rope_base = _get_meta("rope.freq_base", default=10000.0, as_float=True)
    norm_eps = _get_meta("attention.layer_norm_rms_epsilon", default=1e-6, as_float=True)
    n_experts = _get_meta("expert_count", default=0)
    n_used = _get_meta("expert_used_count", default=0)
    expert_ffn = _get_meta("expert_feed_forward_length", default=ffn_dim)

    vocab_size = _get_meta("vocab_size", default=-1)
    if vocab_size < 0:
        for t in reader.tensors:
            if t.name in ("token_embd.weight", "output.weight"):
                shape = t.data.shape
                vocab_size = max(int(shape[0]), int(shape[1]))
                break
    if vocab_size < 0:
        vocab_size = 100000

    print(f"  d_model={d_model} n_layers={n_layers} n_heads={n_heads} "
          f"kv_heads={head_count_kv}")
    print(f"  context={context_length} ffn={ffn_dim} head_dim={head_dim} "
          f"vocab={vocab_size}")
    if n_experts:
        print(f"  experts={n_experts} top_k={n_used} expert_ffn={expert_ffn}")

    if n_experts:
        from configs.v16_flash import ModelConfigV16Flash

        cfg = ModelConfigV16Flash(
            vocab_size=vocab_size,
            context_length=context_length or 2048,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            kv_heads=head_count_kv,
            head_dim=head_dim,
            intermediate_size=expert_ffn,
            num_experts=n_experts,
            top_k=max(n_used, 1),
            norm_type="rmsnorm",
            use_rope=True,
            rope_theta=rope_base,
            norm_eps=norm_eps,
            weight_tying=True,
            dropout=0.0,
        )
        moe = {"num_experts": n_experts}
    else:
        cfg = ModelConfigV15(
            vocab_size=vocab_size,
            context_length=context_length or 2048,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            kv_heads=head_count_kv,
            head_dim=head_dim,
            intermediate_size=ffn_dim,
            norm_type="rmsnorm",
            use_rope=True,
            rope_theta=rope_base,
            norm_eps=norm_eps,
            weight_tying=True,
            dropout=0.0,
        )
        moe = None

    state_dict, _ = read_gguf_state_dict(
        gguf_path, n_layers, moe, n_heads, head_count_kv, undo_permute=(arch == "llama")
    )
    model, missing, unexpected = _build_model(cfg, state_dict)
    if missing:
        print(f"  Missing keys: {missing}")
    if unexpected:
        print(f"  Unexpected keys (ignored): {unexpected}")
    print("  Model weights loaded successfully from GGUF.")

    # -- Tokenize -------------------------------------------------------
    tokenizer_path = resolve_tokenizer_path(cfg, gguf_path, "auto")
    tokenizer = load_tokenizer(tokenizer_path, verbose=False,
                               target_vocab_size=vocab_size) if tokenizer_path else None
    if tokenizer is None:
        print("ERROR: Could not find a tokenizer matching this GGUF.")
        print("  Pass --tokenizer to the converter, or place the tokenizer next "
              "to the checkpoint.")
        return

    try:
        prompt_ids = tokenizer.encode(prompt_text)
    except Exception as exc:
        print(f"ERROR: could not encode prompt: {exc}")
        return
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)

    print(f"\nPrompt ({len(prompt_ids)} tokens): {prompt_text!r}")
    print(f"Generating ({max_new_tokens} tokens)...")

    with torch.no_grad():
        output_ids = model.generate(
            prompt_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_id=tokenizer.eos_id or 2,
        )

    generated = output_ids[0].tolist()[len(prompt_ids):]
    generated_text = tokenizer.decode(generated)

    print(f"\n{'=' * 60}")
    print("GENERATED TEXT")
    print(f"{'=' * 60}")
    print(prompt_text, end="")
    print(generated_text)
    print(f"{'=' * 60}")
    print(f"Generated {len(generated)} tokens.\n")


# ===========================================================================
# MAIN CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert a Dizel .pt checkpoint to GGUF format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # v1.6 Flash-family MoE (config, arch, tokenizer and experts auto-detected)
  python scripts/convert_to_gguf.py ^
      --checkpoint checkpoints/dizel-1.6-preview-m1-sft-final.pt ^
      --output checkpoints/Dizel-1.6-Preview-f16.gguf ^
      --verify

  # v1.5 dense (the historical defaults still work)
  python scripts/convert_to_gguf.py ^
      --checkpoint checkpoints/dizel-v15-sft-best.pt ^
      --tokenizer tokenizer/dizel_v15.model ^
      --output checkpoints/Dizel.gguf ^
      --config-key dizel-v1.5

  # Metadata only (quick validation, no tensors)
  python scripts/convert_to_gguf.py --checkpoint checkpoints/dizel-v15-sft-best.pt --metadata-only

  # Legacy v1.2 checkpoint
  python scripts/convert_to_gguf.py --checkpoint checkpoints/dizel-sft-best.pt --config-key dizel-v1.2

  # Test inference from the newly-created GGUF:
  python -c "from scripts.convert_to_gguf import run_inference_from_gguf; run_inference_from_gguf('checkpoints/Dizel.gguf', 'Hello', max_new_tokens=50)"
        """,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a .pt checkpoint, .safetensors file, or HF model directory",
    )
    parser.add_argument(
        "--tokenizer",
        default="auto",
        help="Tokenizer .model file, tokenizer.json, or directory "
             "(default: auto-detect from the checkpoint family)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output GGUF path (default: alongside the checkpoint, .gguf)",
    )
    parser.add_argument(
        "--config-key",
        default="auto",
        help="Model registry key, 'dizel-v1.6', 'dizel-v1.6-preview', "
             "'dizel-v1.6-flash', 'dizel-v1.6-pro', or 'auto' to read "
             "model_cfg / infer from tensor shapes (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float32", "float16", "bfloat16", "q8_0"],
        help="Weight dtype in GGUF (default: float16; norms/routers stay F32)",
    )
    parser.add_argument(
        "--tie-embeddings",
        default="auto",
        choices=["auto", "yes", "no"],
        help="Omit duplicate output.weight when tied to token_embd.weight "
             "(default: auto -- omits for llama/qwen2, saving 233-311 MB in F16)",
    )
    parser.add_argument(
        "--chat-template",
        default="auto",
        choices=["auto", "chatml", "v15", "none"],
        help="Chat template embedded in tokenizer.chat_template (default: auto)",
    )
    parser.add_argument(
        "--lora-alpha", type=float, default=None,
        help="LoRA alpha used in distillation (defaults to checkpoint metadata)",
    )
    parser.add_argument(
        "--lora-r", type=int, default=None,
        help="LoRA rank used in distillation (defaults to checkpoint metadata)",
    )
    parser.add_argument(
        "--compat-arch",
        default="auto",
        choices=["auto", "none", "llama", "qwen2", "qwen2moe"],
        help="GGUF architecture. 'auto' picks llama for MoE and qwen2 for dense. "
             "'llama' permutes Q/K into llama.cpp's RoPE layout. 'none' writes "
             "the native 'dizel' arch (round-trip only).",
    )
    parser.add_argument(
        "--name",
        default="auto",
        help="general.name written to the GGUF (default: auto-derived from model tier/size)",
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="After writing, verify GGUF logits against the native checkpoint "
             "(native round-trip, plus live llama.cpp when installed)",
    )
    parser.add_argument(
        "--verify-llamacpp", action="store_true",
        help="Verify the written GGUF directly in live llama-cpp-python against PyTorch",
    )
    parser.add_argument(
        "--no-llamacpp-verify", action="store_true",
        help="Skip live llama.cpp check during --verify (native round-trip only)",
    )
    parser.add_argument(
        "--metadata-only", action="store_true",
        help="Only write metadata, skip weight tensors",
    )
    parser.add_argument("--verbose", action="store_true", help="Detailed progress")

    args = parser.parse_args()

    print("Dizel -> GGUF Converter")
    print("=" * 60)

    # =====================================================================
    # 1. Load checkpoint first: its model_cfg / shapes are the truth.
    # =====================================================================
    state_dict, source_info, embedded_cfg, metadata = load_checkpoint(
        args.checkpoint, args.verbose,
        lora_alpha=args.lora_alpha, lora_r=args.lora_r,
    )
    moe = detect_moe(state_dict)
    config, config_source = resolve_model_config(
        args.config_key,
        embedded_cfg,
        verbose=args.verbose,
        state_dict=state_dict,
        metadata=metadata,
        moe=moe,
    )
    config = reconcile_config_with_weights(config, state_dict, moe)
    compat_arch = resolve_compat_arch(args.compat_arch, moe, config=config)

    param_count = count_parameters(state_dict)
    model_name = _resolve_model_name(args.name, config, moe, param_count)

    if args.verbose:
        print(f"\nArchitecture: {type(config).__name__} ({config_source})")
        print(f"  vocab_size       = {config.vocab_size}")
        print(f"  d_model          = {config.d_model}")
        print(f"  n_layers         = {config.n_layers}")
        print(f"  n_heads          = {config.n_heads}")
        print(f"  kv_heads         = {getattr(config, 'kv_heads', config.n_heads)}")
        print(f"  head_dim         = {config.head_dim}")
        print(f"  ffn_dim          = {getattr(config, 'intermediate_size', config.ffn_dim)}")
        print(f"  context_length   = {config.context_length}")
        print(f"  rope_base        = {getattr(config, 'rope_theta', 10000.0)}")
        print(f"  norm_eps         = {getattr(config, 'norm_eps', 1e-5)}")
        print(f"  weight_tying     = {getattr(config, 'weight_tying', True)}")
        if moe:
            print(f"  MoE              = {moe['num_experts']} experts, "
                  f"top_k={getattr(config, 'top_k', '?')}, "
                  f"ffn={moe['expert_ffn_dim']}")
            print(f"  router layers    = {moe['layers_with_router']}")
        print(f"  tensors loaded   = {len(state_dict):,}")
        print(f"  parameters       = {param_count:,}")
        print(f"  GGUF arch        = {compat_arch}")

    # =====================================================================
    # 2. Tokenizer (auto-detect v1.6 Qwen2.5 BPE vs v1.5 SentencePiece)
    # =====================================================================
    tokenizer_path = resolve_tokenizer_path(
        config, args.checkpoint, args.tokenizer, metadata=metadata
    )
    tokenizer = load_tokenizer(
        tokenizer_path, args.verbose, target_vocab_size=config.vocab_size
    ) if tokenizer_path else None
    if tokenizer is None and args.tokenizer not in (None, "auto"):
        print(f"WARNING: could not load tokenizer from {args.tokenizer}")

    # =====================================================================
    # 3. Map tensors
    # =====================================================================
    if args.verbose:
        print(f"\nMapping tensors to GGUF names (dtype={args.dtype}, arch={compat_arch}):")

    tensors = map_dizel_to_gguf_tensors(
        state_dict,
        args.dtype,
        args.verbose,
        compat_arch=compat_arch,
        n_heads=config.n_heads,
        head_dim=config.head_dim,
        n_heads_kv=getattr(config, "kv_heads", config.n_heads),
        moe=moe,
        tie_embeddings=args.tie_embeddings,
    )

    # -- Resolve vocab_size (embedding rows are authoritative) ------------
    resolved_vocab_size = int(config.vocab_size)
    emb_key = "transformer.tok_emb.weight"
    if emb_key in state_dict:
        emb_rows = int(state_dict[emb_key].shape[0])
        if emb_rows != resolved_vocab_size:
            print(
                f"NOTE: embedding rows ({emb_rows:,}) differ from config "
                f"vocab_size ({resolved_vocab_size:,}); using {emb_rows:,}."
            )
        resolved_vocab_size = emb_rows

    if args.output:
        output_path = args.output
    elif os.path.isdir(args.checkpoint):
        output_path = os.path.join(args.checkpoint.rstrip("/\\"), f"{model_name.replace(' ', '-')}.gguf")
    else:
        output_path = os.path.splitext(args.checkpoint)[0] + ".gguf"

    # =====================================================================
    # 4. Write GGUF
    # =====================================================================
    t_start = time.perf_counter()
    write_gguf_file(
        output_path=output_path,
        config=config,
        tensors=tensors,
        tokenizer=tokenizer,
        dtype_str=args.dtype,
        metadata_only=args.metadata_only,
        verbose=args.verbose,
        compat_arch=compat_arch,
        vocab_size=resolved_vocab_size,
        moe=moe,
        name=model_name,
        chat_template_override=args.chat_template,
        source_metadata=metadata,
    )
    elapsed = time.perf_counter() - t_start

    # =====================================================================
    # 5. Optional verification
    # =====================================================================
    verified = None
    verified_llama = None
    if args.verify and not args.metadata_only:
        verified = verify_gguf(
            output_path, state_dict, config, compat_arch, moe, tokenizer=tokenizer
        )
    if (
        (args.verify_llamacpp or (args.verify and not args.no_llamacpp_verify))
        and not args.metadata_only
        and compat_arch in ("llama", "qwen2", "qwen2moe")
    ):
        verified_llama = verify_gguf_llamacpp(
            output_path, state_dict, config, dtype_str=args.dtype
        )

    # =====================================================================
    # 6. Summary
    # =====================================================================
    file_size = os.path.getsize(output_path) if os.path.isfile(output_path) else 0

    print()
    print("=" * 60)
    print("CONVERSION COMPLETE")
    print("=" * 60)
    print(f"  Source checkpoint : {args.checkpoint}")
    print(f"  Source format     : {source_info}")
    print(f"  Model name        : {model_name}")
    print(f"  Config            : {type(config).__name__} ({config_source})")
    print(f"  Tokenizer         : {tokenizer_path or '(none)'}")
    print(f"  GGUF arch         : {compat_arch}")
    print(f"    d_model         : {config.d_model}")
    print(f"    n_layers        : {config.n_layers}")
    print(f"    n_heads         : {config.n_heads}")
    print(f"    kv_heads        : {getattr(config, 'kv_heads', config.n_heads)}")
    print(f"    ffn_dim         : {getattr(config, 'intermediate_size', config.ffn_dim)}")
    print(f"    context_length  : {config.context_length}")
    print(f"    vocab_size      : {resolved_vocab_size:,}")
    if moe:
        print(f"    experts         : {moe['num_experts']} (top-{getattr(config, 'top_k', '?')})")
    print(f"  Parameters        : {param_count:,}")
    print(f"  Output GGUF       : {output_path}")
    print(f"  File size         : {file_size:,} bytes ({file_size / 1024 / 1024:.1f} MB)")
    print(f"  Weight dtype      : {args.dtype}")
    print(f"  Tensors written   : {len(tensors)}", end="")
    print("  (metadata only)" if args.metadata_only else "")
    print(f"  Time elapsed      : {elapsed:.2f} seconds")
    if verified is not None:
        print(f"  Native verify     : {'PASS' if verified else 'FAIL'}")
    if verified_llama is not None:
        print(f"  llama.cpp verify  : {'PASS' if verified_llama else 'FAIL'}")
    if compat_arch == "none":
        print("  WARNING: native 'dizel' arch -- this file will NOT load in llama.cpp.")
    print()

    if verified is False or verified_llama is False:
        sys.exit(1)


def count_parameters(state_dict):
    """Count unique parameters from a state_dict (avoiding double-counting tied lm_head)."""
    emb = state_dict.get("transformer.tok_emb.weight")
    lm = state_dict.get("lm_head.weight")
    skip_lm = emb is not None and lm is not None and _tensors_identical(emb, lm)
    return int(
        sum(
            t.numel()
            for k, t in state_dict.items()
            if hasattr(t, "numel") and not (skip_lm and k == "lm_head.weight")
        )
    )


if __name__ == "__main__":
    main()
