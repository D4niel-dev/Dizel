"""Grow a Dizel 1.6 MoE checkpoint into a wider, deeper, more-expert shape.

Run from the repository root:

    python scripts/expand_v16_checkpoint.py \
        --source checkpoints/dizel-1.6-preview-m1-best.pt \
        --output checkpoints/dizel-1.6-flash-1.5b-init.pt \
        --verify 4

The target shape is the current ``configs/v16_flash.py`` model. The result is
a normal v1.6 pretrain checkpoint carrying the source's ``step`` and
``tokens_seen`` (e.g. step 45,777 / 3.0B tokens) with no optimizer state, so
``pretrain_v16.py`` continues seamlessly from step 45,777 -> 183,106 (+9B
tokens) with a fresh optimizer and LR warmup:

    python training/pretrain_v16.py --config flash \
        --resume checkpoints/dizel-1.6-flash-1.5b-init.pt ...

How each piece grows
--------------------
* Width (``d_model``): trained weights fill the leading block of every
  matrix. New residual dimensions start at exactly zero: everything that
  *writes* the residual stream (embeddings, ``o_proj``, ``down_proj``) is
  zero there, while everything that *reads* it gets a fresh init so gradients
  reach the new dimensions. RMSNorm gains are rescaled by
  ``sqrt(d_old / d_new)`` because the norm now averages over more (zero)
  dimensions.
* Heads: ``head_dim`` and the query/KV group size must not change, so old
  heads keep their RoPE frequencies and KV pairing. New heads read with a
  fresh init and write through zeroed ``o_proj`` columns.
* Experts: each old expert is replicated across the new expert slots, with
  its router row copied. Copies after the first get a little noise so they
  can specialise; identical copies would receive identical gradients
  forever. With ``top_k`` doubled and every expert replicated twice the MoE
  output is unchanged; other ratios are a close warm start, not exact.
  Per-expert hidden units beyond the old ``intermediate_size`` read with a
  fresh init and write through zeroed ``down_proj`` columns.
* Depth: new layers are spread evenly between the old ones (LLaMA-Pro
  style). They copy the readers of the layer before them and zero both
  writers, so each starts as an exact identity.

With ``--noise 0`` and ``--extra-experts copy`` on an exact 2x expert/top-k
ratio, the expanded model reproduces the source logits. ``--verify`` reports
the measured validation loss of both models on real token windows.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from configs.v16_flash import (
    DIZEL_16_FLASH_CONFIG,
    DIZEL_16_FLASH_QWEN2MOE_CONFIG,
    ModelConfigV16Flash,
)
from model.architecture import DizelLM, GQAAttention
from model.rope import RotaryPositionalEmbedding

StateDict = Dict[str, torch.Tensor]

_PREFIXES = ("_orig_mod.", "module.")


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------
def layer_plan(n_src: int, n_dst: int) -> List[Tuple[int, bool]]:
    """``(source_layer, is_new)`` for every target layer.

    New layers are inserted after evenly spaced source layers and borrow
    that layer's readers; they never replace a trained layer.
    """
    extra = n_dst - n_src
    if extra < 0:
        raise ValueError(f"Cannot shrink depth ({n_src} -> {n_dst}).")
    if extra > n_src:
        raise ValueError(
            f"At most one new layer per old layer ({n_src} -> {n_dst})."
        )
    after = {(k + 1) * n_src // extra - 1 for k in range(extra)} if extra else set()
    plan: List[Tuple[int, bool]] = []
    for i in range(n_src):
        plan.append((i, False))
        if i in after:
            plan.append((i, True))
    return plan


def expert_plan(e_src: int, e_dst: int, extra: str) -> List[Optional[int]]:
    """Source expert for every target slot (``None`` = fresh expert).

    ``copy`` cycles through the old experts for every slot. ``fresh`` fills
    only whole replicas and leaves the remainder as new experts whose router
    logit starts at zero and whose output starts at zero.
    """
    if e_dst < e_src:
        raise ValueError(f"Cannot drop experts ({e_src} -> {e_dst}).")
    if extra not in ("copy", "fresh"):
        raise ValueError(f"Unknown --extra-experts mode {extra!r}.")
    whole = (e_dst // e_src) * e_src
    return [
        slot % e_src if slot < whole or extra == "copy" else None
        for slot in range(e_dst)
    ]


def check_compatible(src, dst) -> None:
    def field(cfg, name, default=None):
        return getattr(cfg, name, default)

    problems = []
    for name in ("vocab_size", "head_dim", "rope_theta", "weight_tying", "bias"):
        if field(src, name) != field(dst, name):
            problems.append(f"{name} must match: {field(src, name)!r} -> {field(dst, name)!r}")
    for name in ("d_model", "n_layers", "n_heads", "kv_heads", "intermediate_size", "num_experts"):
        if int(field(dst, name)) < int(field(src, name)):
            problems.append(f"{name} cannot shrink: {field(src, name)} -> {field(dst, name)}")
    if src.n_heads // src.kv_heads != dst.n_heads // dst.kv_heads:
        problems.append(
            "query/KV group size must match so old query heads keep their KV "
            f"heads: {src.n_heads}/{src.kv_heads} -> {dst.n_heads}/{dst.kv_heads}"
        )
    for cfg, label in ((src, "source"), (dst, "target")):
        if cfg.n_heads * cfg.head_dim != cfg.d_model:
            problems.append(f"{label}: n_heads * head_dim must equal d_model")
    if int(field(src, "num_experts", 1)) < 2 or int(field(dst, "num_experts", 1)) < 2:
        problems.append("both source and target must be MoE models")
    src_sh = int(field(src, "shared_expert_intermediate_size", 0) or 0)
    dst_sh = int(field(dst, "shared_expert_intermediate_size", 0) or 0)
    if src_sh > 0 and dst_sh < src_sh:
        problems.append(
            f"shared_expert_intermediate_size cannot shrink: {src_sh} -> {dst_sh}"
        )
    if problems:
        raise ValueError("Cannot expand this checkpoint:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# Expansion
# ---------------------------------------------------------------------------
class _Expander:
    def __init__(self, src_cfg, dst_cfg, noise: float, seed: int):
        self.src = src_cfg
        self.dst = dst_cfg
        self.noise = float(noise)
        self.gen = torch.Generator().manual_seed(int(seed))
        self.gain = math.sqrt(src_cfg.d_model / dst_cfg.d_model)
        self.writer_std = 0.02 / math.sqrt(2 * dst_cfg.n_layers)

    def randn(self, shape, std: float) -> torch.Tensor:
        return torch.randn(shape, generator=self.gen) * std

    def jitter(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.noise <= 0:
            return tensor
        scale = float(tensor.float().std()) or 1.0
        return tensor + self.randn(tensor.shape, self.noise * scale)

    @staticmethod
    def place(base: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
        base[tuple(slice(0, n) for n in block.shape)] = block
        return base

    def reader(self, block: torch.Tensor, shape, std: float = 0.02) -> torch.Tensor:
        """Trained block in the corner, fresh init everywhere else."""
        return self.place(self.randn(shape, std), block)

    def writer(self, block: Optional[torch.Tensor], shape) -> torch.Tensor:
        """Trained block in the corner, zeros everywhere else."""
        out = torch.zeros(shape)
        return out if block is None else self.place(out, block)

    def norm(self, gain: torch.Tensor) -> torch.Tensor:
        scaled = gain.float() * self.gain
        out = torch.full((self.dst.d_model,), float(scaled.mean()))
        out[: gain.numel()] = scaled
        return out


def expand_state_dict(
    src_sd: StateDict,
    src_cfg,
    dst_cfg,
    *,
    extra_experts: str = "copy",
    noise: float = 0.01,
    seed: int = 0,
) -> StateDict:
    """Return a ``dst_cfg`` state dict warm-started from ``src_sd``."""
    check_compatible(src_cfg, dst_cfg)
    sd = {_strip(k): v for k, v in src_sd.items()}
    x = _Expander(src_cfg, dst_cfg, noise, seed)

    d, hd, ff = dst_cfg.d_model, dst_cfg.head_dim, dst_cfg.intermediate_size
    q_rows, kv_rows = dst_cfg.n_heads * hd, dst_cfg.kv_heads * hd
    router_std = float(getattr(dst_cfg, "router_init_std", 0.02))
    slots = expert_plan(src_cfg.num_experts, dst_cfg.num_experts, extra_experts)

    def S(key: str) -> torch.Tensor:
        return sd[key].float()

    out: StateDict = {}
    emb = x.writer(S("transformer.tok_emb.weight"), (dst_cfg.vocab_size, d))
    out["transformer.tok_emb.weight"] = emb
    if dst_cfg.weight_tying:
        out["lm_head.weight"] = emb
    else:
        out["lm_head.weight"] = x.writer(S("lm_head.weight"), (dst_cfg.vocab_size, d))
    out["transformer.ln_f.weight"] = x.norm(S("transformer.ln_f.weight"))

    for j, (i, new) in enumerate(layer_plan(src_cfg.n_layers, dst_cfg.n_layers)):
        sp, dp = f"transformer.blocks.{i}.", f"transformer.blocks.{j}."
        for name in ("input_norm", "post_attn_norm"):
            out[f"{dp}{name}.weight"] = x.norm(S(f"{sp}{name}.weight"))

        a = "attn."
        out[f"{dp}{a}q_proj.weight"] = x.reader(S(f"{sp}{a}q_proj.weight"), (q_rows, d))
        out[f"{dp}{a}k_proj.weight"] = x.reader(S(f"{sp}{a}k_proj.weight"), (kv_rows, d))
        out[f"{dp}{a}v_proj.weight"] = x.reader(S(f"{sp}{a}v_proj.weight"), (kv_rows, d))
        out[f"{dp}{a}o_proj.weight"] = x.writer(
            None if new else S(f"{sp}{a}o_proj.weight"), (d, q_rows)
        )

        router = torch.zeros(dst_cfg.num_experts, d)
        src_router = S(f"{sp}mlp.router.weight")
        seen: Dict[int, int] = {}
        for slot, e in enumerate(slots):
            ep = f"{dp}mlp.experts.{slot}."
            if e is None:
                # Fresh expert: router logit 0 on the old dims, output 0.
                router[slot, src_cfg.d_model:] = x.randn(d - src_cfg.d_model, router_std)
                out[f"{ep}gate_proj.weight"] = x.randn((ff, d), 0.02)
                out[f"{ep}up_proj.weight"] = x.randn((ff, d), 0.02)
                out[f"{ep}down_proj.weight"] = torch.zeros(d, ff)
                continue

            replica = seen.get(e, 0)
            seen[e] = replica + 1
            tweak = x.jitter if replica else (lambda t: t)
            sep = f"{sp}mlp.experts.{e}."
            router[slot] = x.reader(tweak(src_router[e]), (d,), router_std)
            out[f"{ep}gate_proj.weight"] = x.reader(tweak(S(f"{sep}gate_proj.weight")), (ff, d))
            out[f"{ep}up_proj.weight"] = x.reader(tweak(S(f"{sep}up_proj.weight")), (ff, d))
            out[f"{ep}down_proj.weight"] = x.writer(
                None if new else tweak(S(f"{sep}down_proj.weight")), (d, ff)
            )
        out[f"{dp}mlp.router.weight"] = router

        src_sh = int(getattr(src_cfg, "shared_expert_intermediate_size", 0) or 0)
        dst_sh = int(getattr(dst_cfg, "shared_expert_intermediate_size", 0) or 0)
        if dst_sh > 0:
            if src_sh > 0 and f"{sp}mlp.shared_expert.gate_proj.weight" in sd:
                out[f"{dp}mlp.shared_expert.gate_proj.weight"] = x.reader(
                    S(f"{sp}mlp.shared_expert.gate_proj.weight"), (dst_sh, d)
                )
                out[f"{dp}mlp.shared_expert.up_proj.weight"] = x.reader(
                    S(f"{sp}mlp.shared_expert.up_proj.weight"), (dst_sh, d)
                )
                out[f"{dp}mlp.shared_expert.down_proj.weight"] = x.writer(
                    None if new else S(f"{sp}mlp.shared_expert.down_proj.weight"),
                    (d, dst_sh),
                )
                out[f"{dp}mlp.shared_expert_gate.weight"] = x.reader(
                    S(f"{sp}mlp.shared_expert_gate.weight"), (1, d), router_std
                )
            else:
                # Stage 1 function-preserving shared expert: fresh trainable
                # gate/up readers and sigmoid gate (~0.5), zero down_proj writer
                # so initial forward contribution is identically zero while
                # gradients flow into down_proj on the very first step.
                out[f"{dp}mlp.shared_expert.gate_proj.weight"] = x.randn((dst_sh, d), 0.02)
                out[f"{dp}mlp.shared_expert.up_proj.weight"] = x.randn((dst_sh, d), 0.02)
                out[f"{dp}mlp.shared_expert.down_proj.weight"] = torch.zeros(d, dst_sh)
                out[f"{dp}mlp.shared_expert_gate.weight"] = x.randn((1, d), router_std)

    _check_against_model(out, dst_cfg)
    return out


def _strip(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if key.startswith(prefix):
                key, changed = key[len(prefix):], True
    return key


def _check_against_model(sd: StateDict, cfg) -> None:
    with torch.device("meta"):
        ref = DizelLM(cfg).state_dict()
    missing = sorted(set(ref) - set(sd))
    unexpected = sorted(set(sd) - set(ref))
    wrong = [
        f"{k}: {tuple(sd[k].shape)} != {tuple(ref[k].shape)}"
        for k in ref
        if k in sd and tuple(sd[k].shape) != tuple(ref[k].shape)
    ]
    if missing or unexpected or wrong:
        raise RuntimeError(
            "Expanded state does not match DizelLM:\n"
            f"  missing: {missing[:6]}\n  unexpected: {unexpected[:6]}\n  shape: {wrong[:6]}"
        )


# ---------------------------------------------------------------------------
# Models and verification
# ---------------------------------------------------------------------------
def build_model(cfg, sd: StateDict) -> DizelLM:
    """Wrap ``sd`` in a model without allocating a second copy of it."""
    with torch.device("meta"):
        model = DizelLM(cfg)
    model.load_state_dict(sd, strict=True, assign=True)
    if cfg.weight_tying:
        model.lm_head.weight = model.transformer["tok_emb"].weight
    # RoPE tables are non-persistent buffers, so they are still on meta.
    base = getattr(cfg, "rope_theta", 10000.0)
    for module in model.modules():
        if isinstance(module, GQAAttention):
            module.rope = RotaryPositionalEmbedding(
                module.head_dim, cfg.context_length * 2, base
            )
    return model.eval()


def load_windows(data_dir: str, count: int, length: int, seed: int) -> torch.Tensor:
    shards = sorted(glob.glob(os.path.join(data_dir, "*.bin")))
    if not shards:
        raise FileNotFoundError(f"No .bin token shards in {data_dir}")
    tokens = np.memmap(shards[0], dtype=np.uint32, mode="r")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(tokens) - length - 1, size=count)
    return torch.from_numpy(
        np.stack([np.asarray(tokens[s : s + length + 1], dtype=np.int64) for s in starts])
    )


@torch.no_grad()
def mean_loss(model: DizelLM, windows: torch.Tensor) -> float:
    losses = [model(w[None, :-1], w[None, 1:])[1].item() for w in windows]
    return float(sum(losses) / len(losses))


def _resolve_bytes_per_token(data_dir: str, windows: torch.Tensor) -> float:
    """Resolve corpus bytes/token for BPB from manifest.json or local tokenizer."""
    candidates = [
        os.path.join(data_dir, "manifest.json"),
        os.path.join(os.path.dirname(os.path.abspath(data_dir)), "manifest.json"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                tb = float(meta.get("text_bytes", 0) or 0)
                tt = float(meta.get("total_tokens", 0) or 0)
                if tb > 0 and tt > 0:
                    return tb / tt
            except Exception:
                pass
    tok_json = os.path.join(ROOT, "tokenizer", "qwen2.5", "tokenizer.json")
    if os.path.isfile(tok_json):
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(tok_json)
            total_bytes = 0
            total_tokens = 0
            for w in windows:
                ids = w[1:].tolist()
                total_bytes += len(tok.decode(ids).encode("utf-8"))
                total_tokens += len(ids)
            if total_bytes > 0 and total_tokens > 0:
                return total_bytes / total_tokens
        except Exception:
            pass
    return 4.0


@torch.no_grad()
def evaluate_branch(
    model: DizelLM,
    windows: torch.Tensor,
    *,
    bytes_per_token: float,
    ref_logits: Optional[List[torch.Tensor]] = None,
    baseline_logits: Optional[List[torch.Tensor]] = None,
    collect_logits: bool = False,
) -> Tuple[Dict[str, Any], Optional[List[torch.Tensor]]]:
    """Evaluate loss, BPB, perplexity, logit similarity, KL, and router health."""
    losses: List[float] = []
    entropies: List[float] = []
    topk_masses: List[float] = []
    expert_counts_acc: Optional[torch.Tensor] = None
    cos_src: List[float] = []
    kl_src: List[float] = []
    cos_base: List[float] = []
    kl_base: List[float] = []
    saved_logits: Optional[List[torch.Tensor]] = [] if collect_logits else None

    for idx, w in enumerate(windows):
        logits, ce_loss, aux = model(w[None, :-1], w[None, 1:], return_aux=True)
        losses.append(float(ce_loss.item()))
        entropies.append(float(aux["router_entropy"].float().mean().item()))
        topk_masses.append(float(aux["topk_mass_mean"].float().mean().item()))
        counts = aux["expert_counts"].detach().float().sum(dim=0)
        expert_counts_acc = counts if expert_counts_acc is None else expert_counts_acc + counts

        flat = logits[0].detach().float()
        if saved_logits is not None:
            saved_logits.append(flat.clone())

        if ref_logits is not None:
            r = ref_logits[idx]
            cos_src.append(float(F.cosine_similarity(r, flat, dim=-1).mean().item()))
            log_p = F.log_softmax(r, dim=-1)
            log_q = F.log_softmax(flat, dim=-1)
            kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()
            kl_src.append(max(0.0, float(kl)))

        if baseline_logits is not None:
            b = baseline_logits[idx]
            cos_base.append(float(F.cosine_similarity(b, flat, dim=-1).mean().item()))
            log_p = F.log_softmax(b, dim=-1)
            log_q = F.log_softmax(flat, dim=-1)
            kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()
            kl_base.append(max(0.0, float(kl)))

    val_loss = float(sum(losses) / max(len(losses), 1))
    bpb = val_loss / math.log(2.0) / max(bytes_per_token, 1e-9)
    ppl = math.exp(min(val_loss, 30.0))
    shares = (
        (expert_counts_acc / expert_counts_acc.sum().clamp_min(1.0)).tolist()
        if expert_counts_acc is not None
        else []
    )
    metrics: Dict[str, Any] = {
        "val_loss": val_loss,
        "bpb": bpb,
        "ppl": ppl,
        "router_entropy": float(sum(entropies) / max(len(entropies), 1)),
        "topk_mass_mean": float(sum(topk_masses) / max(len(topk_masses), 1)),
        "expert_min_share": min(shares) if shares else 0.0,
        "expert_max_share": max(shares) if shares else 0.0,
        "expert_shares": shares,
        "cos_vs_src": (float(sum(cos_src) / len(cos_src)) if cos_src else 1.0),
        "kl_vs_src": (float(sum(kl_src) / len(kl_src)) if kl_src else 0.0),
        "cos_vs_branch_a": (float(sum(cos_base) / len(cos_base)) if cos_base else None),
        "kl_vs_branch_a": (float(sum(kl_base) / len(kl_base)) if kl_base else None),
    }
    return metrics, saved_logits


def evaluate_migration_branches(
    src_sd: StateDict,
    src_cfg,
    dst_base_cfg,
    windows: torch.Tensor,
    *,
    shared_expert_size: int,
    extra_experts: str = "copy",
    noise: float = 0.01,
    seed: int = 0,
    bytes_per_token: float = 4.0,
    gradual_alphas: Tuple[float, ...] = (0.25, 0.50, 0.75),
) -> List[Dict[str, Any]]:
    """Run the 4-branch A/B/C/D Qwen2-MoE migration diagnostic on identical windows.

    Branches:
      * Source : original checkpoint (e.g. 435M Preview M1)
      * A      : expanded, no shared expert, normalized routing (alpha=0.0)
      * B      : expanded, zero-init shared expert, normalized routing (alpha=0.0)
      * C      : expanded, zero-init shared expert, unnormalized routing (alpha=1.0)
      * D(a)   : expanded, zero-init shared expert, gradual transition alpha in (0, 1)
    """
    results: List[Dict[str, Any]] = []

    # Reference: Source checkpoint
    src_clean = {_strip(k): v.float() for k, v in src_sd.items()}
    src_model = build_model(src_cfg, src_clean)
    src_metrics, src_logits = evaluate_branch(
        src_model, windows, bytes_per_token=bytes_per_token, collect_logits=True
    )
    del src_model, src_clean
    gc.collect()
    results.append({"branch": "Source", "shared": "No", "routing": "Normalized (src)", **src_metrics})

    # Branch A: Expanded, no shared expert, normalized routing
    cfg_a = dataclasses.replace(
        dst_base_cfg,
        shared_expert_intermediate_size=0,
        norm_topk_prob=True,
        routing_unnorm_alpha=0.0,
    )
    sd_a = expand_state_dict(
        src_sd, src_cfg, cfg_a, extra_experts=extra_experts, noise=noise, seed=seed
    )
    model_a = build_model(cfg_a, sd_a)
    metrics_a, logits_a = evaluate_branch(
        model_a,
        windows,
        bytes_per_token=bytes_per_token,
        ref_logits=src_logits,
        collect_logits=True,
    )
    metrics_a["cos_vs_branch_a"] = 1.0
    metrics_a["kl_vs_branch_a"] = 0.0
    del model_a, sd_a
    gc.collect()
    results.append({"branch": "A", "shared": "No", "routing": "Normalized (a=0.00)", **metrics_a})

    # Shared-expert branches B, D(alpha), C reuse the exact same expanded weights.
    cfg_sh = dataclasses.replace(
        dst_base_cfg,
        shared_expert_intermediate_size=int(shared_expert_size),
        norm_topk_prob=True,
        routing_unnorm_alpha=0.0,
    )
    sd_sh = expand_state_dict(
        src_sd, src_cfg, cfg_sh, extra_experts=extra_experts, noise=noise, seed=seed
    )
    model_sh = build_model(cfg_sh, sd_sh)

    # Branch B: Zero-init shared expert, normalized routing (alpha=0.0)
    model_sh.set_routing_alpha(0.0)
    metrics_b, _ = evaluate_branch(
        model_sh,
        windows,
        bytes_per_token=bytes_per_token,
        ref_logits=src_logits,
        baseline_logits=logits_a,
    )
    results.append(
        {"branch": "B", "shared": f"Zero-init ({shared_expert_size})", "routing": "Normalized (a=0.00)", **metrics_b}
    )

    # Branch D: Gradual transition snapshots alpha in (0, 1)
    for alpha in gradual_alphas:
        model_sh.set_routing_alpha(float(alpha))
        metrics_d, _ = evaluate_branch(
            model_sh,
            windows,
            bytes_per_token=bytes_per_token,
            ref_logits=src_logits,
            baseline_logits=logits_a,
        )
        results.append(
            {
                "branch": f"D(a={alpha:.2f})",
                "shared": f"Zero-init ({shared_expert_size})",
                "routing": f"Gradual (a={alpha:.2f})",
                **metrics_d,
            }
        )

    # Branch C: Zero-init shared expert, unnormalized Qwen2-MoE routing (alpha=1.0)
    model_sh.set_routing_alpha(1.0)
    metrics_c, _ = evaluate_branch(
        model_sh,
        windows,
        bytes_per_token=bytes_per_token,
        ref_logits=src_logits,
        baseline_logits=logits_a,
    )
    results.append(
        {"branch": "C", "shared": f"Zero-init ({shared_expert_size})", "routing": "Unnormalized (a=1.00)", **metrics_c}
    )

    del model_sh, sd_sh, src_logits, logits_a
    gc.collect()
    return results


def print_branch_table(results: List[Dict[str, Any]]) -> None:
    print(
        f"\n{'Branch':<10} {'Loss':>7} {'BPB':>7} {'PPL':>7} "
        f"{'cos(src)':>9} {'KL(src)':>9} {'cos(A)':>9} {'KL(A)':>9} "
        f"{'H(r)':>6} {'S_topk':>6} {'Exp min/max':>13}"
    )
    print("-" * 102)
    for r in results:
        ca = f"{r['cos_vs_branch_a']:.6f}" if r.get("cos_vs_branch_a") is not None else "    -    "
        ka = f"{r['kl_vs_branch_a']:.6f}" if r.get("kl_vs_branch_a") is not None else "    -    "
        util = f"{r['expert_min_share']:.3f}/{r['expert_max_share']:.3f}"
        print(
            f"{r['branch']:<10} {r['val_loss']:>7.4f} {r['bpb']:>7.4f} {r['ppl']:>7.2f} "
            f"{r['cos_vs_src']:>9.6f} {r['kl_vs_src']:>9.6f} {ca:>9} {ka:>9} "
            f"{r['router_entropy']:>6.3f} {r['topk_mass_mean']:>6.3f} {util:>13}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def count(cfg) -> str:
    return f"{cfg.param_estimate() / 1e6:,.1f}M total / {cfg.active_param_estimate() / 1e6:,.1f}M active"


def describe(cfg) -> str:
    base = (
        f"d={cfg.d_model} L={cfg.n_layers} H={cfg.n_heads}/{cfg.kv_heads} "
        f"hd={cfg.head_dim} ff={cfg.intermediate_size} "
        f"E={cfg.num_experts} top-{cfg.top_k}"
    )
    sh = int(getattr(cfg, "shared_expert_intermediate_size", 0) or 0)
    if sh > 0:
        base += f" +sh={sh}"
    norm = bool(getattr(cfg, "norm_topk_prob", True))
    alpha = float(getattr(cfg, "routing_unnorm_alpha", 0.0 if norm else 1.0))
    if not norm or alpha > 0.0:
        base += f" alpha={1.0 if not norm else alpha:.2f}"
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--source", required=True, help="v1.6 checkpoint to grow")
    parser.add_argument("--output", default=None, help="where to write the expanded checkpoint")
    parser.add_argument("--extra-experts", choices=("copy", "fresh"), default="copy",
                        help="slots beyond whole replicas: copy old experts, or start fresh")
    parser.add_argument("--noise", type=float, default=0.01,
                        help="relative noise on expert replicas (0 = exact copies)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--qwen2moe",
        action="store_true",
        help="Stage 1 function-preserving Qwen2-MoE expansion (adds zero-init gated shared expert, keeps alpha=0.0 normalized routing)",
    )
    parser.add_argument(
        "--shared-expert-size",
        type=int,
        default=None,
        help="gated shared expert intermediate size (0 disables; --qwen2moe defaults to 1792)",
    )
    parser.add_argument(
        "--routing-alpha",
        type=float,
        default=0.0,
        help="initial routing unnormalization alpha in [0, 1] (0.0=normalized Stage 1, 1.0=unnormalized Qwen2-MoE)",
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=None,
        help="override checkpoint step (default: preserve source step, e.g. 45,777)",
    )
    parser.add_argument(
        "--tokens-per-step",
        type=int,
        default=65536,
        help="used to compute tokens_seen when --start-step overrides source step",
    )
    parser.add_argument("--verify", type=int, default=0, metavar="N",
                        help="compare source/expanded loss on N validation windows")
    parser.add_argument(
        "--eval-branches",
        type=int,
        default=0,
        metavar="N",
        help="run 4-branch (A/B/C/D) Qwen2-MoE migration diagnostic on N validation windows",
    )
    parser.add_argument("--verify-length", type=int, default=512)
    parser.add_argument("--data", default=os.path.join(ROOT, "upload", "v1.6", "data", "val"),
                        help="directory of uint32 token shards for --verify / --eval-branches")
    parser.add_argument("--report-json", default=None, help="optional path to write --eval-branches JSON report")
    parser.add_argument("--dry-run", action="store_true", help="expand and verify, but do not save")
    args = parser.parse_args()

    if not args.dry_run and not args.eval_branches and not args.output:
        parser.error("--output is required unless --dry-run or --eval-branches is specified")

    from training.pretrain_v16 import FORMAT_VERSION, save_checkpoint_v16

    ckpt = torch.load(args.source, map_location="cpu", mmap=True, weights_only=False)
    if ckpt.get("_format_version") != FORMAT_VERSION:
        raise SystemExit(f"{args.source} is not a Dizel {FORMAT_VERSION} checkpoint.")
    src_cfg = ckpt["model_cfg"]

    base_bundle = DIZEL_16_FLASH_QWEN2MOE_CONFIG if args.qwen2moe else DIZEL_16_FLASH_CONFIG
    dst_cfg = copy.deepcopy(base_bundle.model)
    if args.shared_expert_size is not None:
        dst_cfg.shared_expert_intermediate_size = int(args.shared_expert_size)
    alpha = min(max(float(args.routing_alpha), 0.0), 1.0)
    dst_cfg.routing_unnorm_alpha = alpha
    dst_cfg.norm_topk_prob = alpha < 1.0

    src_meta = {
        "step": int(ckpt.get("step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "val_loss": ckpt.get("val_loss"),
        "tokenizer_name": ckpt.get("tokenizer_name"),
        "tokenizer_hash": ckpt.get("tokenizer_hash"),
        "vocab_size": int(ckpt.get("vocab_size", dst_cfg.vocab_size)),
    }

    print(f"source  {describe(src_cfg)}  ({count(src_cfg)})", flush=True)
    print(f"target  {describe(dst_cfg)}  ({count(dst_cfg)})", flush=True)
    print(f"source step {src_meta['step']:,}, tokens {src_meta['tokens_seen']:,}, "
          f"val_loss {src_meta['val_loss']}", flush=True)

    if args.eval_branches:
        sh_eval = int(dst_cfg.shared_expert_intermediate_size or dst_cfg.intermediate_size)
        windows = load_windows(args.data, args.eval_branches, args.verify_length, args.seed)
        bpt = _resolve_bytes_per_token(args.data, windows)
        print(
            f"\nEvaluating 4 migration branches on {args.eval_branches} x {args.verify_length} "
            f"val tokens (bytes/token={bpt:.4f}, shared_ffn={sh_eval}, noise={args.noise})...",
            flush=True,
        )
        branch_results = evaluate_migration_branches(
            ckpt["model_state"],
            src_cfg,
            dst_cfg,
            windows,
            shared_expert_size=sh_eval,
            extra_experts=args.extra_experts,
            noise=args.noise,
            seed=args.seed,
            bytes_per_token=bpt,
        )
        print_branch_table(branch_results)
        if args.report_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.report_json)) or ".", exist_ok=True)
            with open(args.report_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "source": os.path.abspath(args.source),
                        "step": src_meta["step"],
                        "tokens_seen": src_meta["tokens_seen"],
                        "windows": args.eval_branches,
                        "window_length": args.verify_length,
                        "bytes_per_token": bpt,
                        "shared_expert_size": sh_eval,
                        "noise": args.noise,
                        "extra_experts": args.extra_experts,
                        "branches": branch_results,
                    },
                    f,
                    indent=2,
                )
            print(f"\nSaved 4-branch report -> {args.report_json}", flush=True)
        if not args.output or args.dry_run:
            return

    windows = None
    src_loss = None
    if args.verify:
        windows = load_windows(args.data, args.verify, args.verify_length, args.seed)
        src_model = build_model(src_cfg, {_strip(k): v.float() for k, v in ckpt["model_state"].items()})
        src_loss = mean_loss(src_model, windows)
        del src_model
        gc.collect()

    t_exp = time.time()
    sd = expand_state_dict(
        ckpt["model_state"], src_cfg, dst_cfg,
        extra_experts=args.extra_experts, noise=args.noise, seed=args.seed,
    )
    del ckpt
    gc.collect()
    print(f"expanded in {time.time() - t_exp:.1f}s "
          f"({sum(v.numel() for k, v in sd.items() if k != 'lm_head.weight') / 1e6:,.1f}M parameters)",
          flush=True)

    if windows is not None and src_loss is not None:
        dst_model = build_model(dst_cfg, sd)
        dst_loss = mean_loss(dst_model, windows)
        del dst_model
        print(f"verify  {args.verify} x {args.verify_length} tokens: "
              f"source loss {src_loss:.4f}, expanded loss {dst_loss:.4f} "
              f"(delta {dst_loss - src_loss:+.4f})", flush=True)

    if args.dry_run or not args.output:
        return

    class _State:
        def state_dict(self):
            return sd

    class _TokMeta:
        model_name = src_meta["tokenizer_name"]

        def fingerprint(self):
            return src_meta["tokenizer_hash"]

        def __len__(self):
            return src_meta["vocab_size"]

    out_step = src_meta["step"] if args.start_step is None else int(args.start_step)
    out_tokens = (
        src_meta["tokens_seen"]
        if args.start_step is None
        else int(out_step) * int(args.tokens_per_step)
    )

    cfg = dataclasses.replace(base_bundle, model=dst_cfg)
    save_checkpoint_v16(
        _State(), None, None, step=out_step, tokens_seen=out_tokens, val_loss=None, cfg=cfg,
        path=args.output,
        tokenizer=_TokMeta() if src_meta["tokenizer_hash"] else None,
        extra_meta={
            "base_checkpoint": os.path.abspath(args.source),
            "expanded_from": {
                "arch": describe(src_cfg),
                "step": src_meta["step"],
                "tokens_seen": src_meta["tokens_seen"],
                "val_loss": src_meta["val_loss"],
                "extra_experts": args.extra_experts,
                "noise": args.noise,
                "seed": args.seed,
                "shared_expert_intermediate_size": int(dst_cfg.shared_expert_intermediate_size),
                "norm_topk_prob": bool(dst_cfg.norm_topk_prob),
                "routing_unnorm_alpha": float(dst_cfg.routing_unnorm_alpha),
            },
        },
    )


if __name__ == "__main__":
    main()
