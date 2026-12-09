"""
model/architecture.py — Dizel causal Transformer (v1.5, Qwen-style).

Architecture highlights (v1.5)
-----------------------------
* Grouped Query Attention (GQA) — reduces KV cache vs MHA
* Rotary Positional Embeddings (RoPE) — applied to Q and K in attention
* SwiGLU activation in feed-forward (gated SiLU, 3-projection)
* Pre-RMSNorm (applied before attention/MLP, not after)
* Weight tying between token embedding and LM head
* No biases by default
* Dropout for overfitting mitigation

Backward-compatible: accepts both ModelConfig (v1.2) and ModelConfigV15 (v1.5)
at init time. Detects GQA via hasattr(cfg, 'kv_heads').
"""

import inspect
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ModelConfig, ModelConfigV15
from model.rope import RotaryPositionalEmbedding
from model.moe import MoEFFN, moe_aux_losses, router_stats

_SAFE_GLOBALS = [ModelConfig, ModelConfigV15]
try:
    from configs.v16_flash import ModelConfigV16Flash
except ImportError:
    pass
else:
    _SAFE_GLOBALS.append(ModelConfigV16Flash)

torch.serialization.add_safe_globals(_SAFE_GLOBALS)

# SDPA feature detection.  ``enable_gqa`` landed in PyTorch 2.5 and lets the
# flash/efficient kernels consume GQA heads directly instead of materialising
# a repeated K/V tensor.
def _sdpa_supports_gqa() -> bool:
    # ``inspect.signature`` fails on some built-in torch wheels, so prefer the
    # version gate (enable_gqa landed in PyTorch 2.5) and use the signature
    # only as a secondary check.
    try:
        parts = torch.__version__.split("+")[0].split(".")
        if (int(parts[0]), int(parts[1])) >= (2, 5):
            return True
    except (ValueError, IndexError):
        pass
    try:
        params = inspect.signature(F.scaled_dot_product_attention).parameters
        return "enable_gqa" in params
    except (TypeError, ValueError):
        return False


_SDPA_SUPPORTS_GQA = _sdpa_supports_gqa()

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover - older PyTorch
    SDPBackend = None
    sdpa_kernel = None

# ``torch.backends.cuda.is_flash_attention_available()`` reports how the wheel
# was built, not whether the kernel runs on this GPU.  Wheels exist that answer
# False on an A100 where flash works, and others that answer True and then fail
# at runtime.  Run one tiny flash call per (device, dtype) and cache the answer.
_FLASH_PROBE: dict = {}


def _flash_probe(device: torch.device, dtype: torch.dtype) -> bool:
    if sdpa_kernel is None or dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        device = torch.device("cuda", index)
    except (RuntimeError, AssertionError):
        return False
    key = (int(index), dtype)
    cached = _FLASH_PROBE.get(key)
    if cached is not None:
        return cached
    ok = False
    try:
        if torch.cuda.get_device_capability(index)[0] >= 8:
            probe = torch.zeros(1, 4, 64, 32, device=device, dtype=dtype)
            with warnings.catch_warnings():
                # A failed backend selection warns several times before it
                # raises; the exception is the signal we care about.
                warnings.simplefilter("ignore")
                with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    F.scaled_dot_product_attention(
                        probe, probe, probe, is_causal=True
                    )
            ok = True
    except Exception:
        ok = False
    _FLASH_PROBE[key] = ok
    return ok


def _flash_attention_available(tensor: torch.Tensor) -> bool:
    """True when the flash SDPA kernel can consume this tensor."""
    if not tensor.is_cuda:
        return False
    return _flash_probe(tensor.device, tensor.dtype)


def _flash_blocker(tensor: torch.Tensor) -> str:
    """Why flash cannot be used for this tensor ('' if it can)."""
    if not tensor.is_cuda:
        return "the model is not on CUDA"
    if tensor.dtype not in (torch.float16, torch.bfloat16):
        name = str(tensor.dtype).replace("torch.", "")
        return f"activations are {name}, not fp16/bf16 (turn autocast on)"
    try:
        major, minor = torch.cuda.get_device_capability(tensor.device.index)
    except Exception:
        return "the CUDA device capability is unknown"
    if major < 8:
        return f"flash needs an Ampere+ GPU and this is sm{major}{minor}"
    return "this PyTorch wheel has no working flash kernel for this GPU/dtype"


def describe_attention(cfg, device) -> str:
    """Human-readable attention-kernel summary for training startup logs."""
    impl = str(getattr(cfg, "attn_implementation", "auto")).lower()
    if device.type != "cuda":
        return f"{impl} (SDPA; CPU uses the math backend)"
    try:
        major, minor = torch.cuda.get_device_capability(device.index)
    except Exception:
        return f"{impl} (SDPA; unknown CUDA capability)"
    gqa = "native-GQA" if _SDPA_SUPPORTS_GQA else "repeated-KV"
    if impl == "math":
        return f"math (SDPA math backend on sm{major}{minor}; {gqa})"
    if sdpa_kernel is None:
        return f"{impl} (SDPA; this PyTorch has no backend selector)"
    dtypes = [
        name
        for name, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16))
        if _flash_probe(device, dtype)
    ]
    flash = f"available ({', '.join(dtypes)})" if dtypes else "unavailable"
    return f"{impl} (SDPA; flash {flash} on sm{major}{minor}; {gqa})"


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight).to(input_dtype)

    def extra_repr(self):
        return f"dim={self.weight.shape[0]}, eps={self.eps}"


# ---------------------------------------------------------------------------
# Grouped Query Attention
# ---------------------------------------------------------------------------
class GQAAttention(nn.Module):
    """
    Grouped Query Attention with RoPE.
    Falls back to MHA when kv_heads == n_heads.

    Uses PyTorch's scaled_dot_product_attention.  On Ampere+ GPUs in
    fp16/bf16 this dispatches to FlashAttention automatically; set
    ``cfg.attn_implementation = "flash"`` to require it.  ``enable_gqa``
    keeps K/V at ``kv_heads`` so flash does not read a repeated tensor.
    """

    _flash_warned = False

    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.d_model
        n_heads = cfg.n_heads
        kv_heads = getattr(cfg, 'kv_heads', n_heads)
        head_dim = getattr(cfg, 'head_dim', d_model // n_heads)
        bias = cfg.bias
        dropout = cfg.dropout
        rope_base = getattr(cfg, 'rope_theta', getattr(cfg, 'rope_base', 10000.0))

        self.n_heads = n_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.n_groups = n_heads // kv_heads if kv_heads > 0 else 1
        self.attn_implementation = str(
            getattr(cfg, "attn_implementation", "auto")
        ).lower()
        if self.attn_implementation not in ("auto", "flash", "math"):
            raise ValueError(
                "attn_implementation must be 'auto', 'flash', or 'math', "
                f"got {self.attn_implementation!r}"
            )

        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=bias)

        self.rope = RotaryPositionalEmbedding(
            dim=head_dim,
            max_seq_len=cfg.context_length * 2,
            base=rope_base,
        )

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k, seq_len=T)

        # FlashAttention-2 can read grouped K/V heads directly.  Keep the
        # explicit repeat only for backends/PyTorch versions without it.
        use_gqa = (
            self.kv_heads != self.n_heads
            and _SDPA_SUPPORTS_GQA
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
            and self.attn_implementation != "math"
        )
        if self.kv_heads != self.n_heads and not use_gqa:
            k = k.repeat_interleave(self.n_groups, dim=1)
            v = v.repeat_interleave(self.n_groups, dim=1)

        sdpa_kwargs = {
            "attn_mask": None,
            "dropout_p": self.attn_drop.p if self.training else 0.0,
            "is_causal": True,
        }
        if use_gqa:
            sdpa_kwargs["enable_gqa"] = True

        if self.attn_implementation == "flash" and _flash_attention_available(q):
            try:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    y = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
            except RuntimeError:
                # A wheel can advertise sm80+ yet lack the flash kernels.
                if not GQAAttention._flash_warned:
                    print(
                        "  [model] FlashAttention kernel unavailable at "
                        "runtime; falling back to default SDPA"
                    )
                    GQAAttention._flash_warned = True
                y = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
        elif (
            self.attn_implementation == "math"
            and sdpa_kernel is not None
            and q.is_cuda
        ):
            with sdpa_kernel(SDPBackend.MATH):
                y = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
        else:
            if (
                self.attn_implementation == "flash"
                and q.is_cuda
                and not GQAAttention._flash_warned
            ):
                print(
                    "  [model] attn_implementation='flash' fell back to "
                    f"default SDPA: {_flash_blocker(q)}"
                )
                GQAAttention._flash_warned = True
            y = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.o_proj(y))


# ---------------------------------------------------------------------------
# SwiGLU MLP
# ---------------------------------------------------------------------------
class SwiGLUMLP(nn.Module):
    """
    Gated SiLU feed-forward: down(silu(gate(x)) * up(x)).
    """

    def __init__(self, cfg, intermediate_size=None):
        super().__init__()
        d_model = cfg.d_model
        if intermediate_size is not None:
            intermediate = int(intermediate_size)
        else:
            intermediate = getattr(cfg, 'intermediate_size', None) or int(d_model * cfg.ffn_mult)
        bias = cfg.bias

        self.gate_proj = nn.Linear(d_model, intermediate, bias=bias)
        self.up_proj = nn.Linear(d_model, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, d_model, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Decoder Layer
# ---------------------------------------------------------------------------
class DecoderLayer(nn.Module):
    """
    Pre-RMSNorm decoder layer: x + Attn(RMSNorm(x)), x + FFN(RMSNorm(x)).

    The FFN is a dropless top-k MoE block when ``cfg.num_experts > 1``;
    otherwise the dense SwiGLU MLP is used unchanged.
    """

    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.d_model
        eps = getattr(cfg, 'norm_eps', 1e-6)

        self.input_norm = RMSNorm(d_model, eps)
        self.attn = GQAAttention(cfg)
        self.post_attn_norm = RMSNorm(d_model, eps)
        if int(getattr(cfg, "num_experts", 1)) > 1:
            self.mlp = MoEFFN(cfg)
        else:
            self.mlp = SwiGLUMLP(cfg)

    def forward(self, x, return_router_logits=False):
        x = x + self.attn(self.input_norm(x))
        if return_router_logits and isinstance(self.mlp, MoEFFN):
            mlp_out, router_logits = self.mlp(
                self.post_attn_norm(x), return_router_logits=True
            )
            return x + mlp_out, router_logits
        x = x + self.mlp(self.post_attn_norm(x))
        if return_router_logits:
            return x, None
        return x


# ---------------------------------------------------------------------------
# Dizel Language Model
# ---------------------------------------------------------------------------
class DizelLM(nn.Module):
    """
    Dizel: A causal language model (v1.5, Qwen-style architecture).

    Detects config type at init:
      - hasattr(cfg, 'kv_heads')  → v1.5 (GQA, SwiGLU, RMSNorm)
      - no kv_heads               → v1.2 (treated as GQA with kv_heads=n_heads)

    Forward pass
    ------------
    input:  idx   (B, T)   — integer token ids
    output: logits (B, T, vocab_size)
             loss  (scalar, optional)  — cross-entropy NLL

    With ``chunked_loss=N`` and targets supplied, the head runs in token
    chunks and never materialises the full logits tensor, so the first
    output is ``None``.  Callers that need logits must leave it at 0.

    Generation
    ----------
    Use DizelLM.generate() for autoregressive sampling.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict({
            "tok_emb": nn.Embedding(cfg.vocab_size, cfg.d_model),
            "emb_drop": nn.Dropout(cfg.dropout),
            "blocks": nn.ModuleList([
                DecoderLayer(cfg) for _ in range(cfg.n_layers)
            ]),
            "ln_f": RMSNorm(cfg.d_model, getattr(cfg, 'norm_eps', 1e-6)),
        })

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.weight_tying:
            self.lm_head.weight = self.transformer["tok_emb"].weight

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(
                    param, mean=0.0,
                    std=0.02 / math.sqrt(2 * cfg.n_layers)
                )

    # ------------------------------------------------------------------
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if getattr(module, "_skip_weight_init", False):
                # MoE routers are initialized from cfg.router_init_std.
                return
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    # ------------------------------------------------------------------
    @staticmethod
    def _cross_entropy(logits, targets, loss_mask=None):
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-1,
            reduction="none",
        )

        if loss_mask is not None:
            mask = loss_mask.view(-1).float()
            loss = (loss * mask).sum() / (mask.sum() + 1e-8)
        else:
            loss = loss.mean()

        return loss

    # ------------------------------------------------------------------
    @staticmethod
    def _chunked_cross_entropy(head, hidden, targets, loss_mask=None, chunk=4096):
        """Cross-entropy without materialising the full ``(B*T, V)`` logits.

        A 151k-token vocabulary makes the LM head the largest allocation in
        the step: at 16 x 2,048 tokens the logits tensor is ~10 GB, its
        gradient another ~10 GB, and ``log_softmax`` a third copy.  Chunking
        the head over tokens caps each of those at ``chunk x V``.  The
        per-chunk head output is recomputed during backward instead of being
        retained, so peak memory is one chunk rather than the whole batch.

        Returns exactly the same loss as ``_cross_entropy``: an unweighted
        mean over all ``B*T`` positions (``ignore_index`` positions count as
        zero but still divide), or a ``loss_mask``-weighted sum divided by
        the mask total.
        """
        chunk = int(chunk)
        _, _, width = hidden.shape
        flat_hidden = hidden.reshape(-1, width)
        flat_targets = targets.reshape(-1)
        flat_mask = None
        if loss_mask is not None:
            flat_mask = loss_mask.reshape(-1).float()
        total_tokens = flat_targets.numel()

        denom = (
            float(total_tokens)
            if flat_mask is None
            else float(flat_mask.sum()) + 1e-8
        )

        def _segment(h, t, m):
            per_token = F.cross_entropy(
                head(h),
                t,
                ignore_index=-1,
                reduction="none",
            ).float()
            if m is not None:
                per_token = per_token * m
            return per_token.sum()

        total = None
        for start in range(0, total_tokens, chunk):
            stop = min(start + chunk, total_tokens)
            h = flat_hidden[start:stop]
            t = flat_targets[start:stop]
            m = None if flat_mask is None else flat_mask[start:stop]

            if stop - start == total_tokens:
                # One chunk covers the batch: checkpointing would only add a
                # recompute.  Still no full-batch logits beyond this slice.
                segment = _segment(h, t, m)
            else:
                segment = checkpoint(
                    _segment, h, t, m, use_reentrant=False
                )
            total = segment if total is None else total + segment

        return total / denom

    # ------------------------------------------------------------------
    def forward(
        self,
        idx,
        targets=None,
        loss_mask=None,
        return_aux=False,
        attention_mask=None,
        chunked_loss=0,
    ):
        B, T = idx.shape
        assert T <= self.cfg.context_length, \
            f"Input length {T} exceeds context_length {self.cfg.context_length}"

        # Right padding is causally safe for the real-token loss, but router
        # aux/z losses and utilization diagnostics must ignore pad positions.
        # ``attention_mask`` is (B, T) with 1 for real tokens.
        valid_tokens = None
        if attention_mask is not None:
            if tuple(attention_mask.shape) != (B, T):
                raise ValueError(
                    "attention_mask must have shape "
                    f"{(B, T)}, got {tuple(attention_mask.shape)}"
                )
            valid_tokens = attention_mask.reshape(-1).bool()

        blocks = self.transformer["blocks"]
        moe_blocks = []
        if return_aux:
            moe_blocks = [b for b in blocks if isinstance(b.mlp, MoEFFN)]
            if not moe_blocks:
                raise RuntimeError(
                    "return_aux=True requires at least one MoE layer "
                    "(set cfg.num_experts > 1); this model is dense."
                )

        x = self.transformer["tok_emb"](idx)
        x = self.transformer["emb_drop"](x)

        router_logits_list = []
        for block in blocks:
            if return_aux:
                x, block_router_logits = block(
                    x, return_router_logits=True
                )
                if block_router_logits is not None:
                    router_logits_list.append(block_router_logits)
            else:
                x = block(x)

        x = self.transformer["ln_f"](x)

        logits = None
        ce_loss = None
        if targets is not None and int(chunked_loss or 0) > 0:
            # Training-only path: the caller does not need logits, so keep
            # peak head memory at one token chunk instead of B*T*V.
            ce_loss = self._chunked_cross_entropy(
                self.lm_head,
                x,
                targets,
                loss_mask,
                int(chunked_loss),
            )
        else:
            logits = self.lm_head(x)
            if targets is not None:
                ce_loss = self._cross_entropy(logits, targets, loss_mask)

        if not return_aux:
            return logits, ce_loss

        top_k = int(moe_blocks[0].mlp.top_k)
        if valid_tokens is not None:
            # Router logits are flattened to (B*T, num_experts).
            if int(valid_tokens.sum().item()) == 0:
                raise ValueError(
                    "attention_mask contains no real tokens; cannot compute "
                    "router auxiliary losses"
                )
            router_logits_list = [
                rl[valid_tokens] for rl in router_logits_list
            ]
        aux_loss, z_loss = moe_aux_losses(router_logits_list, top_k)
        layer_stats = [
            router_stats(rl, top_k) for rl in router_logits_list
        ]

        expert_counts = torch.stack(
            [s["expert_counts"] for s in layer_stats]
        )
        top1_counts = torch.stack([s["top1_counts"] for s in layer_stats])
        top2_counts = torch.stack([s["top2_counts"] for s in layer_stats])
        router_entropy = torch.stack(
            [s["router_entropy"] for s in layer_stats]
        )
        topk_mass_mean = torch.stack(
            [s["topk_mass_mean"] for s in layer_stats]
        )
        num_tokens = int(layer_stats[0]["num_tokens"])

        if ce_loss is None:
            total_loss = None
        else:
            total_loss = (
                ce_loss
                + float(getattr(self.cfg, "router_aux_loss_coef", 0.01)) * aux_loss
                + float(getattr(self.cfg, "router_z_loss_coef", 0.001)) * z_loss
            )

        aux = {
            "ce_loss": ce_loss,
            "aux_loss": aux_loss,
            "z_loss": z_loss,
            "total_loss": total_loss,
            "expert_counts": expert_counts,
            "top1_counts": top1_counts,
            "top2_counts": top2_counts,
            "router_entropy": router_entropy,
            "topk_mass_mean": topk_mass_mean,
            "num_tokens": num_tokens,
        }
        sh_gates = [
            b.mlp._last_shared_gate_mean
            for b in moe_blocks
            if b.mlp._last_shared_gate_mean is not None
        ]
        if sh_gates:
            aux["shared_gate_mean"] = torch.stack(sh_gates).mean()
        sh_ratios = [
            b.mlp._last_shared_out_ratio
            for b in moe_blocks
            if b.mlp._last_shared_out_ratio is not None
        ]
        if sh_ratios:
            aux["shared_out_ratio"] = torch.stack(sh_ratios).mean()

        return logits, ce_loss, aux

    # ------------------------------------------------------------------
    def set_routing_alpha(self, alpha: float) -> float:
        """Update MoE routing unnormalization factor alpha in [0, 1] across all blocks."""
        a = min(max(float(alpha), 0.0), 1.0)
        for block in self.transformer["blocks"]:
            if isinstance(block.mlp, MoEFFN):
                block.mlp.set_routing_alpha(a)
        if hasattr(self.cfg, "routing_unnorm_alpha"):
            self.cfg.routing_unnorm_alpha = a
        if hasattr(self.cfg, "norm_topk_prob"):
            self.cfg.norm_topk_prob = a < 1.0
        return a

    def get_routing_alpha(self) -> float:
        """Return effective MoE routing unnormalization alpha in [0, 1]."""
        for block in self.transformer["blocks"]:
            if isinstance(block.mlp, MoEFFN):
                return block.mlp.effective_routing_alpha()
        return 0.0

    # ------------------------------------------------------------------
    def enable_gradient_checkpointing(self):
        """
        Recompute each decoder block during backward to trade compute for
        activation memory. Idempotent: calling it twice does not wrap twice.
        """
        from torch.utils.checkpoint import checkpoint as _checkpoint

        for block in self.transformer["blocks"]:
            if getattr(block, "_gradient_checkpointing_enabled", False):
                continue
            original_forward = block.forward

            def checkpointed_forward(
                x,
                return_router_logits=False,
                _forward=original_forward,
            ):
                if not torch.is_grad_enabled():
                    return _forward(x, return_router_logits)
                return _checkpoint(
                    _forward,
                    x,
                    return_router_logits,
                    use_reentrant=False,
                )

            block.forward = checkpointed_forward
            block._gradient_checkpointing_enabled = True

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens=200,
        temperature=0.8,
        top_k=50,
        top_p=0.92,
        repetition_penalty=1.15,
        eos_id=2,
        eos_ids=None,
    ):
        self.eval()
        generated = idx

        stop_ids = set()
        if eos_ids is not None:
            stop_ids.update(eos_ids)
        else:
            stop_ids.add(eos_id)

        for _ in range(max_new_tokens):
            ctx = generated[:, -self.cfg.context_length:]

            logits, _ = self(ctx)
            logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= repetition_penalty
                    else:
                        logits[0, token_id] /= repetition_penalty

            logits = logits / max(temperature, 1e-8)

            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            if top_p < 1.0:
                probs_sorted, sorted_idx = torch.sort(
                    F.softmax(logits, dim=-1), dim=-1, descending=True
                )
                cum_probs = probs_sorted.cumsum(dim=-1)
                remove = cum_probs - probs_sorted > top_p
                probs_sorted[remove] = 0.0
                probs_sorted /= probs_sorted.sum(dim=-1, keepdim=True)
                next_token = torch.multinomial(probs_sorted, num_samples=1)
                next_token = sorted_idx.gather(-1, next_token)
            else:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)

            if next_token.item() in stop_ids:
                break

        return generated

    # ------------------------------------------------------------------
    def num_parameters(self, trainable_only=True):
        return sum(
            p.numel() for p in self.parameters()
            if (not trainable_only or p.requires_grad)
        )

    def __repr__(self):
        n = self.num_parameters()
        kv = getattr(self.cfg, 'kv_heads', self.cfg.n_heads)
        num_experts = int(getattr(self.cfg, 'num_experts', 1))
        moe = ""
        if num_experts > 1:
            moe = (
                f"experts={num_experts}/"
                f"top{getattr(self.cfg, 'top_k', 1)}, "
            )
        return (
            f"DizelLM("
            f"vocab={self.cfg.vocab_size}, "
            f"d_model={self.cfg.d_model}, "
            f"layers={self.cfg.n_layers}, "
            f"heads={self.cfg.n_heads}/kv={kv}, "
            f"{moe}"
            f"params={n/1e6:.2f}M)"
        )


# ---------------------------------------------------------------------------
# Quick sanity-check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from config import ModelConfig, ModelConfigV15

    for name, cfg_cls in [("v1.2", ModelConfig), ("v1.5", ModelConfigV15)]:
        cfg = cfg_cls()
        model = DizelLM(cfg)
        print(f"\n{model}")

        B, T = 2, 64
        idx = torch.randint(0, cfg.vocab_size, (B, T))
        targets = torch.randint(0, cfg.vocab_size, (B, T))
        logits, loss = model(idx, targets)
        print(f"  logits: {logits.shape}, loss: {loss.item():.4f}")

        prompt = torch.zeros(1, 1, dtype=torch.long)
        out = model.generate(prompt, max_new_tokens=10)
        print(f"  generated: {out.shape}")
