"""
configs/v16_flash.py — Dizel 1.6 Flash-family configuration.

This file configures the Dizel 1.6 Flash-family architecture: a 10-expert,
top-4 dropless MoE decoder with GQA, SwiGLU, RMSNorm and RoPE, trained on
the Qwen2.5 151,936-token vocabulary (~1.553B total, ~760M active).

The first Preview M1 run used a smaller 4-expert, top-2 shape (435.3M total,
293.7M active). That shape is kept as ``PREVIEW_M1_435M_ARCH`` so its
checkpoints stay documented; they load through their own pickled config and
are grown into this shape with ``scripts/expand_v16_checkpoint.py``.

The future ``Dizel 1.6 Pro`` capability tier (1B–3B parameters) is not
configured here.

Use ``DIZEL_16_FLASH_CONFIG`` (alias ``V16_FLASH_CONFIG``) as the single
source of truth. ``ModelConfigV16Flash.param_estimate()`` returns the total
parameter count and ``active_param_estimate()`` the per-token active count.
"""

from dataclasses import dataclass, field

from config import ModelConfigV15, PretrainConfigV15

__all__ = [
    "ModelConfigV16Flash",
    "TokenizerConfigV16Flash",
    "PretrainConfigV16Flash",
    "PosttrainConfigV16Flash",
    "SFTConfigV16Flash",
    "DistillConfigV16Flash",
    "DPOConfigV16Flash",
    "GRPOConfigV16Flash",
    "DizelV16FlashConfig",
    "DIZEL_16_FLASH_CONFIG",
    "DIZEL_16_FLASH_QWEN2MOE_CONFIG",
    "V16_FLASH_CONFIG",
    "PREVIEW_M1_435M_ARCH",
]

# Architecture of the first Preview M1 run (435.3M total / 293.7M active).
# ``ModelConfigV16Flash(**PREVIEW_M1_435M_ARCH)`` rebuilds it exactly.
PREVIEW_M1_435M_ARCH = {
    "d_model": 768,
    "n_layers": 20,
    "n_heads": 12,
    "kv_heads": 6,
    "head_dim": 64,
    "intermediate_size": 1536,
    "num_experts": 4,
    "top_k": 2,
}


@dataclass
class ModelConfigV16Flash(ModelConfigV15):
    """Dizel 1.6 Flash-family architecture (~1.553B total, ~760M active).

    ``head_dim`` and the 2:1 query/KV grouping match the 435M Preview M1
    shape, so its attention heads and RoPE frequencies carry over unchanged
    when a checkpoint is expanded. ``Dizel 1.6 Pro`` is not configured here.
    """

    vocab_size: int = 151936
    context_length: int = 2048
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    kv_heads: int = 8
    head_dim: int = 64
    intermediate_size: int = 1792       # per-expert SwiGLU hidden size
    norm_type: str = "rmsnorm"
    norm_eps: float = 1e-6
    use_rope: bool = True
    rope_theta: float = 10000.0
    bias: bool = False
    weight_tying: bool = True
    dropout: float = 0.0

    # Attention kernel selection for the shared SDPA path.
    #   auto  — let PyTorch pick (FlashAttention on Ampere+ in fp16/bf16)
    #   flash — force the FlashAttention SDPA backend when available
    #   math  — force the reference math backend (slow, deterministic)
    # FlashAttention needs CUDA sm80+ and fp16/bf16.  v1.6 targets an A100,
    # so require flash by default; on a T4 the model logs a one-time warning
    # and falls back to the default SDPA kernel.
    attn_implementation: str = "flash"

    # Sparse MoE (dropless top-4; optional Qwen2-MoE gated shared expert)
    num_experts: int = 10
    top_k: int = 4
    shared_expert_intermediate_size: int = 0
    # True = normalized top-k (Preview M1 / llama MoE); False = unnormalized (Qwen2-MoE).
    norm_topk_prob: bool = True
    # Smooth Stage-2 transition factor alpha in [0, 1]: w_i = (p_i / S) * S^alpha.
    # 0.0 = normalized routing, 1.0 = unnormalized Qwen2-MoE routing.
    routing_unnorm_alpha: float = 0.0
    router_aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 0.001
    router_init_std: float = 0.02
    router_logits_dtype: str = "float32"

    # ------------------------------------------------------------------
    # Parameter accounting
    # ------------------------------------------------------------------
    def _layer_params(self, active: bool) -> float:
        d = self.d_model
        attn = d * d * (1 + 2 * self.kv_heads / self.n_heads) + d * d
        experts = 3 * d * self.intermediate_size * (
            self.top_k if active else self.num_experts
        )
        shared_ff = int(getattr(self, "shared_expert_intermediate_size", 0) or 0)
        shared = (3 * d * shared_ff + d) if shared_ff > 0 else 0
        router = d * self.num_experts
        # Two RMSNorm gains per layer (input_norm + post_attn_norm).
        norms = 2 * d
        return attn + experts + shared + router + norms

    def param_estimate(self) -> int:
        """Total parameters, including inactive experts (tied LM head adds 0)."""
        embed = self.vocab_size * self.d_model
        total = (
            embed
            + self.n_layers * self._layer_params(active=False)
            + self.d_model  # final RMSNorm
        )
        if not self.weight_tying:
            total += self.vocab_size * self.d_model
        return int(round(total))

    def active_param_estimate(self) -> int:
        """Parameters used per token: top-k experts + shared attention/embeddings."""
        embed = self.vocab_size * self.d_model
        total = (
            embed
            + self.n_layers * self._layer_params(active=True)
            + self.d_model  # final RMSNorm
        )
        if not self.weight_tying:
            total += self.vocab_size * self.d_model
        return int(round(total))


@dataclass
class TokenizerConfigV16Flash:
    """Qwen2.5 tokenizer, loaded locally at training time.

    The tokenizer actually emits 151,665 ids.  The model keeps 151,936
    embedding rows because that is Qwen2.5's padded model vocabulary and the
    target for future token-level distillation.  The extra rows are never
    produced by the tokenizer and are ignored by cross-entropy.
    """

    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    vocab_size: int = 151665
    trust_remote_code: bool = False
    local_files_only: bool = False


@dataclass
class PretrainConfigV16Flash(PretrainConfigV15):
    """Flash 1.55B Phase A continuation (+9B tokens: step 45,777 -> 183,106).

    ``1 x 32 x 2,048 = 65,536`` tokens/step.  Expanding the finished 45,777-step
    (3B-token) Preview M1 checkpoint preserves ``step=45,777``; ``pretrain_v16``
    anchors ``phase0`` at ``start_step`` and runs ``137,329`` steps (+9.0B
    tokens) to ``183,106`` (~12.0B cumulative tokens).
    """

    # Raw-text fallback.  When tokenized_data_dir is set, the trainer reads
    # laptop-packed uint32 shards and never touches data_path.
    data_path: str = "data/formatted/v16_pretrain.txt"
    tokenized_data_dir: str = ""
    batch_size: int = 1
    grad_accum: int = 32
    max_length: int = 2048

    # Flat aliases (kept in sync with phase1_* below): 137,329 * 65,536 = ~9.0B
    max_steps: int = 137329
    lr: float = 1.5e-4
    min_lr: float = 1.5e-5
    warmup_steps: int = 2000

    phase1_steps: int = 137329
    phase1_lr: float = 1.5e-4
    phase1_min_lr: float = 1.5e-5
    phase1_warmup: int = 2000

    weight_decay: float = 0.1
    grad_clip: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    # Token-chunk size for the LM head + cross-entropy.  The 151k vocabulary
    # makes full-batch logits ~10 GB at 16 x 2,048 tokens; chunking bounds
    # peak head memory to ``loss_chunk_tokens x vocab``.  0 disables chunking.
    loss_chunk_tokens: int = 4096
    eval_interval: int = 500
    eval_iters: int = 50
    save_interval: int = 1000
    checkpoint_dir: str = "checkpoints/dizel-1.6-flash"
    log_dir: str = "runs/dizel-1.6-flash"
    run_name: str = "dizel-1.6-flash-pretrain"

    # Data loading
    train_split: float = 0.90
    seed: int = 42
    shard_size_mb: int = 100
    cache_dir: str = ".cache/tokenized/dizel-1.6"
    num_workers: int = 2
    resume_enabled: bool = True
    reshuffle_every_n_steps: int = 500

    # Release/logging cadence
    drive_checkpoint_dir: str = ""
    log_interval: int = 50
    milestone_interval: int = 5000

    # Stage 2/3 gradual routing transition (alpha: 0 normalized -> 1 unnormalized Qwen2-MoE).
    # Disabled by default (ramp_steps=0, end=0.0).
    routing_alpha_start: float = 0.0
    routing_alpha_end: float = 0.0
    routing_alpha_delay_steps: int = 0
    routing_alpha_ramp_steps: int = 0
    routing_alpha_schedule: str = "cosine"


@dataclass
class PosttrainConfigV16Flash:
    """Shared post-training controls for the v1.6 Flash path.

    The v1.5 post-training scripts assumed a SentencePiece tokenizer and a
    dense FFN.  These configs are intentionally separate: v1.5 checkpoints and
    its dense control remain loadable through the old entry points, while
    v1.6 SFT/KD/DPO runs always use Qwen ChatML and the MoE checkpoint format.
    """

    base_checkpoint: str = ""
    data_path: str = ""
    output_dir: str = "checkpoints/dizel-1.6-flash-posttrain"
    run_name: str = "dizel-1.6-flash-posttrain"

    batch_size: int = 1
    grad_accum: int = 16
    max_steps: int = 2000
    warmup_steps: int = 100
    lr: float = 2e-5
    min_lr: float = 2e-6
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    optim: str = "adamw"

    max_length: int = 2048
    val_fraction: float = 0.05
    seed: int = 42

    use_amp: bool = True
    # bf16 on Ampere+ (A100); make_amp_context falls back to fp16 on a T4.
    amp_dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    eval_interval: int = 250
    # 50 batches was only ~2% of the SFT/KD validation split, so best-checkpoint
    # differences were smaller than sampling error.  500 batches covers ~24% of
    # SFT/KD val and the full 498-pair DPO val split.
    eval_iters: int = 500
    save_interval: int = 500
    log_interval: int = 25
    # Append per-expert router utilization to router_health.csv every N steps.
    router_log_interval: int = 100

    drive_checkpoint_dir: str = ""


@dataclass
class SFTConfigV16Flash(PosttrainConfigV16Flash):
    """ChatML assistant-only SFT for a v1.6 Flash checkpoint.

    The model architecture is read from the checkpoint, so these defaults serve
    the 435M Preview M1 run and any expanded Flash checkpoint.
    """

    data_path: str = "data/v16/posttrain/sft.jsonl"
    output_dir: str = "checkpoints/dizel-1.6-preview-m1-sft"
    run_name: str = "dizel-1.6-preview-m1-sft"
    # One micro-batch of 16 x 2,048 = 32,768 tokens, the same shape that ran at
    # ~27k tok/s during pretraining.  The head is token-chunked, so the 151k
    # vocabulary does not force the micro-batch down to 1.
    batch_size: int = 16
    grad_accum: int = 1
    max_steps: int = 6000
    warmup_steps: int = 200
    lr: float = 1.5e-5
    min_lr: float = 1.5e-6
    max_length: int = 2048
    # Token-chunk size for the LM head + CE, matching the pretrainer.  0 uses
    # one full-batch head and caps the usable micro-batch on a 40 GB card.
    loss_chunk_tokens: int = 4096


@dataclass
class DistillConfigV16Flash(PosttrainConfigV16Flash):
    """Full-parameter token-level KD from Qwen2.5-7B-Instruct.

    Student (151,936 rows) and Qwen2.5-7B-Instruct (152,064 padded rows) share
    the exact 151,665-token Qwen2.5 vocabulary; ``distill_v16.py`` slices to
    the shared 151,936 rows and uses 8-bit AdamW on CUDA when available so
    student + 7B teacher fit comfortably on a 40 GB A100.
    """

    data_path: str = "data/v16/posttrain/distill.jsonl"
    output_dir: str = "checkpoints/dizel-1.6-preview-m1-distill"
    run_name: str = "dizel-1.6-preview-m1-distill"
    teacher_model: str = "Qwen/Qwen2.5-7B-Instruct"
    teacher_local_files_only: bool = False
    optim: str = "adamw8bit"
    # Two records per micro-batch keeps the 7B teacher's logits + activations
    # inside 40 GB while still giving the GPU a real batch to chew on.
    batch_size: int = 2
    grad_accum: int = 8
    max_steps: int = 5000
    warmup_steps: int = 150
    lr: float = 1e-5
    min_lr: float = 1e-6
    max_length: int = 2048
    kl_weight: float = 0.5
    temperature: float = 2.0


@dataclass
class DPOConfigV16Flash(PosttrainConfigV16Flash):
    """Preference tuning on top of the v1.6 Flash SFT/KD checkpoint."""

    data_path: str = "data/v16/posttrain/dpo.jsonl"
    val_data_path: str = ""
    output_dir: str = "checkpoints/dizel-1.6-preview-m1-dpo"
    run_name: str = "dizel-1.6-preview-m1-dpo"
    reference_checkpoint: str = ""
    # Policy + frozen reference both hold fp32 logits; two pairs (four
    # sequences) is the safe 40 GB micro-batch.
    batch_size: int = 2
    grad_accum: int = 8
    max_steps: int = 1500
    warmup_steps: int = 100
    lr: float = 5e-6
    min_lr: float = 5e-7
    max_length: int = 2048
    max_prompt_length: int = 1024
    # Conservative starting point, not an empirically tuned value.  Sweep
    # 0.1 / 0.2 / 0.5 on the held-out val split before committing a release run.
    beta: float = 0.5
    label_smoothing: float = 0.05


@dataclass
class GRPOConfigV16Flash(PosttrainConfigV16Flash):
    """Verifiable math/reasoning Group Relative Policy Optimization."""

    data_path: str = "data/v16/posttrain/grpo.jsonl"
    val_data_path: str = ""
    output_dir: str = "checkpoints/dizel-1.6-preview-m1-grpo"
    run_name: str = "dizel-1.6-preview-m1-grpo"
    reference_checkpoint: str = ""
    optim: str = "adamw8bit"
    # Two prompts x four rollouts per micro-batch; grad accumulation keeps the
    # 16-rollout step budget while halving generation launches.
    batch_size: int = 2
    grad_accum: int = 2
    group_size: int = 4
    max_steps: int = 1000
    warmup_steps: int = 50
    lr: float = 2e-6
    min_lr: float = 2e-7
    max_length: int = 2048
    max_prompt_length: int = 1024
    max_new_tokens: int = 768
    rollout_temperature: float = 0.8
    rollout_top_p: float = 0.95
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    format_bonus: float = 0.1
    eval_interval: int = 100
    eval_iters: int = 50
    save_interval: int = 200


@dataclass
class DizelV16FlashConfig:
    """Complete Dizel 1.6 Flash-family configuration + release identity.

    Instantiates the 1.55B Flash build. ``Dizel 1.6 Pro`` is a separate
    future capability tier and is not configured here.
    """

    model: ModelConfigV16Flash = field(default_factory=ModelConfigV16Flash)
    tokenizer: TokenizerConfigV16Flash = field(
        default_factory=TokenizerConfigV16Flash
    )
    pretrain: PretrainConfigV16Flash = field(
        default_factory=PretrainConfigV16Flash
    )
    sft: SFTConfigV16Flash = field(default_factory=SFTConfigV16Flash)
    distill: DistillConfigV16Flash = field(
        default_factory=DistillConfigV16Flash
    )
    dpo: DPOConfigV16Flash = field(default_factory=DPOConfigV16Flash)
    grpo: GRPOConfigV16Flash = field(default_factory=GRPOConfigV16Flash)

    display_name: str = "Dizel 1.6 Flash Preview"
    family: str = "Dizel 1.6"
    tier: str = "Flash"
    canonical_slug: str = "dizel-1.6-flash"
    preview_slug: str = "dizel-1.6-preview-m1"
    release_stage: str = "preview"


DIZEL_16_FLASH_CONFIG = DizelV16FlashConfig()
V16_FLASH_CONFIG = DIZEL_16_FLASH_CONFIG

# Staged Qwen2-MoE Flash preset: starts function-preserving (zero-init shared
# expert, alpha=0.0 normalized routing), waits 500 steps for shared-expert and
# expanded-dimension warmup, then cosine-ramps alpha 0 -> 1 over 4,000 steps
# (~262M tokens) so the trained model exports natively as GGUF ``qwen2moe``.
DIZEL_16_FLASH_QWEN2MOE_CONFIG = DizelV16FlashConfig(
    model=ModelConfigV16Flash(
        shared_expert_intermediate_size=1792,
        norm_topk_prob=True,
        routing_unnorm_alpha=0.0,
    ),
    pretrain=PretrainConfigV16Flash(
        checkpoint_dir="checkpoints/dizel-1.6-flash-qwen2moe",
        log_dir="runs/dizel-1.6-flash-qwen2moe",
        run_name="dizel-1.6-flash-qwen2moe-pretrain",
        routing_alpha_start=0.0,
        routing_alpha_end=1.0,
        routing_alpha_delay_steps=500,
        routing_alpha_ramp_steps=4000,
        routing_alpha_schedule="cosine",
    ),
)
