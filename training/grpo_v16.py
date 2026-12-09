"""
training/grpo_v16.py — Group Relative Policy Optimization for Dizel 1.6 MoE.

Trains the v1.6 MoE policy on verifiable math/reasoning prompts (``grpo.jsonl``)
using rule-based ``\\boxed{}`` / exact-match rewards, group-relative advantages,
an unbiased token-level KL penalty against a frozen reference checkpoint, and
the standard MoE router auxiliary + z losses.

Usage:
    python training/grpo_v16.py \
        --base_checkpoint checkpoints/dizel-1.6-preview-m1-dpo/dizel-1.6-preview-m1-dpo-best.pt \
        --data data/v16/posttrain/grpo.jsonl \
        --tokenizer_model tokenizer/qwen2.5 --local_files_only

Resume:
    python training/grpo_v16.py \
        --resume checkpoints/dizel-1.6-preview-m1-grpo/dizel-1.6-preview-m1-grpo-last.pt
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.v16_flash import DIZEL_16_FLASH_CONFIG
from configs.v16_pro import DIZEL_16_PRO_CONFIG
from model.architecture import DizelLM, describe_attention
from training.display_utils import (
    StepMeter,
    config_table,
    info,
    ok,
    rule,
    section,
    validation,
    warning,
)
from training.posttrain_checkpoint_v16 import (
    diff_resume_signature,
    load_posttrain_checkpoint,
    make_resume_signature,
    make_schedule_tag,
    read_checkpoint_model_config,
)
from training.posttrain_common_v16 import (
    ResumableBatchStream,
    build_optimizer,
    file_sha256,
    flush_checkpoint_syncs,
    load_jsonl_records,
    log_router_health,
    make_amp_context,
    save_and_sync,
    split_records_stable,
)
from training.posttrain_data_v16 import (
    GRPODataset,
    compute_token_log_probs,
    grpo_collate_fn,
    prompt_hash_for_record,
    score_verifiable_completion,
)
from training.pretrain import cosine_lr_with_warmup, set_lr
from training.tokenizer_qwen import QwenTokenizer, verify_tokenizer

torch.serialization.add_safe_globals(
    [type(DIZEL_16_FLASH_CONFIG.model), type(DIZEL_16_PRO_CONFIG.model)]
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Dizel 1.6 verifiable GRPO")
    parser.add_argument("--config", choices=["flash", "pro"], default="flash")
    parser.add_argument("--base_checkpoint", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--reference_checkpoint", default="")
    parser.add_argument("--data", default="")
    parser.add_argument("--val_data", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--run_name", default="")
    parser.add_argument("--drive_checkpoint_dir", default="")

    parser.add_argument("--tokenizer_model", default="tokenizer/qwen2.5")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--max_prompt_length", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--rollout_temperature", type=float, default=None)
    parser.add_argument("--rollout_top_p", type=float, default=None)
    parser.add_argument("--clip_eps", type=float, default=None)
    parser.add_argument("--kl_coef", type=float, default=None)
    parser.add_argument("--format_bonus", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val_fraction", type=float, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--eval_iters", type=int, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    parser.add_argument("--log_interval", type=int, default=None)
    parser.add_argument("--router_log_interval", type=int, default=None)
    parser.add_argument("--optim", choices=["adamw", "adamw8bit"], default=None)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--amp_dtype", choices=["float16", "bfloat16"], default=None)
    parser.add_argument(
        "--attn_implementation",
        choices=["auto", "flash", "math"],
        default=None,
    )
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    return parser.parse_args(argv)


def apply_overrides(cfg, args):
    gc = cfg.grpo
    for name in (
        "max_steps",
        "warmup_steps",
        "batch_size",
        "grad_accum",
        "group_size",
        "lr",
        "min_lr",
        "weight_decay",
        "seed",
        "val_fraction",
        "eval_interval",
        "eval_iters",
        "save_interval",
        "log_interval",
        "router_log_interval",
        "max_length",
        "max_prompt_length",
        "max_new_tokens",
        "rollout_temperature",
        "rollout_top_p",
        "clip_eps",
        "kl_coef",
        "format_bonus",
        "optim",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(gc, name, value)
    if args.data:
        gc.data_path = args.data
    if args.val_data:
        gc.val_data_path = args.val_data
    if args.output_dir:
        gc.output_dir = args.output_dir
    if args.run_name:
        gc.run_name = args.run_name
    if args.drive_checkpoint_dir:
        gc.drive_checkpoint_dir = args.drive_checkpoint_dir
    if args.base_checkpoint:
        gc.base_checkpoint = args.base_checkpoint
    if args.reference_checkpoint:
        gc.reference_checkpoint = args.reference_checkpoint
    if args.no_amp:
        gc.use_amp = False
    if args.amp_dtype:
        gc.amp_dtype = args.amp_dtype
    if args.no_gradient_checkpointing:
        gc.gradient_checkpointing = False
    return gc


# ---------------------------------------------------------------------------
# Batched rollout + GRPO objective
# ---------------------------------------------------------------------------
def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-mean, unit-std advantages across a single prompt's ``G`` rollouts."""
    r = rewards.float()
    if r.numel() <= 1:
        return torch.zeros_like(r)
    std = r.std(unbiased=False)
    if float(std.item()) < eps:
        return torch.zeros_like(r)
    return (r - r.mean()) / (std + eps)


def grpo_loss(
    policy_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    loss_mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepSeekMath-style token-level clipped GRPO loss + unbiased KL penalty.

    Shapes:
        ``policy_logp``, ``old_logp``, ``ref_logp``, ``loss_mask``: ``(G, T)``
        ``advantages``: ``(G,)``

    Returns ``(total_grpo_loss, pg_loss_detached, mean_kl_detached)``.
    """
    mask = loss_mask.float()
    lengths = mask.sum(dim=-1).clamp(min=1.0)
    adv = advantages.float().unsqueeze(-1)

    log_ratio = (policy_logp - old_logp) * mask
    # Clamp exponent so extreme off-policy steps never overflow fp32.
    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
    clipped = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
    surr = torch.minimum(ratio * adv, clipped * adv) * mask
    pg_per_seq = -surr.sum(dim=-1) / lengths

    # Unbiased non-negative Schulman k3 estimator of KL(policy || ref):
    # exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0.
    log_ref_over_pi = ((ref_logp - policy_logp) * mask).clamp(-20.0, 20.0)
    kl_tokens = (torch.exp(log_ref_over_pi) - log_ref_over_pi - 1.0) * mask
    kl_per_seq = kl_tokens.sum(dim=-1) / lengths

    total = (pg_per_seq + float(kl_coef) * kl_per_seq).mean()
    return total, pg_per_seq.mean().detach(), kl_per_seq.mean().detach()


@torch.no_grad()
def sample_group_completions(
    model: DizelLM,
    prompt_ids: torch.Tensor,
    group_size: int,
    max_new_tokens: int,
    max_length: int,
    temperature: float,
    top_p: float,
    stop_ids: set[int],
    pad_id: int,
    amp_ctx,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[int]]]:
    """Sample ``group_size`` completions in parallel for one prompt ``(T_p,)``.

    Returns ``(input_ids, labels, loss_mask, completion_id_lists)`` ready for
    ``compute_token_log_probs``.
    """
    was_training = model.training
    model.eval()
    device = prompt_ids.device
    p_len = int(prompt_ids.numel())
    budget = max(1, min(int(max_new_tokens), int(max_length) - p_len))

    seq = prompt_ids.unsqueeze(0).expand(group_size, -1).clone()
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    comp_lens = torch.zeros(group_size, dtype=torch.long, device=device)
    stop_tensor = torch.tensor(sorted(stop_ids), dtype=torch.long, device=device)

    for _ in range(budget):
        ctx = seq[:, -model.cfg.context_length :]
        with amp_ctx:
            logits, _ = model(ctx)
        next_logits = logits[:, -1, :].float()
        if temperature <= 0.0:
            sampled = next_logits.argmax(dim=-1, keepdim=True)
        else:
            scaled = next_logits / max(float(temperature), 1e-6)
            if 0.0 < top_p < 1.0:
                probs_sorted, sorted_idx = torch.sort(
                    F.softmax(scaled, dim=-1), dim=-1, descending=True
                )
                cum = probs_sorted.cumsum(dim=-1)
                probs_sorted[cum - probs_sorted > top_p] = 0.0
                probs_sorted /= probs_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                choice = torch.multinomial(probs_sorted, num_samples=1)
                sampled = sorted_idx.gather(-1, choice)
            else:
                sampled = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)

        tok = sampled.squeeze(-1)
        tok = torch.where(finished, torch.full_like(tok, pad_id), tok)
        seq = torch.cat([seq, tok.unsqueeze(-1)], dim=1)

        active = ~finished
        comp_lens = comp_lens + active.long()
        if stop_tensor.numel() > 0:
            hit_stop = (tok.unsqueeze(-1) == stop_tensor.unsqueeze(0)).any(dim=-1)
            finished = finished | hit_stop
        if bool(finished.all()):
            break

    if was_training:
        model.train()

    # Build aligned (input_ids, labels, loss_mask) with -1 padded labels so
    # attention_mask=(labels != -1) excludes trailing pad slots.
    total_width = int(seq.size(1)) - 1
    input_ids = torch.full((group_size, total_width), pad_id, dtype=torch.long, device=device)
    labels = torch.full((group_size, total_width), -1, dtype=torch.long, device=device)
    loss_mask = torch.zeros((group_size, total_width), dtype=torch.float32, device=device)
    completions: list[list[int]] = []

    for i in range(group_size):
        c_len = int(comp_lens[i].item())
        valid_len = p_len + c_len
        full = seq[i, :valid_len]
        w = valid_len - 1
        input_ids[i, :w] = full[:-1]
        labels[i, :w] = full[1:]
        # Prompt next-token positions are 0 .. p_len-2; completion targets start
        # at p_len-1 and run for c_len positions.
        loss_mask[i, p_len - 1 : p_len - 1 + c_len] = 1.0
        comp_ids = seq[i, p_len : p_len + c_len].tolist()
        completions.append([int(t) for t in comp_ids if int(t) not in stop_ids])

    return input_ids, labels, loss_mask, completions


@torch.no_grad()
def evaluate(
    policy: DizelLM,
    tokenizer,
    val_loader,
    eval_iters: int,
    device,
    amp_ctx,
    gc,
    stop_ids: set[int],
) -> dict:
    policy.eval()
    correct_total = 0
    reward_total = 0.0
    format_total = 0
    prompts_seen = 0

    for prompts, answers in val_loader:
        for prompt_ids, gold in zip(prompts, answers):
            if prompts_seen >= eval_iters:
                break
            prompt_dev = prompt_ids.to(device)
            _, _, _, comp_lists = sample_group_completions(
                policy,
                prompt_dev,
                group_size=1,
                max_new_tokens=gc.max_new_tokens,
                max_length=gc.max_length,
                temperature=0.0,
                top_p=1.0,
                stop_ids=stop_ids,
                pad_id=int(tokenizer.pad_id or 0),
                amp_ctx=amp_ctx,
            )
            text = tokenizer.decode(comp_lists[0], skip_special_tokens=True)
            reward, correct, pred = score_verifiable_completion(
                text, gold, format_bonus=gc.format_bonus
            )
            reward_total += reward
            correct_total += int(correct)
            format_total += int(bool(pred))
            prompts_seen += 1
        if prompts_seen >= eval_iters:
            break

    policy.train()
    denom = max(1, prompts_seen)
    acc = correct_total / denom
    return {
        "loss": 1.0 - acc,
        "accuracy": acc,
        "mean_reward": reward_total / denom,
        "format_rate": format_total / denom,
        "evaluated": prompts_seen,
    }


def _resolve_reference_path(args, gc, resumed_state: dict | None) -> str:
    if args.reference_checkpoint:
        return args.reference_checkpoint
    if resumed_state:
        saved = resumed_state.get("reference_checkpoint") or resumed_state.get(
            "base_checkpoint"
        )
        if saved:
            return saved
    if gc.reference_checkpoint:
        return gc.reference_checkpoint
    if gc.base_checkpoint:
        return gc.base_checkpoint
    raise ValueError(
        "GRPO requires a frozen reference checkpoint. Pass --base_checkpoint "
        "for a fresh run, or --reference_checkpoint when resuming a checkpoint "
        "that has no recorded reference path."
    )


def main(argv=None):
    args = parse_args(argv)
    base_cfg = DIZEL_16_PRO_CONFIG if args.config == "pro" else DIZEL_16_FLASH_CONFIG
    cfg = copy.deepcopy(base_cfg)
    gc = apply_overrides(cfg, args)

    rule(f"{cfg.display_name} - verifiable GRPO")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info(f"Device : {device}")
    if not args.resume and not gc.base_checkpoint:
        raise ValueError("Provide --base_checkpoint for a fresh GRPO run or --resume")
    if int(gc.group_size) < 2:
        raise ValueError("--group_size must be at least 2 so group advantages are defined")

    # Policy and frozen reference share the checkpoint's architecture.
    mc = read_checkpoint_model_config(args.resume or gc.base_checkpoint)
    if args.attn_implementation:
        mc.attn_implementation = args.attn_implementation

    use_amp, amp_dtype, amp_ctx, scaler = make_amp_context(gc, device)
    amp_label = (
        f"ON ({str(amp_dtype).replace('torch.', '')})" if use_amp else "OFF (fp32)"
    )
    config_table(
        {
            "Base checkpoint": gc.base_checkpoint or "(resume)",
            "Reference": args.reference_checkpoint or gc.reference_checkpoint or "(base)",
            "Data": gc.data_path,
            "Val data": gc.val_data_path or f"(split {gc.val_fraction:.0%})",
            "Output": gc.output_dir,
            "Batch": f"{gc.batch_size} prompts x {gc.grad_accum} accum x G={gc.group_size}",
            "Steps": f"{gc.max_steps:,} (warmup {gc.warmup_steps:,})",
            "LR": f"{gc.lr} -> {gc.min_lr}",
            "Optimizer": gc.optim,
            "GRPO": f"clip={gc.clip_eps}, kl={gc.kl_coef}, temp={gc.rollout_temperature}",
            "Lengths": f"max {gc.max_length}, prompt {gc.max_prompt_length}, gen {gc.max_new_tokens}",
            "AMP": amp_label,
            "Attention": describe_attention(mc, device),
        }
    )

    tokenizer = QwenTokenizer(
        model_name=args.tokenizer_model,
        local_files_only=args.local_files_only,
    )
    if len(tokenizer) > mc.vocab_size:
        raise ValueError(
            f"Tokenizer emits {len(tokenizer):,} ids but model has "
            f"{mc.vocab_size:,} embedding rows"
        )
    verify_tokenizer(tokenizer)
    stop_ids = {
        int(tok_id)
        for tok_id in (
            tokenizer.eos_id,
            *(tokenizer.encode("<|im_end|>")[:1]),
            *(tokenizer.encode("<|endoftext|>")[:1]),
        )
        if tok_id is not None
    }
    pad_id = int(tokenizer.pad_id or 0)

    records = load_jsonl_records(gc.data_path)
    data_sha = file_sha256(gc.data_path)
    val_sha = ""
    if gc.val_data_path:
        train_records = records
        val_records = load_jsonl_records(gc.val_data_path)
        val_sha = file_sha256(gc.val_data_path)
    else:
        train_records, val_records = split_records_stable(
            records,
            gc.val_fraction,
            gc.seed,
            key_fn=lambda record: prompt_hash_for_record(record, "grpo"),
        )
    section("Data")
    info(f"GRPO prompts: {len(train_records):,} train / {len(val_records):,} val")
    train_ds = GRPODataset(train_records, tokenizer, gc.max_prompt_length)
    val_ds = GRPODataset(val_records, tokenizer, gc.max_prompt_length)
    if not train_ds or not val_ds:
        raise ValueError("GRPO dataset is empty after tokenization/validation")
    ok(f"Tokenized prompts: {len(train_ds):,} train + {len(val_ds):,} val")

    policy = DizelLM(mc).to(device)
    if gc.gradient_checkpointing:
        policy.enable_gradient_checkpointing()
        ok("Gradient checkpointing enabled on policy")
    optimizer = build_optimizer(policy, gc)

    start_step = 0
    best_val = float("inf")
    best_acc = 0.0
    phase0 = 0
    phase_tag = None
    dataset_state = None
    tokens_seen = 0
    base_checkpoint = gc.base_checkpoint
    resumed_state = None
    if args.resume:
        resumed_state = load_posttrain_checkpoint(
            args.resume,
            policy,
            optimizer=optimizer,
            scaler=scaler,
            tokenizer=tokenizer,
            device=str(device),
            expected_phase="grpo",
        )
        start_step = int(resumed_state["step"])
        tokens_seen = int(resumed_state.get("tokens_seen") or 0)
        dataset_state = resumed_state.get("dataset_state")
        phase0 = int(resumed_state.get("phase0") or 0)
        phase_tag = resumed_state.get("phase_tag")
        base_checkpoint = resumed_state.get("base_checkpoint") or base_checkpoint
        if resumed_state.get("best_val") is not None:
            best_val = float(resumed_state["best_val"])
        if resumed_state.get("best_acc") is not None:
            best_acc = float(resumed_state["best_acc"])
        ok(f"Resumed GRPO at step {start_step:,}")
    else:
        load_posttrain_checkpoint(
            gc.base_checkpoint,
            policy,
            tokenizer=tokenizer,
            device=str(device),
        )
        ok(f"Loaded policy from checkpoint: {os.path.basename(gc.base_checkpoint)}")

    reference_path = _resolve_reference_path(args, gc, resumed_state)
    if not os.path.exists(reference_path):
        raise FileNotFoundError(
            f"Reference checkpoint not found: {reference_path!r}"
        )
    ref_sha = file_sha256(reference_path)
    resume_signature = make_resume_signature(
        "grpo", gc, data_sha, val_data_sha256=val_sha, reference_sha256=ref_sha
    )
    if resumed_state is not None and resumed_state.get("resume_signature"):
        diffs = diff_resume_signature(
            resume_signature, resumed_state["resume_signature"]
        )
        if diffs:
            raise ValueError(
                "GRPO resume signature mismatch:\n  " + "\n  ".join(diffs)
            )

    reference = DizelLM(mc).to(device)
    load_posttrain_checkpoint(
        reference_path,
        reference,
        tokenizer=tokenizer,
        device=str(device),
        restore_rng=False,
    )
    reference.eval()
    reference.requires_grad_(False)
    ok(f"Loaded frozen reference: {os.path.basename(reference_path)}")

    expected_tag = make_schedule_tag(
        "grpo", gc.max_steps, gc.lr, gc.min_lr, gc.warmup_steps
    )
    if phase_tag != expected_tag:
        phase_tag = expected_tag
        phase0 = start_step if args.resume else 0
    target_steps = phase0 + gc.max_steps
    info(f"Steps  : {start_step:,} -> {target_steps:,} ({gc.max_steps:,} this phase)")

    section("Training")
    os.makedirs(gc.output_dir, exist_ok=True)
    stream = ResumableBatchStream(
        train_ds,
        batch_size=gc.batch_size,
        collate_fn=grpo_collate_fn,
        seed=gc.seed,
    )
    stream.load_state(dataset_state)
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=max(1, gc.batch_size),
        shuffle=False,
        collate_fn=grpo_collate_fn,
    )
    router_csv = os.path.join(gc.output_dir, "router_health.csv")
    meter = StepMeter(target_steps, start_step=start_step)

    policy.train()
    optimizer.zero_grad(set_to_none=True)
    step = start_step
    micro = 0
    accum_loss = 0.0
    accum_reward = 0.0
    accum_acc = 0.0
    accum_prompts = 0
    window_tokens = 0
    last_lr = gc.lr
    last_aux = None

    while step < target_steps:
        prompts, answers = stream.next_batch()
        batch_losses = []
        for prompt_ids, gold in zip(prompts, answers):
            prompt_dev = prompt_ids.to(device)
            in_ids, labels, mask, comp_lists = sample_group_completions(
                policy,
                prompt_dev,
                group_size=gc.group_size,
                max_new_tokens=gc.max_new_tokens,
                max_length=gc.max_length,
                temperature=gc.rollout_temperature,
                top_p=gc.rollout_top_p,
                stop_ids=stop_ids,
                pad_id=pad_id,
                amp_ctx=amp_ctx,
            )
            rewards_list = []
            correct_list = []
            for comp in comp_lists:
                text = tokenizer.decode(comp, skip_special_tokens=True)
                r, is_corr, _ = score_verifiable_completion(
                    text, gold, format_bonus=gc.format_bonus
                )
                rewards_list.append(r)
                correct_list.append(float(is_corr))
            rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)
            adv = group_advantages(rewards)

            with torch.no_grad(), amp_ctx:
                ref_logp = compute_token_log_probs(reference, in_ids, labels, mask)

            with amp_ctx:
                policy_logp, aux = compute_token_log_probs(
                    policy, in_ids, labels, mask, return_aux=True
                )
                old_logp = policy_logp.detach()
                p_loss, _, _ = grpo_loss(
                    policy_logp,
                    old_logp,
                    ref_logp,
                    mask,
                    adv,
                    clip_eps=gc.clip_eps,
                    kl_coef=gc.kl_coef,
                )
                if aux is not None:
                    p_loss = (
                        p_loss
                        + float(mc.router_aux_loss_coef) * aux["aux_loss"]
                        + float(mc.router_z_loss_coef) * aux["z_loss"]
                    )
                    last_aux = aux

            real_toks = int((labels != -1).sum().item())
            window_tokens += real_toks
            tokens_seen += real_toks
            accum_reward += float(rewards.mean().item())
            accum_acc += sum(correct_list) / max(1, len(correct_list))
            accum_prompts += 1
            batch_losses.append(p_loss)

        loss = torch.stack(batch_losses).mean() / gc.grad_accum
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        accum_loss += float(loss.item())
        micro += 1
        if micro % gc.grad_accum != 0:
            continue

        local = step - phase0
        last_lr = cosine_lr_with_warmup(
            local, gc.warmup_steps, gc.max_steps, gc.lr, gc.min_lr
        )
        set_lr(optimizer, last_lr)
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(policy.parameters(), gc.grad_clip)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        train_loss = accum_loss
        mean_r = accum_reward / max(1, accum_prompts)
        mean_acc = accum_acc / max(1, accum_prompts)
        accum_loss = 0.0
        accum_reward = 0.0
        accum_acc = 0.0
        accum_prompts = 0
        step += 1

        if step % gc.log_interval == 0:
            meter.update(
                step=step,
                loss=train_loss,
                lr=last_lr,
                tokens=window_tokens,
            )
            info(f"  step {step:,}: rollout reward {mean_r:.3f} | solve_rate {mean_acc:.3f}")
            window_tokens = 0
        if gc.router_log_interval and step % gc.router_log_interval == 0:
            summary = log_router_health(last_aux, step, router_csv)
            if summary:
                info(f"step {step:,}: {summary}")

        if step % gc.eval_interval == 0:
            metrics = evaluate(
                policy, tokenizer, val_loader, gc.eval_iters, device, amp_ctx, gc, stop_ids
            )
            validation(
                step,
                metrics["loss"],
                extra=(
                    f"acc {metrics['accuracy']:.3f} "
                    f"reward {metrics['mean_reward']:.3f} "
                    f"fmt {metrics['format_rate']:.3f}"
                ),
            )
            best_val = min(best_val, metrics["loss"])
            if metrics["accuracy"] >= best_acc:
                best_acc = metrics["accuracy"]
                save_and_sync(
                    os.path.join(gc.output_dir, f"{gc.run_name}-best.pt"),
                    policy, optimizer, scaler, step, "grpo", gc, mc,
                    cfg.tokenizer, tokenizer, metrics["loss"], best_val,
                    stream.state(), phase0, phase_tag,
                    base_checkpoint=base_checkpoint,
                    reference_checkpoint=reference_path,
                    drive_dir=gc.drive_checkpoint_dir,
                    tokens_seen=tokens_seen,
                    resume_signature=resume_signature,
                    extra_meta={
                        "best_acc": best_acc,
                        "best_reward": metrics["mean_reward"],
                    },
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % gc.save_interval == 0:
            save_and_sync(
                os.path.join(gc.output_dir, f"{gc.run_name}-last.pt"),
                policy, optimizer, scaler, step, "grpo", gc, mc,
                cfg.tokenizer, tokenizer, None, best_val,
                stream.state(), phase0, phase_tag,
                base_checkpoint=base_checkpoint,
                reference_checkpoint=reference_path,
                drive_dir=gc.drive_checkpoint_dir,
                tokens_seen=tokens_seen,
                resume_signature=resume_signature,
                extra_meta={"best_acc": best_acc},
            )

    metrics = evaluate(
        policy, tokenizer, val_loader, gc.eval_iters, device, amp_ctx, gc, stop_ids
    )
    best_val = min(best_val, metrics["loss"])
    best_acc = max(best_acc, metrics["accuracy"])
    save_and_sync(
        os.path.join(gc.output_dir, f"{gc.run_name}-final.pt"),
        policy, optimizer, scaler, step, "grpo", gc, mc,
        cfg.tokenizer, tokenizer, metrics["loss"], best_val,
        stream.state(), phase0, phase_tag,
        base_checkpoint=base_checkpoint,
        reference_checkpoint=reference_path,
        drive_dir=gc.drive_checkpoint_dir,
        tokens_seen=tokens_seen,
        resume_signature=resume_signature,
        extra_meta={
            "best_acc": best_acc,
            "best_reward": metrics["mean_reward"],
        },
    )
    meter.finalise()
    warning(
        f"Final GRPO pass@1 {metrics['accuracy']:.3f} | "
        f"mean reward {metrics['mean_reward']:.3f} | "
        f"format rate {metrics['format_rate']:.3f}"
    )
    flush_checkpoint_syncs()


if __name__ == "__main__":
    main()
