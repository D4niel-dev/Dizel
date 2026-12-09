"""
training/distill_v16.py — Token-level teacher distillation for Dizel 1.6 Flash.

Unlike the v1.5 LoRA path, v1.6 uses full-parameter distillation.  Student and
teacher share Qwen2.5's 151,936-row vocabulary, so no projector or token
alignment layer is needed: the teacher consumes the exact student input ids and
we align logits position by position.

Loss:
    L = (1 - kl_weight) * CE(response) + kl_weight * KL(teacher || student)

KL is evaluated only on assistant/content tokens and is chunked over rows so a
T4 does not materialise multiple full-vocabulary softmax tensors at once.

Usage:
    python training/distill_v16.py \
        --base_checkpoint checkpoints/dizel-1.6-preview-m1-sft/dizel-1.6-preview-m1-sft-final.pt \
        --data data/v16/posttrain/distill.jsonl \
        --teacher_model Qwen/Qwen2.5-7B-Instruct \
        --tokenizer_model tokenizer/qwen2.5 --local_files_only

Resume:
    python training/distill_v16.py --resume checkpoints/dizel-1.6-preview-m1-distill-last.pt
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.v16_flash import DIZEL_16_FLASH_CONFIG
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
    load_posttrain_checkpoint,
    make_resume_signature,
    make_schedule_tag,
    missing_checkpoint_message,
    read_checkpoint_model_config,
)
from training.posttrain_common_v16 import (
    ResumableBatchStream,
    build_optimizer,
    file_sha256,
    flush_checkpoint_syncs,
    load_hf_token_from_dotenv,
    load_jsonl_records,
    log_router_health,
    make_amp_context,
    save_and_sync,
    split_records_stable,
)
from training.posttrain_data_v16 import (
    ChatSFTDataset,
    distill_collate_fn,
    prompt_hash_for_record,
)
from training.pretrain import cosine_lr_with_warmup, set_lr
from training.tokenizer_qwen import QwenTokenizer, verify_tokenizer

torch.serialization.add_safe_globals([type(DIZEL_16_FLASH_CONFIG.model)])


def parse_args():
    parser = argparse.ArgumentParser(description="Dizel 1.6 token-level KD")
    parser.add_argument("--base_checkpoint", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--data", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--run_name", default="")
    parser.add_argument("--drive_checkpoint_dir", default="")

    parser.add_argument("--teacher_model", default=None)
    parser.add_argument("--teacher_local_files_only", action="store_true")
    parser.add_argument("--tokenizer_model", default="tokenizer/qwen2.5")
    parser.add_argument("--local_files_only", action="store_true")

    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--kl_weight", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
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
        help="Attention kernel: auto (default), flash (force on Ampere+ fp16/bf16), or math.",
    )
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    return parser.parse_args()


def apply_overrides(cfg, args):
    dc = cfg.distill
    for name in (
        "max_steps",
        "warmup_steps",
        "batch_size",
        "grad_accum",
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
        "kl_weight",
        "temperature",
        "optim",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(dc, name, value)
    if args.data:
        dc.data_path = args.data
    if args.output_dir:
        dc.output_dir = args.output_dir
    if args.run_name:
        dc.run_name = args.run_name
    if args.drive_checkpoint_dir:
        dc.drive_checkpoint_dir = args.drive_checkpoint_dir
    if args.base_checkpoint:
        dc.base_checkpoint = args.base_checkpoint
    if args.teacher_model:
        dc.teacher_model = args.teacher_model
    if args.teacher_local_files_only:
        dc.teacher_local_files_only = True
    if args.no_amp:
        dc.use_amp = False
    if args.amp_dtype:
        dc.amp_dtype = args.amp_dtype
    if args.no_gradient_checkpointing:
        dc.gradient_checkpointing = False
    return dc


def _masked_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    loss_mask: torch.Tensor | None,
    temperature: float,
    chunk_rows: int = 64,
) -> torch.Tensor:
    """KL(teacher || student) over loss-masked positions, chunked by row."""
    common_vocab = min(int(student_logits.size(-1)), int(teacher_logits.size(-1)))
    if loss_mask is not None:
        valid = loss_mask.bool()
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return student_logits.sum() * 0.0
        s = student_logits[valid, :common_vocab]
        t = teacher_logits[valid, :common_vocab]
    else:
        n_valid = int(student_logits.size(0))
        if n_valid == 0:
            return student_logits.sum() * 0.0
        s = student_logits[:, :common_vocab]
        t = teacher_logits[:, :common_vocab]
    total = student_logits.sum() * 0.0
    for start in range(0, n_valid, chunk_rows):
        s_chunk = s[start : start + chunk_rows].float() / temperature
        t_chunk = t[start : start + chunk_rows].float() / temperature
        s_log_probs = F.log_softmax(s_chunk, dim=-1)
        t_probs = F.softmax(t_chunk, dim=-1)
        total = total + F.kl_div(s_log_probs, t_probs, reduction="sum")
    return total / n_valid * (temperature ** 2)


def _transformers_major() -> int:
    try:
        import transformers

        return int(transformers.__version__.split(".")[0])
    except (ImportError, ValueError, AttributeError):
        return 4


def _teacher_attn_implementation(mc, device) -> str:
    """Prefer FlashAttention-2 for the teacher on an Ampere+ GPU."""
    if str(getattr(mc, "attn_implementation", "auto")).lower() != "flash":
        return "sdpa"
    if device.type != "cuda":
        return "sdpa"
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return "sdpa"
    return "flash_attention_2" if major >= 8 else "sdpa"


def _check_teacher_vocab(teacher_cfg, mc, tokenizer=None) -> int:
    """Verify teacher shares Qwen2.5's token space and return aligned vocab rows.

    Qwen2.5-0.5B/1.5B/3B pad their embedding table to 151,936 rows, while
    Qwen2.5-7B/14B/32B/72B pad the identical 151,665-token vocabulary to
    152,064 rows for tensor-parallel alignment.  Both are valid direct teachers
    when sliced to ``min(student_vocab, teacher_vocab)``; non-Qwen vocabularies
    are rejected loudly.
    """
    teacher_vocab = int(getattr(teacher_cfg, "vocab_size", 0))
    student_vocab = int(mc.vocab_size)
    tok_vocab = len(tokenizer) if tokenizer is not None else student_vocab
    if teacher_vocab == student_vocab:
        return student_vocab
    # Allow Qwen2.5 TP-padded tables (152,064) when they cover the full
    # tokenizer and carry Qwen2.5's <|endoftext|>/<|im_end|> special token IDs.
    eos = getattr(teacher_cfg, "eos_token_id", None)
    bos = getattr(teacher_cfg, "bos_token_id", None)
    special = set()
    for val in (eos, bos):
        if isinstance(val, (list, tuple, set)):
            special.update(int(x) for x in val if x is not None)
        elif val is not None:
            special.add(int(val))
    is_qwen_padded = (
        teacher_vocab >= tok_vocab
        and teacher_vocab in (151936, 152064)
        and (not special or bool(special & {151643, 151645}))
    )
    if not is_qwen_padded:
        raise ValueError(
            f"Teacher vocab {teacher_vocab:,} != student vocab "
            f"{student_vocab:,}; token-level KD cannot align logits"
        )
    return min(student_vocab, teacher_vocab)


_GIB = 1024 ** 3

# The student's fp32 AdamW state plus activations must coexist with the
# teacher for the whole run, not just at load time.
_TEACHER_GPU_RESERVE = {
    "adamw": 8 * _GIB,
    "adamw8bit": 4 * _GIB,
}


def _gib(value: int) -> str:
    return f"{value / _GIB:.1f} GB"


def teacher_param_count(config) -> int:
    """Approximate parameter count from a causal-LM config.

    ``num_parameters`` is not part of the HF config schema, so the count is
    built from the same fields Qwen2/Llama use. It only feeds the memory
    preflight; a few percent low is fine because the caller adds 10%.
    """
    hidden = int(getattr(config, "hidden_size", 0) or 0)
    layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    inter = int(getattr(config, "intermediate_size", 0) or 0)
    vocab = int(getattr(config, "vocab_size", 0) or 0)
    heads = int(getattr(config, "num_attention_heads", 0) or 0)
    if not (hidden and layers and inter and vocab and heads):
        return 0
    kv_heads = int(getattr(config, "num_key_value_heads", heads) or heads)
    head_dim = int(getattr(config, "head_dim", 0) or hidden // heads)
    q = hidden * heads * head_dim
    kv = 2 * hidden * kv_heads * head_dim
    out = heads * head_dim * hidden
    mlp = 3 * hidden * inter
    per_layer = q + kv + out + mlp + 2 * hidden
    embedding = vocab * hidden
    tied = bool(getattr(config, "tie_word_embeddings", False))
    return embedding + layers * per_layer + hidden + (0 if tied else embedding)


def _available_system_ram() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def teacher_memory_error(
    name: str,
    needed: int,
    vram_total: int,
    ram_available: int | None,
    optim: str,
) -> str | None:
    """A refusal message when the teacher cannot coexist with the run."""
    if ram_available is not None and needed > int(ram_available * 0.9):
        return (
            f"Teacher {name} needs about {_gib(needed)} of system RAM to load, "
            f"but only {_gib(ram_available)} is available. Use a smaller "
            f"teacher (--teacher_model Qwen/Qwen2.5-0.5B-Instruct) or a "
            f"high-RAM runtime."
        )
    if vram_total:
        reserve = _TEACHER_GPU_RESERVE.get(
            str(optim), _TEACHER_GPU_RESERVE["adamw"]
        )
        if needed + reserve > vram_total:
            return (
                f"Teacher {name} needs about {_gib(needed)} of VRAM and the "
                f"student, optimizer and activations need about {_gib(reserve)} "
                f"more, but this GPU has {_gib(vram_total)}. On a 16 GB T4 run "
                f"with --teacher_model Qwen/Qwen2.5-0.5B-Instruct --optim "
                f"adamw; the 7B teacher needs an A100-class GPU (see README, "
                f"'Running M1-M3 on a 16 GB T4')."
            )
    return None


def _preflight_teacher(cfg, device, dtype, optim) -> None:
    """Refuse an impossible teacher before a 15 GB load kills the runtime.

    Loading the 7B teacher on a 16 GB T4 is not a recoverable OOM: the host
    kills the process while the weights are still being read, so the cell
    stops with no traceback. A config-only estimate (a few KB) turns that
    into an actionable error.
    """
    if not str(getattr(cfg, "teacher_model", "") or "").strip():
        return
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            cfg.teacher_model,
            local_files_only=bool(
                getattr(cfg, "teacher_local_files_only", False)
            ),
            trust_remote_code=False,
        )
    except Exception:
        # A gated or offline config is not a memory problem; let the real
        # load report it.
        return
    params = teacher_param_count(config)
    if params <= 0:
        return
    needed = int(params * torch.finfo(dtype).bits / 8 * 1.10)
    vram_total = 0
    if getattr(device, "type", "") == "cuda":
        try:
            vram_total = int(torch.cuda.get_device_properties(device).total_memory)
        except Exception:
            vram_total = 0
    message = teacher_memory_error(
        cfg.teacher_model, needed, vram_total, _available_system_ram(), optim
    )
    if message:
        raise RuntimeError(message)


def load_teacher(cfg, mc, device, use_amp, amp_dtype, tokenizer=None):
    from transformers import AutoModelForCausalLM

    dtype = amp_dtype if use_amp else torch.float32
    _preflight_teacher(cfg, device, dtype, getattr(cfg, "optim", "adamw"))
    # transformers 5.x renamed ``torch_dtype`` to ``dtype``; passing the wrong
    # kwarg silently leaves the 1.7B teacher in fp32 and doubles its memory.
    if _transformers_major() >= 5:
        dtype_kwargs = {"dtype": dtype}
    else:
        dtype_kwargs = {"torch_dtype": dtype}
    base_kwargs = dict(
        **dtype_kwargs,
        local_files_only=bool(cfg.teacher_local_files_only),
        trust_remote_code=False,
    )
    impl = _teacher_attn_implementation(mc, device)
    try:
        teacher = AutoModelForCausalLM.from_pretrained(
            cfg.teacher_model,
            attn_implementation=impl,
            **base_kwargs,
        )
    except (ImportError, ValueError, RuntimeError) as exc:
        # flash-attn is an optional package; fall back rather than abort a run.
        if impl == "flash_attention_2":
            print(
                f"  [distill] teacher flash_attention_2 unavailable "
                f"({exc}); using sdpa"
            )
            teacher = AutoModelForCausalLM.from_pretrained(
                cfg.teacher_model, attn_implementation="sdpa", **base_kwargs
            )
        else:
            raise
    teacher.to(device)
    teacher.eval()
    teacher.requires_grad_(False)
    _check_teacher_vocab(teacher.config, mc, tokenizer=tokenizer)
    return teacher


def distill_objective(
    student,
    teacher,
    x,
    y,
    mask,
    attention_mask,
    mc,
    dc,
):
    student_logits, ce_loss, aux = student(
        x, y, loss_mask=mask, return_aux=True, attention_mask=attention_mask
    )
    common_vocab = int(student_logits.size(-1))
    valid = mask.bool()
    with torch.no_grad():
        teacher_out = teacher(
            input_ids=x,
            attention_mask=attention_mask,
            use_cache=False,
        )
        # Slice to valid assistant positions and shared vocab inside no_grad so
        # the 7B teacher's full (B, T, V) logits tensor is freed before backward.
        teacher_valid = teacher_out.logits[valid, :common_vocab].detach()
        del teacher_out
    kl_loss = _masked_kl(
        student_logits[valid, :common_vocab],
        teacher_valid,
        None,
        float(dc.temperature),
    )
    loss = (1.0 - float(dc.kl_weight)) * ce_loss + float(dc.kl_weight) * kl_loss
    if aux is not None:
        loss = (
            loss
            + float(mc.router_aux_loss_coef) * aux["aux_loss"]
            + float(mc.router_z_loss_coef) * aux["z_loss"]
        )
    return loss, ce_loss, kl_loss, aux


@torch.no_grad()
def evaluate(student, teacher, loader, eval_iters, device, amp_ctx, mc, dc):
    student.eval()
    total = total_ce = total_kl = 0.0
    count = 0
    for batch in loader:
        if count >= eval_iters:
            break
        x, y, mask, attention = (t.to(device) for t in batch)
        with amp_ctx:
            loss, ce, kl, _ = distill_objective(
                student, teacher, x, y, mask, attention, mc, dc
            )
        total += loss.item()
        total_ce += ce.item()
        total_kl += kl.item()
        count += 1
    student.train()
    return {
        "loss": total / max(1, count),
        "ce": total_ce / max(1, count),
        "kl": total_kl / max(1, count),
    }


def main():
    args = parse_args()
    load_hf_token_from_dotenv()
    cfg = DIZEL_16_FLASH_CONFIG
    dc = apply_overrides(cfg, args)

    rule("Dizel 1.6 Flash Preview - token-level distillation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info(f"Device : {device}")

    if not args.resume and not dc.base_checkpoint:
        raise ValueError("Provide --base_checkpoint for a fresh distillation run or --resume")
    if args.resume and not os.path.exists(args.resume):
        raise FileNotFoundError(
            missing_checkpoint_message(args.resume)
            + " Refusing to start a fresh distillation run from an explicit "
            "--resume path."
        )
    if not args.resume and not os.path.exists(dc.base_checkpoint):
        raise FileNotFoundError(missing_checkpoint_message(dc.base_checkpoint))
    if not os.path.exists(dc.data_path):
        raise FileNotFoundError(
            f"Distillation data not found: {dc.data_path}. Run "
            "`python pipelines/prepare_v16_posttrain.py` first."
        )

    # Student architecture comes from the checkpoint being distilled.
    mc = read_checkpoint_model_config(args.resume or dc.base_checkpoint)
    if args.attn_implementation:
        mc.attn_implementation = args.attn_implementation

    use_amp, amp_dtype, amp_ctx, scaler = make_amp_context(dc, device)
    info(f"AMP    : {'ON (' + str(amp_dtype).replace('torch.', '') + ')' if use_amp else 'OFF'}")
    info(f"Attn   : {describe_attention(mc, device)}")
    info(f"Teacher: {dc.teacher_model}")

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

    records = load_jsonl_records(dc.data_path)
    data_sha = file_sha256(dc.data_path)
    resume_signature = make_resume_signature("distill", dc, data_sha)
    train_records, val_records = split_records_stable(
        records,
        dc.val_fraction,
        dc.seed,
        key_fn=lambda record: prompt_hash_for_record(record, "distill"),
    )
    section("Data")
    info(f"Distill records: {len(records):,} ({len(train_records):,} train / {len(val_records):,} val)")
    train_ds = ChatSFTDataset(train_records, tokenizer, dc.max_length, prefix="distill")
    val_ds = ChatSFTDataset(val_records, tokenizer, dc.max_length, prefix="distill")
    if not train_ds or not val_ds:
        raise ValueError("Distillation dataset is empty after tokenization/validation")
    ok(f"Tokenized examples: {len(train_ds):,} train + {len(val_ds):,} val")

    model = DizelLM(mc).to(device)
    if dc.gradient_checkpointing:
        model.enable_gradient_checkpointing()
        ok("Gradient checkpointing enabled")
    optimizer = build_optimizer(model, dc)

    start_step = 0
    best_val = float("inf")
    phase0 = 0
    phase_tag = None
    dataset_state = None
    tokens_seen = 0
    base_checkpoint = dc.base_checkpoint
    if args.resume:
        state = load_posttrain_checkpoint(
            args.resume,
            model,
            optimizer=optimizer,
            scaler=scaler,
            tokenizer=tokenizer,
            device=str(device),
            expected_phase="distill",
            resume_signature=resume_signature,
        )
        start_step = int(state["step"])
        tokens_seen = int(state.get("tokens_seen") or 0)
        dataset_state = state.get("dataset_state")
        phase0 = int(state.get("phase0") or 0)
        phase_tag = state.get("phase_tag")
        base_checkpoint = state.get("base_checkpoint") or base_checkpoint
        if state.get("best_val") is not None:
            best_val = float(state["best_val"])
        if state.get("val_loss") is not None:
            best_val = min(best_val, float(state["val_loss"]))
        ok(f"Resumed distillation at step {start_step:,}")
    else:
        load_posttrain_checkpoint(
            dc.base_checkpoint,
            model,
            tokenizer=tokenizer,
            device=str(device),
        )
        ok(f"Loaded v1.6 SFT checkpoint: {os.path.basename(dc.base_checkpoint)}")

    teacher = load_teacher(dc, mc, device, use_amp, amp_dtype, tokenizer=tokenizer)
    ok("Teacher loaded and frozen")

    expected_tag = make_schedule_tag(
        "distill", dc.max_steps, dc.lr, dc.min_lr, dc.warmup_steps
    )
    if phase_tag != expected_tag:
        phase_tag = expected_tag
        phase0 = start_step if args.resume else 0
    target_steps = phase0 + dc.max_steps
    info(f"Steps  : {start_step:,} -> {target_steps:,} ({dc.max_steps:,} this phase)")

    section("Training")
    os.makedirs(dc.output_dir, exist_ok=True)
    stream = ResumableBatchStream(
        train_ds,
        batch_size=dc.batch_size,
        collate_fn=lambda batch: distill_collate_fn(batch, pad_id=tokenizer.pad_id),
        seed=dc.seed,
    )
    stream.load_state(dataset_state)
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=dc.batch_size,
        shuffle=False,
        collate_fn=lambda batch: distill_collate_fn(batch, pad_id=tokenizer.pad_id),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    config_table(
        {
            "batch size": dc.batch_size,
            "grad accum": dc.grad_accum,
            "context": dc.max_length,
            "learning rate": f"{dc.lr:.2e} -> {dc.min_lr:.2e}",
            "kl weight": dc.kl_weight,
            "temperature": dc.temperature,
        }
    )

    meter = StepMeter(
        target_steps,
        tokens_per_step=dc.batch_size * dc.grad_accum * dc.max_length,
        start_step=start_step,
    )
    router_csv = os.path.join(dc.output_dir, f"{dc.run_name}-router.csv")
    step = start_step
    micro = 0
    accum_loss = 0.0
    window_tokens = 0
    last_lr = dc.lr
    model.train()
    teacher.eval()
    optimizer.zero_grad()

    while step < target_steps:
        x, y, mask, attention = (t.to(device) for t in stream.next_batch())
        with amp_ctx:
            loss, _, _, aux = distill_objective(
                model, teacher, x, y, mask, attention, mc, dc
            )
            loss = loss / dc.grad_accum
        real_tokens = int(attention.sum().item())
        window_tokens += real_tokens
        tokens_seen += real_tokens
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        accum_loss += loss.item()
        micro += 1
        if micro % dc.grad_accum != 0:
            continue

        local = step - phase0
        last_lr = cosine_lr_with_warmup(
            local, dc.warmup_steps, dc.max_steps, dc.lr, dc.min_lr
        )
        set_lr(optimizer, last_lr)
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), dc.grad_clip)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()

        train_loss = accum_loss
        accum_loss = 0.0
        step += 1
        if step % dc.log_interval == 0:
            meter.update(
                step=step,
                loss=train_loss,
                lr=last_lr,
                tokens=window_tokens,
            )
            window_tokens = 0
        if dc.router_log_interval and step % dc.router_log_interval == 0:
            summary = log_router_health(aux, step, router_csv)
            if summary:
                info(f"step {step:,}: {summary}")

        if step % dc.eval_interval == 0:
            metrics = evaluate(
                model, teacher, val_loader, dc.eval_iters, device, amp_ctx, mc, dc
            )
            validation(step, metrics["ce"], extra=f"kl {metrics['kl']:.4f}")
            if metrics["ce"] < best_val:
                best_val = metrics["ce"]
                save_and_sync(
                    os.path.join(dc.output_dir, f"{dc.run_name}-best.pt"),
                    model, optimizer, scaler, step, "distill", dc, mc,
                    cfg.tokenizer, tokenizer, metrics["ce"], best_val,
                    stream.state(), phase0, phase_tag,
                    base_checkpoint=base_checkpoint,
                    drive_dir=dc.drive_checkpoint_dir,
                    tokens_seen=tokens_seen,
                    resume_signature=resume_signature,
                )
            torch.cuda.empty_cache()

        if step % dc.save_interval == 0:
            save_and_sync(
                os.path.join(dc.output_dir, f"{dc.run_name}-last.pt"),
                model, optimizer, scaler, step, "distill", dc, mc,
                cfg.tokenizer, tokenizer, None, best_val,
                stream.state(), phase0, phase_tag,
                base_checkpoint=base_checkpoint,
                drive_dir=dc.drive_checkpoint_dir,
                tokens_seen=tokens_seen,
                resume_signature=resume_signature,
            )

    metrics = evaluate(
        model, teacher, val_loader, dc.eval_iters, device, amp_ctx, mc, dc
    )
    best_val = min(best_val, metrics["ce"])
    save_and_sync(
        os.path.join(dc.output_dir, f"{dc.run_name}-final.pt"),
        model, optimizer, scaler, step, "distill", dc, mc,
        cfg.tokenizer, tokenizer, metrics["ce"], best_val,
        stream.state(), phase0, phase_tag,
        base_checkpoint=base_checkpoint,
        drive_dir=dc.drive_checkpoint_dir,
        tokens_seen=tokens_seen,
        resume_signature=resume_signature,
    )
    meter.finalise()
    warning(
        f"Final distillation CE {metrics['ce']:.4f} | KL {metrics['kl']:.4f}"
    )
    flush_checkpoint_syncs()


if __name__ == "__main__":
    main()
