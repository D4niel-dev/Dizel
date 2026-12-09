"""
scripts/check_router_health.py — Gate 1 for a trained v1.6 MoE checkpoint.

Measures per-layer, per-expert top-1 routing share on real validation tokens
(never padded slots) and fails when any expert falls below the configured
floor.  Gate 1 in the v1.6 plan is "no expert below 5%".

Usage:
    python scripts/check_router_health.py \
        --checkpoint checkpoints/dizel-1.6-preview-m1-sft/dizel-1.6-preview-m1-sft-final.pt \
        --val_data data/v16/posttrain/sft_val.jsonl \
        --tokenizer_model tokenizer/qwen2.5 --local_files_only

If ``--val_data`` is omitted, the stable prompt-hash split of ``--data`` is
used, matching the trainer.

Exit code is 0 when every expert clears the floor, 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch

from configs.v16_flash import DIZEL_16_FLASH_CONFIG
from configs.v16_pro import DIZEL_16_PRO_CONFIG
from model.architecture import DizelLM, describe_attention
from training.display_utils import (
    config_table,
    error,
    info,
    ok,
    rule,
    section,
    warning,
)
from training.posttrain_checkpoint_v16 import (
    load_posttrain_checkpoint,
    read_checkpoint_model_config,
)
from training.posttrain_common_v16 import (
    load_jsonl_records,
    make_amp_context,
    split_records_stable,
)
from training.posttrain_data_v16 import (
    ChatSFTDataset,
    prompt_hash_for_record,
    sft_collate_fn,
)
from training.tokenizer_qwen import QwenTokenizer, verify_tokenizer

torch.serialization.add_safe_globals(
    [type(DIZEL_16_FLASH_CONFIG.model), type(DIZEL_16_PRO_CONFIG.model)]
)


def parse_args():
    parser = argparse.ArgumentParser(description="v1.6 router-health gate")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="")
    parser.add_argument("--val_data", default="")
    parser.add_argument("--tokenizer_model", default="tokenizer/qwen2.5")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--val_fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--csv", default="")
    parser.add_argument("--no_fail", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = DIZEL_16_FLASH_CONFIG
    rule("Dizel 1.6 - router health gate")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    # The checkpoint carries its own architecture, so the same gate serves the
    # 435M Preview and expanded tiers without a config swap.
    mc = read_checkpoint_model_config(args.checkpoint)
    if args.threshold is None:
        args.threshold = min(0.05, 0.5 / max(1, int(mc.num_experts)))
    max_length = int(args.max_length or cfg.sft.max_length)
    max_length = min(max_length, int(mc.context_length))

    if not args.val_data and not args.data:
        raise ValueError("Provide --val_data or --data")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info(f"Device : {device}")
    info(f"Attn   : {describe_attention(mc, device)}")
    use_amp, amp_dtype, amp_ctx, _ = make_amp_context(cfg.sft, device)
    info(f"AMP    : {'ON (' + str(amp_dtype).replace('torch.', '') + ')' if use_amp else 'OFF'}")

    tokenizer = QwenTokenizer(
        model_name=args.tokenizer_model,
        local_files_only=args.local_files_only,
    )
    verify_tokenizer(tokenizer)

    if args.val_data:
        records = load_jsonl_records(args.val_data)
        source = args.val_data
    else:
        records = load_jsonl_records(args.data)
        _, records = split_records_stable(
            records,
            args.val_fraction,
            args.seed,
            key_fn=lambda record: prompt_hash_for_record(record, "sft"),
        )
        source = f"{args.data} (stable val split)"

    max_length = int(args.max_length or cfg.sft.max_length)
    max_length = min(max_length, int(mc.context_length))
    dataset = ChatSFTDataset(records, tokenizer, max_length)
    if not dataset:
        raise ValueError("No usable validation records after tokenization")
    section("Data")
    info(f"Records: {len(dataset):,} usable from {source}")

    model = DizelLM(mc).to(device)
    load_posttrain_checkpoint(
        args.checkpoint,
        model,
        tokenizer=tokenizer,
        device=str(device),
        restore_rng=False,
    )
    model.eval()

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        collate_fn=lambda batch: sft_collate_fn(batch, pad_id=tokenizer.pad_id),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    top1 = None
    top2 = None
    entropy_sum = None
    batches = 0
    tokens = 0
    with torch.no_grad():
        for batch in loader:
            x, y, mask = (t.to(device) for t in batch)
            attn = (y != -1).long()
            with amp_ctx:
                _, _, aux = model(
                    x, y, loss_mask=mask, return_aux=True, attention_mask=attn
                )
            if aux is None:
                raise RuntimeError(
                    "Checkpoint has no MoE router statistics; it is a dense model"
                )
            counts1 = aux["top1_counts"].detach().float().cpu()
            counts2 = aux["top2_counts"].detach().float().cpu()
            ent = aux["router_entropy"].detach().float().cpu()
            top1 = counts1 if top1 is None else top1 + counts1
            top2 = counts2 if top2 is None else top2 + counts2
            entropy_sum = ent if entropy_sum is None else entropy_sum + ent
            batches += 1
            tokens += int(aux["num_tokens"])
            if args.max_batches and batches >= args.max_batches:
                break

    layers, experts = top1.shape
    rows = []
    failures = []
    for layer in range(int(layers)):
        total1 = float(top1[layer].sum().item()) or 1.0
        total2 = float(top2[layer].sum().item()) or 1.0
        for expert in range(int(experts)):
            share1 = float(top1[layer, expert].item()) / total1
            share2 = float(top2[layer, expert].item()) / total2
            rows.append((layer, expert, share1, share2))
            if share1 < args.threshold:
                failures.append((layer, expert, share1))

    section("Router utilisation (real tokens)")
    config_table(
        {
            "batches": batches,
            "tokens": f"{tokens:,}",
            "layers": int(layers),
            "experts": int(experts),
            "floor": f"{args.threshold:.1%}",
        }
    )
    for layer in range(int(layers)):
        cells = [
            f"e{expert} {share1:.1%}"
            for lay, expert, share1, _ in rows
            if lay == layer
        ]
        print(f"  layer {layer:>2}: " + "  ".join(cells))
    mean_entropy = float((entropy_sum / max(1, batches)).mean().item())
    info(f"mean router entropy: {mean_entropy:.3f} (max {torch.log(torch.tensor(float(experts))).item():.3f})")

    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as handle:
            handle.write("layer,expert,top1_fraction,top2_fraction\n")
            for layer, expert, share1, share2 in rows:
                handle.write(
                    f"{layer},{expert},{share1:.6f},{share2:.6f}\n"
                )
        ok(f"wrote {args.csv}")

    if failures:
        warning(
            f"{len(failures)} expert/layer pairs below the {args.threshold:.1%} "
            "floor:"
        )
        for layer, expert, share in failures:
            warning(f"  layer {layer}, expert {expert}: {share:.2%}")
        if not args.no_fail:
            error("GATE 1 FAILED")
            return 1
    else:
        ok(f"GATE 1 PASSED: every expert >= {args.threshold:.1%} top-1 share")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
