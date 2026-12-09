"""
training/posttrain_common_v16.py — Small shared runtime for v1.6 post-training.

Only mechanics live here: JSONL loading, deterministic train/val splits,
optimizer construction, a resumable batch stream, and checkpoint side effects.
The phase-specific losses stay in sft_v16.py, distill_v16.py and dpo_v16.py.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import nullcontext
from typing import Callable, Optional

import torch
import torch.optim as optim
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from training.posttrain_checkpoint_v16 import (
    flush_checkpoint_syncs,
    queue_checkpoint_sync,
    save_posttrain_checkpoint,
)

__all__ = [
    "load_jsonl_records",
    "file_sha256",
    "split_indices",
    "split_records",
    "stable_split_fraction",
    "split_records_stable",
    "log_router_health",
    "build_optimizer",
    "make_amp_context",
    "ResumableBatchStream",
    "save_and_sync",
    "flush_checkpoint_syncs",
    "load_hf_token_from_dotenv",
]


def load_hf_token_from_dotenv() -> bool:
    """Load ``HF_TOKEN`` from the repository .env without printing it.

    Colab shell exports are usually enough, but local runs should not require
    the token on the command line.  Existing environment values win, so this
    never overwrites an explicitly supplied token.
    """
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"):
        return False
    candidates = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"),
    ]
    seen = set()
    for path in candidates:
        path = os.path.abspath(path)
        if path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    if key.startswith("export "):
                        key = key[len("export "):].strip()
                    if key not in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
                        continue
                    value = value.strip().strip('"').strip("'")
                    if value:
                        os.environ["HF_TOKEN"] = value
                        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", value)
                        return True
        except OSError:
            continue
    return False


def load_jsonl_records(path: str, limit: Optional[int] = None) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Post-training data not found: {path!r}. Run "
            "`python pipelines/prepare_v16_posttrain.py` first."
        )
    records = []
    bad = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(record, dict):
                records.append(record)
            else:
                bad += 1
            if limit is not None and len(records) >= limit:
                break
    if bad:
        print(f"  [posttrain] skipped {bad:,} malformed JSONL records in {path}")
    return records


def split_indices(count: int, val_fraction: float, seed: int):
    """Return deterministic ``(train_indices, val_indices)`` for a dataset.

    The split is defined once here so offline data filters and the trainers
    cannot silently disagree about which records are held out.  A dataset with
    more than one record always reserves at least one validation record.
    """
    if count <= 0:
        raise ValueError("Cannot split an empty post-training dataset")
    order = list(range(count))
    rng = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(order), generator=rng).tolist()
    n_val = int(count * max(0.0, min(0.5, float(val_fraction))))
    if count > 1:
        n_val = max(1, n_val)
    else:
        n_val = 0
    n_train = count - n_val
    return order[:n_train], order[n_train:]


def split_records(records: list[dict], val_fraction: float, seed: int):
    """Deterministic split; always leaves at least one training example."""
    train_indices, val_indices = split_indices(len(records), val_fraction, seed)
    return (
        [records[index] for index in train_indices],
        [records[index] for index in val_indices],
    )


def file_sha256(path: str) -> str:
    """Streaming SHA-256 used to lock a resume to its exact input file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_split_fraction(key: str, seed: int) -> float:
    """Map a stable record key to [0, 1) independently of file order.

    Using a threshold rather than a per-file shuffle keeps the same record on
    the same side of the split across SFT, KD, and DPO even though each phase
    materialises a different subset of the corpus.
    """
    if not key:
        raise ValueError("stable_split_fraction requires a non-empty key")
    digest = hashlib.sha256(f"{int(seed)}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_records_stable(
    records: list[dict],
    val_fraction: float,
    seed: int,
    key_fn: Callable[[dict], str],
):
    """Hash-threshold split shared by every post-training phase.

    ``key_fn`` must return the same key for a conversation and for a DPO pair
    derived from it (see ``prompt_hash_for_record``).  Records whose key is
    missing fall back to their position, which is still deterministic for a
    single file but cannot align across phases.
    """
    if not records:
        raise ValueError("Cannot split an empty post-training dataset")
    fraction = max(0.0, min(0.5, float(val_fraction)))
    keyed = []
    for index, record in enumerate(records):
        key = key_fn(record) or f"index:{index}"
        keyed.append((stable_split_fraction(key, seed), index, record))

    val_rows = [row for row in keyed if row[0] < fraction]
    train_rows = [row for row in keyed if row[0] >= fraction]

    # A threshold can produce an empty side on a tiny or skewed dataset.
    # Move exactly one record so callers always have both sides.
    if len(records) > 1 and not val_rows:
        train_rows.sort(key=lambda row: (row[0], row[1]))
        val_rows = [train_rows.pop(0)]
    if len(records) > 1 and not train_rows:
        val_rows.sort(key=lambda row: (row[0], row[1]))
        train_rows = [val_rows.pop()]

    return (
        [record for _, _, record in train_rows],
        [record for _, _, record in val_rows],
    )


def log_router_health(aux, step: int, csv_path: Optional[str] = None):
    """Format router utilization and append per-expert rows to a CSV.

    Gate 1 ("no expert below 5%") must be measured on real tokens, so callers
    pass the aux dict produced by a forward with ``attention_mask``.  Returns
    a compact console summary, or ``None`` when the model is dense.
    """
    if not aux or "top1_counts" not in aux:
        return None
    top1 = aux["top1_counts"].detach().float().cpu()
    top2 = aux["top2_counts"].detach().float().cpu()
    entropy = aux["router_entropy"].detach().float().cpu()
    num_layers = int(top1.shape[0])
    min_share = float("inf")
    max_share = 0.0
    rows = []
    for layer in range(num_layers):
        total1 = float(top1[layer].sum().item()) or 1.0
        total2 = float(top2[layer].sum().item()) or 1.0
        for expert in range(int(top1.shape[1])):
            share1 = float(top1[layer, expert].item()) / total1
            share2 = float(top2[layer, expert].item()) / total2
            min_share = min(min_share, share1)
            max_share = max(max_share, share1)
            rows.append((step, layer, expert, share1, share2))
    if csv_path:
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", encoding="utf-8", newline="") as handle:
            if write_header:
                handle.write(
                    "step,layer,expert,top1_fraction,top2_fraction\n"
                )
            for row in rows:
                handle.write(
                    f"{row[0]},{row[1]},{row[2]},{row[3]:.6f},{row[4]:.6f}\n"
                )
    mean_entropy = float(entropy.mean().item()) if num_layers else 0.0
    return (
        f"router top1 min {min_share:.3f} max {max_share:.3f} "
        f"entropy {mean_entropy:.3f}"
    )


def build_optimizer(model, cfg) -> optim.Optimizer:
    decay, no_decay = [], []
    is_cuda = False
    for _, param in model.named_parameters():
        if param.is_cuda:
            is_cuda = True
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": float(cfg.weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kind = str(getattr(cfg, "optim", "adamw") or "adamw").lower()
    if kind == "adamw8bit":
        if is_cuda:
            try:
                import bitsandbytes as bnb  # type: ignore[import-not-found]

                return bnb.optim.AdamW8bit(
                    groups,
                    lr=float(cfg.lr),
                    betas=(0.9, 0.95),
                    eps=1e-8,
                )
            except ImportError:
                print(
                    "  [posttrain] bitsandbytes not installed; falling back to fp32 AdamW"
                )
        else:
            print("  [posttrain] adamw8bit requires CUDA; using fp32 AdamW on CPU")
    elif kind != "adamw":
        raise ValueError(f"Unsupported optimizer {kind!r}; expected 'adamw' or 'adamw8bit'")
    return optim.AdamW(
        groups,
        lr=float(cfg.lr),
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def make_amp_context(cfg, device):
    use_amp = bool(cfg.use_amp) and device.type == "cuda"
    amp_dtype = torch.float32
    if use_amp:
        # ``is_bf16_supported()`` includes software emulation by default in
        # recent PyTorch, which is unusably slow on pre-Ampere GPUs (T4).
        native_bf16 = False
        if str(cfg.amp_dtype) == "bfloat16" and torch.cuda.is_bf16_supported():
            try:
                native_bf16 = torch.cuda.is_bf16_supported(
                    including_emulation=False
                )
            except TypeError:
                major, _ = torch.cuda.get_device_capability(device)
                native_bf16 = major >= 8
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        amp_ctx = nullcontext()
    scaler = GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16)
    )
    return use_amp, amp_dtype, amp_ctx, scaler


class ResumableBatchStream:
    """Deterministic, resumable epoch stream for map-style datasets.

    Each epoch uses ``seed + epoch`` for its DataLoader generator.  On resume,
    the stream skips the number of already-consumed batches in the saved epoch.
    The model RNG is restored separately by the checkpoint loader.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        collate_fn: Callable,
        seed: int,
        num_workers: int = 0,
        drop_last: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.collate_fn = collate_fn
        self.seed = int(seed)
        self.num_workers = int(num_workers)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.batch_index = 0
        self._iterator = None
        self._skip = 0

    def state(self) -> dict:
        return {"epoch": int(self.epoch), "batch_index": int(self.batch_index)}

    def load_state(self, state: Optional[dict]) -> None:
        if not state:
            return
        self.epoch = int(state.get("epoch", 0))
        self.batch_index = int(state.get("batch_index", 0))
        self._skip = self.batch_index
        self._iterator = None

    def _make_loader(self, epoch: int):
        generator = torch.Generator().manual_seed(self.seed + int(epoch))
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=self.drop_last,
        )

    def _new_iterator(self):
        iterator = iter(self._make_loader(self.epoch))
        if self._skip:
            for _ in range(self._skip):
                try:
                    next(iterator)
                except StopIteration:
                    break
            self._skip = 0
        self._iterator = iterator

    def next_batch(self):
        if self._iterator is None:
            self._new_iterator()
        try:
            batch = next(self._iterator)
        except StopIteration:
            self.epoch += 1
            self.batch_index = 0
            self._skip = 0
            self._iterator = iter(self._make_loader(self.epoch))
            batch = next(self._iterator)
        self.batch_index += 1
        return batch


def save_and_sync(
    path: str,
    model,
    optimizer,
    scaler,
    step: int,
    phase: str,
    phase_cfg,
    model_cfg,
    tokenizer_cfg,
    tokenizer,
    val_loss: Optional[float],
    best_val: Optional[float],
    dataset_state: Optional[dict],
    phase0: Optional[int],
    phase_tag: Optional[str],
    base_checkpoint: Optional[str] = None,
    reference_checkpoint: Optional[str] = None,
    drive_dir: str = "",
    tokens_seen: Optional[int] = None,
    resume_signature: Optional[dict] = None,
    extra_meta: Optional[dict] = None,
):
    save_posttrain_checkpoint(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        step=step,
        phase=phase,
        phase_cfg=phase_cfg,
        model_cfg=model_cfg,
        tokenizer_cfg=tokenizer_cfg,
        path=path,
        tokenizer=tokenizer,
        val_loss=val_loss,
        best_val=best_val,
        dataset_state=dataset_state,
        phase0=phase0,
        phase_tag=phase_tag,
        base_checkpoint=base_checkpoint,
        reference_checkpoint=reference_checkpoint,
        tokens_seen=tokens_seen,
        resume_signature=resume_signature,
        extra_meta=extra_meta,
    )
    if drive_dir:
        queue_checkpoint_sync(path, drive_dir)
    return path
