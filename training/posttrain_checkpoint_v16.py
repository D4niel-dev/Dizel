"""
training/posttrain_checkpoint_v16.py — v1.6 checkpoint helpers for SFT/KD/DPO.

The pre-training saver is tied to ``PretrainConfigV16Flash`` because it writes
a pretraining scheduler block.  Post-training needs the same on-disk contract
(model config, tokenizer hash, optimizer/scaler, RNG, dataset position, phase
metadata) without pretending to be a pre-training run.  This module keeps the
contract in one place and delegates loading to ``load_checkpoint_v16``.
"""

from __future__ import annotations

import atexit
import dataclasses
import hashlib
import json
import os
import shutil
import threading
from typing import Optional

import torch
import torch.optim as optim

from configs.v16_flash import (
    DPOConfigV16Flash,
    DistillConfigV16Flash,
    ModelConfigV16Flash,
    SFTConfigV16Flash,
)
from training.pretrain_v16 import (
    FORMAT_VERSION,
    _finite_or_none,
    _rng_state,
    _write_json_atomic,
    git_commit,
    load_checkpoint_v16,
)
from training.display_utils import error


__all__ = [
    "POSTTRAIN_FORMAT_VERSION",
    "missing_checkpoint_message",
    "read_checkpoint_model_config",
    "make_schedule_tag",
    "make_resume_signature",
    "diff_resume_signature",
    "posttrain_config_hash",
    "save_posttrain_checkpoint",
    "rebuild_sidecar",
    "load_posttrain_checkpoint",
    "queue_checkpoint_sync",
    "flush_checkpoint_syncs",
]

POSTTRAIN_FORMAT_VERSION = FORMAT_VERSION


def missing_checkpoint_message(path: str) -> str:
    """Explain a missing checkpoint without hiding the likely cause.

    A sidecar that exists while its weights do not is the signature of an
    interrupted multi-GB save, not a wrong path: the small JSON completes
    while the weight file is still being written or uploaded, and a runtime
    that ends before the blob lands leaves the sidecar behind alone.
    """
    message = f"Checkpoint not found: {path}"
    sidecar = path + ".json"
    if os.path.isfile(sidecar):
        message += (
            f"\n  A sidecar exists at {sidecar} but its weights do not. That "
            "is an interrupted save: the small JSON completed while the "
            "multi-GB weight file was still being written or uploaded "
            "(Google Drive buffers large copies), and the runtime ended "
            "before the weights landed. A sidecar alone cannot be resumed."
        )
    return message


def read_checkpoint_model_config(path: str) -> ModelConfigV16Flash:
    """Return the architecture config stored inside a v1.6 checkpoint.

    Every v1.6 saver writes ``model_cfg`` alongside the weights, so a
    checkpoint is self-describing.  Post-training entry points build their
    model from this instead of the global tier config: the same code bundle
    then serves the 435M Preview and any expanded checkpoint, and a stale
    global config cannot silently build a model with the wrong shape (the
    loader would only reject it after paying to construct it).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(missing_checkpoint_message(path))
    ckpt = torch.load(
        path, map_location="cpu", mmap=True, weights_only=False
    )
    model_cfg = ckpt.get("model_cfg")
    if model_cfg is None:
        raise ValueError(
            f"Checkpoint '{os.path.basename(path)}' has no model_cfg; it is "
            "not a Dizel 1.6 checkpoint."
        )
    return model_cfg


def make_schedule_tag(
    phase: str,
    max_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
) -> str:
    """Stable identifier for a post-training phase's LR schedule."""
    return (
        f"v16-post|{phase}|b={int(max_steps)}|lr={float(lr)!r}|"
        f"min={float(min_lr)!r}|w={int(warmup_steps)}"
    )


def _as_dict(value):
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, dict):
        return value
    return vars(value)


def posttrain_config_hash(model_cfg, tokenizer_cfg, phase: str, phase_cfg) -> str:
    payload = {
        "phase": phase,
        "model": _as_dict(model_cfg),
        "tokenizer": _as_dict(tokenizer_cfg),
        "phase_config": _as_dict(phase_cfg),
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_resume_signature(
    phase: str,
    phase_cfg,
    data_sha256: str,
    val_data_sha256: Optional[str] = None,
    reference_sha256: Optional[str] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Material fields that must not change silently across a resume.

    Paths and output locations are deliberately excluded: moving a checkpoint
    or writing to a new directory must not invalidate a resume.  Everything
    that changes the data stream, objective, or numeric behaviour is included.
    """
    signature = {
        "phase": str(phase),
        "data_sha256": str(data_sha256),
        "val_data_sha256": val_data_sha256 or "",
        "max_length": int(phase_cfg.max_length),
        "batch_size": int(phase_cfg.batch_size),
        "grad_accum": int(phase_cfg.grad_accum),
        "seed": int(phase_cfg.seed),
        "val_fraction": float(phase_cfg.val_fraction),
        "max_steps": int(phase_cfg.max_steps),
        "warmup_steps": int(phase_cfg.warmup_steps),
        "lr": float(phase_cfg.lr),
        "min_lr": float(phase_cfg.min_lr),
        "amp_dtype": str(phase_cfg.amp_dtype),
    }
    for name in (
        "kl_weight",
        "temperature",
        "beta",
        "label_smoothing",
        "clip_eps",
        "kl_coef",
        "rollout_temperature",
        "rollout_top_p",
        "format_bonus",
    ):
        if hasattr(phase_cfg, name):
            signature[name] = float(getattr(phase_cfg, name))
    for name in ("group_size", "max_new_tokens", "max_prompt_length"):
        if hasattr(phase_cfg, name):
            signature[name] = int(getattr(phase_cfg, name))
    if reference_sha256:
        signature["reference_sha256"] = str(reference_sha256)
    if extra:
        signature.update(extra)
    return signature


def diff_resume_signature(expected: dict, saved: dict) -> list[str]:
    """Human-readable differences between a saved and a current signature."""
    differences = []
    for key in sorted(set(expected) | set(saved)):
        if expected.get(key) != saved.get(key):
            differences.append(
                f"{key}: checkpoint={saved.get(key)!r} current={expected.get(key)!r}"
            )
    return differences


def _sidecar_payload(ckpt: dict) -> dict:
    """Public metadata written beside every checkpoint.

    Derived entirely from the checkpoint dict so the saver and
    :func:`rebuild_sidecar` cannot drift apart.
    """
    sidecar = {
        "step": int(ckpt.get("step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "val_loss": _finite_or_none(ckpt.get("val_loss")),
        "best_val": _finite_or_none(ckpt.get("best_val")),
        "phase": ckpt.get("phase"),
        "config_hash": ckpt.get("config_hash"),
        "tokenizer_hash": ckpt.get("tokenizer_hash"),
        "chat_format": ckpt.get("chat_format"),
        "supports_system_prompt": ckpt.get("supports_system_prompt"),
        "git_commit": ckpt.get("git_commit"),
        "num_experts": ckpt.get("num_experts"),
        "top_k": ckpt.get("top_k"),
        "arch_version": ckpt.get("arch_version"),
        "release_stage": ckpt.get("release_stage"),
    }
    if ckpt.get("dataset_state") is not None:
        sidecar["dataset_state"] = ckpt["dataset_state"]
    return sidecar


def save_posttrain_checkpoint(
    model,
    optimizer: Optional[optim.Optimizer],
    scaler,
    step: int,
    phase: str,
    phase_cfg,
    model_cfg,
    tokenizer_cfg,
    path: str,
    tokenizer=None,
    val_loss: Optional[float] = None,
    best_val: Optional[float] = None,
    dataset_state: Optional[dict] = None,
    phase0: Optional[int] = None,
    phase_tag: Optional[str] = None,
    base_checkpoint: Optional[str] = None,
    reference_checkpoint: Optional[str] = None,
    extra_meta: Optional[dict] = None,
    tokens_seen: Optional[int] = None,
    resume_signature: Optional[dict] = None,
) -> str:
    """Atomically save a v1.6 post-training checkpoint and JSON sidecar."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tokenizer_name = getattr(tokenizer, "model_name", None)
    tokenizer_hash = tokenizer.fingerprint() if tokenizer is not None else None
    vocab_size = (
        len(tokenizer) if tokenizer is not None else int(model_cfg.vocab_size)
    )
    scaler_state = (
        scaler.state_dict()
        if scaler is not None and scaler.is_enabled()
        else None
    )
    scheduler = {
        "type": "cosine_warmup",
        "phase": phase,
        "max_steps": int(getattr(phase_cfg, "max_steps", 0)),
        "warmup_steps": int(getattr(phase_cfg, "warmup_steps", 0)),
        "lr": float(getattr(phase_cfg, "lr", 0.0)),
        "min_lr": float(getattr(phase_cfg, "min_lr", 0.0)),
    }
    ckpt = {
        "step": int(step),
        "tokens_seen": int(tokens_seen or 0),
        "val_loss": val_loss,
        "best_val": best_val,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state": scaler_state,
        "model_cfg": model_cfg,
        "_format_version": POSTTRAIN_FORMAT_VERSION,
        "arch_version": "dizel-1.6-preview-m1",
        "release_stage": "preview",
        "phase": phase,
        "config_hash": posttrain_config_hash(
            model_cfg, tokenizer_cfg, phase, phase_cfg
        ),
        "git_commit": git_commit(),
        "vocab_size": int(vocab_size),
        "tokenizer_name": tokenizer_name,
        "tokenizer_hash": tokenizer_hash,
        # The loader defaults v1.6 to ChatML + system turns anyway; writing
        # the flags makes the contract explicit for readers and future
        # non-v1.6 formats.
        "chat_format": "chatml",
        "supports_system_prompt": True,
        "num_experts": int(getattr(model_cfg, "num_experts", 1)),
        "top_k": int(getattr(model_cfg, "top_k", 1)),
        "router": {
            "aux_loss_coef": float(getattr(model_cfg, "router_aux_loss_coef", 0.0)),
            "z_loss_coef": float(getattr(model_cfg, "router_z_loss_coef", 0.0)),
            "dropless": True,
        },
        "scheduler": scheduler,
        "rng_state": _rng_state(),
    }
    if dataset_state is not None:
        ckpt["dataset_state"] = dataset_state
    if phase0 is not None:
        ckpt["phase0"] = int(phase0)
    if phase_tag is not None:
        ckpt["phase_tag"] = phase_tag
    if base_checkpoint:
        ckpt["base_checkpoint"] = base_checkpoint
    if reference_checkpoint:
        ckpt["reference_checkpoint"] = reference_checkpoint
    if resume_signature:
        ckpt["resume_signature"] = resume_signature
    if extra_meta:
        ckpt.update(extra_meta)

    tmp = path + ".tmp"
    try:
        torch.save(ckpt, tmp)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise

    _write_json_atomic(path + ".json", _sidecar_payload(ckpt))
    print(f"  checkpoint saved -> {os.path.basename(path)} (step={step:,})")
    return path


def rebuild_sidecar(path: str) -> str:
    """Regenerate ``<checkpoint>.json`` from the checkpoint's own metadata.

    The sidecar is convenience data: the loader reads the ``.pt`` and never
    opens it.  A lost or stale sidecar (for example after a runtime reset, or
    when only the weights were copied to Drive) can therefore be rebuilt
    without paying to materialise the model weights.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(missing_checkpoint_message(path))
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    _write_json_atomic(path + ".json", _sidecar_payload(ckpt))
    print(
        f"  sidecar rebuilt -> {os.path.basename(path)}.json "
        f"(step={int(ckpt.get('step', 0)):,})"
    )
    return path + ".json"


def load_posttrain_checkpoint(
    path: str,
    model,
    optimizer=None,
    scaler=None,
    tokenizer=None,
    device: str = "cpu",
    restore_rng: bool = True,
    expected_phase: Optional[str] = None,
    resume_signature: Optional[dict] = None,
):
    """Load a v1.6 checkpoint and expose post-training metadata.

    ``restore_rng=False`` is used for frozen reference models: loading a
    reference must never clobber the RNG state restored for the policy run.

    ``expected_phase`` and ``resume_signature`` enforce the resume contract.
    A checkpoint saved before signatures existed is accepted with a warning;
    a checkpoint whose phase or material fields differ is rejected.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(missing_checkpoint_message(path))
    state = load_checkpoint_v16(
        path,
        model,
        optimizer=optimizer,
        scaler=scaler,
        tokenizer=tokenizer,
        device=device,
        restore_rng=restore_rng,
    )
    saved_phase = state.get("phase")
    if expected_phase is not None and saved_phase not in (None, expected_phase):
        raise ValueError(
            f"Checkpoint '{os.path.basename(path)}' belongs to phase "
            f"{saved_phase!r}, but this run is {expected_phase!r}. "
            "Use --base_checkpoint for a new phase."
        )
    if resume_signature is not None:
        saved_signature = state.get("resume_signature")
        if not saved_signature:
            print(
                "  [posttrain] warning: checkpoint has no resume_signature; "
                "resuming without material-field validation"
            )
        else:
            differences = diff_resume_signature(
                resume_signature, saved_signature
            )
            if differences:
                raise ValueError(
                    "Resume signature mismatch; refusing to continue with a "
                    "different data stream or objective:\n  "
                    + "\n  ".join(differences)
                )
    return state


def _copy_checkpoint_to_drive(
    local_path: str, drive_dir: str, destination: str
) -> str:
    """Copy one checkpoint + sidecar to Drive, verified by size.

    The pair is snapshotted with hard links first: the trainer may replace
    ``path`` and ``path.json`` with the next step while a 5 GB copy is in
    flight, and the backup must contain one consistent step.  Size (not
    SHA-256) is verified because DriveFS serves the read-back from its local
    cache, so re-hashing doubles the traffic without proving durability.
    """
    os.makedirs(drive_dir, exist_ok=True)
    suffix = f".sync-{os.getpid()}-{threading.get_ident()}"
    snapshot = local_path + suffix
    snapshot_sidecar = snapshot + ".json"
    try:
        try:
            os.link(local_path, snapshot)
        except OSError:
            shutil.copy2(local_path, snapshot)
        if os.path.exists(local_path + ".json"):
            try:
                os.link(local_path + ".json", snapshot_sidecar)
            except OSError:
                shutil.copy2(local_path + ".json", snapshot_sidecar)

        size = os.path.getsize(snapshot)
        tmp = destination + ".tmp"
        shutil.copy2(snapshot, tmp)
        copied = os.path.getsize(tmp)
        if copied != size:
            raise RuntimeError(f"size {copied}/{size} bytes")
        os.replace(tmp, destination)

        if os.path.exists(snapshot_sidecar):
            sidecar_dst = destination + ".json"
            sidecar_tmp = sidecar_dst + ".tmp"
            shutil.copy2(snapshot_sidecar, sidecar_tmp)
            os.replace(sidecar_tmp, sidecar_dst)
    finally:
        for leftover in (snapshot, snapshot_sidecar):
            try:
                os.remove(leftover)
            except OSError:
                pass
    print(f"  drive sync -> {destination} ({size / 1e9:.2f} GB)")
    return destination


class _DriveSyncQueue:
    """Latest-wins background copier for Drive checkpoint backups.

    Colab's DriveFS acknowledges a write into a local cache and flushes it to
    Google afterwards.  A synchronous 5 GB copy therefore stalls the step loop
    for tens of minutes and can fail under cache backpressure, while a failed
    backup raises through the save path and kills a healthy run.  Backups must
    not gate training: copies run on one background thread, only the newest
    checkpoint per destination is kept, and failures are reported without
    interrupting training.  ``flush()`` (also registered with ``atexit``)
    waits for the final copy before the process exits.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: dict[str, tuple[str, str]] = {}
        self._stop = False
        self._thread: Optional[threading.Thread] = None

    def submit(self, local_path: str, drive_dir: str) -> str:
        local_path = os.path.abspath(local_path)
        drive_dir = os.path.abspath(drive_dir)
        destination = os.path.join(drive_dir, os.path.basename(local_path))
        if os.path.normcase(local_path) == os.path.normcase(destination):
            return destination
        with self._condition:
            self._pending[destination] = (local_path, drive_dir)
            if self._thread is None or not self._thread.is_alive():
                self._stop = False
                self._thread = threading.Thread(
                    target=self._run, name="drive-checkpoint-sync", daemon=True
                )
                self._thread.start()
            self._condition.notify()
        return destination

    def flush(self) -> None:
        with self._condition:
            self._stop = True
            self._condition.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._stop:
                    self._condition.wait()
                if not self._pending:
                    return
                pending = list(self._pending.items())
                self._pending.clear()
            for destination, (local_path, drive_dir) in pending:
                try:
                    _copy_checkpoint_to_drive(local_path, drive_dir, destination)
                except Exception as exc:  # noqa: BLE001 - a backup must not kill a run
                    error(f"Drive checkpoint sync failed -> {destination}: {exc}")


_DRIVE_SYNC_QUEUE: Optional["_DriveSyncQueue"] = None


def _drive_sync_queue() -> "_DriveSyncQueue":
    global _DRIVE_SYNC_QUEUE
    if _DRIVE_SYNC_QUEUE is None:
        _DRIVE_SYNC_QUEUE = _DriveSyncQueue()
        atexit.register(_DRIVE_SYNC_QUEUE.flush)
    return _DRIVE_SYNC_QUEUE


def queue_checkpoint_sync(local_path: str, drive_checkpoint_dir: str):
    """Queue a background, size-verified copy of a checkpoint to Drive."""
    if not drive_checkpoint_dir:
        return None
    return _drive_sync_queue().submit(local_path, drive_checkpoint_dir)


def flush_checkpoint_syncs() -> None:
    """Wait until every queued Drive copy has finished."""
    if _DRIVE_SYNC_QUEUE is not None:
        _DRIVE_SYNC_QUEUE.flush()
