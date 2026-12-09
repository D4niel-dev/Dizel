"""Sync local v1.6 code and data hard-links into ``upload/v1.6/``.

Run from the repository root before uploading ``upload/v1.6/`` to Google Drive:

    python scripts/sync_upload_v16.py

What it does:
1. Copies the self-contained v1.6 training/pipeline/test bundle into
   ``upload/v1.6/code/`` (removing any ``__pycache__`` directories).
2. Regenerates ``upload/v1.6/code/checksums.sha256`` with LF line endings so
   Colab's ``sha256sum --quiet -c checksums.sha256`` check passes.
3. Refreshes ``upload/v1.6/data/`` hard-links from ``data/v16/`` (``train/``,
   ``val/``, ``holdout/``, ``posttrain/`` deliverables, and top-level manifests,
   excluding ``source_tokens/`` and ``posttrain/filtered|state`` scratch).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CODE_FILES = [
    "config.py",
    "configs/__init__.py",
    "configs/v16_flash.py",
    "configs/v16_pro.py",
    "model/__init__.py",
    "model/architecture.py",
    "model/lora_merge.py",
    "model/moe.py",
    "model/registry.py",
    "model/rope.py",
    "pipelines/clean_v15_data.py",
    "pipelines/identity_guard.py",
    "pipelines/prepare_v16_data.py",
    "pipelines/prepare_v16_posttrain.py",
    "scripts/check_router_health.py",
    "scripts/convert_to_gguf.py",
    "scripts/eval_holdout_bpb.py",
    "scripts/expand_v16_checkpoint.py",
    "scripts/rebuild_sidecar.py",
    "scripts/score_dpo_pairs_v16.py",
    "scripts/smoke_test_reward_filter_cli.py",
    "scripts/smoke_test_v16.py",
    "scripts/smoke_test_v16_pro.py",
    "scripts/sync_upload_v16.py",
    "scripts/test_convert_gguf.py",
    "scripts/test_expand_v16.py",
    "scripts/test_reward_filter_v16.py",
    "scripts/test_v16_mix.py",
    "scripts/test_v16_posttrain.py",
    "scripts/validate_v16_posttrain.py",
    "tokenizer/qwen2.5/tokenizer.json",
    "tokenizer/qwen2.5/tokenizer_config.json",
    "training/__init__.py",
    "training/dataset.py",
    "training/display_utils.py",
    "training/distill_v16.py",
    "training/dpo_v16.py",
    "training/grpo_v16.py",
    "training/posttrain_checkpoint_v16.py",
    "training/posttrain_common_v16.py",
    "training/posttrain_data_v16.py",
    "training/pretokenized.py",
    "training/pretrain.py",
    "training/pretrain_v16.py",
    "training/sft_v16.py",
    "training/tokenizer_qwen.py",
]

DATA_TOP_FILES = [
    "manifest.json",
    "sources.json",
    "checksums.sha256",
    "verification.json",
]
DATA_DIRS = ["train", "val", "holdout"]
POSTTRAIN_FILES = [
    "sft.jsonl",
    "distill.jsonl",
    "dpo.jsonl",
    "dpo_rm_filtered.jsonl",
    "dpo_rm_val.jsonl",
    "dpo_rm_report.json",
    "grpo.jsonl",
    "manifest.json",
    "audit.json",
]


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sync_code(upload_code_dir: str) -> int:
    os.makedirs(upload_code_dir, exist_ok=True)
    for root, dirs, _ in os.walk(upload_code_dir):
        for d in list(dirs):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(root, d))
                dirs.remove(d)

    for rel in CODE_FILES:
        src = os.path.join(ROOT, *rel.split("/"))
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing source file: {src}")
        dst = os.path.join(upload_code_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    hashed_rels = sorted([*CODE_FILES, "requirements-train.txt"])
    lines = []
    for rel in hashed_rels:
        full = os.path.join(upload_code_dir, *rel.split("/"))
        if not os.path.isfile(full):
            raise FileNotFoundError(f"Missing bundle file for checksum: {full}")
        lines.append(f"{sha256_file(full)}  {rel}")

    checksums_path = os.path.join(upload_code_dir, "checksums.sha256")
    with open(checksums_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return len(lines)


def sync_data(src_data_dir: str, dst_data_dir: str) -> int:
    if not os.path.isdir(src_data_dir):
        return 0
    linked = 0
    os.makedirs(dst_data_dir, exist_ok=True)

    for name in DATA_TOP_FILES:
        src = os.path.join(src_data_dir, name)
        if os.path.isfile(src):
            link_or_copy(src, os.path.join(dst_data_dir, name))
            linked += 1

    for sub in DATA_DIRS:
        src_sub = os.path.join(src_data_dir, sub)
        dst_sub = os.path.join(dst_data_dir, sub)
        if not os.path.isdir(src_sub):
            continue
        if os.path.isdir(dst_sub):
            shutil.rmtree(dst_sub)
        os.makedirs(dst_sub, exist_ok=True)
        for root, _, files in os.walk(src_sub):
            for fname in files:
                s = os.path.join(root, fname)
                rel = os.path.relpath(s, src_sub)
                link_or_copy(s, os.path.join(dst_sub, rel))
                linked += 1

    src_post = os.path.join(src_data_dir, "posttrain")
    dst_post = os.path.join(dst_data_dir, "posttrain")
    if os.path.isdir(src_post):
        if os.path.isdir(dst_post):
            shutil.rmtree(dst_post)
        os.makedirs(dst_post, exist_ok=True)
        for name in POSTTRAIN_FILES:
            s = os.path.join(src_post, name)
            if os.path.isfile(s):
                link_or_copy(s, os.path.join(dst_post, name))
                linked += 1
    return linked


def verify_checksums(upload_code_dir: str) -> int:
    checksums_path = os.path.join(upload_code_dir, "checksums.sha256")
    raw = open(checksums_path, "rb").read()
    if b"\r\n" in raw:
        raise ValueError("checksums.sha256 contains CRLF; Linux sha256sum will fail")
    checked = 0
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        actual = sha256_file(os.path.join(upload_code_dir, *rel.split("/")))
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {rel}: {actual} != {expected}")
        checked += 1
    return checked


def main() -> int:
    upload_root = os.path.join(ROOT, "upload", "v1.6")
    code_dir = os.path.join(upload_root, "code")
    data_dir = os.path.join(upload_root, "data")
    src_data = os.path.join(ROOT, "data", "v16")

    n_code = sync_code(code_dir)
    n_verified = verify_checksums(code_dir)
    n_data = sync_data(src_data, data_dir)
    print(f"Synced {n_code} code files -> upload/v1.6/code/ (verified {n_verified} LF SHA-256 entries)")
    print(f"Hard-linked {n_data} data files -> upload/v1.6/data/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
