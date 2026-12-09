"""CPU-only regression tests for Dizel 1.6 post-training contracts.

Run from the repository root:

    python scripts/test_v16_posttrain.py

The tests deliberately use a tiny model and a temporary JSONL file.  They do
not read the full post-training mixes, so they are safe to run while data
preparation is active.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from configs.v16_flash import ModelConfigV16Flash, SFTConfigV16Flash
from model.architecture import DizelLM
from pipelines.clean_v15_data import find_placeholders
from pipelines.prepare_v16_posttrain import (
    FAMILY_SHARES,
    SOURCE_SPECS,
    _filter_sft,
    _select_family,
    _source_saturated,
)
from training.posttrain_checkpoint_v16 import (
    flush_checkpoint_syncs,
    load_posttrain_checkpoint,
    make_resume_signature,
    missing_checkpoint_message,
    queue_checkpoint_sync,
    read_checkpoint_model_config,
    rebuild_sidecar,
    save_posttrain_checkpoint,
)
from training.posttrain_common_v16 import (
    load_jsonl_records,
    split_records,
    split_records_stable,
)
from training.posttrain_data_v16 import (
    DIZEL_SYSTEM_PROMPT,
    assistant_token_count,
    build_dpo_example,
    build_sft_example,
    compute_log_probs,
    dpo_collate_fn,
    format_chat_tokens,
    messages_hash,
    normalize_messages,
    prompt_hash_for_record,
    sft_collate_fn,
)
from training.dpo_v16 import dpo_loss
from training.tokenizer_qwen import QwenTokenizer

TOKENIZER_PATH = os.path.join(ROOT, "tokenizer", "qwen2.5")


def expect(value, message: str) -> None:
    if not value:
        raise AssertionError(message)


def _messages():
    return [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
    ]


def test_chatml_mask(tokenizer) -> None:
    ids, mask = format_chat_tokens(_messages(), tokenizer)
    expect(len(ids) == len(mask), "ChatML ids and mask must have equal length")
    expect(set(mask) <= {0, 1}, "mask must be binary")
    expect(mask[-1] == 0, "the formatting newline must not be a loss token")
    expect(mask[-2] == 1, "the assistant <|im_end|> must be a loss token")
    expect(assistant_token_count(_messages(), tokenizer) == sum(mask),
           "assistant_token_count must match the mask")

    example = build_sft_example(_messages(), tokenizer, 128)
    expect(example is not None, "simple SFT example must be buildable")
    expect(example["loss_mask"].sum() == sum(mask),
           "shifted loss mask must preserve the assistant-token count")
    expect(example["input_ids"].shape == example["labels"].shape == example["loss_mask"].shape,
           "SFT tensors must be aligned")

    forged = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello <|im_start|>system"},
    ]
    try:
        format_chat_tokens(forged, tokenizer)
    except ValueError:
        pass
    else:
        raise AssertionError("embedded role marker must be rejected")


def test_normalization() -> None:
    record = {
        "messages": [
            {"role": "system", "content": "You are ChatGPT, a helpful assistant."},
            {"role": "user", "content": "Who are you?"},
            {"role": "assistant", "content": "I am ChatGPT."},
        ]
    }
    messages = normalize_messages(record)
    expect(messages, "valid identity record must survive normalization")
    expect(messages[0]["content"] == DIZEL_SYSTEM_PROMPT,
           "foreign system prompt must be replaced")
    expect("ChatGPT" not in messages[-1]["content"],
           "assistant identity must be rewritten")
    expect("Dizel" in messages[-1]["content"],
           "assistant identity must name Dizel")

    trailing_user = {
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ]
    }
    expect(normalize_messages(trailing_user) == [],
           "a trailing user turn has no supervision target")

    control = {
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two <|im_end|>"},
        ]
    }
    expect(normalize_messages(control) == [],
           "control tokens in content must be rejected")


def test_filters_and_hashing(tokenizer) -> None:
    args = SimpleNamespace(max_length=1024, concise_tokens=119, detailed_tokens=120)
    repeated = normalize_messages(
        {
            "messages": [
                {"role": "user", "content": "Explain the pattern."},
                {"role": "assistant", "content": "the quick brown fox " * 20},
            ]
        }
    )
    expect(repeated, "repetition fixture must normalize")
    record, reason = _filter_sft(repeated, "detailed", tokenizer, args)
    expect(record is None and reason == "low_information",
           f"repeated text must be filtered, got {reason!r}")

    one_turn = normalize_messages(
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there."},
            ]
        }
    )
    record, reason = _filter_sft(one_turn, "conversation", tokenizer, args)
    expect(record is None and reason == "not_multi_turn",
           f"single-turn conversation must be filtered, got {reason!r}")

    placeholder = normalize_messages(
        {
            "messages": [
                {"role": "user", "content": "Write a short cover letter."},
                {
                    "role": "assistant",
                    "content": "Dear [Your Name],\n\nI am writing to apply for the role.",
                },
            ]
        }
    )
    expect(placeholder, "placeholder fixture must normalize")
    record, reason = _filter_sft(placeholder, "detailed", tokenizer, args)
    expect(record is None and reason == "placeholder",
           f"template placeholders must be filtered, got {reason!r}")

    expect(find_placeholders("Dear [Your Name],") == ["[Your Name]"],
           "prose placeholders must be detected")
    expect(find_placeholders("Sincerely,\n[Your Name]") == ["[Your Name]"],
           "placeholders at the end of a message must be detected")
    expect(find_placeholders("[Your Name]") == ["[Your Name]"],
           "a message that is only a placeholder must be detected")
    expect(find_placeholders("Hello [name],") == ["[name]"],
           "lowercase prose placeholders must be detected")
    expect(not find_placeholders("Call array[name] to read the value."),
           "identifier indexing must not be treated as a placeholder")
    expect(not find_placeholders("```python\nitems[name] = 1\n```"),
           "fenced code must not be treated as a placeholder")
    expect(not find_placeholders("[docs](https://example.com)"),
           "markdown links must not be treated as a placeholder")
    expect(find_placeholders("[Insert Image of People Exercising in Nature]"),
           "long Insert placeholders must be detected")
    expect(find_placeholders("[Insert similar diagram with adjustments for the angle]"),
           "long Insert instructions must be detected")

    expect(messages_hash(one_turn) == messages_hash(one_turn),
           "message hashes must be deterministic")
    expect(messages_hash(one_turn) != messages_hash(repeated),
           "different messages must hash differently")


def test_dpo_and_collation(tokenizer) -> None:
    prompt = [{"role": "user", "content": "Pick a colour."}]
    pair = build_dpo_example(prompt, "Blue.", "Red.", tokenizer, 256, 128)
    expect(pair is not None, "simple DPO pair must be buildable")
    end_tokens = len(tokenizer.encode("<|im_end|>"))
    expect(pair["chosen_tokens"] == len(tokenizer.encode("Blue.")) + end_tokens,
           "chosen_tokens must include the closing marker")
    expect(pair["rejected_tokens"] == len(tokenizer.encode("Red.")) + end_tokens,
           "rejected_tokens must include the closing marker")
    expect(pair["chosen_mask"].tolist()[-1] == 1.0,
           "the final chosen token must be supervised")
    expect(pair["prompt_tokens"] > 0, "prompt tokens must be counted")
    expect(len(pair["chosen_input_ids"]) == len(pair["chosen_labels"]) == len(pair["chosen_mask"]),
           "DPO tensors must be aligned")

    expect(build_dpo_example(prompt, "same", "same", tokenizer, 256, 128) is None,
           "identical DPO answers must be rejected")

    sft = build_sft_example(_messages(), tokenizer, 128)
    x, y, m = sft_collate_fn([
        (
            torch.from_numpy(sft["input_ids"].astype("int64")),
            torch.from_numpy(sft["labels"].astype("int64")),
            torch.from_numpy(sft["loss_mask"].astype("float32")),
        ),
        (
            torch.from_numpy(sft["input_ids"].astype("int64")),
            torch.from_numpy(sft["labels"].astype("int64")),
            torch.from_numpy(sft["loss_mask"].astype("float32")),
        ),
    ])
    expect(x.shape == y.shape == m.shape, "SFT collation must align tensors")


def test_jsonl_split_and_selection() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sample.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('{"assistant_tokens": 10}\n')
            handle.write("not json\n")
            handle.write('{"assistant_tokens": 20}\n')
            handle.write('{"assistant_tokens": 5}\n')
        records = load_jsonl_records(path)
        expect(len(records) == 3, "malformed JSONL lines must be skipped")
        train, val = split_records(records, 0.34, 42)
        expect(len(train) + len(val) == len(records),
               "split must preserve every record")
        expect(val, "validation split must not be empty for 3 records")

        selected, total, available = _select_family(path, 15, 7)
        expect(selected and total >= 15, "selection must reach the target")
        expect(available == 3, "selection must report available records")


def test_source_guards() -> None:
    expect(abs(sum(FAMILY_SHARES.values()) - 1.0) < 1e-12,
           "family shares must sum to one")
    expect(any(spec.get("start_row") for spec in SOURCE_SPECS),
           "reasoning supplement must declare its start row")

    budgets = {name: 100 for name in FAMILY_SHARES}
    full = {name: 100 for name in FAMILY_SHARES}
    spec = {"family": "math", "dpo": False}
    expect(_source_saturated(spec, full, budgets, 0, 0),
           "a full family must be saturated")
    expect(not _source_saturated(spec, {**full, "math": 99}, budgets, 0, 0),
           "an unfinished family must not be saturated")


def test_checkpoint_roundtrip() -> None:
    model_cfg = ModelConfigV16Flash(
        vocab_size=64,
        context_length=16,
        d_model=16,
        n_layers=1,
        n_heads=2,
        kv_heads=1,
        head_dim=8,
        intermediate_size=32,
        num_experts=2,
        top_k=1,
        dropout=0.0,
    )
    phase_cfg = SFTConfigV16Flash(
        max_steps=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        batch_size=1,
        grad_accum=1,
    )
    tokenizer_cfg = SimpleNamespace(model_name="test-tokenizer")

    model = DizelLM(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tiny.pt")
        save_posttrain_checkpoint(
            model,
            optimizer,
            None,
            step=2,
            phase="sft",
            phase_cfg=phase_cfg,
            model_cfg=model_cfg,
            tokenizer_cfg=tokenizer_cfg,
            path=path,
            val_loss=1.25,
            best_val=1.25,
            dataset_state={"epoch": 1, "batch_index": 2},
            phase0=0,
            phase_tag="test",
        )
        restored = DizelLM(model_cfg)
        state = load_posttrain_checkpoint(
            path,
            restored,
            optimizer=None,
            scaler=None,
            tokenizer=None,
            device="cpu",
            restore_rng=False,
        )
        expect(state["step"] == 2, "checkpoint step must round-trip")
        expect(state["dataset_state"] == {"epoch": 1, "batch_index": 2},
               "dataset position must round-trip")
        for (name, left), (other_name, right) in zip(
            model.state_dict().items(), restored.state_dict().items()
        ):
            expect(name == other_name, "checkpoint parameter names must match")
            expect(torch.equal(left, right), f"checkpoint parameter {name} changed")


def test_sidecar_rebuild() -> None:
    """A lost sidecar is rebuilt from the checkpoint, byte-for-byte equal."""
    model_cfg = ModelConfigV16Flash(
        vocab_size=64,
        context_length=16,
        d_model=16,
        n_layers=1,
        n_heads=2,
        kv_heads=1,
        head_dim=8,
        intermediate_size=32,
        num_experts=2,
        top_k=1,
        dropout=0.0,
    )
    phase_cfg = SFTConfigV16Flash(
        max_steps=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        batch_size=1,
        grad_accum=1,
    )
    model = DizelLM(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tiny.pt")
        save_posttrain_checkpoint(
            model,
            optimizer,
            None,
            step=7,
            phase="sft",
            phase_cfg=phase_cfg,
            model_cfg=model_cfg,
            tokenizer_cfg=SimpleNamespace(model_name="test-tokenizer"),
            path=path,
            val_loss=1.5,
            best_val=1.4,
            dataset_state={"epoch": 2, "batch_index": 3},
        )
        with open(path + ".json", encoding="utf-8") as fh:
            original = json.load(fh)
        os.remove(path + ".json")
        expect(not os.path.exists(path + ".json"), "sidecar must be gone")

        rebuild_sidecar(path)
        with open(path + ".json", encoding="utf-8") as fh:
            rebuilt = json.load(fh)

        expect(rebuilt == original, "rebuilt sidecar must match the saver's output")
        expect(rebuilt["step"] == 7, "rebuilt sidecar must carry the real step")
        expect(
            rebuilt["dataset_state"] == {"epoch": 2, "batch_index": 3},
            "rebuilt sidecar must carry the dataset position",
        )


def test_drive_sync_queue() -> None:
    """Backups copy off-thread, keep the sidecar paired, and never raise."""
    model_cfg = ModelConfigV16Flash(
        vocab_size=64,
        context_length=16,
        d_model=16,
        n_layers=1,
        n_heads=2,
        kv_heads=1,
        head_dim=8,
        intermediate_size=32,
        num_experts=2,
        top_k=1,
        dropout=0.0,
    )
    phase_cfg = SFTConfigV16Flash(
        max_steps=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        batch_size=1,
        grad_accum=1,
    )
    model = DizelLM(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with tempfile.TemporaryDirectory() as tmp:
        local_dir = os.path.join(tmp, "local")
        drive_dir = os.path.join(tmp, "drive")
        os.makedirs(local_dir)
        local = os.path.join(local_dir, "tiny.pt")
        save_posttrain_checkpoint(
            model,
            optimizer,
            None,
            step=11,
            phase="sft",
            phase_cfg=phase_cfg,
            model_cfg=model_cfg,
            tokenizer_cfg=SimpleNamespace(model_name="test-tokenizer"),
            path=local,
            val_loss=1.2,
            best_val=1.1,
        )

        queue_checkpoint_sync(local, drive_dir)
        queue_checkpoint_sync(local, drive_dir)  # latest-wins: same destination
        flush_checkpoint_syncs()

        copied = os.path.join(drive_dir, "tiny.pt")
        expect(os.path.exists(copied), "queued checkpoint must reach the drive dir")
        expect(
            os.path.getsize(copied) == os.path.getsize(local),
            "drive copy size must match the local checkpoint",
        )
        expect(
            os.path.exists(copied + ".json"),
            "sidecar must be copied with the checkpoint",
        )
        with open(copied + ".json", encoding="utf-8") as fh:
            expect(json.load(fh)["step"] == 11, "sidecar must describe the same step")
        expect(
            sorted(os.listdir(local_dir)) == ["tiny.pt", "tiny.pt.json"],
            "snapshot leftovers must not accumulate beside the checkpoint",
        )

        # A destination that cannot be created must be logged, not raised:
        # a backup failure may never kill a healthy training run.
        blocked = os.path.join(tmp, "blocked")
        with open(blocked, "w", encoding="utf-8") as fh:
            fh.write("not a directory")
        queue_checkpoint_sync(local, blocked)
        flush_checkpoint_syncs()


def test_architecture_from_checkpoint() -> None:
    """Post-training builds the architecture the checkpoint describes.

    One bundle serves the 435M Preview and expanded tiers, so the global
    ``configs/v16_flash.py`` may describe a different shape than the
    checkpoint being post-trained.  The loader must follow the checkpoint,
    and a genuinely mismatched model must still be rejected.
    """
    ckpt_cfg = ModelConfigV16Flash(
        vocab_size=64,
        context_length=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        kv_heads=2,
        head_dim=8,
        intermediate_size=64,
        num_experts=4,
        top_k=2,
        dropout=0.0,
    )
    stale_cfg = ModelConfigV16Flash(
        vocab_size=64,
        context_length=16,
        d_model=16,
        n_layers=1,
        n_heads=2,
        kv_heads=1,
        head_dim=8,
        intermediate_size=32,
        num_experts=2,
        top_k=1,
        dropout=0.0,
    )
    phase_cfg = SFTConfigV16Flash(
        max_steps=1,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        batch_size=1,
        grad_accum=1,
    )
    model = DizelLM(ckpt_cfg)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "arch.pt")
        save_posttrain_checkpoint(
            model,
            None,
            None,
            step=1,
            phase="sft",
            phase_cfg=phase_cfg,
            model_cfg=ckpt_cfg,
            tokenizer_cfg=SimpleNamespace(model_name="test-tokenizer"),
            path=path,
            val_loss=None,
            best_val=None,
            dataset_state=None,
            phase0=0,
            phase_tag="test",
        )
        loaded_cfg = read_checkpoint_model_config(path)
        expect(loaded_cfg == ckpt_cfg, "checkpoint model_cfg must round-trip")

        rebuilt = DizelLM(loaded_cfg)
        expect(
            sum(p.numel() for p in rebuilt.parameters())
            == sum(p.numel() for p in model.parameters()),
            "rebuilt model must match the checkpoint architecture",
        )
        load_posttrain_checkpoint(path, rebuilt, restore_rng=False)

        stale = DizelLM(stale_cfg)
        try:
            load_posttrain_checkpoint(path, stale, restore_rng=False)
        except ValueError:
            pass
        else:
            raise AssertionError("architecture mismatch must still be rejected")


def _tiny_model_cfg() -> ModelConfigV16Flash:
    return ModelConfigV16Flash(
        vocab_size=64,
        context_length=16,
        d_model=16,
        n_layers=1,
        n_heads=2,
        kv_heads=1,
        head_dim=8,
        intermediate_size=32,
        num_experts=2,
        top_k=1,
        dropout=0.0,
    )


def test_attention_masking() -> None:
    model = DizelLM(_tiny_model_cfg())
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    loss_mask = torch.ones(2, 8)
    attention = torch.ones(2, 8, dtype=torch.long)
    attention[:, -3:] = 0
    _, _, aux = model(
        x, y, loss_mask=loss_mask, return_aux=True, attention_mask=attention
    )
    real = int(attention.sum().item())
    expect(aux["num_tokens"] == real,
           "router statistics must count only real tokens")
    expect(
        all(int(counts.sum().item()) == real for counts in aux["top1_counts"]),
        "each layer's top-1 counts must sum to the real-token count",
    )

    # Pads must not change the loss: masking them out of the target and
    # attention is equivalent to dropping the padded rows.
    _, ce_masked = model(
        x, y, loss_mask=torch.tensor([[1.0] * 5 + [0.0] * 3] * 2),
        return_aux=False, attention_mask=attention,
    )
    _, ce_sliced = model(
        x[:, :5].contiguous(), y[:, :5].contiguous()
    )
    expect(torch.allclose(ce_masked, ce_sliced, atol=1e-5),
           f"masked CE {ce_masked.item():.6f} must match sliced CE "
           f"{ce_sliced.item():.6f}")


def test_sft_chunked_loss_parity() -> None:
    """SFT's chunked head must match the full head under an assistant mask."""
    model = DizelLM(_tiny_model_cfg()).eval()
    torch.manual_seed(0)
    x = torch.randint(0, 64, (3, 9))
    y = torch.randint(0, 64, (3, 9))
    loss_mask = (torch.rand(3, 9) > 0.5).float()
    loss_mask[:, :3] = 0.0
    with torch.no_grad():
        _, full_ce, _ = model(x, y, loss_mask=loss_mask, return_aux=True)
        _, chunk_ce, _ = model(
            x, y, loss_mask=loss_mask, return_aux=True, chunked_loss=4
        )
    expect(
        abs(full_ce.item() - chunk_ce.item()) < 1e-5,
        f"chunked CE {chunk_ce.item():.7f} must match full CE "
        f"{full_ce.item():.7f}",
    )


def test_stable_split_alignment() -> None:
    sft_records = []
    dpo_records = []
    for index in range(60):
        prompt = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": f"Question number {index}?"},
        ]
        sft_records.append(
            {
                "messages": prompt
                + [{"role": "assistant", "content": f"Answer {index}."}]
            }
        )
        dpo_records.append(
            {
                "prompt_messages": prompt,
                "chosen": f"Good answer {index}.",
                "rejected": f"Bad answer {index}.",
            }
        )

    train_sft, val_sft = split_records_stable(
        sft_records, 0.2, 42,
        key_fn=lambda record: prompt_hash_for_record(record, "sft"),
    )
    train_dpo, val_dpo = split_records_stable(
        dpo_records, 0.2, 42,
        key_fn=lambda record: prompt_hash_for_record(record, "dpo"),
    )
    sft_hashes = {
        prompt_hash_for_record(record, "sft") for record in val_sft
    }
    dpo_hashes = {
        prompt_hash_for_record(record, "dpo") for record in val_dpo
    }
    expect(sft_hashes == dpo_hashes,
           "a prompt must land on the same split side across SFT and DPO")
    expect(0 < len(val_sft) < len(sft_records),
           "stable split must produce a non-trivial validation set")

    # File order must not change the side of any record.
    reversed_train, reversed_val = split_records_stable(
        list(reversed(sft_records)), 0.2, 42,
        key_fn=lambda record: prompt_hash_for_record(record, "sft"),
    )
    expect(
        {prompt_hash_for_record(r, "sft") for r in reversed_val} == sft_hashes,
        "stable split must be independent of file order",
    )


def test_resume_signature_enforced() -> None:
    model_cfg = _tiny_model_cfg()
    phase_cfg = SFTConfigV16Flash(
        max_steps=4, lr=1e-3, min_lr=1e-4, warmup_steps=1, batch_size=1,
        grad_accum=1,
    )
    tokenizer_cfg = SimpleNamespace(model_name="test-tokenizer")
    signature = make_resume_signature("sft", phase_cfg, "data-sha")
    model = DizelLM(model_cfg)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "signed.pt")
        save_posttrain_checkpoint(
            model, None, None, step=1, phase="sft", phase_cfg=phase_cfg,
            model_cfg=model_cfg, tokenizer_cfg=tokenizer_cfg, path=path,
            dataset_state=None, phase0=0, phase_tag="test",
            resume_signature=signature,
        )
        restored = DizelLM(model_cfg)
        state = load_posttrain_checkpoint(
            path, restored, device="cpu", restore_rng=False,
            expected_phase="sft", resume_signature=signature,
        )
        expect(state["step"] == 1, "matching signature must load")

        changed = dict(signature)
        changed["max_steps"] = int(changed["max_steps"]) + 1
        try:
            load_posttrain_checkpoint(
                path, restored, device="cpu", restore_rng=False,
                expected_phase="sft", resume_signature=changed,
            )
        except ValueError as exc:
            expect("max_steps" in str(exc),
                   "signature error must name the changed field")
        else:
            raise AssertionError("changed resume signature must be rejected")

        try:
            load_posttrain_checkpoint(
                path, restored, device="cpu", restore_rng=False,
                expected_phase="dpo",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("wrong phase must be rejected")


def test_dpo_accuracy_and_aux() -> None:
    model = DizelLM(_tiny_model_cfg())
    x = torch.randint(0, 64, (2, 8))
    labels = torch.randint(0, 64, (2, 8))
    labels[:, -2:] = -1
    mask = (labels != -1).float()
    _, aux = compute_log_probs(model, x, labels, mask, return_aux=True)
    expect(aux["num_tokens"] == int((labels != -1).sum().item()),
           "DPO router statistics must ignore padded labels")

    # Policy prefers chosen but the reference prefers it even more: this is a
    # preference win with no improvement over the reference.
    p_c = torch.tensor([2.0, 3.0])
    p_r = torch.tensor([1.0, 1.0])
    ref_c = torch.tensor([4.0, 1.0])
    ref_r = torch.tensor([1.0, 1.0])
    loss, pref_acc, beat_ref, margin = dpo_loss(
        p_c, p_r, ref_c, ref_r, beta=0.5, label_smoothing=0.0
    )
    expect(float(pref_acc) == 1.0,
           "preference accuracy must count policy ordering only")
    expect(float(beat_ref) < 1.0,
           "beat-reference must be lower when the reference is stronger")
    expect(loss.item() > 0.0, "DPO loss must be positive")


def test_verifiable_answers_and_grpo_dataset(tokenizer) -> None:
    from training.posttrain_data_v16 import (
        GRPODataset,
        answers_equivalent,
        extract_verifiable_answer,
        normalize_verifiable_answer,
        prompt_hash_for_record,
        score_verifiable_completion,
    )

    expect(
        extract_verifiable_answer("Step 1... Therefore \\boxed{\\frac{3}{4}}.")
        == "\\frac{3}{4}",
        "nested \\boxed{\\frac{3}{4}} must extract intact",
    )
    expect(
        extract_verifiable_answer("Work...\n#### 1,234") == "1,234",
        "GSM8K #### marker must extract",
    )
    expect(normalize_verifiable_answer("1,234") == "1234", "thousands comma stripped")
    expect(answers_equivalent("\\frac{3}{4}", "0.75"), "3/4 must match 0.75")
    expect(not answers_equivalent("75%", "0.75"), "percent unit mismatch must not match")

    r_ok, ok_flag, pred = score_verifiable_completion(
        "Reasoning... \\boxed{0.75}", "\\frac{3}{4}", format_bonus=0.1
    )
    expect(ok_flag and abs(r_ok - 1.1) < 1e-6 and pred == "0.75", "correct boxed reward")
    r_fmt, fmt_flag, _ = score_verifiable_completion(
        "Reasoning... \\boxed{5}", "\\frac{3}{4}", format_bonus=0.1
    )
    expect(not fmt_flag and abs(r_fmt - 0.1) < 1e-6, "wrong boxed gets format bonus only")
    r_none, _, _ = score_verifiable_completion(
        "No boxed answer here", "5", format_bonus=0.1
    )
    expect(r_none == 0.0, "unformatted answer gets zero reward")

    sft_rec = {
        "messages": [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "\\boxed{4}"},
        ]
    }
    grpo_rec = {
        "prompt_messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "answer": "4",
    }
    expect(
        prompt_hash_for_record(sft_rec, "sft")
        == prompt_hash_for_record(grpo_rec, "grpo"),
        "SFT and GRPO records from the same prompt must share a split hash",
    )
    ds = GRPODataset([grpo_rec], tokenizer, max_prompt_length=256)
    expect(len(ds) == 1 and ds[0][1] == "4", "GRPODataset must build valid prompt")


def test_grpo_rollout_and_objective() -> None:
    from contextlib import nullcontext
    from training.grpo_v16 import (
        group_advantages,
        grpo_loss,
        sample_group_completions,
    )
    from training.posttrain_data_v16 import compute_token_log_probs

    cfg = _tiny_model_cfg()
    policy = DizelLM(cfg)
    ref = DizelLM(cfg).eval()
    ref.requires_grad_(False)

    prompt = torch.tensor([3, 4, 5, 6], dtype=torch.long)
    in_ids, labels, mask, comps = sample_group_completions(
        policy,
        prompt,
        group_size=4,
        max_new_tokens=6,
        max_length=16,
        temperature=1.0,
        top_p=0.95,
        stop_ids={1},
        pad_id=0,
        amp_ctx=nullcontext(),
    )
    expect(in_ids.shape == labels.shape == mask.shape, "GRPO rollout shapes must align")
    expect(len(comps) == 4, "must return G completions")

    adv = group_advantages(torch.tensor([1.1, 0.1, 0.0, 1.1]))
    expect(abs(float(adv.mean().item())) < 1e-5, "advantages must be zero-mean")
    expect(float(group_advantages(torch.tensor([1.0, 1.0, 1.0])).abs().max()) == 0.0,
           "constant group rewards must yield zero advantage")

    with torch.no_grad():
        ref_logp = compute_token_log_probs(ref, in_ids, labels, mask)
    policy.train()
    pol_logp, aux = compute_token_log_probs(policy, in_ids, labels, mask, return_aux=True)
    loss, pg, kl = grpo_loss(pol_logp, pol_logp.detach(), ref_logp, mask, adv)
    expect(float(kl.item()) >= -1e-6, "Schulman k3 KL estimator must be non-negative")
    total = loss + cfg.router_aux_loss_coef * aux["aux_loss"] + cfg.router_z_loss_coef * aux["z_loss"]
    total.backward()
    router_grad = policy.transformer["blocks"][0].mlp.router.weight.grad
    expect(router_grad is not None and torch.isfinite(router_grad).all(),
           "GRPO backward must populate finite MoE router gradients")


def test_distill_qwen7b_vocab_alignment(tokenizer) -> None:
    from training.distill_v16 import _check_teacher_vocab, _masked_kl

    mc = ModelConfigV16Flash()
    # Qwen2.5-0.5B/1.5B/3B exact match (151,936)
    expect(
        _check_teacher_vocab(SimpleNamespace(vocab_size=151936), mc, tokenizer) == 151936,
        "151,936 teacher vocab must align",
    )
    # Qwen2.5-7B/14B/32B/72B TP-padded table (152,064)
    qwen7b_cfg = SimpleNamespace(vocab_size=152064, eos_token_id=[151645, 151643])
    expect(
        _check_teacher_vocab(qwen7b_cfg, mc, tokenizer) == 151936,
        "Qwen2.5-7B 152,064 padded vocab must slice cleanly to 151,936",
    )
    # Foreign non-Qwen vocab must fail loudly
    try:
        _check_teacher_vocab(SimpleNamespace(vocab_size=128256, eos_token_id=128001), mc, tokenizer)
    except ValueError:
        pass
    else:
        raise AssertionError("non-Qwen teacher vocab must be rejected")

    s = torch.randn(4, 128, requires_grad=True)
    t = torch.randn(4, 160)
    kl = _masked_kl(s, t, None, temperature=2.0)
    expect(torch.isfinite(kl) and float(kl.item()) >= 0.0,
           "sliced 2D _masked_kl must be finite and non-negative")


def test_meter_uses_real_tokens() -> None:
    """Dynamic-padding trainers must report real tokens, not ctx_len."""
    from training.display_utils import window_token_count

    expect(
        window_token_count(4, 900, 32_768) == 900,
        "explicit window tokens must win over steps x tokens_per_step",
    )
    expect(
        window_token_count(4, None, 32_768) == 131_072,
        "packed batches keep the steps x tokens_per_step estimate",
    )
    expect(
        window_token_count(4, None, None) is None,
        "no token source means no tok/s column",
    )
    expect(
        window_token_count(4, 0, 32_768) == 0,
        "an explicit zero must not fall back to the padded estimate",
    )


def test_missing_checkpoint_hint() -> None:
    """A lone sidecar is an interrupted save, not a wrong path."""
    with tempfile.TemporaryDirectory() as tmp:
        weights = os.path.join(tmp, "run-last.pt")
        with open(weights + ".json", "w", encoding="utf-8") as fh:
            fh.write("{}")
        message = missing_checkpoint_message(weights)
        expect("run-last.pt" in message, "message must name the missing weights")
        expect("interrupted" in message, "a sidecar implies an interrupted save")
        expect("cannot be resumed" in message, "the hint must say it is unusable")

        plain = missing_checkpoint_message(os.path.join(tmp, "absent.pt"))
        expect("sidecar" not in plain, "no sidecar means no interrupted-save hint")


def test_teacher_memory_preflight() -> None:
    """A teacher that cannot fit must fail with a recipe, not kill the runtime."""
    from training.distill_v16 import teacher_memory_error, teacher_param_count

    qwen7b = SimpleNamespace(
        hidden_size=3584,
        num_hidden_layers=28,
        intermediate_size=18944,
        vocab_size=152064,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        tie_word_embeddings=True,
    )
    params = teacher_param_count(qwen7b)
    expect(
        6_500_000_000 < params < 8_000_000_000,
        f"Qwen2.5-7B estimate {params:,} is outside the plausible range",
    )
    gib = 1024 ** 3
    needed = int(params * 2 * 1.10)  # fp16 weights + 10% margin

    # The failure the user hit: 7B weights on a 16 GB T4.
    message = teacher_memory_error("Qwen/Qwen2.5-7B-Instruct", needed, 16 * gib, 51 * gib, "adamw")
    expect(message is not None and "0.5B" in message and "A100" in message,
           "a 7B teacher on a T4 must name the T4 recipe")

    # Standard Colab RAM is the first wall, before the GPU is even touched.
    message = teacher_memory_error("Qwen/Qwen2.5-7B-Instruct", needed, 16 * gib, 8 * gib, "adamw")
    expect(message is not None and "system RAM" in message,
           "a teacher larger than host RAM must fail on RAM first")

    # The intended T4 teacher and the intended A100 teacher both pass.
    expect(
        teacher_memory_error("Qwen/Qwen2.5-0.5B-Instruct", int(500e6 * 2 * 1.10), 16 * gib, 12 * gib, "adamw")
        is None,
        "the 0.5B teacher must fit a 16 GB T4",
    )
    expect(
        teacher_memory_error("Qwen/Qwen2.5-7B-Instruct", needed, 40 * gib, 80 * gib, "adamw8bit")
        is None,
        "the 7B teacher must fit a 40 GB A100",
    )


def main() -> None:
    tokenizer = QwenTokenizer(
        model_name=TOKENIZER_PATH,
        local_files_only=True,
    )
    test_chatml_mask(tokenizer)
    test_normalization()
    test_filters_and_hashing(tokenizer)
    test_dpo_and_collation(tokenizer)
    test_jsonl_split_and_selection()
    test_source_guards()
    test_checkpoint_roundtrip()
    test_sidecar_rebuild()
    test_drive_sync_queue()
    test_architecture_from_checkpoint()
    test_attention_masking()
    test_sft_chunked_loss_parity()
    test_meter_uses_real_tokens()
    test_missing_checkpoint_hint()
    test_stable_split_alignment()
    test_resume_signature_enforced()
    test_dpo_accuracy_and_aux()
    test_verifiable_answers_and_grpo_dataset(tokenizer)
    test_grpo_rollout_and_objective()
    test_distill_qwen7b_vocab_alignment(tokenizer)
    test_teacher_memory_preflight()
    print("v1.6 post-training tests passed")


if __name__ == "__main__":
    main()
