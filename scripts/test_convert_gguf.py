"""Regression tests for scripts/convert_to_gguf.py (native + live llama.cpp).

Run from the repository root:

    python scripts/test_convert_gguf.py
"""

from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gguf
import torch

from config import ModelConfigV15
from configs.v16_flash import ModelConfigV16Flash
from model.architecture import DizelLM
from scripts.convert_to_gguf import (
    _gguf_file_type,
    _normalize_state_dict_keys,
    detect_moe,
    infer_config_from_state_dict,
    load_checkpoint,
    load_tokenizer,
    map_dizel_to_gguf_tensors,
    permute_rope_weights,
    read_gguf_state_dict,
    reconcile_config_with_weights,
    resolve_compat_arch,
    resolve_model_config,
    resolve_tokenizer_path,
    unpermute_rope_weights,
    verify_gguf,
    verify_gguf_llamacpp,
    write_gguf_file,
)


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_rope_permutation_exact_inverse() -> None:
    for n_heads, kv_heads, hd in ((16, 8, 64), (16, 8, 80), (4, 2, 16)):
        q = torch.randn(n_heads * hd, 32)
        k = torch.randn(kv_heads * hd, 32)
        qp = permute_rope_weights(q, n_heads, n_heads)
        kp = permute_rope_weights(k, n_heads, kv_heads)
        expect(not torch.equal(q, qp), "permutation must actually reorder dims")
        expect(torch.equal(q, unpermute_rope_weights(qp, n_heads, n_heads)),
               f"Q unpermute failed for hd={hd}")
        expect(torch.equal(k, unpermute_rope_weights(kp, n_heads, kv_heads)),
               f"K unpermute failed for hd={hd}")


def test_shape_inference_and_normalization() -> None:
    cfg = ModelConfigV16Flash(
        vocab_size=256, context_length=64, d_model=256, n_layers=2,
        n_heads=4, kv_heads=2, head_dim=64, intermediate_size=192,
        num_experts=6, top_k=2, attn_implementation="math",
    )
    sd = DizelLM(cfg).state_dict()
    moe = detect_moe(sd)
    inferred = infer_config_from_state_dict(sd, metadata={"top_k": 2}, moe=moe)
    expect(inferred.vocab_size == 256 and inferred.d_model == 256, "inferred embed shape")
    expect(inferred.n_layers == 2 and inferred.num_experts == 6, "inferred depth/experts")
    expect(inferred.intermediate_size == 192 and inferred.top_k == 2, "inferred ffn/top_k")
    expect(inferred.n_heads == 4 and inferred.kv_heads == 2 and inferred.head_dim == 64,
           f"inferred heads wrong: {inferred.n_heads}/{inferred.kv_heads}/{inferred.head_dim}")

    # Explicit metadata head_dim hint overrides the standard-head_dim heuristic.
    small_cfg = ModelConfigV16Flash(
        vocab_size=256, context_length=64, d_model=128, n_layers=1,
        n_heads=4, kv_heads=2, head_dim=32, intermediate_size=128,
        num_experts=4, top_k=2, attn_implementation="math",
    )
    small_sd = DizelLM(small_cfg).state_dict()
    small_inf = infer_config_from_state_dict(
        small_sd, metadata={"top_k": 2, "head_dim": 32}, moe=detect_moe(small_sd),
    )
    expect(small_inf.n_heads == 4 and small_inf.kv_heads == 2 and small_inf.head_dim == 32,
           f"metadata head_dim hint wrong: {small_inf.n_heads}/{small_inf.kv_heads}/{small_inf.head_dim}")

    # Reconcile mismatched config against actual weights.
    wrong = ModelConfigV16Flash(vocab_size=512, d_model=64, n_layers=1, n_heads=2, kv_heads=1, head_dim=32, intermediate_size=64, num_experts=4, top_k=2)
    fixed = reconcile_config_with_weights(wrong, sd, moe)
    expect(fixed.vocab_size == 256 and fixed.d_model == 256 and fixed.n_layers == 2 and fixed.num_experts == 6,
           "reconcile_config_with_weights must align dimensions")

    # Legacy v1.2 fused QKV splitting + DDP/compile prefix stripping.
    legacy = {
        "_orig_mod.module.transformer.blocks.0.attn.qkv.weight": torch.randn(3 * 64, 64),
        "module.transformer.blocks.0.attn.proj.weight": torch.randn(64, 64),
        "transformer.blocks.0.ln1.weight": torch.ones(64),
        "transformer.blocks.0.ln2.weight": torch.ones(64),
    }
    norm = _normalize_state_dict_keys(legacy)
    for k in (
        "transformer.blocks.0.attn.q_proj.weight",
        "transformer.blocks.0.attn.k_proj.weight",
        "transformer.blocks.0.attn.v_proj.weight",
        "transformer.blocks.0.attn.o_proj.weight",
        "transformer.blocks.0.input_norm.weight",
        "transformer.blocks.0.post_attn_norm.weight",
    ):
        expect(k in norm, f"missing normalized key {k}")

    # Registry / config-key lookup for v1.6 Pro.
    pro_cfg, _ = resolve_model_config("dizel-v1.6-pro", None)
    expect(pro_cfg.d_model == 1280 and pro_cfg.num_experts == 8, "v1.6-pro config lookup")

    # Auto-tokenizer must pick Qwen2.5 BPE for 151,936-vocab checkpoints even when
    # a legacy checkpoints/tokenizer.model (100K SP) sits in the same directory.
    v16_tok_path = resolve_tokenizer_path(
        ModelConfigV16Flash(),
        os.path.join(ROOT, "checkpoints", "dizel-1.6-preview-m1-best.pt"),
        "auto",
    )
    expect(
        v16_tok_path is not None and "qwen2.5" in v16_tok_path.lower(),
        f"v1.6 auto-tokenizer picked wrong path: {v16_tok_path}",
    )


def test_moe_dtypes_tied_and_llamacpp() -> None:
    torch.manual_seed(7)
    # head_dim=64 matches real v1.6 Flash (exposes the old involution bug!)
    cfg = ModelConfigV16Flash(
        vocab_size=151936, context_length=256, d_model=128, n_layers=2,
        n_heads=2, kv_heads=1, head_dim=64, intermediate_size=128,
        num_experts=10, top_k=4, attn_implementation="math",
    )
    model = DizelLM(cfg).eval()
    sd = model.state_dict()
    moe = detect_moe(sd)
    tok = load_tokenizer(os.path.join(ROOT, "tokenizer", "qwen2.5"), target_vocab_size=cfg.vocab_size)
    expect(tok is not None and tok.kind == "bpe", "Qwen2.5 BPE tokenizer must load")
    expect(resolve_compat_arch("auto", moe) == "llama", "MoE auto arch must be llama")

    with tempfile.TemporaryDirectory() as td:
        for dtype_str in ("float32", "float16", "bfloat16", "q8_0"):
            out = os.path.join(td, f"moe_{dtype_str}.gguf")
            tensors = map_dizel_to_gguf_tensors(
                sd, dtype_str, compat_arch="llama",
                n_heads=cfg.n_heads, head_dim=cfg.head_dim, n_heads_kv=cfg.kv_heads,
                moe=moe, tie_embeddings="auto",
            )
            names = {name for name, _, _ in tensors}
            expect("output.weight" not in names, "tied output.weight should be omitted in auto mode")
            router_dtypes = [dt for name, _, dt in tensors if name.endswith("ffn_gate_inp.weight")]
            expect(router_dtypes and all(dt == gguf.GGMLQuantizationType.F32 for dt in router_dtypes),
                   f"routers must stay F32 for {dtype_str}, got {router_dtypes}")

            write_gguf_file(
                out, cfg, tensors, tok, dtype_str, compat_arch="llama",
                vocab_size=cfg.vocab_size, moe=moe, name=f"Dizel-Test-{dtype_str}",
            )
            reader = gguf.GGUFReader(out)
            ft = int(reader.get_field("general.file_type").contents())
            expect(ft == _gguf_file_type(dtype_str), f"file_type mismatch for {dtype_str}: {ft}")
            mmap_obj = getattr(getattr(reader, "data", None), "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            del reader

            ok_native = verify_gguf(out, sd, cfg, "llama", moe, tokenizer=tok)
            expect(ok_native, f"native round-trip failed for {dtype_str}")

            ok_llama = verify_gguf_llamacpp(out, sd, cfg, dtype_str=dtype_str)
            if ok_llama is not None:
                expect(ok_llama, f"llama.cpp verification failed for {dtype_str}")


def test_dense_v15_and_safetensors_roundtrip() -> None:
    torch.manual_seed(11)
    cfg = ModelConfigV15(
        vocab_size=100000, context_length=256, d_model=128, n_layers=2,
        n_heads=2, kv_heads=1, head_dim=64, intermediate_size=192,
        norm_type="rmsnorm", use_rope=True, rope_theta=10000.0,
        norm_eps=1e-6, weight_tying=True, dropout=0.0,
    )
    model = DizelLM(cfg).eval()
    sd = model.state_dict()
    sp_path = os.path.join(ROOT, "tokenizer", "dizel_v15.model")
    tok = load_tokenizer(sp_path, target_vocab_size=cfg.vocab_size) if os.path.isfile(sp_path) else None

    with tempfile.TemporaryDirectory() as td:
        # Test .safetensors input loading + shape inference when safetensors is available.
        try:
            from safetensors.torch import save_file
            st_path = os.path.join(td, "dense.safetensors")
            save_file({k: v.clone() for k, v in sd.items() if k != "lm_head.weight"}, st_path)
            loaded_sd, src_info, embedded, meta = load_checkpoint(st_path)
            expect("safetensors" in src_info and embedded is None, "safetensors loader")
            inferred_cfg, _ = resolve_model_config("auto", embedded, state_dict=loaded_sd, metadata=meta)
            expect(inferred_cfg.d_model == 128 and inferred_cfg.intermediate_size == 192,
                   "safetensors shape inference")
        except ImportError:
            pass

        out = os.path.join(td, "dense_f16.gguf")
        tensors = map_dizel_to_gguf_tensors(
            sd, "float16", compat_arch="qwen2",
            n_heads=cfg.n_heads, head_dim=cfg.head_dim, n_heads_kv=cfg.kv_heads,
            moe=None, tie_embeddings="auto",
        )
        write_gguf_file(
            out, cfg, tensors, tok, "float16", compat_arch="qwen2",
            vocab_size=cfg.vocab_size, moe=None,
        )
        expect(verify_gguf(out, sd, cfg, "qwen2", None, tokenizer=tok), "dense native verify")
        if tok is not None:
            ok_llama = verify_gguf_llamacpp(out, sd, cfg, dtype_str="float16")
            if ok_llama is not None:
                expect(ok_llama, "dense llama.cpp verify")


def test_qwen2moe_roundtrip_and_llamacpp() -> None:
    torch.manual_seed(17)
    cfg = ModelConfigV16Flash(
        vocab_size=151936, context_length=256, d_model=128, n_layers=2,
        n_heads=2, kv_heads=1, head_dim=64, intermediate_size=128,
        num_experts=6, top_k=2, shared_expert_intermediate_size=128,
        norm_topk_prob=False, routing_unnorm_alpha=1.0,
        attn_implementation="math",
    )
    model = DizelLM(cfg).eval()
    sd = model.state_dict()
    moe = detect_moe(sd)
    expect(moe is not None and moe["shared_expert_ffn_dim"] == 128,
           f"detect_moe must detect shared_expert_ffn_dim=128, got {moe}")
    expect(resolve_compat_arch("auto", moe, config=cfg) == "qwen2moe",
           "qwen2moe model must auto-resolve to qwen2moe")

    # Stage-1 normalized shared-expert checkpoint must be refused for qwen2moe export.
    cfg_stage1 = ModelConfigV16Flash(
        vocab_size=151936, context_length=256, d_model=128, n_layers=2,
        n_heads=2, kv_heads=1, head_dim=64, intermediate_size=128,
        num_experts=6, top_k=2, shared_expert_intermediate_size=128,
        norm_topk_prob=True, routing_unnorm_alpha=0.0,
        attn_implementation="math",
    )
    try:
        resolve_compat_arch("qwen2moe", moe, config=cfg_stage1)
    except SystemExit:
        pass
    else:
        raise AssertionError("Stage-1 alpha=0.0 checkpoint must be refused for qwen2moe export")

    tok = load_tokenizer(os.path.join(ROOT, "tokenizer", "qwen2.5"), target_vocab_size=cfg.vocab_size)
    expect(tok is not None and tok.kind == "bpe", "Qwen2.5 BPE tokenizer must load")

    with tempfile.TemporaryDirectory() as td:
        for dtype_str in ("float32", "float16", "q8_0"):
            out = os.path.join(td, f"qwen2moe_{dtype_str}.gguf")
            tensors = map_dizel_to_gguf_tensors(
                sd, dtype_str, compat_arch="qwen2moe",
                n_heads=cfg.n_heads, head_dim=cfg.head_dim, n_heads_kv=cfg.kv_heads,
                moe=moe, tie_embeddings="auto",
            )
            names = {name for name, _, _ in tensors}
            expect("output.weight" in names, "qwen2moe must keep output.weight for llama.cpp")
            expect("blk.0.ffn_gate_shexp.weight" in names, "missing ffn_gate_shexp.weight")
            expect("blk.0.ffn_gate_inp_shexp.weight" in names, "missing ffn_gate_inp_shexp.weight")
            sh_gate_dtypes = [
                (arr.shape, dt)
                for name, arr, dt in tensors
                if name.endswith("ffn_gate_inp_shexp.weight")
            ]
            expect(
                all(shape == (cfg.d_model,) and dt == gguf.GGMLQuantizationType.F32 for shape, dt in sh_gate_dtypes),
                f"ffn_gate_inp_shexp must be 1D F32, got {sh_gate_dtypes}",
            )

            write_gguf_file(
                out, cfg, tensors, tok, dtype_str, compat_arch="qwen2moe",
                vocab_size=cfg.vocab_size, moe=moe, name=f"Dizel-Qwen2MoE-{dtype_str}",
            )
            ok_native = verify_gguf(out, sd, cfg, "qwen2moe", moe, tokenizer=tok)
            expect(ok_native, f"qwen2moe native round-trip failed for {dtype_str}")

            ok_llama = verify_gguf_llamacpp(out, sd, cfg, dtype_str=dtype_str)
            if ok_llama is not None:
                expect(ok_llama, f"qwen2moe llama.cpp verification failed for {dtype_str}")


def main() -> None:
    test_rope_permutation_exact_inverse()
    test_shape_inference_and_normalization()
    test_moe_dtypes_tied_and_llamacpp()
    test_qwen2moe_roundtrip_and_llamacpp()
    test_dense_v15_and_safetensors_roundtrip()
    print("GGUF converter tests passed")


if __name__ == "__main__":
    main()
