"""CPU-only tests for scripts/expand_v16_checkpoint.py.

Run from the repository root:

    python scripts/test_expand_v16.py

Uses tiny models only; the real checkpoint is exercised by the script's own
``--verify`` flag.
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from configs.v16_flash import (
    DIZEL_16_FLASH_CONFIG,
    PREVIEW_M1_435M_ARCH,
    ModelConfigV16Flash,
)
from model.architecture import DizelLM
from scripts.expand_v16_checkpoint import (
    build_model,
    check_compatible,
    evaluate_migration_branches,
    expand_state_dict,
    expert_plan,
    layer_plan,
)

VOCAB = 97


def tiny(**overrides) -> ModelConfigV16Flash:
    base = dict(
        vocab_size=VOCAB, context_length=32, d_model=32, n_layers=2, n_heads=4,
        kv_heads=2, head_dim=8, intermediate_size=16, num_experts=2, top_k=1,
        attn_implementation="math",
    )
    base.update(overrides)
    return ModelConfigV16Flash(**base)


SRC = tiny()
# 2x experts with 2x top_k, plus wider, more heads, more depth.
DST = tiny(d_model=48, n_layers=3, n_heads=6, kv_heads=3, intermediate_size=24,
           num_experts=4, top_k=2)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def trained_source() -> DizelLM:
    torch.manual_seed(0)
    model = DizelLM(SRC).eval()
    # Unit-scale embeddings and non-trivial norm gains, matching a trained
    # checkpoint rather than std=0.02 init where RMSNorm's eps dominates.
    with torch.no_grad():
        model.transformer["tok_emb"].weight.normal_(0.0, 0.5)
        for name, param in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("ln_f.weight"):
                param.uniform_(0.5, 1.5)
    return model


def logits(model: DizelLM, idx: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(idx)[0]


def test_plans() -> None:
    expect(layer_plan(20, 24) == [
        *[(i, False) for i in range(5)], (4, True),
        *[(i, False) for i in range(5, 10)], (9, True),
        *[(i, False) for i in range(10, 15)], (14, True),
        *[(i, False) for i in range(15, 20)], (19, True),
    ], "new layers must be spread evenly after old ones")
    expect(layer_plan(4, 4) == [(i, False) for i in range(4)], "same depth is a copy")
    expect(expert_plan(4, 10, "copy") == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1], "copy cycles")
    expect(expert_plan(4, 10, "fresh") == [0, 1, 2, 3, 0, 1, 2, 3, None, None],
           "fresh fills only whole replicas")


def test_rejects_incompatible_shapes() -> None:
    for bad in (tiny(head_dim=16, n_heads=2, kv_heads=1),   # head_dim changes
                tiny(n_heads=4, kv_heads=1),                # group size changes
                tiny(d_model=16, n_heads=2, kv_heads=1)):   # shrinks
        try:
            check_compatible(SRC, bad)
        except ValueError:
            continue
        raise AssertionError(f"expected rejection for {bad}")


def test_exact_expansion_preserves_logits() -> None:
    src = trained_source()
    sd = expand_state_dict(src.state_dict(), SRC, DST, noise=0.0)
    dst = build_model(DST, sd)
    idx = torch.randint(0, VOCAB, (3, 24), generator=torch.Generator().manual_seed(1))
    a, b = logits(src, idx), logits(dst, idx)
    diff = float((a - b).abs().max())
    expect(diff < 1e-4, f"exact expansion must preserve logits (max diff {diff:.2e})")


def test_noise_breaks_replica_symmetry() -> None:
    src = trained_source()
    sd = expand_state_dict(src.state_dict(), SRC, DST, noise=0.01)
    a = sd["transformer.blocks.0.mlp.experts.0.gate_proj.weight"][: SRC.intermediate_size, : SRC.d_model]
    b = sd["transformer.blocks.0.mlp.experts.2.gate_proj.weight"][: SRC.intermediate_size, : SRC.d_model]
    expect(not torch.equal(a, b), "replicas must not be identical")
    expect(float((a - b).abs().max()) < 0.01, "replica noise must stay small")
    router = sd["transformer.blocks.0.mlp.router.weight"][:, : SRC.d_model]
    expect(not torch.equal(router[0], router[2]), "replica router rows must differ")

    # Small noise keeps the model close to the source.
    dst = build_model(DST, sd)
    idx = torch.randint(0, VOCAB, (2, 16), generator=torch.Generator().manual_seed(2))
    diff = float((logits(src, idx) - logits(dst, idx)).abs().max())
    expect(diff < 0.25, f"noisy expansion drifted too far (max diff {diff:.3f})")


def test_new_dims_and_layers_start_silent() -> None:
    src = trained_source()
    sd = expand_state_dict(src.state_dict(), SRC, DST, noise=0.0)
    emb = sd["transformer.tok_emb.weight"]
    expect(emb[:, SRC.d_model:].abs().sum() == 0, "new embedding dims must be zero")
    expect(sd["lm_head.weight"] is emb, "tied head must share the embedding tensor")
    # SRC has 2 layers, DST 3: the new layer is block 2 (after old layer 1).
    expect(sd["transformer.blocks.2.attn.o_proj.weight"].abs().sum() == 0,
           "new layer attention must start as identity")
    for slot in range(DST.num_experts):
        down = sd[f"transformer.blocks.2.mlp.experts.{slot}.down_proj.weight"]
        expect(down.abs().sum() == 0, "new layer experts must start as identity")
    # Readers of the new dims are trainable, not dead.
    q = sd["transformer.blocks.0.attn.q_proj.weight"]
    expect(q[:, SRC.d_model:].abs().sum() > 0, "new-dim readers need a fresh init")


def test_fresh_extra_experts_start_silent() -> None:
    src_cfg = tiny()
    dst_cfg = tiny(num_experts=3, top_k=2)
    sd = expand_state_dict(trained_source().state_dict(), src_cfg, dst_cfg,
                           extra_experts="fresh", noise=0.0)
    expect(sd["transformer.blocks.0.mlp.experts.2.down_proj.weight"].abs().sum() == 0,
           "fresh expert output must start at zero")
    expect(sd["transformer.blocks.0.mlp.router.weight"][2].abs().sum() == 0,
           "fresh expert router logit must start at zero")


def test_real_shapes() -> None:
    old = ModelConfigV16Flash(**PREVIEW_M1_435M_ARCH)
    new = ModelConfigV16Flash()
    expect(old.param_estimate() == 435_284_736, "435M preset drifted")
    check_compatible(old, new)
    expect(len(layer_plan(old.n_layers, new.n_layers)) == new.n_layers, "depth plan")

    pc = DIZEL_16_FLASH_CONFIG.pretrain
    tokens_per_step = pc.batch_size * pc.grad_accum * new.context_length
    expect(tokens_per_step == 65_536, "tokens_per_step must stay 65,536")
    end_step = 45_777 + pc.max_steps
    expect(end_step == 183_106, f"expected step 45,777 -> 183,106, got {end_step}")
    total_tokens = end_step * tokens_per_step
    expect(abs(total_tokens - 12_000_000_000) < 65_536, f"expected ~12B tokens, got {total_tokens}")


def test_stage1_shared_expert_preserves_logits_and_learns() -> None:
    src = trained_source()
    dst_sh = tiny(
        d_model=48, n_layers=3, n_heads=6, kv_heads=3, intermediate_size=24,
        num_experts=4, top_k=2, shared_expert_intermediate_size=24,
        norm_topk_prob=True, routing_unnorm_alpha=0.0,
    )
    sd_a = expand_state_dict(src.state_dict(), SRC, DST, noise=0.0, seed=0)
    sd_b = expand_state_dict(src.state_dict(), SRC, dst_sh, noise=0.0, seed=0)
    model_a = build_model(DST, sd_a)
    model_b = build_model(dst_sh, sd_b)
    idx = torch.randint(0, VOCAB, (2, 20), generator=torch.Generator().manual_seed(7))
    la, lb = logits(model_a, idx), logits(model_b, idx)
    diff_ab = float((la - lb).abs().max())
    expect(diff_ab < 1e-6, f"Stage 1 shared expert must match Branch A exactly (diff {diff_ab:.2e})")

    # Verify gradients flow immediately into shared_expert.down_proj on step 1
    # and into gate_proj/up_proj/shared_expert_gate on step 2.
    model_b.train()
    opt = torch.optim.SGD(model_b.parameters(), lr=0.1)
    x_in, y_tg = idx[:, :-1].contiguous(), idx[:, 1:].contiguous()
    _, loss1 = model_b(x_in, y_tg)
    loss1.backward()
    down_grad = model_b.transformer["blocks"][0].mlp.shared_expert.down_proj.weight.grad
    expect(down_grad is not None and float(down_grad.abs().sum()) > 0.0,
           "shared_expert.down_proj must receive non-zero gradient on step 1")
    opt.step()
    opt.zero_grad()

    _, loss2 = model_b(x_in, y_tg)
    loss2.backward()
    sh_gate_grad = model_b.transformer["blocks"][0].mlp.shared_expert_gate.weight.grad
    sh_up_grad = model_b.transformer["blocks"][0].mlp.shared_expert.up_proj.weight.grad
    expect(sh_gate_grad is not None and float(sh_gate_grad.abs().sum()) > 0.0,
           "shared_expert_gate must receive gradient on step 2")
    expect(sh_up_grad is not None and float(sh_up_grad.abs().sum()) > 0.0,
           "shared_expert.up_proj must receive gradient on step 2")


def test_stage2_routing_alpha_and_four_branch_eval() -> None:
    src = trained_source()
    windows = torch.randint(0, VOCAB, (3, 17), generator=torch.Generator().manual_seed(9))
    results = evaluate_migration_branches(
        src.state_dict(),
        SRC,
        DST,
        windows,
        shared_expert_size=24,
        noise=0.0,
        seed=0,
        bytes_per_token=3.8,
        gradual_alphas=(0.5,),
    )
    by_name = {r["branch"]: r for r in results}
    expect(set(by_name) == {"Source", "A", "B", "D(a=0.50)", "C"}, f"unexpected branches: {by_name.keys()}")
    # B vs A must be identical (function-preserving Stage 1).
    expect(by_name["B"]["kl_vs_branch_a"] < 1e-6,
           f"Branch B must match Branch A (KL={by_name['B']['kl_vs_branch_a']})")
    expect(by_name["B"]["cos_vs_branch_a"] > 0.999999,
           f"Branch B cosine vs A must be ~1.0 (got {by_name['B']['cos_vs_branch_a']})")
    # Verify alpha=1.0 equals norm_topk_prob=False identically.
    cfg_unnorm = tiny(
        d_model=48, n_layers=3, n_heads=6, kv_heads=3, intermediate_size=24,
        num_experts=4, top_k=2, shared_expert_intermediate_size=24,
        norm_topk_prob=False, routing_unnorm_alpha=1.0,
    )
    sd_sh = expand_state_dict(src.state_dict(), SRC, cfg_unnorm, noise=0.0, seed=0)
    m_direct = build_model(cfg_unnorm, sd_sh)
    m_interp = build_model(cfg_unnorm, sd_sh)
    m_interp.set_routing_alpha(1.0)
    d = float((logits(m_direct, windows[:, :-1]) - logits(m_interp, windows[:, :-1])).abs().max())
    expect(d < 1e-6, f"alpha=1.0 must equal unnormalized routing (diff {d:.2e})")


def main() -> None:
    test_plans()
    test_rejects_incompatible_shapes()
    test_exact_expansion_preserves_logits()
    test_noise_breaks_replica_symmetry()
    test_new_dims_and_layers_start_silent()
    test_fresh_extra_experts_start_silent()
    test_real_shapes()
    test_stage1_shared_expert_preserves_logits_and_learns()
    test_stage2_routing_alpha_and_four_branch_eval()
    print("v1.6 checkpoint expansion tests passed")


if __name__ == "__main__":
    main()
