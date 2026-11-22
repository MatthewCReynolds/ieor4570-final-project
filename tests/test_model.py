"""The model is what the paper will be about, so every component gets checked
against a property it must have, not just "it runs"."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from mgpt.config import ModelConfig
from mgpt.model import (
    GPT,
    MoEFeedForward,
    MultiHeadLatentAttention,
    RMSNorm,
    SwiGLU,
    apply_rope,
    build_rope_cache,
    kv_cache_floats_per_token,
)

# The ladder, cumulatively, plus the MoE stretch rung.
RUNGS: dict[str, dict] = {
    "baseline": {},
    "rope": {"pos_encoding": "rope"},
    "rmsnorm": {"pos_encoding": "rope", "norm": "rmsnorm"},
    "swiglu": {"pos_encoding": "rope", "norm": "rmsnorm", "mlp": "swiglu"},
    "mla": {"pos_encoding": "rope", "norm": "rmsnorm", "mlp": "swiglu", "attention": "mla"},
    "moe": {"pos_encoding": "rope", "norm": "rmsnorm", "mlp": "moe", "attention": "mla", "moe_n_routed": 4},
}
ALL = list(RUNGS)


def tiny(rung: str = "baseline", **over) -> ModelConfig:
    kw = dict(vocab_size=97, block_size=32, n_layer=2, n_head=4, n_embd=32)
    kw.update(RUNGS[rung])
    kw.update(over)
    return ModelConfig(**kw)


def batch(cfg: ModelConfig, B: int = 4, T: int | None = None, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    T = T or cfg.block_size
    x = torch.randint(0, cfg.vocab_size, (B, T), generator=g)
    y = torch.randint(0, cfg.vocab_size, (B, T), generator=g)
    return x, y


# ---------------------------------------------------------------------------
# Size: the baseline is exactly GPT-2 small, and each rung's size is known
# ---------------------------------------------------------------------------

# Hand-derived (see the arithmetic in docs/EXPERIMENT_DESIGN.md), not copied from the code's output.
FULL_SIZE_PARAMS = {
    "baseline": 124_439_808,  # the published GPT-2 small count
    "rope": 123_653_376,  # - 1024 * 768 learned positions
    "rmsnorm": 123_634_176,  # - 25 norm biases of 768
    "swiglu": 123_646_464,  # + 1024 bias terms per block (weights are matched exactly)
    "mla": 118_612_992,  # - 419,456 per block: low-rank q/k/v factors
}


@pytest.mark.slow
@pytest.mark.parametrize("rung", list(FULL_SIZE_PARAMS))
def test_full_size_parameter_counts(rung):
    model = GPT(ModelConfig(**RUNGS[rung]))
    assert model.num_params() == FULL_SIZE_PARAMS[rung]
    assert model.param_breakdown()["total"] == FULL_SIZE_PARAMS[rung]


def test_position_parameters_only_exist_for_learned_positions():
    assert "wpe" in GPT(tiny("baseline")).transformer
    for rung in ALL[1:]:
        assert "wpe" not in GPT(tiny(rung)).transformer


def test_embedding_is_tied_to_output_head():
    model = GPT(tiny())
    assert model.transformer.wte.weight is model.lm_head.weight


def test_kv_cache_accounting():
    assert kv_cache_floats_per_token(ModelConfig()) == 2 * 768 * 12
    mla = ModelConfig(**RUNGS["mla"])
    assert kv_cache_floats_per_token(mla) == (256 + 32) * 12
    assert kv_cache_floats_per_token(ModelConfig()) / kv_cache_floats_per_token(mla) == pytest.approx(5.333, abs=1e-3)


# ---------------------------------------------------------------------------
# Behaviour every rung must have
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rung", ALL)
def test_shapes_and_initial_loss(rung):
    cfg = tiny(rung)
    model = GPT(cfg)
    x, y = batch(cfg)
    logits, loss, aux = model(x, y)
    assert logits.shape == (4, cfg.block_size, cfg.vocab_size)
    # An untrained model should be close to uniform: loss ~ ln(vocab).
    assert loss.item() == pytest.approx(math.log(cfg.vocab_size), abs=0.3)
    assert aux.ndim == 0 and torch.isfinite(aux)
    assert (aux.item() > 0) == (rung == "moe")
    logits2, loss2, _ = model(x)
    assert loss2 is None and torch.equal(logits, logits2)


@pytest.mark.parametrize("rung", ALL)
def test_causality_no_information_from_the_future(rung):
    """Changing token t must not change any output before position t.

    This is the test that catches a wrong mask or a mis-shaped rotary/latent
    tensor in the hand-written attention variants.
    """
    cfg = tiny(rung)
    model = GPT(cfg).eval()
    x, _ = batch(cfg, B=2)
    base, _, _ = model(x)
    for t in (1, cfg.block_size // 2, cfg.block_size - 1):
        x2 = x.clone()
        x2[:, t] = (x2[:, t] + 1) % cfg.vocab_size
        out, _, _ = model(x2)
        assert torch.allclose(out[:, :t], base[:, :t], atol=1e-5), f"position {t} leaked backwards"
        assert not torch.allclose(out[:, t], base[:, t], atol=1e-5), f"position {t} had no effect on itself"


@pytest.mark.parametrize("rung", ALL)
def test_rows_of_a_batch_do_not_interact(rung):
    """Each sequence's output must not depend on its batch-mates (catches MoE dispatch mix-ups)."""
    cfg = tiny(rung)
    model = GPT(cfg).eval()
    x, _ = batch(cfg, B=3)
    together, _, _ = model(x)
    for i in range(3):
        alone, _, _ = model(x[i : i + 1])
        assert torch.allclose(together[i], alone[0], atol=1e-5)


@pytest.mark.parametrize("rung", ALL)
def test_position_information_is_used(rung):
    """Shuffling the prefix must change the last-position prediction for every rung.

    A bag-of-words model (position signal accidentally dropped) would give the
    same output regardless of prefix order.
    """
    cfg = tiny(rung)
    model = GPT(cfg).eval()
    x, _ = batch(cfg, B=1)
    perm = torch.arange(cfg.block_size)
    perm[:-1] = torch.flip(perm[:-1], dims=[0])
    a, _, _ = model(x)
    b, _, _ = model(x[:, perm])
    assert not torch.allclose(a[0, -1], b[0, -1], atol=1e-4)


@pytest.mark.parametrize("rung", ALL)
def test_every_parameter_receives_gradient(rung):
    cfg = tiny(rung)
    model = GPT(cfg)
    x, y = batch(cfg, B=8)
    _, loss, aux = model(x, y)
    (loss + aux).backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not dead, f"no/invalid gradient for: {dead}"
    zero = [n for n, p in model.named_parameters() if p.grad.abs().sum() == 0]
    assert not zero, f"gradient is identically zero for: {zero}"


@pytest.mark.parametrize("rung", ALL)
def test_can_memorise_one_batch(rung):
    """If the model cannot drive loss down on 4 fixed sequences, something is disconnected."""
    cfg = tiny(rung)
    model = GPT(cfg)
    x, y = batch(cfg, B=4, T=16)
    opt = model.configure_optimizer(lr=3e-3, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8, device_type="cpu")
    first = None
    for _ in range(150):
        _, loss, aux = model(x, y)
        first = first if first is not None else loss.item()
        opt.zero_grad(set_to_none=True)
        (loss + aux).backward()
        opt.step()
    assert loss.item() < 0.25 * first, f"{rung}: loss only went {first:.3f} -> {loss.item():.3f}"


@pytest.mark.parametrize("rung", ALL)
def test_bf16_autocast_forward_backward(rung):
    """The real runs use bf16 autocast; dtype plumbing bugs should surface here, not on the GPU."""
    cfg = tiny(rung)
    model = GPT(cfg)
    x, y = batch(cfg)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits, loss, aux = model(x, y)
    (loss + aux).backward()
    assert torch.isfinite(loss) and torch.isfinite(aux)
    full, loss32, _ = model(x, y)
    assert loss.item() == pytest.approx(loss32.item(), abs=0.05)


@pytest.mark.parametrize("rung", ALL)
def test_state_dict_round_trip(rung):
    cfg = tiny(rung)
    a, b = GPT(cfg), GPT(cfg)
    sd = a.state_dict()
    assert not any("rope_" in k for k in sd), "rotary tables are derived, they must not be in checkpoints"
    b.load_state_dict(sd)
    x, _ = batch(cfg)
    assert torch.equal(a.eval()(x)[0], b.eval()(x)[0])


def test_shorter_sequences_and_block_size_limit():
    cfg = tiny("mla")
    model = GPT(cfg).eval()
    x, _ = batch(cfg, T=cfg.block_size)
    full, _, _ = model(x)
    short, _, _ = model(x[:, :10])
    assert torch.allclose(full[:, :10], short, atol=1e-5)
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros((1, cfg.block_size + 1), dtype=torch.long))


def test_generate_is_reproducible():
    cfg = tiny("rope")
    model = GPT(cfg).eval()
    start = torch.zeros((2, 1), dtype=torch.long)
    a = model.generate(start, 12, generator=torch.Generator().manual_seed(7))
    b = model.generate(start, 12, generator=torch.Generator().manual_seed(7))
    assert a.shape == (2, 13) and torch.equal(a, b)
    assert a.max() < cfg.vocab_size


def test_weight_decay_only_on_matrices():
    model = GPT(tiny("mla"))
    opt = model.configure_optimizer(lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8, device_type="cpu")
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"]) and all(p.dim() < 2 for p in no_decay["params"])
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == model.num_params()


def test_residual_projections_get_scaled_init():
    cfg = tiny("baseline", n_layer=8, n_embd=128, n_head=4)
    model = GPT(cfg)
    proj = model.transformer.h[0].mlp.c_proj.weight.std().item()
    other = model.transformer.h[0].mlp.c_fc.weight.std().item()
    assert other == pytest.approx(0.02, rel=0.1)
    assert proj == pytest.approx(0.02 / math.sqrt(2 * cfg.n_layer), rel=0.1)


# ---------------------------------------------------------------------------
# Component-level properties
# ---------------------------------------------------------------------------


def test_rope_preserves_norm_and_depends_only_on_relative_position():
    T, D = 24, 16
    cos, sin = build_rope_cache(64, D)
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(D, generator=g), torch.randn(D, generator=g)

    def rot(v, pos):
        return apply_rope(v.view(1, D), cos[pos : pos + 1], sin[pos : pos + 1])[0]

    assert rot(q, 5).norm().item() == pytest.approx(q.norm().item(), rel=1e-5)
    assert torch.allclose(rot(q, 0), q, atol=1e-6)  # position 0 is the identity
    # <R(m)q, R(n)k> must equal <R(m+s)q, R(n+s)k> for any shift s.
    ref = torch.dot(rot(q, 3), rot(k, 9))
    for shift in (1, 7, T):
        assert torch.dot(rot(q, 3 + shift), rot(k, 9 + shift)).item() == pytest.approx(ref.item(), abs=1e-4)
    # ... and must change when the *relative* offset changes.
    assert abs(torch.dot(rot(q, 3), rot(k, 10)).item() - ref.item()) > 1e-3


def test_rope_rejects_odd_dims():
    with pytest.raises(ValueError):
        build_rope_cache(8, 5)


def test_rmsnorm_gives_unit_rms_and_has_no_bias():
    norm = RMSNorm(64)
    x = torch.randn(3, 5, 64) * 7 + 2
    y = norm(x)
    assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(3, 5), atol=1e-4)
    assert [n for n, _ in norm.named_parameters()] == ["weight"]
    # Unlike LayerNorm it must NOT remove the mean.
    assert y.mean().abs().item() > 0.05


def test_swiglu_matches_formula_and_gelu_mlp_size():
    m = SwiGLU(768, 2048, bias=False)
    assert sum(p.numel() for p in m.parameters()) == 2 * 768 * (4 * 768)
    x = torch.randn(2, 3, 768)
    expected = F.linear(F.silu(F.linear(x, m.w_gate.weight)) * F.linear(x, m.w_up.weight), m.c_proj.weight)
    assert torch.allclose(m(x), expected, atol=1e-6)


def test_mla_structure_follows_the_paper():
    cfg = ModelConfig(**RUNGS["mla"])
    attn = MultiHeadLatentAttention(cfg)
    assert attn.kv_down.out_features == 256 == 4 * cfg.head_dim  # KV latent
    assert attn.k_up.in_features == 256 and attn.v_up.in_features == 256  # k and v share the latent
    assert attn.k_rope.out_features == 32 == cfg.head_dim // 2  # ONE rotary key, shared by all heads
    assert attn.q_rope.out_features == cfg.n_head * 32  # rotary queries are per head
    assert attn.k_rope.in_features == cfg.n_embd  # rotary key comes from h, not from the latent
    # Content keys carry no position signal: without the rotary part, attention is order-blind.
    x = torch.randn(1, 8, cfg.n_embd)
    c_kv = attn.kv_norm(attn.kv_down(x))
    perm = torch.randperm(8)
    assert torch.allclose(attn.k_up(c_kv)[:, perm], attn.k_up(attn.kv_norm(attn.kv_down(x[:, perm]))), atol=1e-5)


def _moe_dense_reference(moe: MoEFeedForward, x: torch.Tensor) -> torch.Tensor:
    """Run every expert on every token and mask afterwards: slow but obviously right."""
    B, T, C = x.shape
    flat = x.reshape(B * T, C)
    scores, top_w, top_i = moe.route(flat)
    gates = torch.zeros_like(scores).scatter(1, top_i, top_w)
    out = sum(e(flat) for e in moe.shared) if len(moe.shared) else torch.zeros_like(flat)
    for e, expert in enumerate(moe.experts):
        out = out + expert(flat) * gates[:, e : e + 1]
    return out.view(B, T, C)


@pytest.mark.parametrize("n_shared", [0, 1, 2])
def test_moe_sparse_dispatch_matches_dense_reference(n_shared):
    cfg = tiny("moe", moe_n_shared=n_shared, moe_n_routed=6, moe_top_k=2)
    moe = MoEFeedForward(cfg)
    x = torch.randn(3, 11, cfg.n_embd)
    out, aux = moe(x)
    assert torch.allclose(out, _moe_dense_reference(moe, x), atol=1e-5)
    assert aux.item() > 0


def test_moe_routing_and_balance_loss():
    cfg = tiny("moe", moe_n_routed=6, moe_top_k=2, moe_balance_coef=0.5)
    moe = MoEFeedForward(cfg)
    flat = torch.randn(200, cfg.n_embd)
    scores, top_w, top_i = moe.route(flat)
    assert top_i.shape == (200, 2)
    assert (top_i[:, 0] != top_i[:, 1]).all(), "a token must pick k distinct experts"
    assert torch.allclose(scores.sum(-1), torch.ones(200), atol=1e-5)

    # Perfectly uniform routing gives exactly coef * 1.0 ...
    with torch.no_grad():
        moe.router.weight.zero_()
    _, aux_uniform = moe(flat.view(1, 200, -1))
    assert aux_uniform.item() == pytest.approx(0.5, rel=1e-4)
    # ... and collapsing onto the same experts for every token costs more.
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0] = 5.0
        moe.router.weight[1] = 4.0
    _, aux_collapsed = moe(flat.abs().view(1, 200, -1))
    assert aux_collapsed.item() > aux_uniform.item() * 1.5
    # The loss must be able to push the router.
    moe.router.weight.grad = None
    aux_collapsed.backward()
    assert moe.router.weight.grad.abs().sum() > 0


@pytest.mark.slow
@pytest.mark.parametrize("rung", ["baseline", "rope", "rmsnorm", "swiglu", "mla"])
def test_torch_compile_traces_cleanly_and_matches_eager(rung):
    """The real runs use torch.compile. Check each rung traces as ONE graph and gives the same numbers.

    The `aot_eager` backend runs the full capture pipeline (TorchDynamo tracing
    plus the autograd trace of the backward pass) and skips only the final
    C++/GPU code generation, so it works on machines without a modern compiler.
    """
    import torch._dynamo as dynamo

    cfg = tiny(rung)
    model = GPT(cfg)
    x, y = batch(cfg)
    ref, ref_loss, _ = model(x, y)

    dynamo.reset()
    explanation = dynamo.explain(model)(x, y)
    assert explanation.graph_break_count == 0, f"graph breaks: {explanation.break_reasons}"

    compiled = torch.compile(model, backend="aot_eager")
    out, loss, aux = compiled(x, y)
    assert torch.allclose(out, ref, atol=1e-4)
    assert loss.item() == pytest.approx(ref_loss.item(), abs=1e-4)
    (loss + aux).backward()
    assert all(p.grad is not None for p in model.parameters())
    # A different batch size (what the out-of-memory fallback does) must also work.
    out2, _, _ = compiled(x[:2], y[:2])
    assert torch.allclose(out2, ref[:2], atol=1e-4)
    dynamo.reset()
