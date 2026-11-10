"""Evaluation code: scoring logic on rigged models, and the real GPT-2 as ground truth."""

from __future__ import annotations

import json
import logging
import math

import pytest
import torch

from mgpt.config import DataConfig, ModelConfig
from mgpt.data import TokenData, build_synthetic_dataset
from mgpt.evaluate import (
    convert_gpt2_state_dict,
    estimate_val_loss,
    evaluate_hellaswag,
    load_hellaswag,
    make_autocast,
)
from mgpt.model import GPT

CPU = torch.device("cpu")


class Rigged(torch.nn.Module):
    """A fake LM that always predicts `favourite` as the next token, with fixed confidence."""

    def __init__(self, vocab: int, favourite: int):
        super().__init__()
        self.cfg = ModelConfig(vocab_size=vocab, block_size=64, n_layer=1, n_head=1, n_embd=8)
        self.favourite = favourite
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, idx, targets=None):
        logits = torch.zeros(*idx.shape, self.cfg.vocab_size)
        logits[..., self.favourite] = 5.0
        loss = None
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, torch.zeros(())


def test_hellaswag_picks_the_most_likely_ending():
    # Token 7 is "likely" under the rigged model. The right ending is the one made of 7s.
    examples = [
        {"ctx": [1, 2, 3], "endings": [[4, 4], [7, 7, 7], [5], [6, 6]], "label": 1},
        {"ctx": [1], "endings": [[7], [4, 4, 4, 4], [5, 5], [6]], "label": 0},
        {"ctx": [9, 9, 9, 9, 9], "endings": [[4], [5], [6], [7, 7]], "label": 3},
        {"ctx": [2, 2], "endings": [[7, 7], [5], [6], [4]], "label": 2},  # model will pick 0 -> wrong
    ]
    out = evaluate_hellaswag(Rigged(16, 7), examples, device=CPU, block_size=64)
    assert out["n"] == 4 and out["correct"] == 3 and out["accuracy"] == pytest.approx(0.75)


def test_hellaswag_uses_average_not_total_loss():
    """A long ending of mostly-likely tokens must beat a short unlikely one (length normalisation)."""
    examples = [{"ctx": [1], "endings": [[7, 7, 7, 7, 7, 7, 3], [3], [4], [5]], "label": 0}]
    assert evaluate_hellaswag(Rigged(16, 7), examples, device=CPU, block_size=64)["correct"] == 1


def test_hellaswag_ignores_the_context_tokens_and_padding():
    # Contexts full of unlikely tokens and very different lengths must not affect the choice.
    examples = [{"ctx": [3] * 30, "endings": [[4], [7], [5, 5, 5, 5, 5, 5], [6]], "label": 1}] * 3
    out = evaluate_hellaswag(Rigged(16, 7), examples, device=CPU, block_size=64, logit_budget_bytes=1)
    assert out["accuracy"] == 1.0  # logit_budget_bytes=1 also forces one example per batch


def test_hellaswag_truncates_overlong_examples_from_the_left():
    examples = [{"ctx": [3] * 100, "endings": [[4], [7], [5], [6]], "label": 1}]
    assert evaluate_hellaswag(Rigged(16, 7), examples, device=CPU, block_size=64)["correct"] == 1


def test_hellaswag_on_a_real_model_is_chance_level_and_restores_train_mode():
    cfg = ModelConfig(vocab_size=50, block_size=32, n_layer=1, n_head=2, n_embd=16)
    model = GPT(cfg).train()
    g = torch.Generator().manual_seed(0)
    examples = [
        {"ctx": torch.randint(0, 50, (6,), generator=g).tolist(),
         "endings": [torch.randint(0, 50, (int(n),), generator=g).tolist() for n in torch.randint(1, 6, (4,), generator=g)],
         "label": int(torch.randint(0, 4, (1,), generator=g))}
        for _ in range(200)
    ]
    out = evaluate_hellaswag(model, examples, device=CPU, block_size=32)
    assert 0.1 < out["accuracy"] < 0.45, "an untrained model should be near 25%"
    assert out["stderr"] == pytest.approx(math.sqrt(out["accuracy"] * (1 - out["accuracy"]) / 200))
    assert model.training


def test_load_hellaswag_subset_is_spread_through_the_file(tmp_path):
    """The real file is sorted by source, and the sources differ in difficulty: a subset must not be its head."""
    path = tmp_path / "hs.json"
    path.write_text(json.dumps({"examples": [{"ctx": [i], "endings": [[1]] * 4, "label": 0} for i in range(100)]}))
    assert len(load_hellaswag(path)) == 100 and len(load_hellaswag(path, 0)) == 100 and len(load_hellaswag(path, 500)) == 100
    picked = [ex["ctx"][0] for ex in load_hellaswag(path, 10)]
    assert picked == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert [ex["ctx"][0] for ex in load_hellaswag(path, 3)] == [0, 33, 66]
    assert load_hellaswag(path, 10) == load_hellaswag(path, 10), "deterministic"


def test_val_loss_matches_a_manual_computation(tmp_path):
    cfg = DataConfig(name="s", kind="synthetic", vocab_size=32, train_tokens=4000, val_tokens=1000,
                     shard_tokens=2000, hellaswag=False)
    build_synthetic_dataset(cfg, tmp_path)
    data = TokenData(tmp_path)
    model = GPT(ModelConfig(vocab_size=32, block_size=16, n_layer=1, n_head=2, n_embd=16)).train()
    loss, n_tokens = estimate_val_loss(model, data, batch_size=4, seq_len=16, max_sequences=0, device=CPU)
    assert model.training, "must hand the model back in training mode"

    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in data.val_batches(4, 16):
            logits, _, _ = model(x)
            total += torch.nn.functional.cross_entropy(logits.view(-1, 32), y.view(-1), reduction="sum").item()
            count += y.numel()
    assert n_tokens == count
    assert loss == pytest.approx(total / count, rel=1e-5)
    # Deterministic: the same call gives the same number.
    assert estimate_val_loss(model, data, batch_size=4, seq_len=16, max_sequences=0, device=CPU)[0] == pytest.approx(loss, rel=1e-6)
    # And respects max_sequences / autocast plumbing.
    _, n_small = estimate_val_loss(model, data, batch_size=4, seq_len=16, max_sequences=8, device=CPU,
                                   autocast=make_autocast("cpu", False))
    assert n_small == 8 * 16


def test_gpt2_state_dict_conversion_is_strict():
    ours = GPT(ModelConfig(vocab_size=30, block_size=8, n_layer=1, n_head=2, n_embd=8)).state_dict()
    # Build a "theirs" in OpenAI layout from ours: no prefix, Conv1D (transposed) weights, mask buffers.
    theirs = {}
    for k, v in ours.items():
        if k == "lm_head.weight":
            continue
        short = k.removeprefix("transformer.")
        theirs[short] = v.t().clone() if short.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")) else v.clone()
    theirs["h.0.attn.bias"] = torch.ones(1, 1, 8, 8)
    mapped = convert_gpt2_state_dict(theirs, ours)
    assert set(mapped) == set(ours) and all(torch.equal(mapped[k], ours[k]) for k in ours)

    broken = dict(theirs)
    del broken["h.0.mlp.c_fc.weight"]
    with pytest.raises(ValueError, match="missing"):
        convert_gpt2_state_dict(broken, ours)
    extra = dict(theirs, surprise=torch.zeros(1))
    with pytest.raises(ValueError, match="unexpected"):
        convert_gpt2_state_dict(extra, ours)
    wrong = dict(theirs)
    wrong["wte.weight"] = torch.zeros(31, 8)
    with pytest.raises(ValueError, match="shape mismatch"):
        convert_gpt2_state_dict(wrong, ours)


# ---------------------------------------------------------------------------
# Ground truth: OpenAI's GPT-2 (opt-in: downloads ~550 MB)
# ---------------------------------------------------------------------------


@pytest.mark.heavy
def test_baseline_architecture_is_exactly_gpt2():
    """Load OpenAI's weights into OUR model and compare logits with the reference implementation.

    If this passes, the baseline rung of the ladder is GPT-2 -- not something GPT-2-shaped.
    """
    from transformers import GPT2LMHeadModel

    from mgpt.evaluate import GPT2_REPO, GPT2_REVISION, load_pretrained_gpt2

    ours = load_pretrained_gpt2(logging.getLogger("mgpt")).eval()
    ref = GPT2LMHeadModel.from_pretrained(GPT2_REPO, revision=GPT2_REVISION).eval()
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 50257, (2, 256), generator=g)
    with torch.no_grad():
        mine, _, _ = ours(idx)
        theirs = ref(idx).logits
    assert mine.shape == theirs.shape
    assert torch.allclose(mine, theirs, atol=2e-3, rtol=1e-4), f"max abs diff {(mine - theirs).abs().max().item():.2e}"
    assert (mine.argmax(-1) == theirs.argmax(-1)).float().mean().item() > 0.999

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    prompt = torch.tensor([enc.encode("The capital of France is")])
    with torch.no_grad():
        mine_top = ours(prompt)[0][0, -1].topk(20).indices.tolist()
        ref_top = ref(prompt).logits[0, -1].topk(20).indices.tolist()
    assert mine_top == ref_top, "same ranking of next tokens as the reference on real text"
    assert " Paris" in [enc.decode([t]) for t in mine_top], "and the ranking is sensible English"
