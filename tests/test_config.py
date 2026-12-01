"""Config loading is strict, and the ladder really changes one thing at a time."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from mgpt.config import (
    MODEL_CHOICES,
    ConfigError,
    ModelConfig,
    TrainConfig,
    diff_identity,
    identity_hash,
    load_experiment,
    parse_experiment,
)

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def _minimal(**top):
    raw = {
        "name": "t",
        "data": {"name": "d", "kind": "synthetic", "vocab_size": 64, "train_tokens": 5000,
                 "val_tokens": 2000, "shard_tokens": 2000, "hellaswag": False},
        "defaults": {
            "model": {"vocab_size": 64, "block_size": 16, "n_layer": 1, "n_head": 2, "n_embd": 16},
            "train": {"max_tokens": 6400, "batch_size": 4, "micro_batch_size": 2, "seq_len": 16,
                      "warmup_steps": 2, "hellaswag": False},
        },
        "runs": [{"name": "a"}],
    }
    raw.update(top)
    return raw


def test_defaults_are_gpt2_small():
    m = ModelConfig()
    m.validate()
    assert (m.n_layer, m.n_head, m.n_embd, m.block_size, m.vocab_size) == (12, 12, 768, 1024, 50257)
    assert (m.pos_encoding, m.norm, m.mlp, m.attention) == ("learned", "layernorm", "gelu", "mha")
    assert m.swiglu_hidden_dim == 2048  # 3 * 768 * 2048 == 2 * 768 * 3072: same weights as the GELU MLP
    assert 3 * 768 * m.swiglu_hidden_dim == 2 * 768 * 4 * 768
    assert (m.mla_kv_latent_dim, m.mla_q_latent_dim, m.mla_rope_dim_) == (256, 384, 32)


def test_max_steps_covers_the_token_budget():
    t = TrainConfig(max_tokens=2_000_000_000, batch_size=256, seq_len=1024)
    assert t.tokens_per_step == 262_144
    assert t.max_steps == 7630
    assert t.max_steps * t.tokens_per_step >= t.max_tokens


def test_minimal_experiment_parses():
    exp = parse_experiment(_minimal())
    assert exp.name == "t" and len(exp.runs) == 1
    assert exp.runs[0].model.n_embd == 16


def test_unknown_key_is_rejected_with_a_suggestion():
    raw = _minimal()
    raw["defaults"]["train"]["max_lrr"] = 0.1
    with pytest.raises(ConfigError, match="did you mean 'max_lr'"):
        parse_experiment(raw)


@pytest.mark.parametrize("where", ["top", "defaults", "run"])
def test_unknown_keys_rejected_at_every_level(where):
    raw = _minimal()
    if where == "top":
        raw["bogus"] = 1
    elif where == "defaults":
        raw["defaults"]["bogus"] = {}
    else:
        raw["runs"][0]["bogus"] = 1
    with pytest.raises(ConfigError, match="unknown"):
        parse_experiment(raw)


def test_yaml_scientific_notation_strings_are_coerced():
    # PyYAML reads `6e-4` and `2e9` as *strings*; a silent string would break training much later.
    raw = _minimal()
    raw["defaults"]["train"]["max_lr"] = "6e-4"
    raw["defaults"]["train"]["max_tokens"] = "6.4e3"
    exp = parse_experiment(raw)
    assert exp.runs[0].train.max_lr == pytest.approx(6e-4)
    assert exp.runs[0].train.max_tokens == 6400 and isinstance(exp.runs[0].train.max_tokens, int)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("train", "max_lr", "fast"),
        ("train", "batch_size", 2.5),
        ("train", "batch_size", True),
        ("train", "compile", "yes"),
        ("train", "max_lr", float("nan")),
        ("model", "norm", 3),
        ("model", "n_layer", None),
    ],
)
def test_wrong_types_are_rejected(section, key, value):
    raw = _minimal()
    raw["defaults"][section][key] = value
    with pytest.raises(ConfigError):
        parse_experiment(raw)


@pytest.mark.parametrize(
    "section,override",
    [
        ("model", {"norm": "batchnorm"}),
        ("model", {"n_embd": 15}),  # not divisible by n_head
        ("model", {"attention": "mla"}),  # mla without rope
        ("model", {"dropout": 1.5}),
        ("model", {"mlp": "moe", "moe_top_k": 99}),
        ("train", {"micro_batch_size": 3}),  # does not divide batch_size
        ("train", {"warmup_steps": 10_000}),  # longer than the run
        ("train", {"seq_len": 32}),  # longer than block_size
        ("train", {"checkpoint_interval_s": 0, "checkpoint_interval_steps": 0}),
        ("train", {"device": "tpu"}),
        ("train", {"hellaswag": True}),  # data has no hellaswag
    ],
)
def test_impossible_combinations_are_rejected(section, override):
    raw = _minimal()
    raw["defaults"][section].update(override)
    with pytest.raises(ConfigError):
        parse_experiment(raw)


def test_duplicate_and_bad_run_names_rejected():
    raw = _minimal()
    raw["runs"] = [{"name": "a"}, {"name": "a"}]
    with pytest.raises(ConfigError, match="duplicate"):
        parse_experiment(raw)
    raw["runs"] = [{"name": "Has Spaces"}]
    with pytest.raises(ConfigError, match="lowercase"):
        parse_experiment(raw)


def test_all_runs_disabled_rejected():
    raw = _minimal()
    raw["runs"] = [{"name": "a", "enabled": False}]
    with pytest.raises(ConfigError, match="disabled"):
        parse_experiment(raw)


def test_identity_ignores_mechanics_but_not_science():
    exp = parse_experiment(_minimal())
    run = exp.runs[0]
    base = run.identity("fp")
    # Changing how the run is executed must not change its identity ...
    mech = dataclasses.replace(run, train=dataclasses.replace(run.train, micro_batch_size=4, log_interval=3, compile=False))
    assert identity_hash(mech.identity("fp")) == identity_hash(base)
    # ... changing what is computed must.
    for change in ({"max_lr": 1e-3}, {"seed": 1}, {"max_tokens": 12800}, {"batch_size": 8, "micro_batch_size": 2}):
        sci = dataclasses.replace(run, train=dataclasses.replace(run.train, **change))
        assert identity_hash(sci.identity("fp")) != identity_hash(base), change
    arch = dataclasses.replace(run, model=dataclasses.replace(run.model, norm="rmsnorm"))
    assert identity_hash(arch.identity("fp")) != identity_hash(base)
    assert identity_hash(run.identity("other-data")) != identity_hash(base)
    assert diff_identity(base, arch.identity("fp")) == ["model.norm: checkpoint has 'layernorm', config has 'rmsnorm'"]


def test_micro_batch_size_is_identity_only_for_moe():
    """MoE's balance loss is computed per forward pass, so there (and only there) the micro-batch
    size changes the objective slightly and must not vary within one run."""
    raw = _minimal()
    raw["runs"] = [{"name": "dense"}, {"name": "moe", "model": {"pos_encoding": "rope", "mlp": "moe", "moe_n_routed": 4}}]
    exp = parse_experiment(raw)
    for run, expect_change in zip(exp.runs, (False, True)):
        other = dataclasses.replace(run, train=dataclasses.replace(run.train, micro_batch_size=4))
        changed = identity_hash(other.identity("fp")) != identity_hash(run.identity("fp"))
        assert changed is expect_change, run.name


def test_missing_file_and_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_experiment(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_experiment(bad)


# ---------------------------------------------------------------------------
# The shipped experiment files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ladder.yaml", "smoke.yaml", "rehearsal.yaml"])
def test_shipped_configs_load(name):
    exp = load_experiment(CONFIGS / name)
    assert len(exp.enabled_runs) >= 5


@pytest.mark.parametrize("name", ["ladder.yaml", "smoke.yaml", "rehearsal.yaml"])
def test_ladder_changes_exactly_one_switch_per_rung(name):
    """The experimental design, as an executable check.

    Rung 0 must be vanilla GPT-2. Each later rung must differ from the one
    before by exactly one of the four switches, and by nothing else -- same
    size, same optimiser recipe, same budget, same seed.
    """
    exp = load_experiment(CONFIGS / name)
    rungs = [r for r in exp.enabled_runs if r.name.startswith("r")]
    assert [r.name for r in rungs] == ["r0-baseline", "r1-rope", "r2-rmsnorm", "r3-swiglu", "r4-mla"]

    base = rungs[0].model
    assert (base.pos_encoding, base.norm, base.mlp, base.attention) == ("learned", "layernorm", "gelu", "mha")

    expected_change = ["pos_encoding", "norm", "mlp", "attention"]
    for prev, cur, switch in zip(rungs, rungs[1:], expected_change):
        a, b = dataclasses.asdict(prev.model), dataclasses.asdict(cur.model)
        changed = [k for k in a if a[k] != b[k]]
        assert changed == [switch], f"{prev.name} -> {cur.name} changed {changed}, expected only [{switch!r}]"
        assert switch in MODEL_CHOICES
        assert prev.train == cur.train, f"{prev.name} and {cur.name} have different training recipes"


def test_ladder_real_run_settings():
    exp = load_experiment(CONFIGS / "ladder.yaml")
    assert exp.orchestration.require_cuda and exp.orchestration.require_mirror
    for run in exp.enabled_runs:
        assert run.model.n_layer == 12 and run.model.n_embd == 768 and run.model.vocab_size == 50257
        assert run.train.device == "cuda" and run.train.amp == "bf16"
        assert run.train.max_tokens <= exp.data.train_tokens, "budget exceeds one pass over the data"
    # Decided 2026-12-01 after the GPU check: the noise-floor run is on, MoE is not run.
    assert [r.name for r in exp.enabled_runs] == ["r0-baseline", "r1-rope", "r2-rmsnorm", "r3-swiglu", "r4-mla",
                                                  "x1-baseline-seed2"], "the ladder first, the extra last"
    assert [r.name for r in exp.runs if not r.enabled] == ["x2-moe"]
    # The noise-floor run is the baseline with only the seed changed.
    seed2, base = exp.get_run("x1-baseline-seed2"), exp.get_run("r0-baseline")
    assert seed2.model == base.model
    assert dataclasses.replace(seed2.train, seed=base.train.seed) == base.train
