"""Loss by position: the numbers add up to the validation loss, pairing is real, extrapolation is causal-correct."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from mgpt.checkpoint import CheckpointError, save_checkpoint
from mgpt.config import DataConfig, ModelConfig, Paths, load_experiment
from mgpt.data import TokenData, build_synthetic_dataset
from mgpt.evaluate import estimate_val_loss
from mgpt.model import GPT
from mgpt.position_loss import (
    bucket_edges,
    can_extrapolate,
    main,
    paired_difference,
    per_window_buckets,
    position_losses,
    stretched,
)

CPU = torch.device("cpu")
TINY = dict(vocab_size=32, block_size=16, n_layer=1, n_head=2, n_embd=16)


@pytest.fixture
def data(tmp_path):
    cfg = DataConfig(name="s", kind="synthetic", vocab_size=32, train_tokens=4000, val_tokens=1000,
                     shard_tokens=2000, hellaswag=False)
    build_synthetic_dataset(cfg, tmp_path)
    return TokenData(tmp_path)


def test_mean_over_positions_is_the_validation_loss(data):
    model = GPT(ModelConfig(**TINY)).train()
    losses = position_losses(model, data, seq_len=16, batch_size=4, max_sequences=0, device=CPU)
    assert model.training, "must hand the model back in the mode it came in"
    assert losses.shape == (data.n_val_sequences(16), 16)
    expected, _ = estimate_val_loss(model, data, batch_size=4, seq_len=16, max_sequences=0, device=CPU)
    assert losses.mean(dtype=np.float64) == pytest.approx(expected, rel=1e-5)


def test_windows_do_not_depend_on_batch_size(data):
    """Pairing across runs relies on row i being the same window whatever memory setting a run used."""
    model = GPT(ModelConfig(**TINY))
    a = position_losses(model, data, seq_len=16, batch_size=4, max_sequences=0, device=CPU)
    b = position_losses(model, data, seq_len=16, batch_size=7, max_sequences=0, device=CPU)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    assert position_losses(model, data, seq_len=16, batch_size=4, max_sequences=5, device=CPU).shape == (5, 16)


def test_each_column_is_the_loss_at_that_position(data):
    """Column p must be the loss of predicting token p+1, computed by hand."""
    model = GPT(ModelConfig(**TINY)).eval()
    losses = position_losses(model, data, seq_len=16, batch_size=4, max_sequences=4, device=CPU)
    x, y = next(data.val_batches(4, 16, 4))
    with torch.no_grad():
        logits, _, _ = model(x)
    p = 9
    manual = torch.nn.functional.cross_entropy(logits[:, p], y[:, p], reduction="none").numpy()
    np.testing.assert_allclose(losses[:, p], manual, rtol=1e-5)


@pytest.mark.parametrize("attention", ["mha", "mla"])
def test_stretched_rope_model_agrees_with_the_original_inside_the_trained_length(data, attention):
    """Causal attention: on a 32-token window, positions 0..15 see exactly what a 16-token window would."""
    cfg = ModelConfig(**TINY, pos_encoding="rope", attention=attention, norm="rmsnorm", mlp="swiglu")
    model = GPT(cfg)
    longer = stretched(model, 32)
    assert longer.cfg.block_size == 32 and model.cfg.block_size == 16, "the original is not modified"
    x, _ = next(data.val_batches(3, 32, 3))
    with torch.no_grad():
        short_logits, _, _ = model.eval()(x[:, :16])
        long_logits, _, _ = longer.eval()(x)
    torch.testing.assert_close(long_logits[:, :16], short_logits, rtol=1e-4, atol=1e-5)


def test_learned_positions_cannot_be_stretched():
    model = GPT(ModelConfig(**TINY))
    assert not can_extrapolate(model.cfg)
    with pytest.raises(ValueError, match="beyond block_size"):
        stretched(model, 32)


def test_bucket_edges():
    assert bucket_edges(1024) == [0, 1, 4, 16, 64, 256, 1024]
    assert bucket_edges(64) == [0, 1, 4, 16, 64]
    assert bucket_edges(100) == [0, 1, 4, 16, 64, 100]
    assert bucket_edges(2) == [0, 1, 2]
    assert bucket_edges(1) == [0, 1]
    with pytest.raises(ValueError):
        bucket_edges(0)


def test_paired_difference():
    rng = np.random.default_rng(0)
    base = rng.normal(3.0, 1.0, size=(200, 16)).astype(np.float32)
    edges = bucket_edges(16)
    same = paired_difference(base, base, edges)
    assert all(d["diff"] == 0 and d["stderr"] == 0 for d in same)
    shifted = paired_difference(base - 0.1, base, edges)
    assert all(d["diff"] == pytest.approx(-0.1, abs=1e-6) for d in shifted)
    assert all(d["stderr"] == pytest.approx(0, abs=1e-6) for d in shifted), "a constant shift has no pairing noise"
    with pytest.raises(ValueError, match="different windows"):
        paired_difference(base[:100], base, edges)
    assert per_window_buckets(base, edges).shape == (200, len(edges) - 1)


# --------------------------------------------------------------------------
# End to end, on saved checkpoints laid out the way the trainer leaves them
# --------------------------------------------------------------------------

EXPERIMENT = """
name: pos
data: {name: syn, kind: synthetic, vocab_size: 32, train_tokens: 4000, val_tokens: 1200, shard_tokens: 2000,
       hellaswag: false}
defaults:
  model: {vocab_size: 32, block_size: 16, n_layer: 1, n_head: 2, n_embd: 16}
  train: {max_tokens: 640, batch_size: 4, micro_batch_size: 4, seq_len: 16, warmup_steps: 1, hellaswag: false,
          device: cpu, amp: "off", compile: false}
runs:
  - name: r0-baseline
  - name: r1-rope
    model: {pos_encoding: rope}
  - name: r2-rmsnorm
    model: {pos_encoding: rope, norm: rmsnorm}
"""


def _fake_run(paths: Paths, data: TokenData, name: str, cfg: ModelConfig, *, step: int = 10,
              result_step: int | None = 10, val_loss: float | None = None) -> None:
    model = GPT(cfg)
    run_dir = paths.run_dir(name)
    save_checkpoint(run_dir / "checkpoints", step, {
        "step": step, "run": {"name": name, "model": dataclasses.asdict(cfg)}, "model": model.state_dict(),
    })
    if result_step is not None:
        loss = val_loss if val_loss is not None else estimate_val_loss(
            model, data, batch_size=4, seq_len=16, max_sequences=0, device=CPU)[0]
        (run_dir / "result.json").write_text(json.dumps({
            "status": "complete", "steps": result_step, "val_loss": loss, "data_fingerprint": data.fingerprint,
        }))


@pytest.fixture
def experiment(tmp_path):
    path = tmp_path / "pos.yaml"
    path.write_text(EXPERIMENT)
    exp = load_experiment(path)
    paths = Paths.for_experiment(tmp_path / "work", exp)
    build_synthetic_dataset(exp.data, paths.data_dir)
    return path, exp, paths, TokenData(paths.data_dir)


def test_end_to_end_writes_tables_figures_and_checks_against_the_trainer(experiment, capsys):
    path, exp, paths, data = experiment
    for run in exp.runs:
        _fake_run(paths, data, run.name, run.model)
    code = main(["--experiment", str(path), "--work-dir", str(paths.work_dir), "--extrapolate", "2"])
    assert code == 0
    out = paths.exp_dir / "position_loss"
    for f in ("position_loss.json", "position_loss.md", "position_loss.csv", "position_loss.png",
              "position_loss_extrapolation.png"):
        assert (out / f).is_file(), f
    summary = json.loads((out / "position_loss.json").read_text())
    assert [r["run"] for r in summary["runs"]] == ["r0-baseline", "r1-rope", "r2-rmsnorm"]
    assert all(r["matches_reported"] for r in summary["runs"])
    assert summary["baseline"] == "r0-baseline" and "vs_baseline" not in summary["runs"][0]
    ext = summary["extrapolation"]
    assert ext["length"] == 32 and ext["trained_length"] == 16
    assert ext["runs"]["r0-baseline"] is None, "learned positions are listed as unable to run, not dropped"
    assert ext["runs"]["r1-rope"]["n_windows"] == data.n_val_sequences(32)
    assert "cannot run" in (out / "position_loss.md").read_text()
    assert "Loss by position" in capsys.readouterr().out


def test_a_wrong_checkpoint_is_flagged_not_hidden(experiment):
    path, exp, paths, data = experiment
    _fake_run(paths, data, "r0-baseline", exp.runs[0].model, val_loss=9.99)  # result.json from some other model
    assert main(["--experiment", str(path), "--work-dir", str(paths.work_dir), "--no-figures"]) == 0
    summary = json.loads((paths.exp_dir / "position_loss" / "position_loss.json").read_text())
    assert summary["runs"][0]["matches_reported"] is False
    assert "MISMATCH" in (paths.exp_dir / "position_loss" / "position_loss.md").read_text()


def test_unfinished_runs_are_skipped_unless_asked(experiment):
    path, exp, paths, data = experiment
    _fake_run(paths, data, "r0-baseline", exp.runs[0].model)
    _fake_run(paths, data, "r1-rope", exp.runs[1].model, result_step=None)  # checkpoint, no result: still training
    args = ["--experiment", str(path), "--work-dir", str(paths.work_dir), "--no-figures"]
    assert main(args) == 0
    summary = json.loads((paths.exp_dir / "position_loss" / "position_loss.json").read_text())
    assert [r["run"] for r in summary["runs"]] == ["r0-baseline"]
    assert main(args + ["--allow-incomplete"]) == 0
    summary = json.loads((paths.exp_dir / "position_loss" / "position_loss.json").read_text())
    assert [r["run"] for r in summary["runs"]] == ["r0-baseline", "r1-rope"]
    assert "reported_val_loss" not in summary["runs"][1]


def test_a_mid_run_checkpoint_is_not_reported_as_final(experiment):
    path, exp, paths, data = experiment
    _fake_run(paths, data, "r0-baseline", exp.runs[0].model, step=5, result_step=10)
    from mgpt.position_loss import analyse
    from mgpt.utils import setup_logging

    with pytest.raises(CheckpointError, match="mid-run"):
        analyse(exp, paths, device=CPU, figures=False, log=setup_logging())


def test_nothing_to_score_is_an_error_not_an_empty_report(experiment):
    path, _, paths, _ = experiment
    assert main(["--experiment", str(path), "--work-dir", str(paths.work_dir), "--no-figures"]) != 0
    assert not (paths.exp_dir / "position_loss" / "position_loss.json").exists()


def test_unknown_run_name_is_a_config_error(experiment):
    path, _, paths, _ = experiment
    assert main(["--experiment", str(path), "--work-dir", str(paths.work_dir), "--runs", "r9-nope"]) != 0


def test_figures_draw_inside_a_notebook_that_sets_its_own_backend(tmp_path):
    """Colab exports MPLBACKEND=module://matplotlib_inline.backend_inline, which this environment does not
    have. That crashed the first real run after all the scoring was done. A fresh process is needed: once
    matplotlib is imported, the variable is no longer read."""
    import os
    import subprocess
    import sys

    code = ("from pathlib import Path; from mgpt.report import pyplot; plt = pyplot(); "
            f"fig = plt.figure(); fig.savefig(Path({str(tmp_path)!r}) / 'ok.png')")
    env = {**os.environ, "MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "ok.png").exists()
