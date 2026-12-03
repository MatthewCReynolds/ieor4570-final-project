"""Loss by position in the context window: what each rung does with the context it is given.

The headline validation loss averages over all 1024 positions of a window. That
average hides the most direct effect of the position-encoding change (r0 -> r1):
how quickly loss falls as the model gets more context to look at, and what
happens past the length it was trained on. This module keeps the position.

    uv run python -m mgpt.position_loss --experiment configs/ladder.yaml --work-dir work
    uv run python -m mgpt.position_loss --experiment configs/smoke.yaml --work-dir work --extrapolate 2

For every finished run it loads the final checkpoint and scores the whole
validation split (the same fixed windows the trainer's final evaluation uses),
keeping the loss of every token at its position. Writes into
``<experiment>/position_loss/``:

    position_loss.md / .csv / .json    tables: loss by position bucket, paired differences against the baseline
    position_loss.png                  loss vs position, and difference from the baseline vs position
    position_loss_extrapolation.png    RoPE rungs evaluated on windows longer than they were trained on

Why the numbers can be trusted:

* **Same tokens for every run.** The windows depend only on the window length,
  so position *p* of window *i* is the same token for every rung. Differences
  between rungs are therefore *paired*, and their error bars come from the
  per-window differences, which is much tighter than comparing two noisy means.
* **Checked against the trainer.** The mean over all positions is exactly the
  validation loss. Each run's number is compared with the ``val_loss`` in its
  ``result.json`` and the difference is printed in the table; a mismatch means
  the wrong checkpoint or the wrong data.
* **Extrapolation is honest about what cannot run.** Learned absolute positions
  have no embedding past ``block_size``, so those runs are listed as "cannot
  run", not silently skipped. RoPE rungs are rebuilt with a longer rotary table
  (the weights do not depend on the length) and scored on longer windows; the
  in-range part of the *same* windows is the reference, so the comparison is
  again paired.

Needs the checkpoints and the dataset on the machine it runs on. After a cloud
run, on the laptop:

    cloud/fetch_results.sh --with-checkpoints     # ~1.5 GB per run, checked and made loadable
    gcloud storage rsync --recursive gs://<bucket>/<prefix>/data/<data name> results/data/<data name>
    uv run python -m mgpt.position_loss --experiment configs/ladder.yaml --work-dir results --device mps --extrapolate 2

(The whole dataset is needed, not just the validation shard, because it is
opened with its manifest; ``results/data/`` is git-ignored.) Runs on CPU,
slowly; Apple's ``mps`` or a CUDA GPU makes the full split minutes per run.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mgpt.checkpoint import CheckpointError, load_latest_valid
from mgpt.config import ConfigError, Experiment, ModelConfig, Paths, load_experiment
from mgpt.data import DataError, TokenData
from mgpt.evaluate import AutocastFactory, make_autocast, no_autocast, pick_device
from mgpt.model import GPT
from mgpt.utils import (
    EXIT_CONFIG,
    EXIT_FAILURE,
    EXIT_OK,
    atomic_write_json,
    atomic_write_text,
    read_json,
    setup_logging,
    utc_now,
)

OUT_DIR = "position_loss"
# Above this gap between our mean and the trainer's reported val_loss, something is wrong (wrong checkpoint,
# wrong data). bf16 on a GPU moves the last digits, so the bar is loose enough for that and no looser.
MATCH_TOLERANCE = 0.01


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


@torch.no_grad()
def position_losses(
    model: torch.nn.Module,
    data: TokenData,
    *,
    seq_len: int,
    batch_size: int,
    max_sequences: int,
    device: torch.device,
    autocast: AutocastFactory = no_autocast,
) -> np.ndarray:
    """Next-token loss (nats) of every validation token, as a (n_windows, seq_len) float32 array.

    Row *i* is validation window *i* (see ``TokenData.val_batches``: fixed,
    non-overlapping, in order); column *p* is the loss of predicting the token
    at position *p* + 1 from positions 0..*p*. Column 0 therefore sees a single
    token of context. Leaves the model in the mode it was in.
    """
    was_training = model.training
    model.eval()
    rows: list[np.ndarray] = []
    try:
        for x, y in data.val_batches(batch_size, seq_len, max_sequences):
            x, y = x.to(device), y.to(device)
            with autocast():
                logits, _, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
            rows.append(loss.view(y.shape).cpu().numpy().astype(np.float32))
    finally:
        model.train(was_training)
    return np.concatenate(rows, axis=0)


def can_extrapolate(cfg: ModelConfig) -> bool:
    """Only rotary positions have a meaning past block_size; a learned table simply ends there."""
    return cfg.pos_encoding == "rope"


def stretched(model: GPT, length: int) -> GPT:
    """The same weights in a model whose rotary tables (and length check) reach ``length`` tokens.

    The rotary tables are non-persistent buffers computed from the config, so
    nothing learned depends on ``block_size`` and the state dict loads strictly.
    """
    if not can_extrapolate(model.cfg):
        raise ValueError(f"pos_encoding={model.cfg.pos_encoding!r} has no positions beyond block_size")
    longer = GPT(dataclasses.replace(model.cfg, block_size=length))
    longer.load_state_dict(model.state_dict(), strict=True)
    return longer.to(next(model.parameters()).device)


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------


def bucket_edges(seq_len: int) -> list[int]:
    """Position buckets growing 4x: [0,1) [1,4) [4,16) [16,64) [64,256) [256,1024) for a 1024 window.

    Loss changes fastest in the first few positions and slowly after, so equal-width buckets would put all the
    action in the first one. The last bucket always ends at ``seq_len``.
    """
    if seq_len < 1:
        raise ValueError("seq_len must be at least 1")
    edges = [0, 1]
    while edges[-1] * 4 < seq_len:
        edges.append(edges[-1] * 4)
    if seq_len > edges[-1]:
        edges.append(seq_len)
    return edges


def bucket_label(lo: int, hi: int) -> str:
    """Human positions, counted from 1 (position 1 = predicting with one token of context)."""
    return f"{lo + 1}" if hi - lo == 1 else f"{lo + 1}-{hi}"


def per_window_buckets(losses: np.ndarray, edges: list[int]) -> np.ndarray:
    """(n_windows, n_buckets): each window's mean loss inside each bucket. Means over these are paired-comparable."""
    return np.stack([losses[:, lo:hi].mean(axis=1, dtype=np.float64) for lo, hi in zip(edges, edges[1:])], axis=1)


def mean_and_stderr(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over windows (axis 0) and its standard error. Windows are the independent unit, not tokens."""
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    mean = values.mean(axis=0)
    stderr = values.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.full_like(mean, float("nan"))
    return mean, stderr


def summarise_run(losses: np.ndarray, edges: list[int]) -> dict:
    curve, curve_se = mean_and_stderr(losses)
    bmean, bse = mean_and_stderr(per_window_buckets(losses, edges))
    return {
        "n_windows": int(losses.shape[0]),
        "seq_len": int(losses.shape[1]),
        "mean_loss": float(losses.mean(dtype=np.float64)),
        "curve": curve.tolist(),
        "curve_stderr": curve_se.tolist(),
        "buckets": [
            {"positions": bucket_label(lo, hi), "lo": lo, "hi": hi, "loss": float(m), "stderr": float(s)}
            for (lo, hi), m, s in zip(zip(edges, edges[1:]), bmean, bse)
        ],
    }


def paired_difference(losses: np.ndarray, baseline: np.ndarray, edges: list[int]) -> list[dict]:
    """Per bucket: mean of (run - baseline) over the same windows, with the paired standard error."""
    if losses.shape != baseline.shape:
        raise ValueError(f"cannot pair {losses.shape} with baseline {baseline.shape}: different windows")
    diff = per_window_buckets(losses, edges) - per_window_buckets(baseline, edges)
    mean, se = mean_and_stderr(diff)
    return [
        {"positions": bucket_label(lo, hi), "lo": lo, "hi": hi, "diff": float(m), "stderr": float(s)}
        for (lo, hi), m, s in zip(zip(edges, edges[1:]), mean, se)
    ]


def summarise_extrapolation(losses: np.ndarray, trained_len: int) -> dict:
    """Loss inside vs beyond the trained length, on the same (longer) windows. Paired, so the gap is clean."""
    inside = losses[:, :trained_len].mean(axis=1, dtype=np.float64)
    beyond = losses[:, trained_len:].mean(axis=1, dtype=np.float64)
    m_in, se_in = mean_and_stderr(inside)
    m_out, se_out = mean_and_stderr(beyond)
    m_gap, se_gap = mean_and_stderr(beyond - inside)
    curve, curve_se = mean_and_stderr(losses)
    return {
        "length": int(losses.shape[1]), "trained_length": int(trained_len), "n_windows": int(losses.shape[0]),
        "inside": float(m_in), "inside_stderr": float(se_in),
        "beyond": float(m_out), "beyond_stderr": float(se_out),
        "gap": float(m_gap), "gap_stderr": float(se_gap),
        "curve": curve.tolist(), "curve_stderr": curve_se.tolist(),
    }


# --------------------------------------------------------------------------
# Finding the runs
# --------------------------------------------------------------------------


def find_run_checkpoint(exp: Experiment, paths: Paths, run_name: str, *, allow_incomplete: bool,
                        log: logging.Logger) -> tuple[GPT, dict, dict | None] | None:
    """(model, checkpoint payload, result.json or None) for one run, or None if there is nothing to score."""
    run_dir = paths.run_dir(run_name)
    result = read_json(run_dir / "result.json")
    complete = isinstance(result, dict) and result.get("status") == "complete"
    if not complete and not allow_incomplete:
        log.info("%-20s skipped: not finished (pass --allow-incomplete to score its latest checkpoint)", run_name)
        return None
    payload, path = load_latest_valid(run_dir / "checkpoints", log=log)
    if payload is None:
        log.warning("%-20s skipped: no readable checkpoint in %s (after a cloud run, fetch them with "
                    "cloud/fetch_results.sh --with-checkpoints)", run_name, run_dir / "checkpoints")
        return None
    if complete and int(payload["step"]) != int(result.get("steps", payload["step"])):
        raise CheckpointError(f"{run_name}: newest checkpoint is step {payload['step']} but the run finished at "
                              f"step {result.get('steps')}; refusing to report a mid-run model as the final one")
    model = GPT(ModelConfig(**payload["run"]["model"]))
    model.load_state_dict(payload["model"], strict=True)
    log.info("%-20s step %d from %s", run_name, payload["step"], path.name)
    return model, payload, result if complete else None


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def _fmt_diff(d: dict) -> str:
    sig = abs(d["diff"]) > 2 * d["stderr"] if math.isfinite(d["stderr"]) else False
    return f"{d['diff']:+.4f} ± {d['stderr']:.4f}" + ("" if sig else " (tie)")


def markdown(summary: dict) -> str:
    runs = summary["runs"]
    base = summary["baseline"]
    edges_labels = [b["positions"] for b in runs[0]["buckets"]] if runs else []
    lines = [
        f"# Loss by position in the context window: {summary['experiment']}",
        "",
        f"Whole validation split, {runs[0]['n_windows']:,} windows of {runs[0]['seq_len']} tokens, the same windows "
        "for every run. Position *p* means predicting a token from the *p* tokens before it. Loss in nats/token.",
        "",
        "## Loss by position",
        "",
        "| Run | " + " | ".join(edges_labels) + " | all | trainer's val_loss |",
        "|---|" + "---:|" * (len(edges_labels) + 2),
    ]
    for r in runs:
        check = "-" if r.get("reported_val_loss") is None else (
            f"{r['reported_val_loss']:.4f}" + ("" if r["matches_reported"] else " **MISMATCH**"))
        lines.append(f"| `{r['run']}` | " + " | ".join(f"{b['loss']:.4f}" for b in r["buckets"])
                     + f" | {r['mean_loss']:.4f} | {check} |")
    others = [r for r in runs if r["run"] != base]
    if base and others:
        lines += [
            "",
            f"## Difference from `{base}`, paired by window",
            "",
            "Negative is better. ± is one standard error of the per-window difference; \"tie\" means the gap is "
            "under two standard errors. This is evaluation noise only: training noise (another seed) is not in it, "
            "see `x1-baseline-seed2`.",
            "",
            "| Run | " + " | ".join(edges_labels) + " |",
            "|---|" + "---:|" * len(edges_labels),
        ]
        for r in others:
            if r.get("vs_baseline"):
                lines.append(f"| `{r['run']}` | " + " | ".join(_fmt_diff(d) for d in r["vs_baseline"]) + " |")
    ext = summary.get("extrapolation")
    if ext:
        lines += [
            "",
            f"## Beyond the trained length ({ext['length']} tokens, trained on {ext['trained_length']})",
            "",
            "Each RoPE run scored on longer windows. *Inside* is positions 1 to the trained length of those same "
            "windows, *beyond* is the rest; the gap is paired by window.",
            "",
            "| Run | inside | beyond | gap |",
            "|---|---:|---:|---:|",
        ]
        for name, e in ext["runs"].items():
            if e is None:
                lines.append(f"| `{name}` | | cannot run: learned positions stop at {ext['trained_length']} | |")
            else:
                gap = _fmt_diff({"diff": e["gap"], "stderr": e["gap_stderr"]})
                lines.append(f"| `{name}` | {e['inside']:.4f} | {e['beyond']:.4f} | {gap} |")
    lines += ["", f"_Generated {summary['generated_utc']} by `mgpt.position_loss`._", ""]
    return "\n".join(lines)


def write_csv(path: Path, summary: dict) -> None:
    """Long format, one row per (run, position): easy to re-plot in anything."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["run", "window_length", "position", "loss", "stderr"])
    for r in summary["runs"]:
        for p, (m, s) in enumerate(zip(r["curve"], r["curve_stderr"])):
            w.writerow([r["run"], r["seq_len"], p + 1, f"{m:.6f}", f"{s:.6f}"])
    ext = summary.get("extrapolation")
    if ext:
        for name, e in ext["runs"].items():
            if e is not None:
                for p, (m, s) in enumerate(zip(e["curve"], e["curve_stderr"])):
                    w.writerow([name, e["length"], p + 1, f"{m:.6f}", f"{s:.6f}"])
    atomic_write_text(path, buf.getvalue())


def _smooth(y: np.ndarray, x: np.ndarray, per_decade: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Average into log-spaced bins so the long tail of positions reads as a line, not a fuzz."""
    if len(y) <= per_decade:
        return x, y
    edges = np.unique(np.round(np.logspace(0, math.log10(len(y)), per_decade * max(1, int(math.log10(len(y))))
                                           + 1)).astype(int))
    edges = np.concatenate(([0], edges[edges > 0]))
    edges[-1] = len(y)
    xs = np.array([x[lo:hi].mean() for lo, hi in zip(edges, edges[1:]) if hi > lo])
    ys = np.array([y[lo:hi].mean() for lo, hi in zip(edges, edges[1:]) if hi > lo])
    return xs, ys


def write_figures(summary: dict, diffs_by_position: dict[str, tuple[np.ndarray, np.ndarray]], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mgpt.report import INK, INK_2, MUTED, SERIES, SURFACE, _style

    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    written = []
    runs = summary["runs"]
    slot = {name: i for i, name in enumerate(summary["run_order"])}

    def color(name: str) -> str:
        i = slot.get(name, len(SERIES))
        return SERIES[i] if i < len(SERIES) else MUTED

    fig, (ax_l, ax_d) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160, facecolor=SURFACE)
    for r in runs:
        y = np.asarray(r["curve"])
        x = np.arange(1, len(y) + 1, dtype=float)
        xs, ys = _smooth(y, x)
        ax_l.plot(xs, ys, color=color(r["run"]), linewidth=2, label=r["run"])
    ax_l.set_xscale("log")
    _style(ax_l, "position in window (log scale)", "validation loss (nats / token)")
    ax_l.set_title("Loss at each position", loc="left", color=INK_2, fontsize=10)

    base = summary["baseline"]
    ax_d.axhline(0, color=color(base), linewidth=1.2, linestyle="--")
    for name, (mean, se) in diffs_by_position.items():
        x = np.arange(1, len(mean) + 1, dtype=float)
        xs, ys = _smooth(mean, x)
        _, ses = _smooth(se, x)  # a bin's mean diff has a smaller error than this; the band is conservative
        ax_d.fill_between(xs, ys - 2 * ses, ys + 2 * ses, color=color(name), alpha=0.15, linewidth=0)
        ax_d.plot(xs, ys, color=color(name), linewidth=2)
    ax_d.set_xscale("log")
    _style(ax_d, "position in window (log scale)", f"loss minus {base}")
    ax_d.set_title(f"Difference from {base} (paired; band = ±2 standard errors)", loc="left", color=INK_2, fontsize=10)

    fig.suptitle("What each rung does with more context", x=0.012, y=0.975, ha="left", color=INK, fontsize=13,
                 fontweight="semibold")
    fig.text(0.012, 0.9, f"Whole validation split, same {runs[0]['n_windows']:,} windows for every run. "
             "Below zero on the right = better than the baseline at that position.", ha="left", color=INK_2,
             fontsize=9.5)
    handles, labels = ax_l.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 7), frameon=False, fontsize=9.5,
               labelcolor=INK_2, handlelength=1.6, columnspacing=1.8, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.8, bottom=0.225, wspace=0.2)
    out = out_dir / "position_loss.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    written.append(out)

    ext = summary.get("extrapolation")
    scored = {k: v for k, v in (ext or {}).get("runs", {}).items() if v is not None}
    if scored:
        fig, ax = plt.subplots(figsize=(11, 4.6), dpi=160, facecolor=SURFACE)
        in_range = []
        for name, e in scored.items():
            y = np.asarray(e["curve"])
            x = np.arange(1, len(y) + 1, dtype=float)
            # Linear x here: the interesting part is the far end, which a log axis squashes.
            k = max(1, len(y) // 128)
            xs = x[: len(y) // k * k].reshape(-1, k).mean(axis=1)
            ys = y[: len(y) // k * k].reshape(-1, k).mean(axis=1)
            ax.plot(xs, ys, color=color(name), linewidth=2, label=name)
            in_range += list(ys[xs <= ext["trained_length"]][1:])
        trained = ext["trained_length"]
        ax.axvline(trained, color=MUTED, linewidth=1.2, linestyle="--")
        ax.text(trained, 1.0, f"  trained length ({trained})", transform=ax.get_xaxis_transform(), color=MUTED,
                fontsize=9, va="top")
        if in_range:  # keep the in-range curves readable even if extrapolation blows up
            lo, hi = min(in_range), max(in_range)
            top = ax.get_ylim()[1]
            ax.set_ylim(lo - 0.1 * (hi - lo + 1e-3), min(top, hi + 3 * (hi - lo + 1e-3)))
        _style(ax, "position in window", "validation loss (nats / token)")
        cannot = [k for k, v in ext["runs"].items() if v is None]
        fig.suptitle(f"Past the trained length: RoPE rungs on {ext['length']}-token windows", x=0.012, y=0.975,
                     ha="left", color=INK, fontsize=13, fontweight="semibold")
        sub = "Rotary tables extended, weights unchanged, no fine-tuning."
        if cannot:
            sub += f" Cannot run (learned positions): {', '.join(cannot)}."
        fig.text(0.012, 0.9, sub, ha="left", color=INK_2, fontsize=9.5)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 7), frameon=False, fontsize=9.5,
                   labelcolor=INK_2, handlelength=1.6, columnspacing=1.8, bbox_to_anchor=(0.5, 0.005))
        fig.subplots_adjust(left=0.065, right=0.985, top=0.8, bottom=0.2)
        out = out_dir / "position_loss_extrapolation.png"
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        written.append(out)
    return written


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def analyse(
    exp: Experiment,
    paths: Paths,
    *,
    runs: list[str] | None = None,
    baseline: str | None = None,
    device: torch.device,
    batch_size: int = 8,
    max_sequences: int = 0,
    extrapolate: float = 0.0,
    allow_incomplete: bool = False,
    figures: bool = True,
    log: logging.Logger,
) -> dict:
    """Score every requested run and write the outputs. Returns the summary that went into the JSON."""
    names = runs or [r.name for r in exp.runs if r.enabled or (paths.run_dir(r.name) / "result.json").exists()]
    unknown = [n for n in names if n not in {r.name for r in exp.runs}]
    if unknown:
        raise ConfigError(f"no such run(s) in {exp.name}: {', '.join(unknown)}")
    data = TokenData(paths.data_dir)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = make_autocast(device.type, amp)

    scored: dict[str, np.ndarray] = {}
    entries: list[dict] = []
    models: dict[str, GPT] = {}
    seq_len = None
    for name in names:
        found = find_run_checkpoint(exp, paths, name, allow_incomplete=allow_incomplete, log=log)
        if found is None:
            continue
        model, payload, result = found
        if result is not None and result.get("data_fingerprint") not in (None, data.fingerprint):
            raise DataError(f"{name} was trained on dataset {result.get('data_fingerprint')}, but the dataset here "
                            f"is {data.fingerprint}")
        run_len = min(model.cfg.block_size, exp.get_run(name).train.seq_len)
        if seq_len is None:
            seq_len = run_len
        elif run_len != seq_len:
            raise ConfigError(f"{name} uses windows of {run_len} tokens, others {seq_len}: not comparable")
        model.to(device)
        losses = position_losses(model, data, seq_len=seq_len, batch_size=batch_size, max_sequences=max_sequences,
                                 device=device, autocast=autocast)
        entry = {"run": name, "step": int(payload["step"]), **summarise_run(losses, bucket_edges(seq_len))}
        reported = None if result is None else result.get("val_loss")
        final_split = exp.get_run(name).train.final_eval_sequences == 0 and max_sequences == 0
        if reported is not None and final_split:
            entry["reported_val_loss"] = float(reported)
            entry["matches_reported"] = abs(entry["mean_loss"] - float(reported)) <= MATCH_TOLERANCE
            if not entry["matches_reported"]:
                log.error("%s: mean over positions %.4f differs from the trainer's val_loss %.4f -- wrong checkpoint "
                          "or wrong data?", name, entry["mean_loss"], reported)
        log.info("%-20s mean loss %.4f over %s windows", name, entry["mean_loss"], f"{losses.shape[0]:,}")
        scored[name] = losses
        entries.append(entry)
        models[name] = model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not entries:
        raise DataError("no finished run with a readable checkpoint to score")
    base = baseline or entries[0]["run"]
    if base not in scored:
        raise ConfigError(f"baseline {base!r} was not scored (not finished, or no checkpoint)")
    edges = bucket_edges(seq_len)
    diffs_by_position = {}
    for e in entries:
        if e["run"] != base:
            e["vs_baseline"] = paired_difference(scored[e["run"]], scored[base], edges)
            diffs_by_position[e["run"]] = mean_and_stderr(scored[e["run"]] - scored[base])

    summary = {
        "experiment": exp.name, "generated_utc": utc_now(), "baseline": base, "device": str(device), "amp_bf16": amp,
        "bucket_edges": edges, "run_order": [r.name for r in exp.runs], "runs": entries,
    }

    if extrapolate:
        length = int(round(extrapolate * seq_len))
        if length <= seq_len:
            raise ConfigError(f"--extrapolate {extrapolate} gives {length} tokens, not more than the trained {seq_len}")
        if data.n_val_sequences(length) < 2:
            raise DataError(f"validation split is too small for windows of {length} tokens")
        ext_runs: dict[str, dict | None] = {}
        for name, model in models.items():
            if not can_extrapolate(model.cfg):
                ext_runs[name] = None
                continue
            longer = stretched(model.to(device), length)
            losses = position_losses(longer, data, seq_len=length, batch_size=max(1, batch_size * seq_len // length),
                                     max_sequences=max_sequences, device=device, autocast=autocast)
            ext_runs[name] = summarise_extrapolation(losses, seq_len)
            log.info("%-20s at %d tokens: inside %.4f, beyond %.4f", name, length, ext_runs[name]["inside"],
                     ext_runs[name]["beyond"])
            model.cpu()
            del longer
        summary["extrapolation"] = {"length": length, "trained_length": seq_len, "runs": ext_runs}

    out_dir = paths.exp_dir / OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "position_loss.json", summary)
    atomic_write_text(out_dir / "position_loss.md", markdown(summary))
    write_csv(out_dir / "position_loss.csv", summary)
    if figures:
        write_figures(summary, diffs_by_position, out_dir)
    log.info("wrote %s", out_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validation loss by position in the context window, per run.")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--work-dir", default="work")
    parser.add_argument("--runs", help="comma-separated run names (default: every enabled or finished run)")
    parser.add_argument("--baseline", help="run to compare against (default: the first one scored)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8, help="windows per forward pass (memory knob only)")
    parser.add_argument("--max-sequences", type=int, default=0, help="validation windows to score (0 = all)")
    parser.add_argument("--extrapolate", type=float, default=0.0,
                        help="also score RoPE runs on windows this many times the trained length (e.g. 2)")
    parser.add_argument("--allow-incomplete", action="store_true", help="score unfinished runs' latest checkpoints")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    log = setup_logging()
    try:
        exp = load_experiment(args.experiment)
        paths = Paths.for_experiment(args.work_dir, exp)
        summary = analyse(
            exp, paths, runs=[r.strip() for r in args.runs.split(",")] if args.runs else None,
            baseline=args.baseline, device=pick_device(args.device), batch_size=args.batch_size,
            max_sequences=args.max_sequences, extrapolate=args.extrapolate, allow_incomplete=args.allow_incomplete,
            figures=not args.no_figures, log=log,
        )
    except (ConfigError, DataError, CheckpointError) as e:
        log.error("%s", e)
        return EXIT_CONFIG
    except Exception as e:  # noqa: BLE001
        log.error("position analysis failed: %s: %s", type(e).__name__, e)
        return EXIT_FAILURE
    print(markdown(summary))
    return EXIT_OK


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
