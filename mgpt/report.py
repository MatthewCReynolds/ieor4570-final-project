"""Turn finished runs into the results table and figures.

    uv run python -m mgpt.report --experiment configs/ladder.yaml --work-dir work

Writes into the experiment directory:

    summary.md / summary.csv / summary.json   the table (one row per run)
    val_loss_vs_tokens.png                    learning curves at equal data
    val_loss_vs_time.png                      learning curves at equal compute time
    final_val_loss.png                        the final numbers side by side

Everything is derived from each run's result.json and metrics.jsonl, so this
can be re-run at any time (also on a laptop, after cloud/fetch_results.sh).
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import sys
from pathlib import Path

from mgpt.config import ConfigError, Experiment, Paths, load_experiment
from mgpt.utils import (
    EXIT_CONFIG,
    EXIT_OK,
    atomic_write_json,
    atomic_write_text,
    dedupe_metrics,
    human_duration,
    read_json,
    read_jsonl,
    setup_logging,
    utc_now,
)

# --- chart style -------------------------------------------------------------
# Categorical colours in a fixed order (run k always gets slot k), checked for
# colour-blind separation and contrast with the dataviz palette validator.
# Three of them sit below 3:1 contrast on the light surface, which is why every
# figure has a legend and the numbers also live in summary.md (the table view).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


# --------------------------------------------------------------------------
# Collecting
# --------------------------------------------------------------------------


def _curve(run_dir: Path) -> list[dict]:
    """Periodic validation points of one run: step, tokens, training time, loss."""
    records = dedupe_metrics(read_jsonl(run_dir / "metrics.jsonl"))
    return [r for r in records if r.get("kind") == "val"]


def loss_at_time(curve: list[dict], t: float) -> float | None:
    """Validation loss after ``t`` seconds of training, linearly interpolated between evals."""
    pts = sorted((float(r["train_time_s"]), float(r["val_loss"])) for r in curve)
    # Times are stored rounded in more than one place, so "the end of this run" can land a hair
    # outside its own curve. Within a second of either end counts as that end.
    if not pts or t < pts[0][0] - 1.0 or t > pts[-1][0] + 1.0:
        return None
    t = min(max(t, pts[0][0]), pts[-1][0])
    for (t0, l0), (t1, l1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return l0 if t1 == t0 else l0 + (l1 - l0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def x_at_loss(curve: list[dict], target: float, key: str = "tokens") -> float | None:
    """Where on the x axis (``key``: "tokens" or "train_time_s") a learning curve reaches ``target`` for good.

    "For good" means the curve is at or below ``target`` at every later evaluation too, so one lucky noisy
    evaluation that dips under the target and bounces back does not count. The crossing is linearly
    interpolated between the last evaluation above the target and the one after it. Nothing is extrapolated:
    a curve that is still above the target at its last point returns None. Uses the periodic "val" points
    only (one fixed evaluation subset), so ``target`` must come from the same kind of point.
    """
    pts = sorted((float(r[key]), float(r["val_loss"])) for r in curve if key in r and "val_loss" in r)
    if not pts or pts[-1][1] > target:
        return None
    above = [i for i, (_, loss) in enumerate(pts) if loss > target]
    if not above:
        return pts[0][0]  # at or below the target from the first evaluation on
    i = above[-1]  # last point above the target; pts[i + 1] exists because the last point is not above it
    (x0, l0), (x1, l1) = pts[i], pts[i + 1]
    return x0 + (l0 - target) / (l0 - l1) * (x1 - x0)


def tokens_at_loss(curve: list[dict], target: float) -> float | None:
    return x_at_loss(curve, target, "tokens")


def collect(exp: Experiment, paths: Paths) -> dict:
    rows = []
    for i, run in enumerate(exp.runs):
        run_dir = paths.run_dir(run.name)
        result = read_json(run_dir / "result.json")
        status = read_json(run_dir / "status.json", {})
        done = isinstance(result, dict) and result.get("status") == "complete" and "val_loss" in result
        if not done and not run.enabled and not status:
            continue  # an optional run that was never started
        row = {
            "run": run.name, "slot": i, "notes": run.notes, "complete": done,
            "state": "complete" if done else status.get("state", "not started"),
            "step": status.get("step", 0), "max_steps": run.train.max_steps,
            "pos_encoding": run.model.pos_encoding, "norm": run.model.norm, "mlp": run.model.mlp,
            "attention": run.model.attention, "curve": _curve(run_dir),
        }
        if done:
            hs = result.get("hellaswag") or {}
            row.update(
                val_loss=float(result["val_loss"]), perplexity=result.get("perplexity"), n_params=result.get("n_params"),
                hellaswag=hs.get("accuracy"), hellaswag_stderr=hs.get("stderr"),
                tok_per_s=result.get("tok_per_s"), train_time_s=result.get("train_time_s"),
                tokens_seen=result.get("tokens_seen"), kv_cache_floats_per_token=result.get("kv_cache_floats_per_token"),
                compiled=result.get("compiled"), gpu=result.get("gpu"), seed=(result.get("train") or {}).get("seed"),
            )
        rows.append(row)

    done_rows = [r for r in rows if r["complete"]]
    # "Equal compute" view: every finished run read off at the training time of the fastest one.
    times = [r["train_time_s"] for r in done_rows if r.get("train_time_s")]
    equal_t = min(times) if times else None
    for r in done_rows:
        r["val_loss_at_equal_time"] = loss_at_time(r["curve"], equal_t) if equal_t else None
    # "vs prev" only makes sense along the ladder itself (runs named r0, r1, ...); the optional
    # x-runs (second seed, MoE) are compared with the baseline only.
    # "vs prev" compares a rung with the rung just before it in the experiment file. If that rung did not
    # finish there is nothing to compare with (None), rather than silently skipping back to an older rung.
    ladder_names = [run.name for run in exp.runs if run.name.startswith("r")]
    done_by_name = {r["run"]: r for r in done_rows}
    for i, name in enumerate(ladder_names):
        cur = done_by_name.get(name)
        if cur is None:
            continue
        prev = done_by_name.get(ladder_names[i - 1]) if i > 0 else None
        cur["delta_prev"] = None if prev is None else cur["val_loss"] - prev["val_loss"]
    base = next((r for r in done_rows if r["slot"] == 0), None)
    for r in done_rows:
        r["delta_base"] = None if base is None or r is base else r["val_loss"] - base["val_loss"]
    # Tokens to match the baseline: the baseline's last learning-curve point is the target, read off every
    # run's learning curve (same evaluation subset), so the comparison never mixes subset and whole-split loss.
    base_curve_loss = None
    if base is not None and base["curve"]:
        base_curve_loss = float(sorted(base["curve"], key=lambda p: float(p["tokens"]))[-1]["val_loss"])
    for r in done_rows:
        r["tokens_to_base_loss"] = None if base_curve_loss is None else x_at_loss(r["curve"], base_curve_loss, "tokens")
        r["time_to_base_loss"] = None if base_curve_loss is None else x_at_loss(r["curve"], base_curve_loss, "train_time_s")
    # Measured noise floor: how far apart two seeds of the baseline ended (whole-split loss, like the table).
    seed2 = done_by_name.get("x1-baseline-seed2")
    noise = abs(seed2["val_loss"] - base["val_loss"]) if base is not None and seed2 is not None else None
    return {
        "noise_floor": noise, "base_curve_loss": base_curve_loss,
        "experiment": exp.name, "generated_utc": utc_now(), "rows": rows, "equal_time_s": equal_t,
        "reference_gpt2": read_json(paths.exp_dir / "reference_gpt2.json"),
        "state": read_json(paths.exp_dir / "experiment_state.json", {}),
    }


# --------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------


def _fmt(value, spec: str, missing: str = "-") -> str:
    return missing if value is None else format(value, spec)


def markdown(summary: dict) -> str:
    rows = summary["rows"]
    lines = [f"# Results: {summary['experiment']}", "", f"Generated {summary['generated_utc']}.", ""]
    state = summary.get("state") or {}
    if state.get("outcome"):
        cost = f", estimated cost ${state['est_cost_usd']:.2f}" if state.get("est_cost_usd") else ""
        lines += [f"Outcome: **{state['outcome'].replace('_', ' ')}** after "
                  f"{human_duration(state.get('billed_seconds'))} of machine time{cost}.", ""]
    head = ["run", "pos", "norm", "mlp", "attn", "params (M)", "val loss", "vs prev", "vs base",
            "HellaSwag", "tok/s", "train time", "loss @ equal time", "KV floats/token"]
    lines += ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:" if h not in ("pos", "norm", "mlp", "attn") else "---" for h in head[1:]]) + "|"]
    for r in rows:
        if not r["complete"]:
            lines.append(f"| {r['run']} | {r['pos_encoding']} | {r['norm']} | {r['mlp']} | {r['attention']} | "
                         f"| *{r['state']}, step {r['step']}/{r['max_steps']}* | | | | | | | |")
            continue
        hs = "-" if r["hellaswag"] is None else f"{100 * r['hellaswag']:.1f}% ±{100 * (r['hellaswag_stderr'] or 0):.1f}"
        lines.append("| " + " | ".join([
            r["run"], r["pos_encoding"], r["norm"], r["mlp"], r["attention"],
            _fmt(r["n_params"] / 1e6 if r["n_params"] else None, ".2f"), f"{r['val_loss']:.4f}",
            _fmt(r.get("delta_prev"), "+.4f"), _fmt(r.get("delta_base"), "+.4f"), hs,
            _fmt(r["tok_per_s"], ",.0f"), human_duration(r["train_time_s"]),
            _fmt(r.get("val_loss_at_equal_time"), ".4f"), _fmt(r["kv_cache_floats_per_token"], ","),
        ]) + " |")
    ref = summary.get("reference_gpt2")
    if isinstance(ref, dict):
        hs = ref.get("hellaswag") or {}
        hs_txt = "-" if not hs else f"{100 * hs['accuracy']:.1f}% ±{100 * hs['stderr']:.1f}"
        lines.append(f"| *OpenAI GPT-2 124M (reference)* | learned | layernorm | gelu | mha | {ref['params'] / 1e6:.2f} | "
                     f"{ref['val_loss']:.4f} | | | {hs_txt} | | | | 18,432 |")
    lines += _match_section(summary)
    lines += [
        "",
        "How to read this:",
        "",
        "- **val loss** is next-token cross-entropy in nats on the full held-out split, identical tokens for every run. Lower is better.",
        "- **vs prev / vs base** are differences in val loss against the previous rung and against the baseline. Negative means the added component helped.",
        "- Every run saw the same number of training tokens (the fixed budget). **loss @ equal time** instead reads each run's curve at the "
        f"training time of the fastest run ({human_duration(summary.get('equal_time_s'))}), which is the fair comparison if a component makes steps slower. "
        "It uses the periodic evaluation subset, so compare it across runs, not against the val loss column.",
        "- **HellaSwag** is multiple-choice accuracy (chance = 25%), ± one standard error.",
        "- **KV floats/token** is how many numbers an inference-time attention cache must hold per token across all layers; it is what multi-head latent attention is designed to shrink.",
        "- The reference row is OpenAI's released GPT-2 scored with the same code. It was trained on different data for far longer, so it is context, not a rung.",
        "- A single run per rung cannot tell a real gap from seed noise. The optional `x1-baseline-seed2` run measures that noise; treat gaps smaller than it as ties.",
        "",
    ]
    return "\n".join(lines)


def _match_section(summary: dict) -> list[str]:
    """Extra table: tokens each run needs to reach the baseline's final loss, and which gaps are ties."""
    rows = summary["rows"]
    base = next((r for r in rows if r["complete"] and r["slot"] == 0), None)
    others = [r for r in rows if r["complete"] and r is not base and r["run"] != "x1-baseline-seed2"]
    target = summary.get("base_curve_loss")
    if base is None or target is None or not others:
        return []
    noise = summary.get("noise_floor")
    budget = float(sorted(base["curve"], key=lambda p: float(p["tokens"]))[-1]["tokens"])
    out = ["", "## Tokens needed to match the baseline", "",
           f"Target: the baseline's last learning-curve loss, {target:.4f} (evaluation subset), reached at "
           f"{budget:,.0f} tokens. Each run's own curve is read at the point after which it stays at or below that loss; nothing is extrapolated. "
           "Time is training time inside optimizer steps, so a slower component (for example MLA's attention) shows up there.", "",
           "| run | gap to baseline (final val loss) | tokens to match | vs baseline's tokens | time to match | vs baseline's time |",
           "|---|---:|---:|---|---:|---|"]
    base_time = float(sorted(base["curve"], key=lambda p: float(p["tokens"]))[-1].get("train_time_s", 0) or 0)
    for r in others:
        gap = r.get("delta_base")
        reached = r.get("tokens_to_base_loss")
        if reached is None:
            tok, note = "-", "never reached"
        else:
            saving = 100 * (1 - reached / budget)
            tok, note = f"{reached:,.0f}", (f"{saving:.1f}% fewer tokens" if saving >= 0 else f"{-saving:.1f}% more tokens")
        tie = " (within noise)" if noise is not None and gap is not None and abs(gap) < noise else ""
        t_reached = r.get("time_to_base_loss")
        if t_reached is None or base_time <= 0:
            t_txt, t_note = "-", ("never reached" if reached is None else "-")
        else:
            t_save = 100 * (1 - t_reached / base_time)
            t_txt = human_duration(t_reached)
            t_note = f"{t_save:.1f}% less time" if t_save >= 0 else f"{-t_save:.1f}% more time"
        out.append(f"| {r['run']} | {_fmt(gap, '+.4f')}{tie} | {tok} | {note} | {t_txt} | {t_note} |")
    if noise is None:
        out += ["", "No `x1-baseline-seed2` result yet, so there is no measured noise floor: treat small gaps as inconclusive."]
    else:
        out += ["", f"Noise floor: the second baseline seed ended {noise:.4f} nats from the first. This is one pair of seeds, "
                    "so it is a rough estimate; gaps smaller than it are marked as within noise."]
    return out


CSV_FIELDS = ["run", "complete", "state", "pos_encoding", "norm", "mlp", "attention", "n_params", "val_loss",
              "perplexity", "delta_prev", "delta_base", "hellaswag", "hellaswag_stderr", "tok_per_s", "train_time_s",
              "tokens_seen", "val_loss_at_equal_time", "kv_cache_floats_per_token", "seed", "compiled", "gpu"]


def write_csv(path: Path, rows: list[dict]) -> None:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    atomic_write_text(path, buf.getvalue())


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)


def pyplot():
    """matplotlib.pyplot, drawing to files only.

    Notebooks (Colab, Jupyter) export ``MPLBACKEND`` pointing at their own inline backend, which this
    project's environment does not have. matplotlib rejects that value as soon as it is imported, before
    ``matplotlib.use("Agg")`` gets a chance to override it, so the variable is overridden first.
    """
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _curves_figure(rows: list[dict], x_key: str, x_scale: float, xlabel: str, title: str, subtitle: str, out: Path) -> None:
    plt = pyplot()

    series = [r for r in rows if len(r["curve"]) >= 2]
    if not series:
        return
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160, facecolor=SURFACE)
    x_max = max(float(r["curve"][-1][x_key]) for r in series) / x_scale
    tail_vals = []
    for r in series:
        color = SERIES[r["slot"]] if r["slot"] < len(SERIES) else MUTED
        xs = [float(p[x_key]) / x_scale for p in r["curve"]]
        ys = [float(p["val_loss"]) for p in r["curve"]]
        for ax in (ax_all, ax_zoom):
            ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=r["run"])
            ax.plot(xs[-1:], ys[-1:], "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        tail_vals += [y for x, y in zip(xs, ys) if x >= 0.6 * x_max]
    _style(ax_all, xlabel, "validation loss (nats / token)")
    _style(ax_zoom, xlabel, "")
    ax_all.set_title("Whole run", loc="left", color=INK_2, fontsize=10)
    ax_zoom.set_title("Last 40% of the budget, zoomed", loc="left", color=INK_2, fontsize=10)
    if tail_vals:
        lo, hi = min(tail_vals), max(tail_vals)
        pad = max(1e-3, 0.08 * (hi - lo))
        ax_zoom.set_xlim(0.6 * x_max, x_max * 1.02)
        ax_zoom.set_ylim(lo - pad, hi + pad)
    fig.suptitle(title, x=0.012, y=0.975, ha="left", color=INK, fontsize=13, fontweight="semibold")
    fig.text(0.012, 0.9, subtitle, ha="left", color=INK_2, fontsize=9.5)
    handles, labels = ax_all.get_legend_handles_labels()
    per_row = 7
    rows_of_legend = math.ceil(len(labels) / per_row)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), per_row), frameon=False, fontsize=9.5,
               labelcolor=INK_2, handlelength=1.6, columnspacing=1.8, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.8, bottom=0.17 + 0.055 * rows_of_legend, wspace=0.13)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def _final_figure(rows: list[dict], reference: dict | None, out: Path) -> None:
    plt = pyplot()

    done = [r for r in rows if r["complete"]]
    if not done:
        return
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    labels = [r["run"] for r in done]
    values = [r["val_loss"] for r in done]
    colors = [SERIES[0]] * len(done)  # one measure -> one colour; the row label carries identity
    if isinstance(reference, dict):
        labels.append("OpenAI GPT-2 124M\n(reference)")
        values.append(reference["val_loss"])
        colors.append(MUTED)
    height = 0.5 * len(labels) + 1.7
    fig, ax = plt.subplots(figsize=(8, height), dpi=160, facecolor=SURFACE)
    ys = list(range(len(labels)))[::-1]
    span = max(values) - min(values) or 0.01
    ax.set_xlim(min(values) - 0.12 * span, max(values) + 0.22 * span)
    # Full-width row guides, not stems: on an axis that does not start at zero a
    # line from the edge to the dot would suggest a length that means nothing.
    ax.hlines(ys, *ax.get_xlim(), color=GRID, linewidth=0.8)
    ax.scatter(values, ys, s=90, color=colors, edgecolor=SURFACE, linewidth=2, zorder=3)
    for v, y in zip(values, ys):
        ax.annotate(f"{v:.4f}", (v, y), xytext=(9, 0), textcoords="offset points", va="center", color=INK,
                    fontsize=9.5, bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
    _style(ax, "final validation loss (nats / token) - lower is better", "")
    ax.grid(False)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, color=INK_2, fontsize=10)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.spines["left"].set_visible(False)
    fig.suptitle("Final validation loss by run", x=0.012, y=1 - 0.12 / height, ha="left", va="top", color=INK,
                 fontsize=13, fontweight="semibold")
    fig.text(0.012, 1 - 0.5 / height, "Same held-out tokens and same training-token budget for every run. "
             "The axis does not start at zero.", ha="left", va="top", color=INK_2, fontsize=9.5)
    fig.subplots_adjust(left=0.2, right=0.97, top=1 - 0.85 / height, bottom=0.62 / height)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------


def write_report(exp: Experiment, paths: Paths, log: logging.Logger) -> dict:
    summary = collect(exp, paths)
    out = paths.exp_dir
    slim = {**summary, "rows": [{k: v for k, v in r.items() if k != "curve"} for r in summary["rows"]]}
    slim.pop("state", None)
    atomic_write_json(out / "summary.json", slim)
    write_csv(out / "summary.csv", summary["rows"])
    atomic_write_text(out / "summary.md", markdown(summary))
    figures = [
        ("val_loss_vs_tokens.png", lambda p: _curves_figure(
            summary["rows"], "tokens", 1e6, "training tokens (millions)", "Validation loss at equal data",
            "Every run trains on the same batches in the same order; only the architecture differs.", p)),
        ("val_loss_vs_time.png", lambda p: _curves_figure(
            summary["rows"], "train_time_s", 60.0, "training time (minutes)", "Validation loss at equal compute time",
            "Same curves against time spent in optimizer steps: a component that slows each step shifts right.", p)),
        ("final_val_loss.png", lambda p: _final_figure(summary["rows"], summary.get("reference_gpt2"), p)),
    ]
    for name, draw in figures:
        try:
            draw(out / name)
        except Exception as e:  # noqa: BLE001 - a figure must never cost us the table
            log.error("could not draw %s: %s: %s", name, type(e).__name__, e)
    n_done = sum(r["complete"] for r in summary["rows"])
    log.info("report written to %s (%d finished run(s))", out / "summary.md", n_done)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the results table and figures for an experiment.")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--work-dir", default="work")
    args = parser.parse_args(argv)
    log = setup_logging()
    try:
        exp = load_experiment(args.experiment)
    except ConfigError as e:
        log.error("%s", e)
        return EXIT_CONFIG
    paths = Paths.for_experiment(args.work_dir, exp)
    summary = write_report(exp, paths, log)
    print(markdown(summary))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
