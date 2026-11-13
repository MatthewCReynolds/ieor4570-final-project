"""The 'tokens to match the baseline' additions to mgpt.report, and the fixed 'vs prev' column."""

from __future__ import annotations

import json

from mgpt.config import Paths, load_experiment
from mgpt.report import _match_section, collect, markdown, tokens_at_loss, x_at_loss


def curve(points):
    """Learning-curve records from (tokens, val_loss) pairs; training time is tokens / 10."""
    return [{"kind": "val", "step": i, "tokens": t, "train_time_s": t / 10, "val_loss": loss}
            for i, (t, loss) in enumerate(points, 1)]


# --- x_at_loss -------------------------------------------------------------------------------


def test_interpolates_between_the_two_evaluations_around_the_target():
    assert x_at_loss(curve([(1, 5), (2, 4), (3, 3)]), 3.5) == 2.5


def test_a_curve_that_ends_above_the_target_never_reaches_it():
    assert x_at_loss(curve([(1, 5), (2, 4), (3, 4.5)]), 4.2) is None


def test_a_lucky_dip_that_bounces_back_does_not_count():
    # Dips under 4.0 at token 2, is back above it at token 3, and stays under from token 4 on.
    got = x_at_loss(curve([(1, 5), (2, 3.9), (3, 4.5), (4, 3.8)]), 4.0)
    assert got == 3 + (4.5 - 4.0) / (4.5 - 3.8)


def test_already_below_target_at_the_first_evaluation():
    assert x_at_loss(curve([(1, 3), (2, 2)]), 3.5) == 1


def test_target_exactly_hit_counts_as_reached():
    assert x_at_loss(curve([(1, 5), (2, 4)]), 4.0) == 2


def test_other_axis_and_unsorted_input():
    pts = curve([(3, 3), (1, 5), (2, 4)])
    assert x_at_loss(pts, 3.5, "train_time_s") == 0.25
    assert tokens_at_loss(pts, 3.5) == 2.5


def test_empty_or_malformed_curves_do_not_crash():
    assert x_at_loss([], 3.0) is None
    assert x_at_loss([{"tokens": 1}, {"val_loss": 2}], 3.0) is None


# --- the report section ----------------------------------------------------------------------


def _row(run, slot, pts, delta_base=None, tokens=None, time=None):
    return {"run": run, "slot": slot, "complete": True, "curve": curve(pts),
            "delta_base": delta_base, "tokens_to_base_loss": tokens, "time_to_base_loss": time}


def _summary(noise=None):
    base = _row("r0-baseline", 0, [(100, 5), (200, 4)])
    fast = _row("r1-rope", 1, [(100, 4), (200, 3.5)], delta_base=-0.5, tokens=150, time=15)
    stuck = _row("r4-mla", 2, [(100, 5), (200, 4.5)], delta_base=0.5)
    seed2 = _row("x1-baseline-seed2", 3, [(100, 5), (200, 4.05)], delta_base=0.05)
    return {"rows": [base, fast, stuck, seed2], "base_curve_loss": 4.0, "noise_floor": noise}


def test_section_reports_savings_and_never_reached():
    text = "\n".join(_match_section(_summary(noise=0.1)))
    assert "25.0% fewer tokens" in text
    assert "never reached" in text


def test_section_leaves_the_seed_run_out_of_the_table_and_uses_it_as_the_noise_floor():
    text = "\n".join(_match_section(_summary(noise=0.05)))
    assert "| x1-baseline-seed2 |" not in text
    assert "0.0500 nats" in text


def test_small_gaps_are_marked_within_noise():
    summary = _summary(noise=0.6)
    text = "\n".join(_match_section(summary))
    assert text.count("(within noise)") == 2  # both |gap| = 0.5 < 0.6


def test_without_a_second_seed_the_section_says_there_is_no_noise_floor():
    text = "\n".join(_match_section(_summary(noise=None)))
    assert "no measured noise floor" in text


def test_no_section_without_a_baseline_or_without_other_runs():
    summary = _summary()
    assert _match_section({**summary, "rows": summary["rows"][1:]}) == []
    assert _match_section({**summary, "rows": summary["rows"][:1]}) == []


# --- collect(): vs prev only compares adjacent rungs -----------------------------------------


def _write_run(paths, name, end_loss):
    run_dir = paths.run_dir(name)
    run_dir.mkdir(parents=True, exist_ok=True)
    pts = [(1_000, end_loss + 1.0), (2_000, end_loss)]
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in curve(pts)))
    (run_dir / "result.json").write_text(json.dumps({
        "status": "complete", "val_loss": end_loss, "n_params": 1e6, "tok_per_s": 1000.0,
        "train_time_s": 200.0, "tokens_seen": 2_000, "kv_cache_floats_per_token": 100,
    }))


def test_vs_prev_is_empty_when_the_previous_rung_did_not_finish(tmp_path):
    exp = load_experiment("configs/smoke.yaml")
    paths = Paths.for_experiment(tmp_path, exp)
    by_prefix = {r.name[:2]: r.name for r in exp.runs if r.name[:2] in {"r0", "r1", "r2", "r3", "r4"}}
    losses = {"r0": 3.0, "r1": 2.9, "r3": 2.7, "r4": 2.8}  # r2 never finishes
    for prefix, loss in losses.items():
        _write_run(paths, by_prefix[prefix], loss)

    rows = {r["run"]: r for r in collect(exp, paths)["rows"] if r["complete"]}
    assert abs(rows[by_prefix["r1"]]["delta_prev"] - (-0.1)) < 1e-9
    assert rows[by_prefix["r3"]]["delta_prev"] is None  # r2 is missing: nothing adjacent to compare with
    assert abs(rows[by_prefix["r4"]]["delta_prev"] - 0.1) < 1e-9


def test_markdown_includes_the_new_section_once_two_runs_finish(tmp_path):
    exp = load_experiment("configs/smoke.yaml")
    paths = Paths.for_experiment(tmp_path, exp)
    names = [r.name for r in exp.runs][:2]
    _write_run(paths, names[0], 3.0)
    _write_run(paths, names[1], 2.9)
    text = markdown(collect(exp, paths))
    assert "## Tokens needed to match the baseline" in text
