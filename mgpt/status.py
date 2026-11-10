"""Where is the experiment right now?

    uv run python -m mgpt.status --experiment configs/ladder.yaml --mirror gs://my-bucket/mgpt
    uv run python -m mgpt.status --experiment configs/smoke.yaml --work-dir work

Reads the heartbeat files the trainer and orchestrator write (from the mirror
or from a local work dir) and prints one screen: what is done, what is running
and how far along, when it will finish, what it has cost, and whether the
heartbeat is fresh. Read-only: safe to run at any time, from anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mgpt.config import ConfigError, Experiment, Paths, load_experiment
from mgpt.mirror import Mirror, MirrorError, make_mirror
from mgpt.preflight import OVERHEAD_FACTOR
from mgpt.utils import EXIT_CONFIG, EXIT_FAILURE, EXIT_OK, human_duration, parse_utc, read_json

STALE_AFTER_S = 15 * 60


class _Reader:
    """Read JSON either from a local experiment directory or from the mirror."""

    def __init__(self, exp_dir: Path | None, mirror: Mirror | None, exp_key: str):
        self.exp_dir, self.mirror, self.exp_key = exp_dir, mirror, exp_key

    def json(self, rel: str):
        if self.mirror is not None:
            return self.mirror.read_json(f"{self.exp_key}/{rel}")
        return read_json(self.exp_dir / rel)


def _age(stamp: str | None, now: float) -> float | None:
    if not stamp:
        return None
    try:
        return max(0.0, now - parse_utc(stamp))
    except ValueError:
        return None


def collect_status(exp: Experiment, reader: _Reader, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    state = reader.json("experiment_state.json") or {}
    finished = reader.json("FINISHED.json")
    preflight = reader.json("preflight.json") or {}
    projected = {k: v.get("projected_train_hours") for k, v in (preflight.get("benchmarks") or {}).items()}

    runs, remaining_s, fresh_rate = [], 0.0, None
    for run in exp.runs:
        entry = (state.get("runs") or {}).get(run.name, {})
        status = reader.json(f"runs/{run.name}/status.json") or {}
        result = reader.json(f"runs/{run.name}/result.json") or {}
        done = result.get("status") == "complete"
        if not run.enabled and not status and not done:
            continue
        queue_state = "done" if done else entry.get("status", "pending")
        row = {
            "run": run.name, "queue_state": queue_state, "trainer_state": status.get("state"),
            "step": status.get("step", 0), "max_steps": run.train.max_steps,
            "percent": 100.0 if done else status.get("percent", 0.0),
            "val_loss": result.get("val_loss") if done else status.get("last_val_loss"),
            "train_loss": status.get("train_loss_ema"), "tok_per_s": status.get("tok_per_s"),
            "eta_s": None, "attempts": entry.get("attempts", 0), "failures": entry.get("failures", 0),
            "last_error": entry.get("last_error") if queue_state == "failed" else status.get("error"),
            "last_checkpoint_step": status.get("last_checkpoint_step"),
            "checkpoint_age_s": _age(status.get("last_checkpoint_utc"), now),
            "checkpoint_seconds": status.get("last_checkpoint_seconds"),
            "heartbeat_age_s": _age(status.get("updated_utc"), now),
            "mirror_failures": (status.get("mirror") or {}).get("consecutive_failures", 0),
            "micro_batch_size": status.get("micro_batch_size"), "compiled": status.get("compiled"),
        }
        if queue_state in ("pending", "running"):
            tokens_left = max(0, run.train.max_steps - row["step"]) * run.train.tokens_per_step
            rate = status.get("tok_per_s") or 0
            if queue_state == "running" and rate > 0:
                fresh_rate = rate
                row["eta_s"] = tokens_left / rate * OVERHEAD_FACTOR
            elif projected.get(run.name):
                row["eta_s"] = projected[run.name] * 3600 * OVERHEAD_FACTOR * (1 - row["step"] / max(1, run.train.max_steps))
            elif fresh_rate:
                row["eta_s"] = tokens_left / fresh_rate * OVERHEAD_FACTOR
            if row["eta_s"] is not None:
                remaining_s += row["eta_s"]
        runs.append(row)

    rate_usd = state.get("usd_per_hour") or 0
    active = next((r for r in runs if r["queue_state"] == "running"), None)
    heartbeat_age = _age(state.get("updated_utc"), now)
    warnings = []
    if finished is None and state:
        beats = [a for a in (heartbeat_age, active["heartbeat_age_s"] if active else None) if a is not None]
        if beats and min(beats) > STALE_AFTER_S:
            warnings.append(f"no heartbeat for {human_duration(min(beats))}: the machine is stopped, preempted or hung "
                            f"(cloud/status.sh shows which; cloud/watch.sh restarts it)")
    if active and (active["checkpoint_seconds"] or 0) > 15:
        warnings.append(f"saving a checkpoint takes {active['checkpoint_seconds']:.0f}s. A preempted VM gets about 30 seconds, so "
                        f"the save-on-preemption may not always finish; the regular checkpoints (every ~10 minutes) still "
                        f"bound what a preemption can cost")
    if active and active["mirror_failures"] >= 3:
        warnings.append(f"the last {active['mirror_failures']} mirror uploads failed: checkpoints are only on the VM's disk right now")
    for r in runs:
        if r["queue_state"] == "failed":
            warnings.append(f"run '{r['run']}' failed for good: {r['last_error']}")
    return {
        "experiment": exp.name, "phase": state.get("phase", "not started"), "outcome": state.get("outcome"),
        "finished": finished, "host": state.get("host"), "code_version": state.get("code_version"),
        "heartbeat_age_s": heartbeat_age, "billed_seconds": state.get("billed_seconds"),
        "est_cost_usd": state.get("est_cost_usd"), "max_usd": state.get("max_usd") or None,
        "usd_per_hour": rate_usd or None, "remaining_s": remaining_s if remaining_s > 0 else None,
        "remaining_usd": round(remaining_s / 3600 * rate_usd, 2) if remaining_s > 0 and rate_usd else None,
        "preflight_passed": (state.get("preflight") or {}).get("passed"),
        "runs": runs, "warnings": warnings,
    }


def render(s: dict) -> str:
    lines = []
    head = f"Experiment '{s['experiment']}'"
    if s["finished"]:
        head += f" -- FINISHED: {s['finished'].get('outcome', '?').replace('_', ' ')} ({s['finished'].get('message', '')})"
    else:
        head += f" -- phase: {s['phase']}"
        if s["heartbeat_age_s"] is not None:
            head += f" -- last heartbeat {human_duration(s['heartbeat_age_s'])} ago"
    lines.append(head)
    meta = []
    if s["host"]:
        meta.append(f"host {s['host']}")
    if s["code_version"]:
        meta.append(f"code {s['code_version']}")
    if s["billed_seconds"]:
        meta.append(f"machine time {human_duration(s['billed_seconds'])}")
    if s["est_cost_usd"] is not None:
        meta.append(f"est. cost ${s['est_cost_usd']:.2f}" + (f" of ${s['max_usd']:.2f} cap" if s["max_usd"] else ""))
    if meta:
        lines.append("  " + " | ".join(meta))
    if s["preflight_passed"] is False:
        lines.append("  PREFLIGHT FAILED -- nothing was started; see orchestrator.log")
    lines.append("")
    lines.append(f"  {'run':<22} {'state':<10} {'progress':<18} {'val loss':>9} {'tok/s':>10} {'eta':>8}  checkpoint")
    for r in s["runs"]:
        state = r["queue_state"] if r["queue_state"] != "running" else (r["trainer_state"] or "running")
        progress = f"{r['step']}/{r['max_steps']} {r['percent']:5.1f}%" if (r["step"] or r["queue_state"] == "done") else ""
        val = f"{r['val_loss']:.4f}" if r["val_loss"] is not None else ""
        rate = f"{r['tok_per_s']:,.0f}" if r["tok_per_s"] and r["queue_state"] == "running" else ""
        eta = human_duration(r["eta_s"]) if r["eta_s"] is not None else ""
        ckpt = ""
        if r["queue_state"] == "running" and r["last_checkpoint_step"] is not None and r["last_checkpoint_step"] >= 0:
            ckpt = f"step {r['last_checkpoint_step']}"
            if r["checkpoint_age_s"] is not None:
                ckpt += f", {human_duration(r['checkpoint_age_s'])} ago"
            if r["checkpoint_seconds"] is not None:
                ckpt += f" (took {r['checkpoint_seconds']:.0f}s)"
        extra = f"  ({r['failures']} failure(s))" if r["failures"] and r["queue_state"] != "failed" else ""
        lines.append(f"  {r['run']:<22} {state[:10]:<10} {progress:<18} {val:>9} {rate:>10} {eta:>8}  {ckpt}{extra}")
    lines.append("")
    if s["remaining_s"] and not s["finished"]:
        tail = f"  Remaining: about {human_duration(s['remaining_s'])}"
        if s["remaining_usd"] is not None:
            tail += f" (~${s['remaining_usd']:.2f} more)"
        lines.append(tail)
    for w in s["warnings"]:
        lines.append(f"  !! {w}")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show the progress of an experiment (read-only).")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--work-dir", default="work", help="read from this local work dir ...")
    parser.add_argument("--mirror", default="", help="... or from the mirror (gs://bucket/prefix or a directory)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)
    try:
        exp = load_experiment(args.experiment)
        paths = Paths.for_experiment(args.work_dir, exp)
        mirror = make_mirror(args.mirror) if args.mirror else None
        reader = _Reader(paths.exp_dir, mirror, paths.exp_key)
        status = collect_status(exp, reader)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}", file=sys.stderr)
        return EXIT_CONFIG
    except MirrorError as e:
        print(f"could not read the mirror: {e}", file=sys.stderr)
        return EXIT_FAILURE
    print(json.dumps(status, indent=2) if args.json else render(status))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
