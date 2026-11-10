"""Preflight: find every problem that can be found *before* the meter is running.

The checks answer four questions:

1. Is this machine what we think it is? (GPU visible, bf16, disk space)
2. Is the safety net up? (mirror round trip)
3. Will every run in the queue actually start? Each one is built on the real
   device and pushed through real forward/backward passes on real data, in a
   subprocess -- so a shape bug or an out-of-memory in run five surfaces now,
   not after four runs have been paid for.
4. What will it cost? Measured throughput -> hours -> dollars, against the budget.

A check is PASS, WARN (worth reading, not blocking) or FAIL (the experiment
will not start).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from mgpt.config import Experiment, Paths, RunSpec
from mgpt.data import TokenData
from mgpt.mirror import Mirror, MirrorError
from mgpt.utils import code_version, free_disk_bytes, human_bytes, human_duration, read_json, utc_now

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
REPO_ROOT = Path(__file__).resolve().parent.parent

# Evaluation, checkpointing and compilation add a little on top of pure training time.
OVERHEAD_FACTOR = 1.08


@dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


def check_environment(exp: Experiment) -> list[Check]:
    out = [Check("python / torch", PASS, f"python {sys.version.split()[0]}, torch {torch.__version__}, code {code_version()}")]
    wants_cuda = exp.orchestration.require_cuda or any(r.train.device == "cuda" for r in exp.enabled_runs)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out.append(Check("GPU", PASS, f"{torch.cuda.get_device_name(0)}, {human_bytes(props.total_memory)}, "
                                      f"CUDA runtime {torch.version.cuda}"))
        if torch.cuda.is_bf16_supported():
            out.append(Check("bf16 autocast", PASS, "supported"))
        else:
            out.append(Check("bf16 autocast", FAIL if any(r.train.amp == "bf16" for r in exp.enabled_runs) else WARN,
                             "this GPU does not support bfloat16", "use an A100/L4/T4-or-newer GPU, or set train.amp: off"))
    elif wants_cuda:
        smi = shutil.which("nvidia-smi")
        detail = "PyTorch cannot see a CUDA GPU"
        if smi:
            try:
                res = subprocess.run([smi], capture_output=True, text=True, timeout=30)
                detail += f"; nvidia-smi exit {res.returncode}: {(res.stdout or res.stderr).strip().splitlines()[-1][:200] if (res.stdout or res.stderr).strip() else 'no output'}"
            except (OSError, subprocess.SubprocessError) as e:
                detail += f"; nvidia-smi failed: {e}"
        else:
            detail += "; nvidia-smi is not installed (no NVIDIA driver on this machine)"
        out.append(Check("GPU", FAIL, detail,
                         "this experiment needs a GPU machine with the NVIDIA driver installed -- see the troubleshooting table in docs/RUNBOOK.md"))
    else:
        out.append(Check("GPU", WARN, "no CUDA GPU; running on CPU (fine for smoke tests and rehearsals only)"))
    return out


def check_disk(exp: Experiment, paths: Paths, data_present: bool) -> Check:
    from mgpt.model import GPT  # local import: building models is not free

    biggest = 0
    for run in exp.enabled_runs:
        # 4 bytes per parameter for the weights + 8 for AdamW's two moment buffers.
        n = sum(p.numel() for p in GPT(run.model).parameters())
        biggest = max(biggest, n * 12)
    need = biggest * (max(r.train.keep_checkpoints for r in exp.enabled_runs) + 2)
    need += biggest * len(exp.enabled_runs)  # one final checkpoint kept per finished run
    if not data_present:
        need += 2 * (exp.data.train_tokens + exp.data.val_tokens) + 3 * 2**30
    need += 2 * 2**30
    free = free_disk_bytes(paths.work_dir)
    detail = f"{human_bytes(free)} free, about {human_bytes(need)} needed (largest checkpoint ~{human_bytes(biggest)})"
    if free < need:
        return Check("disk space", FAIL, detail, "use a bigger boot disk (BOOT_DISK_GB in cloud/config.env)")
    return Check("disk space", PASS, detail)


def check_mirror(exp: Experiment, mirror: Mirror) -> Check:
    if not mirror.enabled:
        if exp.orchestration.require_mirror:
            return Check("mirror", FAIL, "no mirror configured, but this experiment requires one",
                         "pass --mirror gs://<bucket>/<prefix> (cloud/launch.sh does this for you)")
        return Check("mirror", WARN, "no mirror configured: checkpoints exist on this disk only")
    try:
        mirror.probe()
    except MirrorError as e:
        status = FAIL if exp.orchestration.require_mirror else WARN
        return Check("mirror", status, f"{mirror.description}: round trip failed: {e}",
                     "check the bucket exists and the VM's service account can write to it (docs/RUNBOOK.md, step 3)")
    return Check("mirror", PASS, f"{mirror.description}: write / read / delete round trip OK")


def check_data(exp: Experiment, paths: Paths) -> list[Check]:
    data = TokenData(paths.data_dir)
    out = [Check("dataset", PASS, f"{data.train_tokens:,} train / {data.val_tokens:,} val tokens, "
                                  f"fingerprint {data.fingerprint}, all checksums verified")]
    over = [r.name for r in exp.enabled_runs if r.train.max_tokens > data.train_tokens]
    if over:
        out.append(Check("token budget vs data", WARN,
                         f"runs {over} train on more tokens than the dataset holds, so text repeats",
                         "raise data.train_tokens or lower train.max_tokens"))
    if any(r.train.hellaswag for r in exp.enabled_runs):
        if data.hellaswag_path() is None:
            out.append(Check("HellaSwag", WARN, "not available in this dataset; runs will report validation loss only",
                             "the download failed at data-prep time; see the data-stage log"))
        else:
            out.append(Check("HellaSwag", PASS, "tokenised validation set present"))
    return out


def benchmark_run(
    run: RunSpec, experiment_path: str, work_dir: Path, micro_steps: int, log: logging.Logger, timeout_s: float = 3600.0
) -> tuple[Check, dict | None]:
    """Build and exercise one run's model in a subprocess; returns the check and the measurement."""
    cmd = [sys.executable, "-m", "mgpt.train", "--experiment", str(experiment_path), "--run", run.name,
           "--work-dir", str(work_dir), "--benchmark", str(micro_steps)]
    env = dict(os.environ)
    if not env.get("MGPT_FAULT", "").startswith("benchcrash"):
        env.pop("MGPT_FAULT", None)  # faults aimed at training must not hit the dry run
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout_s, env=env)
    except subprocess.TimeoutExpired:
        return Check(f"dry run: {run.name}", FAIL, f"did not finish within {human_duration(timeout_s)}"), None
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("BENCHMARK_RESULT ")), None)
    if proc.returncode != 0 or line is None:
        tail = " | ".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-6:])
        return Check(f"dry run: {run.name}", FAIL, f"exit code {proc.returncode}: {tail[-900:]}",
                     "this run's model could not complete a training step on this machine; fix before launching"), None
    bench = json.loads(line.removeprefix("BENCHMARK_RESULT "))
    detail = (f"{bench['n_params']:,} params, {bench['tok_per_s']:,.0f} tok/s, micro-batch {bench['micro_batch_size']}, "
              f"compiled={bench['compiled']}")
    if bench.get("peak_gpu_mem_bytes"):
        detail += f", peak GPU memory {human_bytes(bench['peak_gpu_mem_bytes'])}"
    detail += f" -> {human_duration(bench['projected_train_hours'] * 3600)} of training"
    status = PASS
    fix = ""
    if run.train.compile and not bench["compiled"]:
        status, fix = WARN, "torch.compile fell back to eager mode: results are unaffected but this run will be slower (see the log)"
    if bench["micro_batch_size"] < run.train.micro_batch_size:
        status = WARN
        fix = (fix + " " if fix else "") + f"ran out of memory at micro_batch_size={run.train.micro_batch_size}; using {bench['micro_batch_size']} (same math)"
    return Check(f"dry run: {run.name}", status, detail, fix), bench


def check_budget(benchmarks: dict[str, dict], usd_per_hour: float, max_usd: float, spent_usd: float) -> Check:
    hours = sum(b["projected_train_hours"] for b in benchmarks.values()) * OVERHEAD_FACTOR
    if usd_per_hour <= 0:
        return Check("cost projection", WARN,
                     f"about {human_duration(hours * 3600)} of machine time for the remaining runs; hourly price unknown",
                     "set USD_PER_HOUR in cloud/config.env to get a dollar figure and a spending guard")
    projected = hours * usd_per_hour
    total = projected + spent_usd
    detail = (f"remaining runs: ~{human_duration(hours * 3600)} x ${usd_per_hour:.2f}/h = ${projected:.2f}; "
              f"already spent ${spent_usd:.2f}; projected total ${total:.2f}")
    if max_usd <= 0:
        return Check("cost projection", WARN, detail + "; no spending cap set", "set MAX_USD in cloud/config.env")
    detail += f" of the ${max_usd:.2f} cap"
    if total > max_usd:
        scale = max(0.0, (max_usd - spent_usd) / projected) if projected > 0 else 0.0
        return Check("cost projection", FAIL, detail,
                     f"over budget: lower train.max_tokens to about {scale:.0%} of its current value, "
                     f"disable a run, or raise MAX_USD")
    if total > 0.85 * max_usd:
        return Check("cost projection", WARN, detail, "less than 15% headroom: a single retry could hit the cap")
    return Check("cost projection", PASS, detail)


def summarise(checks: list[Check], log: logging.Logger) -> bool:
    """Log the table. Returns True when nothing failed."""
    log.info("-" * 78)
    log.info("PREFLIGHT")
    for c in checks:
        log.log(logging.ERROR if c.status == FAIL else logging.WARNING if c.status == WARN else logging.INFO,
                "  [%s] %-28s %s", c.status, c.name, c.detail)
        if c.fix and c.status != PASS:
            log.log(logging.ERROR if c.status == FAIL else logging.WARNING, "         -> %s", c.fix)
    n_fail = sum(c.status == FAIL for c in checks)
    n_warn = sum(c.status == WARN for c in checks)
    log.info("PREFLIGHT RESULT: %s (%d checks, %d warnings, %d failures)",
             "FAILED" if n_fail else "PASSED", len(checks), n_warn, n_fail)
    log.info("-" * 78)
    return n_fail == 0


def report_dict(checks: list[Check], benchmarks: dict[str, dict], cache_key: str) -> dict:
    return {
        "passed": not any(c.status == FAIL for c in checks),
        "checks": [asdict(c) for c in checks],
        "benchmarks": benchmarks,
        "cache_key": cache_key,
        "code_version": code_version(),
        "utc": utc_now(),
    }


def cached_benchmarks(path: Path, cache_key: str) -> dict[str, dict]:
    """Benchmarks from an earlier boot of the same machine/code/config, so a restart does not re-pay for them."""
    prev = read_json(path)
    if isinstance(prev, dict) and prev.get("cache_key") == cache_key and isinstance(prev.get("benchmarks"), dict):
        return prev["benchmarks"]
    return {}
