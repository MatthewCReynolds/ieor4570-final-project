"""The run queue: finishes what it can, survives what it must, and never loops forever."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from test_train import MLA, assert_identical, experiment_dict

from mgpt.checkpoint import list_checkpoints, load_checkpoint
from mgpt.config import Paths, load_experiment
from mgpt.mirror import make_mirror
from mgpt.orchestrate import Orchestrator
from mgpt.report import collect, loss_at_time, markdown
from mgpt.status import _Reader, collect_status, render
from mgpt.utils import (
    EXIT_BUDGET,
    EXIT_CONFIG,
    EXIT_DONE_WITH_FAILURES,
    EXIT_FAILURE,
    EXIT_FATAL,
    EXIT_OK,
    EXIT_PREEMPTED,
    atomic_write_json,
    read_json,
    utc_now,
)

REPO = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.slow


def two_run_experiment(**train_over) -> dict:
    exp = experiment_dict(**train_over)
    exp["runs"] = [{"name": "base"}, {"name": "mla", "model": MLA}]
    exp["orchestration"] = {"max_failures_per_run": 2, "benchmark_micro_steps": 3}
    return exp


class Lab:
    """A work dir + experiment file + (optional) mirror, with helpers to run the orchestrator on it."""

    def __init__(self, root: Path, name: str = "vm", exp: dict | None = None, mirror: str = ""):
        self.root, self.name = root, name
        self.work = root / name
        self.exp_path = root / f"{name}.yaml"
        self.mirror = mirror
        self.write(exp or two_run_experiment())

    def write(self, exp: dict) -> None:
        self.exp_path.write_text(yaml.safe_dump(exp))
        self.exp = load_experiment(self.exp_path)
        self.paths = Paths.for_experiment(self.work, self.exp)

    @property
    def exp_dir(self) -> Path:
        return self.paths.exp_dir

    def env(self, **extra) -> dict:
        env = {k: v for k, v in os.environ.items() if not k.startswith("MGPT_FAULT")}
        env.update(MGPT_FAST_POLL="1", MGPT_RETRY_PAUSE_S="0", MGPT_BOOT_ALLOWANCE_S="0")
        env.update({k: str(v) for k, v in extra.items()})
        return env

    def command(self, *args: str) -> list[str]:
        cmd = [sys.executable, "-m", "mgpt.orchestrate", "--experiment", str(self.exp_path), "--work-dir", str(self.work), *args]
        if self.mirror:
            cmd += ["--mirror", self.mirror]
        return cmd

    def run(self, *args: str, timeout: float = 300, **env) -> subprocess.CompletedProcess:
        return subprocess.run(self.command(*args), cwd=REPO, env=self.env(**env), capture_output=True, text=True, timeout=timeout)

    def state(self) -> dict:
        return read_json(self.exp_dir / "experiment_state.json")

    def finished(self) -> dict | None:
        return read_json(self.exp_dir / "FINISHED.json")

    def log(self) -> str:
        return (self.exp_dir / "orchestrator.log").read_text()

    def result(self, run: str) -> dict | None:
        return read_json(self.paths.run_dir(run) / "result.json")

    def final_state(self, run: str) -> dict:
        return load_checkpoint(list_checkpoints(self.paths.run_dir(run) / "checkpoints")[-1][1])

    def status(self) -> dict:
        return collect_status(self.exp, _Reader(self.exp_dir, None, self.paths.exp_key))


@pytest.fixture(scope="module")
def reference(tmp_path_factory) -> Lab:
    """An undisturbed pass through the queue. Every disturbed scenario must end with the same weights."""
    lab = Lab(tmp_path_factory.mktemp("orch-ref"), "ref", mirror=str(tmp_path_factory.mktemp("orch-ref-mirror")))
    out = lab.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    return lab


@pytest.fixture
def lab(tmp_path) -> Lab:
    return Lab(tmp_path)


def assert_matches_reference(reference: Lab, lab: Lab) -> None:
    for run in ("base", "mla"):
        assert_identical(reference.final_state(run), lab.final_state(run))
        assert lab.result(run)["val_loss"] == reference.result(run)["val_loss"]


# ---------------------------------------------------------------------------
# The happy path
# ---------------------------------------------------------------------------


def test_whole_experiment_end_to_end(reference):
    state = reference.state()
    assert state["outcome"] == "complete" and state["phase"] == "finished" and state["dirty"] is False
    assert {n: r["status"] for n, r in state["runs"].items()} == {"base": "done", "mla": "done"}
    assert all(r["attempts"] == 1 and r["failures"] == 0 for r in state["runs"].values())
    finished = reference.finished()
    assert finished["outcome"] == "complete" and finished["mirror_synced"] is True
    assert finished["runs"]["mla"]["val_loss"] == reference.result("mla")["val_loss"]

    preflight = read_json(reference.exp_dir / "preflight.json")
    assert preflight["passed"] and set(preflight["benchmarks"]) == {"base", "mla"}
    names = [c["name"] for c in preflight["checks"]]
    assert {"python / torch", "GPU", "mirror", "dataset", "disk space", "dry run: base", "dry run: mla", "cost projection"} <= set(names)

    for name in ("summary.md", "summary.csv", "summary.json", "val_loss_vs_tokens.png", "val_loss_vs_time.png", "final_val_loss.png"):
        assert (reference.exp_dir / name).stat().st_size > 0, name
    summary = (reference.exp_dir / "summary.md").read_text()
    assert "| base | learned | layernorm | gelu | mha |" in summary and "| mla | rope | rmsnorm | swiglu | mla |" in summary

    # Everything a fresh machine (or your laptop) needs is on the mirror.
    m = Path(reference.mirror)
    for rel in ("data/d/manifest.json", "experiments/t/FINISHED.json", "experiments/t/experiment_state.json",
                "experiments/t/summary.md", "experiments/t/orchestrator.log", "experiments/t/preflight.json",
                "experiments/t/runs/base/result.json", "experiments/t/runs/base/metrics.jsonl",
                "experiments/t/runs/mla/train.log", "experiments/t/runs/mla/checkpoints/INDEX.json",
                "experiments/t/runs/mla/checkpoints/ckpt_000000040.pt"):
        assert (m / rel).is_file(), f"missing on mirror: {rel}"


def test_running_again_changes_nothing(reference):
    before = {run: (reference.paths.run_dir(run) / "result.json").stat().st_mtime_ns for run in ("base", "mla")}
    out = reference.run()
    assert out.returncode == EXIT_OK
    assert "already finished" in out.stdout
    assert before == {run: (reference.paths.run_dir(run) / "result.json").stat().st_mtime_ns for run in ("base", "mla")}
    assert reference.finished()["outcome"] == "complete"


def test_status_view_of_a_finished_experiment(reference):
    s = reference.status()
    assert s["finished"]["outcome"] == "complete" and not s["warnings"]
    assert [(r["run"], r["queue_state"], r["percent"]) for r in s["runs"]] == [("base", "done", 100.0), ("mla", "done", 100.0)]
    text = render(s)
    assert "FINISHED: complete" in text and "40/40 100.0%" in text
    # The same view straight from the mirror (what you run from your laptop).
    via_mirror = collect_status(reference.exp, _Reader(None, make_mirror(reference.mirror), reference.paths.exp_key))
    assert [r["val_loss"] for r in via_mirror["runs"]] == [r["val_loss"] for r in s["runs"]]
    out = subprocess.run([sys.executable, "-m", "mgpt.status", "--experiment", str(reference.exp_path),
                          "--mirror", reference.mirror], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert out.returncode == EXIT_OK and "FINISHED: complete" in out.stdout


def test_stages_data_and_preflight_start_nothing(lab):
    out = lab.run("--stage", "data")
    assert out.returncode == EXIT_OK and (lab.paths.data_dir / "manifest.json").exists()
    assert not (lab.exp_dir / "preflight.json").exists()

    out = lab.run("--stage", "preflight")
    assert out.returncode == EXIT_OK, out.stdout
    assert "PREFLIGHT RESULT: PASSED" in out.stdout and "everything is ready" in out.stdout
    assert read_json(lab.exp_dir / "preflight.json")["passed"]
    for run in ("base", "mla"):
        assert not (lab.paths.run_dir(run) / "checkpoints").exists() and lab.result(run) is None
    assert lab.finished() is None and lab.state()["dirty"] is False

    # The real launch reuses the measurements instead of paying for them again.
    out = lab.run()
    assert out.returncode == EXIT_OK and out.stdout.count("measured on an earlier boot") == 2


# ---------------------------------------------------------------------------
# Interruptions
# ---------------------------------------------------------------------------


def test_trainer_stop_is_not_a_failure_and_queue_resumes(reference, lab, tmp_path):
    """A trainer that exits 'stopped, resumable' is simply started again -- and it is not counted against the run."""
    out = lab.run(MGPT_FAULT="stop@17", MGPT_FAULT_RUN="mla", MGPT_FAULT_MARKER=tmp_path / "fired")
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    entry = lab.state()["runs"]["mla"]
    assert entry["attempts"] == 2 and entry["failures"] == 0 and entry["status"] == "done"
    assert_matches_reference(reference, lab)


def test_crash_is_retried_from_checkpoint(reference, lab, tmp_path):
    out = lab.run(MGPT_FAULT="crash@23", MGPT_FAULT_RUN="base", MGPT_FAULT_MARKER=tmp_path / "fired")
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    entry = lab.state()["runs"]["base"]
    assert entry["attempts"] == 2 and entry["failures"] == 1 and entry["status"] == "done"
    assert "retrying from its last checkpoint" in out.stdout
    assert_matches_reference(reference, lab)


def test_sigterm_to_the_orchestrator_stops_cleanly_and_resumes_exactly(reference, lab):
    """The VM is being stopped: orchestrator and trainer both get SIGTERM. Nothing is lost, nothing is 'failed'."""
    proc = subprocess.Popen(lab.command(), cwd=REPO, env=lab.env(MGPT_FAULT="slow@0"), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 120
        status_file = lab.paths.run_dir("base") / "status.json"
        while time.monotonic() < deadline:
            st = read_json(status_file, {})
            if st.get("state") == "training" and st.get("step", 0) >= 6:
                break
            assert proc.poll() is None, proc.stdout.read()
            time.sleep(0.05)
        else:
            pytest.fail("never started training")
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == EXIT_PREEMPTED, out
    state = lab.state()
    assert state["dirty"] is False and state["outcome"] is None
    assert state["runs"]["base"]["status"] == "pending" and state["runs"]["base"]["failures"] == 0
    stopped = read_json(lab.paths.run_dir("base") / "status.json")
    assert stopped["state"] == "stopped" and 6 <= stopped["step"] < 40
    assert lab.finished() is None

    out = lab.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert_matches_reference(reference, lab)


def test_machine_destroyed_mid_experiment_new_machine_finishes_it(reference, tmp_path):
    """Kill everything with no warning in the middle of run 2, throw the disk away, start over elsewhere."""
    bucket = tmp_path / "bucket"
    vm1 = Lab(tmp_path, "vm1", mirror=str(bucket))
    proc = subprocess.Popen(vm1.command(), cwd=REPO, env=vm1.env(MGPT_FAULT="slow@0", MGPT_FAULT_RUN="mla"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        index = bucket / "experiments" / "t" / "runs" / "mla" / "checkpoints" / "INDEX.json"
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            entries = (read_json(index) or {}).get("checkpoints", [])
            if entries and entries[-1]["step"] >= 10:
                break
            assert proc.poll() is None, "orchestrator exited before it could be killed"
            time.sleep(0.05)
        else:
            pytest.fail("run 2 never got a checkpoint onto the mirror")
        os.killpg(proc.pid, signal.SIGKILL)  # orchestrator AND trainer, instantly
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    assert (bucket / "experiments" / "t" / "runs" / "base" / "result.json").exists(), "run 1 should have finished first"
    assert not (bucket / "experiments" / "t" / "FINISHED.json").exists()
    shutil.rmtree(vm1.work)

    vm2 = Lab(tmp_path, "vm2", mirror=str(bucket))
    out = vm2.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert "dataset restored from directory mirror" in out.stdout
    assert "run 'base' was already completed on another machine" in out.stdout
    assert "RESUMED from directory mirror" in (vm2.paths.run_dir("mla") / "train.log").read_text()
    assert not (vm2.paths.run_dir("base") / "checkpoints").exists(), "run 1 must not be retrained"
    assert_identical(reference.final_state("mla"), vm2.final_state("mla"))
    assert vm2.result("mla")["val_loss"] == reference.result("mla")["val_loss"]
    assert read_json(vm2.paths.run_dir("base") / "result.json")["val_loss"] == reference.result("base")["val_loss"]
    assert vm2.finished()["outcome"] == "complete"
    assert json.loads((bucket / "experiments" / "t" / "FINISHED.json").read_text())["outcome"] == "complete"
    # Nothing of the dead machine's record was lost from the bucket: the interrupted run's whole
    # learning curve, and the orchestrator's log from the first session.
    from mgpt.utils import dedupe_metrics, read_jsonl

    curve = dedupe_metrics(read_jsonl(bucket / "experiments" / "t" / "runs" / "mla" / "metrics.jsonl"))
    assert [m["step"] for m in curve if m["kind"] == "val"] == [0, 10, 20, 30, 40]
    assert (bucket / "experiments" / "t" / "orchestrator.log").read_text().count("experiment 't' | stage=all") == 2
    # The state carried over from the dead machine: this was session 2, and it knew a session died.
    assert vm2.state()["sessions"] == 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="parent-death signal is a Linux feature")
def test_trainer_does_not_outlive_a_killed_orchestrator(reference, lab):
    proc = subprocess.Popen(lab.command(), cwd=REPO, env=lab.env(MGPT_FAULT="slow@0"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    status_file = lab.paths.run_dir("base") / "status.json"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and (read_json(status_file, {}).get("step", 0) < 6):
        time.sleep(0.05)
    trainer_pid = read_json(status_file)["pid"]
    proc.kill()  # only the orchestrator
    proc.wait()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            os.kill(trainer_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(trainer_pid, signal.SIGKILL)
        pytest.fail("trainer kept running after its orchestrator was killed")
    assert read_json(status_file)["state"] == "stopped", "it should have checkpointed and stopped cleanly"
    out = lab.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert_matches_reference(reference, lab)


# ---------------------------------------------------------------------------
# Failures that stay failures
# ---------------------------------------------------------------------------


def test_a_run_that_keeps_crashing_is_abandoned_and_the_queue_moves_on(reference, lab):
    out = lab.run(MGPT_FAULT="crash@5", MGPT_FAULT_RUN="base")  # no marker: crashes on every attempt
    assert out.returncode == EXIT_DONE_WITH_FAILURES, out.stdout + out.stderr
    state = lab.state()
    assert state["outcome"] == "complete_with_failures"
    assert state["runs"]["base"]["status"] == "failed" and state["runs"]["base"]["attempts"] == 2
    assert "injected crash at step 5" in state["runs"]["base"]["last_error"]
    assert state["runs"]["mla"]["status"] == "done", "the next run must still happen"
    assert "FAILED for good" in out.stdout
    finished = lab.finished()
    assert finished["outcome"] == "complete_with_failures" and "base" in finished["message"]
    assert_identical(reference.final_state("mla"), lab.final_state("mla"))

    status = lab.status()
    assert any("run 'base' failed for good" in w for w in status["warnings"])
    summary = (lab.exp_dir / "summary.md").read_text()
    assert "| base |" in summary and "failed" in summary

    # Plain relaunch: the failed run stays failed (no infinite retries across boots) ...
    out = lab.run(MGPT_FAULT="crash@5", MGPT_FAULT_RUN="base")
    assert out.returncode == EXIT_DONE_WITH_FAILURES and lab.state()["runs"]["base"]["attempts"] == 2
    # ... until someone explicitly asks for another go (here: with the cause removed).
    out = lab.run("--retry-failed")
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert lab.state()["outcome"] == "complete"
    assert_matches_reference(reference, lab)


def test_editing_the_experiment_after_runs_finished_is_refused(reference, tmp_path):
    """Lowering the token budget (or any other 'science' setting) half-way must not quietly mix
    old and new runs in one table."""
    import shutil

    lab = Lab(tmp_path)
    shutil.copytree(reference.work, lab.work)  # an experiment whose runs are all finished
    before = lab.result("base")
    lab.write(two_run_experiment(max_tokens=4 * 16 * 20))
    out = lab.run()
    assert out.returncode == EXIT_CONFIG, out.stdout + out.stderr
    assert "already completed with different settings" in out.stdout and "new `name:`" in out.stdout
    assert lab.result("base") == before, "the finished run must not be touched"
    # Mechanics (logging cadence, micro-batch) are not 'settings' in this sense.
    lab.write(two_run_experiment(log_interval=3, micro_batch_size=4))
    assert lab.run().returncode == EXIT_OK


def test_editing_the_yaml_while_the_queue_is_running_does_not_leak_into_later_runs(reference, lab):
    """Each trainer re-reads the experiment file. The orchestrator therefore freezes a copy at start;
    an edit made half-way through must not give run 2 different settings than run 1."""
    proc = subprocess.Popen(lab.command(), cwd=REPO, env=lab.env(MGPT_FAULT="slow@0", MGPT_FAULT_RUN="base"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        status_file = lab.paths.run_dir("base") / "status.json"
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and read_json(status_file, {}).get("step", 0) < 5:
            assert proc.poll() is None, proc.stdout.read()
            time.sleep(0.05)
        original = lab.exp_path.read_text()
        lab.exp_path.write_text(yaml.safe_dump(two_run_experiment(max_lr=0.05, max_tokens=4 * 16 * 10)))  # mid-run edit
        out, _ = proc.communicate(timeout=240)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == EXIT_OK, out
    lab.exp_path.write_text(original)
    assert_matches_reference(reference, lab)
    frozen = load_experiment(lab.exp_dir / "experiment.yaml")
    assert frozen.get_run("mla").train.max_lr == 0.003, "the snapshot is the file as it was at launch"


def test_nan_run_is_marked_failed_not_retried_forever(lab):
    out = lab.run(MGPT_FAULT="nan@7", MGPT_FAULT_RUN="mla")
    assert out.returncode == EXIT_DONE_WITH_FAILURES
    entry = lab.state()["runs"]["mla"]
    assert entry["status"] == "failed" and entry["attempts"] == 2 and "non-finite" in entry["last_error"]
    assert lab.state()["runs"]["base"]["status"] == "done"


def test_preflight_failure_starts_nothing(lab):
    """If any run in the queue cannot take a training step, find out before run 1 -- not after it."""
    exp = two_run_experiment()
    exp["runs"][1]["train"] = {"device": "cuda"}  # run 2 is broken on this (GPU-less) machine
    lab.write(exp)
    import torch

    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    out = lab.run()
    assert out.returncode == EXIT_CONFIG, out.stdout + out.stderr
    assert "PREFLIGHT RESULT: FAILED" in out.stdout and "nothing was started" in out.stdout
    assert "[FAIL] GPU" in out.stdout
    assert read_json(lab.exp_dir / "preflight.json")["passed"] is False
    assert lab.result("base") is None and not (lab.paths.run_dir("base") / "checkpoints").exists()
    # A terminal marker is published so the VM powers off and the watcher does not restart it into the same wall.
    assert lab.finished()["outcome"] == "preflight_failed"
    assert lab.status()["preflight_passed"] is False and "PREFLIGHT FAILED" in render(lab.status())


def test_a_run_that_cannot_take_a_step_is_caught_by_its_dry_run(reference, lab):
    """Run 2 of the queue is broken in a way only execution reveals. Find out before paying for run 1."""
    out = lab.run(MGPT_FAULT="benchcrash@0", MGPT_FAULT_RUN="mla")
    assert out.returncode == EXIT_CONFIG, out.stdout + out.stderr
    assert "[PASS] dry run: base" in out.stdout and "[FAIL] dry run: mla" in out.stdout
    assert "injected crash in the dry run" in out.stdout, "the failure reason must be in the preflight table"
    assert lab.result("base") is None and not (lab.paths.run_dir("base") / "checkpoints").exists()
    assert lab.finished()["outcome"] == "preflight_failed"
    # Fixed and relaunched: the old marker is cleared and the experiment runs normally.
    out = lab.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert lab.finished()["outcome"] == "complete"
    assert_matches_reference(reference, lab)


def test_required_mirror_that_does_not_work_blocks_the_launch(tmp_path, fake_gcloud):
    exp = two_run_experiment()
    exp["orchestration"]["require_mirror"] = True
    lab = Lab(tmp_path, exp=exp, mirror="gs://bucket/mgpt")
    out = lab.run(FAKE_GCLOUD_FAIL_MATCH="storage")
    # Nothing on this disk and a bucket that cannot be read: refuse outright (a blank experiment record
    # started here could later overwrite a real one), and say what to check.
    assert out.returncode == EXIT_FAILURE, out.stdout + out.stderr
    assert "refusing to start a blank one" in out.stdout and "docs/RUNBOOK.md, step 3" in out.stdout
    assert lab.result("base") is None and not (lab.paths.data_dir / "manifest.json").exists()

    lab2 = Lab(tmp_path, "no-mirror", exp=exp, mirror="")
    out = lab2.run()
    assert out.returncode == EXIT_CONFIG and "requires one" in out.stdout


def test_mirror_that_breaks_later_fails_the_preflight_with_instructions(tmp_path, fake_gcloud):
    exp = two_run_experiment()
    exp["orchestration"]["require_mirror"] = True
    lab = Lab(tmp_path, exp=exp, mirror="gs://bucket/mgpt")
    assert lab.run("--stage", "data").returncode == EXIT_OK  # the bucket worked when this machine first ran
    out = lab.run(FAKE_GCLOUD_FAIL_MATCH="storage")
    assert out.returncode == EXIT_CONFIG, out.stdout + out.stderr
    assert "[FAIL] mirror" in out.stdout and "round trip failed" in out.stdout and lab.result("base") is None


def test_whole_experiment_through_fake_gcs(reference, tmp_path, fake_gcloud):
    exp = two_run_experiment()
    exp["orchestration"]["require_mirror"] = True
    lab = Lab(tmp_path, exp=exp, mirror="gs://bucket/mgpt")
    out = lab.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    remote = fake_gcloud / "bucket" / "mgpt" / "experiments" / "t"
    assert json.loads((remote / "FINISHED.json").read_text())["outcome"] == "complete"
    assert (remote / "runs" / "mla" / "checkpoints" / "ckpt_000000040.pt").is_file()
    assert (fake_gcloud / "bucket" / "mgpt" / "data" / "d" / "manifest.json").is_file()
    assert_matches_reference(reference, lab)


# ---------------------------------------------------------------------------
# Spending guard and crash-loop guard
# ---------------------------------------------------------------------------


def test_over_budget_projection_fails_preflight(lab):
    out = lab.run(MGPT_USD_PER_HOUR=3_600_000, MGPT_MAX_USD=1)  # $1000 per second, $1 cap
    assert out.returncode in (EXIT_CONFIG, EXIT_BUDGET)
    assert lab.result("base") is None, "nothing may train once the projection is over budget"


def test_budget_guard_stops_mid_run_and_a_higher_cap_resumes(reference, tmp_path):
    """Runs turn out slower than the preflight projected. The guard stops at the cap, saved and resumable."""
    exp = two_run_experiment(max_tokens=4 * 16 * 40)
    lab = Lab(tmp_path, exp=exp)
    assert lab.run("--stage", "preflight").returncode == EXIT_OK  # spend the setup time before the meter matters
    assert lab.state()["billed_seconds"] > 0 and lab.state()["billed_usd"] == 0, "no price was set for that session"
    cap = 6.0 * 1000  # at $1000/s: about six seconds of budget for the real launch
    out = lab.run(MGPT_USD_PER_HOUR=3_600_000, MGPT_MAX_USD=cap, MGPT_FAULT="slow@0")
    if out.returncode == EXIT_OK:
        pytest.skip("machine too fast for the guard to trip in this test")
    assert out.returncode == EXIT_BUDGET, out.stdout + out.stderr
    state = lab.state()
    assert state["outcome"] == "budget_halt" and state["dirty"] is False
    assert lab.finished()["outcome"] == "budget_halt" and "reached the cap" in lab.finished()["message"]
    assert "asking the trainer to stop (budget)" in out.stdout
    # The run that was in flight either checkpointed and reported "stopped", or was still starting up
    # (nothing to save yet). Either way it is not a failure, and nothing is marked failed.
    states = [(read_json(lab.paths.run_dir(r) / "status.json") or {}).get("state") for r in ("base", "mla")]
    assert states.count("stopped") <= 1 and "failed" not in states
    assert all(entry["failures"] == 0 and entry["status"] != "failed" for entry in state["runs"].values())

    # Same cap again: refuses immediately, trains nothing.
    again = lab.run(MGPT_USD_PER_HOUR=3_600_000, MGPT_MAX_USD=cap)
    assert again.returncode == EXIT_BUDGET
    # Raise the cap: picks up exactly where it stopped.
    out = lab.run(MGPT_USD_PER_HOUR=3_600_000, MGPT_MAX_USD=cap * 1000)
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert lab.finished()["outcome"] == "complete" and lab.finished()["est_cost_usd"] > 0
    assert_matches_reference(reference, lab)


def test_cost_is_accumulated_at_each_sessions_own_price(lab):
    """The data stage runs on a cheap CPU machine. Its hour must not later be re-priced at the GPU rate."""
    assert lab.run("--stage", "data", MGPT_USD_PER_HOUR=3600).returncode == EXIT_OK  # $1 per second
    first = lab.state()
    assert first["billed_usd"] == pytest.approx(first["billed_seconds"], abs=0.3)  # seconds are stored rounded
    assert lab.run("--stage", "preflight", MGPT_USD_PER_HOUR=36_000).returncode == EXIT_OK  # ten times the price
    second = lab.state()
    added_seconds = second["billed_seconds"] - first["billed_seconds"]
    assert added_seconds > 2, "the preflight session should take a few seconds"
    # The exact arithmetic is pinned down by the fake-clock test below. Here, with real clocks: the new
    # seconds are (almost all) at the new price -- on Linux the short gap between the two processes is
    # machine time too, billed at the old price -- and the first session's seconds were not re-priced.
    added_usd = second["billed_usd"] - first["billed_usd"]
    assert 5 * added_seconds < added_usd <= 10 * added_seconds + 3


def test_crash_loop_without_progress_gives_up(lab):
    exp = two_run_experiment()
    exp["orchestration"]["max_crashes"] = 3
    lab.write(exp)
    assert lab.run("--stage", "data").returncode == EXIT_OK
    state = lab.state()
    state.update(dirty=True, crashes=2, progress_marker=0)  # two sessions already died having achieved nothing
    atomic_write_json(lab.exp_dir / "experiment_state.json", state)
    out = lab.run()
    assert out.returncode == EXIT_FATAL, "its own exit code, so the VM supervisor stops instead of retrying"
    assert lab.finished()["outcome"] == "fatal" and "without making progress" in lab.finished()["message"]
    assert lab.result("base") is None
    # "Fatal" must not be a trap: launching again (a human decision) starts the count afresh.
    out = lab.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert "crash counter reset" in out.stdout and lab.state()["outcome"] == "complete" and lab.state()["crashes"] == 0


def test_progress_in_a_clean_session_also_resets_the_crash_count(lab):
    """Most preemptions end cleanly. If those hours of progress did not reset the counter, a handful of
    unlucky hard kills spread over a whole experiment would add up to 'fatal'."""
    exp = two_run_experiment()
    exp["orchestration"]["max_crashes"] = 3
    lab.write(exp)
    assert lab.run("--stage", "data").returncode == EXIT_OK
    state = lab.state()
    state.update(crashes=2, dirty=False)  # two bad sessions earlier in the experiment
    atomic_write_json(lab.exp_dir / "experiment_state.json", state)
    proc = subprocess.Popen(lab.command(), cwd=REPO, env=lab.env(MGPT_FAULT="slow@0"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    status_file = lab.paths.run_dir("base") / "status.json"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and read_json(status_file, {}).get("step", 0) < 12:
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)  # a clean stop, after real progress
    assert proc.wait(timeout=120) == EXIT_PREEMPTED
    assert lab.state()["crashes"] == 0 and lab.state()["dirty"] is False


def test_a_mirror_outage_at_the_start_of_a_run_is_waited_out_not_counted(reference, lab, tmp_path):
    out = lab.run(MGPT_FAULT="mirrordown@0", MGPT_FAULT_RUN="base", MGPT_FAULT_MARKER=tmp_path / "fired", MGPT_MIRROR_WAIT_S="0")
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert "the mirror is unavailable; 'base' has not started. Waiting" in out.stdout
    entry = lab.state()["runs"]["base"]
    assert entry["status"] == "done" and entry["failures"] == 0 and entry["attempts"] == 2
    assert_matches_reference(reference, lab)


def test_a_mirror_that_stays_down_ends_the_session_without_failing_any_run(lab):
    """Every run starts with no checkpoint, so counting an outage against the run would cascade:
    within minutes the whole queue would be 'failed'. Instead the session ends (to be retried)."""
    out = lab.run(MGPT_FAULT="mirrordown@0", MGPT_MIRROR_WAIT_S="0", MGPT_MIRROR_MAX_WAITS="2")
    assert out.returncode == EXIT_FAILURE, out.stdout + out.stderr
    assert "cannot continue (mirror)" in out.stdout
    state = lab.state()
    assert all(r["status"] != "failed" and r["failures"] == 0 for r in state["runs"].values())
    assert state["outcome"] is None and lab.finished() is None
    out = lab.run()  # the outage is over
    assert out.returncode == EXIT_OK, out.stdout + out.stderr


def test_a_fresh_machine_does_not_start_a_blank_state_when_the_mirror_cannot_be_read(tmp_path, fake_gcloud):
    """A blank state would later be uploaded over the real one: spend so far forgotten, budget guard reset."""
    exp = two_run_experiment()
    lab = Lab(tmp_path, exp=exp, mirror="gs://bucket/mgpt")
    remote = fake_gcloud / "bucket" / "mgpt" / "experiments" / "t" / "experiment_state.json"
    remote.parent.mkdir(parents=True)
    real = {"experiment": "t", "sessions": 7, "crashes": 0, "billed_seconds": 36000.0, "billed_usd": 55.0,
            "billing": {}, "dirty": False, "progress_marker": 0, "outcome": None, "phase": "runs", "runs": {}}
    remote.write_text(json.dumps(real))
    out = lab.run(FAKE_GCLOUD_FAIL_MATCH="experiment_state.json")
    assert out.returncode == EXIT_FAILURE
    assert "refusing to start a blank one" in out.stdout
    assert json.loads(remote.read_text()) == real, "the record in the bucket must be untouched"
    # Once readable again, the new machine continues the books where the old one left them.
    out = lab.run("--stage", "data")
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert lab.state()["sessions"] == 8 and lab.state()["billed_seconds"] > 36000 and lab.state()["billed_usd"] >= 55.0


def test_billing_is_priced_per_segment_across_boots_and_price_changes(tmp_path, monkeypatch):
    """Unit test with a fake machine clock, so it means the same on Linux (real uptime) and macOS."""
    import mgpt.orchestrate as orch_mod
    from mgpt.mirror import NullMirror

    lab = Lab(tmp_path)
    clock = {"boot": "boot-1", "uptime": 100.0}
    monkeypatch.setattr(orch_mod, "_boot_identity", lambda: (clock["boot"], clock["uptime"]))
    monkeypatch.setenv("MGPT_BOOT_ALLOWANCE_S", "0")

    def session(rate: float) -> Orchestrator:
        monkeypatch.setenv("MGPT_USD_PER_HOUR", str(rate))
        o = Orchestrator(lab.exp, str(lab.exp_path), str(lab.work), "", NullMirror())
        o._load_state()
        o._billing()  # the session's first look at the clock
        return o

    a = session(3600.0)  # $1 per second
    clock["uptime"] += 100
    a._save_state()
    assert (a.state["billed_seconds"], a.state["billed_usd"]) == (100.0, pytest.approx(100.0))

    b = session(36000.0)  # same boot, ten times the price (e.g. a relaunch with a corrected USD_PER_HOUR)
    clock["uptime"] += 50
    b._save_state()
    assert b.state["billed_seconds"] == 150.0
    assert b.state["billed_usd"] == pytest.approx(100 + 500), "the first 100 s keep their own price"

    clock.update(boot="boot-2", uptime=30.0)  # a reboot; back to the cheap price
    c = session(3600.0)
    clock["uptime"] += 20
    c._save_state()
    assert c.state["billed_seconds"] == 170.0 and c.state["billed_usd"] == pytest.approx(620.0)

    # The boot allowance: minutes spent booting before the first session of a boot are billed too.
    monkeypatch.setenv("MGPT_BOOT_ALLOWANCE_S", "600")
    clock.update(boot="boot-3", uptime=240.0)  # 4 minutes of boot and install before we first ran
    d = session(3600.0)
    d._save_state()
    assert d.state["billed_seconds"] == 170.0 + 240.0


def test_restart_projection_only_charges_for_what_is_left(lab):
    """At every restart the preflight re-projects the cost. A run that is three-quarters done must be
    projected at a quarter of its cost -- otherwise a restart near the end could 'fail the budget'."""
    assert lab.run("--stage", "preflight").returncode == EXIT_OK
    full = lab.state()["preflight"]["remaining_hours"]
    env = lab.env(MGPT_FAULT="stop@30")
    out = subprocess.run([sys.executable, "-m", "mgpt.train", "--experiment", str(lab.exp_dir / "experiment.yaml"),
                          "--run", "base", "--work-dir", str(lab.work)], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == EXIT_PREEMPTED, out.stdout + out.stderr
    out = lab.run("--stage", "preflight")
    assert out.returncode == EXIT_OK and "75% of this run is already done" in out.stdout
    left = lab.state()["preflight"]["remaining_hours"]
    assert left["base"] == pytest.approx(0.25 * full["base"], rel=1e-6)
    assert left["mla"] == pytest.approx(full["mla"], rel=1e-6)
    assert read_json(lab.paths.run_dir("base") / "status.json")["step"] == 30, "and the dry runs left its status alone"


def test_retry_token_is_honoured_once(lab):
    out = lab.run(MGPT_FAULT="crash@5", MGPT_FAULT_RUN="base")
    assert out.returncode == EXIT_DONE_WITH_FAILURES and lab.state()["runs"]["base"]["status"] == "failed"
    # The token arrives (as on the VM) through the environment; the cause of the failure is still there.
    out = lab.run(MGPT_RETRY_TOKEN="retry-1", MGPT_FAULT="crash@5", MGPT_FAULT_RUN="base")
    assert out.returncode == EXIT_DONE_WITH_FAILURES
    assert lab.state()["runs"]["base"]["attempts"] == 4, "one fresh set of two attempts, and it failed again"
    out = lab.run(MGPT_RETRY_TOKEN="retry-1", MGPT_FAULT="crash@5", MGPT_FAULT_RUN="base")  # a reboot re-reads the same token
    assert lab.state()["runs"]["base"]["attempts"] == 4, "the same token must not trigger another round"
    out = lab.run(MGPT_RETRY_TOKEN="retry-2")  # a new request, and the cause is gone
    assert out.returncode == EXIT_OK, out.stdout + out.stderr


def test_unclean_exits_with_progress_do_not_count_as_a_crash_loop(reference, lab):
    """Hard preemptions look like crashes. As long as training advances between them, keep going."""
    exp = two_run_experiment()
    exp["orchestration"]["max_crashes"] = 2
    lab.write(exp)
    for _ in range(3):  # three hard kills in a row, each after some progress
        proc = subprocess.Popen(lab.command(), cwd=REPO, env=lab.env(MGPT_FAULT="slow@0"), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        before = sum((read_json(lab.paths.run_dir(r) / "status.json") or {}).get("step", 0) for r in ("base", "mla"))
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and proc.poll() is None:
            now = sum((read_json(lab.paths.run_dir(r) / "status.json") or {}).get("step", 0) for r in ("base", "mla"))
            if now >= before + 6:
                break
            time.sleep(0.05)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    out = lab.run()
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert lab.state()["crashes"] == 0
    assert_matches_reference(reference, lab)


# ---------------------------------------------------------------------------
# Status and report details
# ---------------------------------------------------------------------------


def test_status_flags_a_stale_heartbeat(lab):
    assert lab.run("--stage", "data").returncode == EXIT_OK
    state = lab.state()
    state["runs"]["base"]["status"] = "running"
    state["updated_utc"] = "2026-01-01T00:00:00Z"
    atomic_write_json(lab.exp_dir / "experiment_state.json", state)
    run_dir = lab.paths.run_dir("base")
    run_dir.mkdir(parents=True)
    atomic_write_json(run_dir / "status.json", {"state": "training", "step": 10, "percent": 25.0, "tok_per_s": 1000.0,
                                                "updated_utc": "2026-01-01T00:00:00Z", "last_checkpoint_step": 10,
                                                "last_checkpoint_utc": "2026-01-01T00:00:00Z",
                                                "last_checkpoint_seconds": 22.0,
                                                "mirror": {"consecutive_failures": 4}})
    s = lab.status()
    assert any("no heartbeat" in w for w in s["warnings"])
    assert any("mirror uploads failed" in w for w in s["warnings"])
    assert any("saving a checkpoint takes 22s" in w for w in s["warnings"])
    text = render(s)
    assert "training" in text and "10/40" in text and "!!" in text
    # With a fresh heartbeat there is an ETA and no stale warning.
    state["updated_utc"] = utc_now()
    atomic_write_json(lab.exp_dir / "experiment_state.json", state)
    s = lab.status()
    assert not any("no heartbeat" in w for w in s["warnings"])
    assert s["runs"][0]["eta_s"] == pytest.approx(30 * 64 / 1000.0 * 1.08)


def test_status_of_an_experiment_that_never_started(lab):
    s = lab.status()
    assert s["phase"] == "not started" and [r["queue_state"] for r in s["runs"]] == ["pending", "pending"]
    assert "not started" in render(s)


def test_loss_at_time_interpolates():
    curve = [{"train_time_s": 0, "val_loss": 4.0}, {"train_time_s": 10, "val_loss": 3.0}, {"train_time_s": 20, "val_loss": 2.5}]
    assert loss_at_time(curve, 0) == 4.0 and loss_at_time(curve, 5) == pytest.approx(3.5)
    assert loss_at_time(curve, 15) == pytest.approx(2.75) and loss_at_time(curve, 20) == 2.5
    assert loss_at_time([], 1) is None and loss_at_time(curve, 22) is None and loss_at_time(curve, -2) is None
    # Times are rounded differently in different files; a hair past the end still means "the end".
    assert loss_at_time(curve, 20.04) == 2.5 and loss_at_time(curve, -0.01) == 4.0


def test_report_table_semantics(reference):
    summary = collect(reference.exp, reference.paths)
    base, mla = summary["rows"]
    assert base["complete"] and mla["complete"]
    assert base.get("delta_prev") is None and base["delta_base"] is None
    assert mla["delta_base"] == pytest.approx(mla["val_loss"] - base["val_loss"])
    assert len(base["curve"]) == 5 and all(p["kind"] == "val" for p in base["curve"])
    fastest = min(base["train_time_s"], mla["train_time_s"])
    assert summary["equal_time_s"] == fastest
    text = markdown(summary)
    assert "Outcome: **complete**" in text and f"{mla['val_loss']:.4f}" in text
