"""The trainer under fire: stop it, kill it, corrupt its files, take its mirror away --
and check that what comes out the other end is *identical* to an undisturbed run."""

from __future__ import annotations

import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml

from mgpt.checkpoint import list_checkpoints, load_checkpoint, sidecar_path
from mgpt.config import Paths, TrainConfig, load_experiment
from mgpt.data import ensure_dataset
from mgpt.mirror import NullMirror, make_mirror
from mgpt.train import Trainer, lr_at
from mgpt.utils import (
    EXIT_CONFIG,
    EXIT_FAILURE,
    EXIT_HANG,
    EXIT_MIRROR_DOWN,
    EXIT_NONFINITE,
    EXIT_OK,
    EXIT_PREEMPTED,
    dedupe_metrics,
    get_logger,
    read_json,
    read_jsonl,
)

REPO = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.slow

MLA = {"pos_encoding": "rope", "norm": "rmsnorm", "mlp": "swiglu", "attention": "mla"}
MOE = {"pos_encoding": "rope", "norm": "rmsnorm", "mlp": "moe", "attention": "mla", "moe_n_routed": 4}


def experiment_dict(**train_over) -> dict:
    train = {
        "max_tokens": 4 * 16 * 40, "batch_size": 4, "micro_batch_size": 2, "seq_len": 16,  # 40 steps
        "max_lr": 0.003, "warmup_steps": 4, "eval_interval": 10, "eval_sequences": 8,
        "hellaswag": False, "sample_tokens": 0, "log_interval": 1,
        "checkpoint_interval_s": 1000, "checkpoint_interval_steps": 5, "keep_checkpoints": 2,
        "mirror_interval_s": 0.2, "device": "cpu", "amp": "off", "compile": False, "hang_timeout_s": 120,
    }
    train.update(train_over)
    return {
        "name": "t",
        "data": {"name": "d", "kind": "synthetic", "vocab_size": 64, "train_tokens": 20000,
                 "val_tokens": 2000, "shard_tokens": 8000, "hellaswag": False},
        "defaults": {"model": {"vocab_size": 64, "block_size": 16, "n_layer": 2, "n_head": 2, "n_embd": 16},
                     "train": train},
        "runs": [{"name": "base"}, {"name": "mla", "model": MLA}, {"name": "moe", "model": MOE}],
    }


class Env:
    """One isolated 'machine': a work dir, an experiment file, and helpers to run the trainer on it."""

    def __init__(self, root: Path, name: str = "vm", exp: dict | None = None):
        self.root = root
        self.work = root / name
        self.exp_path = root / f"{name}.yaml"
        self.write(exp or experiment_dict())

    def write(self, exp: dict) -> None:
        self.exp_path.write_text(yaml.safe_dump(exp))
        self.exp = load_experiment(self.exp_path)
        self.paths = Paths.for_experiment(self.work, self.exp)
        ensure_dataset(self.exp.data, self.paths.data_dir, NullMirror(), self.paths.data_key, get_logger())

    def run_dir(self, run: str = "base") -> Path:
        return self.paths.run_dir(run)

    def train(self, run: str = "base", mirror: str = "", fault: str = "", extra_env: dict | None = None,
              timeout: float = 120, args: tuple = ()) -> subprocess.CompletedProcess:
        """Run the trainer as a real subprocess, the way the orchestrator does."""
        env = dict(os.environ)
        for k in ("MGPT_FAULT", "MGPT_FAULT_RUN", "MGPT_FAULT_MARKER", "MGPT_MIRROR"):
            env.pop(k, None)
        if fault:
            env["MGPT_FAULT"] = fault
        env.update(extra_env or {})
        return subprocess.run(self.command(run, mirror, args), cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)

    def command(self, run: str = "base", mirror: str = "", args: tuple = ()) -> list[str]:
        cmd = [sys.executable, "-m", "mgpt.train", "--experiment", str(self.exp_path), "--run", run,
               "--work-dir", str(self.work), *args]
        if mirror:
            cmd += ["--mirror", mirror]
        return cmd

    def train_inproc(self, run: str = "base", mirror: str = "", fault: str = "", monkeypatch=None) -> int:
        """Same thing inside the test process (faster; for cases that need no real signals)."""
        if monkeypatch is not None:
            monkeypatch.delenv("MGPT_FAULT", raising=False)
            if fault:
                monkeypatch.setenv("MGPT_FAULT", fault)
        return Trainer(self.exp, self.exp.get_run(run), self.paths, make_mirror(mirror)).execute()

    def final_state(self, run: str = "base") -> dict:
        ckpts = list_checkpoints(self.run_dir(run) / "checkpoints")
        assert ckpts, "no checkpoint to compare"
        return load_checkpoint(ckpts[-1][1])

    def result(self, run: str = "base") -> dict:
        return read_json(self.run_dir(run) / "result.json")

    def log(self, run: str = "base") -> str:
        return (self.run_dir(run) / "train.log").read_text()

    def status(self, run: str = "base") -> dict:
        return read_json(self.run_dir(run) / "status.json")


def assert_identical(a: dict, b: dict) -> None:
    """Two checkpoints hold exactly the same weights and optimizer state, bit for bit."""
    assert a["step"] == b["step"] and a["tokens_seen"] == b["tokens_seen"]
    assert a["model"].keys() == b["model"].keys()
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), f"weights differ: {k}"
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys()
    for pid in sa:
        for field in sa[pid]:
            va, vb = sa[pid][field], sb[pid][field]
            assert torch.equal(torch.as_tensor(va), torch.as_tensor(vb)), f"optimizer state differs: {pid}/{field}"


def assert_same_metrics(a: Env, b: Env, run: str = "base") -> None:
    """After de-duplication, two runs logged exactly the same loss at exactly the same steps."""
    ma = dedupe_metrics(read_jsonl(a.run_dir(run) / "metrics.jsonl"))
    mb = dedupe_metrics(read_jsonl(b.run_dir(run) / "metrics.jsonl"))
    assert [(m["kind"], m["step"]) for m in ma] == [(m["kind"], m["step"]) for m in mb]
    assert [m.get("loss", m.get("val_loss")) for m in ma] == [m.get("loss", m.get("val_loss")) for m in mb]


@pytest.fixture(scope="module")
def reference(tmp_path_factory) -> Env:
    """Undisturbed runs of every rung -- the ground truth every fault test must reproduce."""
    env = Env(tmp_path_factory.mktemp("reference"), "ref")
    for run in ("base", "mla", "moe"):
        assert Trainer(env.exp, env.exp.get_run(run), env.paths, NullMirror()).execute() == EXIT_OK
    return env


@pytest.fixture
def env(tmp_path) -> Env:
    return Env(tmp_path)


# ---------------------------------------------------------------------------
# Normal operation
# ---------------------------------------------------------------------------


def test_lr_schedule():
    cfg = TrainConfig(max_tokens=1000 * 16, batch_size=1, micro_batch_size=1, seq_len=16, max_lr=1.0,
                      min_lr_ratio=0.1, warmup_steps=10)
    assert cfg.max_steps == 1000
    assert lr_at(0, cfg) == pytest.approx(0.1) and lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(10, cfg) == pytest.approx(1.0)
    assert lr_at(505, cfg) == pytest.approx(0.55, abs=1e-6)  # midpoint of the cosine
    assert lr_at(999, cfg) == pytest.approx(0.1, abs=1e-4) and lr_at(5000, cfg) == pytest.approx(0.1)
    lrs = [lr_at(s, cfg) for s in range(10, 1000)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:])), "monotone decay after warmup"


def test_run_completes_learns_and_leaves_a_full_record(reference):
    result = reference.result()
    assert result["status"] == "complete" and result["steps"] == 40 and result["tokens_seen"] == 2560
    metrics = dedupe_metrics(read_jsonl(reference.run_dir() / "metrics.jsonl"))
    val = {m["step"]: m["val_loss"] for m in metrics if m["kind"] == "val"}
    assert sorted(val) == [0, 10, 20, 30, 40]
    assert val[0] == pytest.approx(math.log(64), abs=0.3), "untrained loss should be ~ln(vocab)"
    assert val[40] < val[0] - 0.3, "the model must have learned something"
    # The table number comes from one separate pass over the WHOLE validation split.
    (final,) = [m for m in metrics if m["kind"] == "final"]
    assert final["step"] == 40 and final["val_tokens"] > 10 * 8 * 16
    assert result["val_loss"] == final["val_loss"] and result["perplexity"] == pytest.approx(math.exp(final["val_loss"]))
    assert result["val_loss"] == pytest.approx(val[40], abs=0.2), "subset and full-split losses should be close"
    assert [m["step"] for m in metrics if m["kind"] == "train"] == list(range(1, 41))
    assert all(math.isfinite(m["loss"]) and m["grad_norm"] > 0 for m in metrics if m["kind"] == "train")

    status = reference.status()
    assert status["state"] == "complete" and status["step"] == 40 and status["percent"] == 100.0
    assert status["last_checkpoint_step"] == 40
    config = read_json(reference.run_dir() / "config.json")
    assert config["n_params"] == result["n_params"] and config["max_steps"] == 40
    assert [s for s, _ in list_checkpoints(reference.run_dir() / "checkpoints")] == [40], "only the final checkpoint is kept"
    assert reference.result("moe")["n_params"] > reference.result("mla")["n_params"]


def test_rerunning_a_finished_run_does_nothing(reference):
    before = (reference.run_dir() / "result.json").stat().st_mtime_ns
    ckpt = reference.final_state()
    assert reference.train_inproc() == EXIT_OK
    assert (reference.run_dir() / "result.json").stat().st_mtime_ns == before
    assert_identical(ckpt, reference.final_state())
    assert "already complete" in reference.log()


def test_training_is_deterministic(reference, env):
    assert env.train_inproc() == EXIT_OK
    assert_identical(reference.final_state(), env.final_state())
    assert env.result()["val_loss"] == reference.result()["val_loss"]


# ---------------------------------------------------------------------------
# Interruptions: the resumed run must be IDENTICAL to the undisturbed one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run", ["base", "mla", "moe"])
@pytest.mark.parametrize("stop_at", [1, 17, 39])
def test_stop_and_resume_is_bit_exact(reference, env, monkeypatch, run, stop_at):
    assert env.train_inproc(run, fault=f"stop@{stop_at}", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    assert env.status(run)["state"] == "stopped" and env.status(run)["step"] == stop_at
    assert env.final_state(run)["step"] == stop_at, "a checkpoint must exist exactly where it stopped"
    assert not (env.run_dir(run) / "result.json").exists()

    assert env.train_inproc(run, monkeypatch=monkeypatch) == EXIT_OK
    assert f"RESUMED from local disk at step {stop_at}/40" in env.log(run)
    assert_identical(reference.final_state(run), env.final_state(run))
    assert env.result(run)["val_loss"] == reference.result(run)["val_loss"]


def test_many_interruptions_in_a_row(reference, env, monkeypatch):
    for stop_at in (3, 4, 11, 12, 28, 37):
        assert env.train_inproc(fault=f"stop@{stop_at}", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    assert env.train_inproc(monkeypatch=monkeypatch) == EXIT_OK
    assert_identical(reference.final_state(), env.final_state())
    assert_same_metrics(reference, env)


def test_real_sigterm_saves_state_and_resumes_exactly(reference, env):
    """What a spot preemption or `gcloud compute instances stop` actually does to the process."""
    env_vars = {k: v for k, v in os.environ.items() if not k.startswith("MGPT_")}
    env_vars["MGPT_FAULT"] = "slow@0"
    proc = subprocess.Popen(env.command(), cwd=REPO, env=env_vars, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = read_json(env.run_dir() / "status.json", {})
            if status.get("state") == "training" and status.get("step", 0) >= 7:
                break
            assert proc.poll() is None, f"trainer exited early:\n{proc.stdout.read()}"
            time.sleep(0.05)
        else:
            pytest.fail("trainer never reached step 7")
        proc.send_signal(signal.SIGTERM)
        proc.send_signal(signal.SIGTERM)  # a shutdown often delivers it twice; must be harmless
        out, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == EXIT_PREEMPTED, out
    status = env.status()
    stopped_at = status["step"]
    assert status["state"] == "stopped" and 7 <= stopped_at < 40
    assert env.final_state()["step"] == stopped_at
    assert "stopped by SIGTERM" in env.log()

    done = env.train()
    assert done.returncode == EXIT_OK, done.stdout + done.stderr
    assert_identical(reference.final_state(), env.final_state())


def test_sigkill_mid_run_resumes_from_last_checkpoint_exactly(reference, env):
    """No warning at all (power loss, OOM-killer). Loses at most one checkpoint interval, then catches up exactly."""
    killed = env.train(fault="kill@23")
    assert killed.returncode == -signal.SIGKILL
    assert [s for s, _ in list_checkpoints(env.run_dir() / "checkpoints")] == [15, 20]
    done = env.train()
    assert done.returncode == EXIT_OK, done.stdout + done.stderr
    assert "RESUMED from local disk at step 20/40" in env.log()
    assert_identical(reference.final_state(), env.final_state())
    # Steps 21-23 were logged before the kill and again after the resume. The raw log keeps both
    # (it is append-only); de-duplicated it is one clean series identical to the undisturbed run.
    raw = read_jsonl(env.run_dir() / "metrics.jsonl")
    assert len(raw) > len(dedupe_metrics(raw))
    assert_same_metrics(reference, env)


def test_crash_is_recorded_and_resumable(reference, env):
    crashed = env.train(fault="crash@12")
    assert crashed.returncode == EXIT_FAILURE
    failure = read_json(env.run_dir() / "last_failure.json")
    assert failure["kind"] == "crash" and failure["step"] == 12
    assert "injected crash at step 12" in failure["error"] and "Traceback" in failure["traceback"]
    assert env.status()["state"] == "failed" and "injected crash" in env.status()["error"]
    assert len(list((env.run_dir() / "failures").glob("*.json"))) == 1
    assert env.train().returncode == EXIT_OK
    assert_identical(reference.final_state(), env.final_state())


# ---------------------------------------------------------------------------
# Damaged or missing state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["flip_bit", "truncate", "no_sidecar"])
def test_damaged_newest_checkpoint_falls_back_and_still_matches(reference, env, monkeypatch, damage):
    assert env.train_inproc(fault="stop@17", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    ckpts = list_checkpoints(env.run_dir() / "checkpoints")
    assert [s for s, _ in ckpts] == [15, 17]
    newest = ckpts[-1][1]
    raw = bytearray(newest.read_bytes())
    if damage == "flip_bit":
        raw[len(raw) // 3] ^= 0x10
        newest.write_bytes(bytes(raw))
    elif damage == "truncate":
        newest.write_bytes(bytes(raw[: len(raw) // 2]))
    else:
        sidecar_path(newest).unlink()

    assert env.train_inproc(monkeypatch=monkeypatch) == EXIT_OK
    log = env.log()
    assert "RESUMED from local disk at step 15/40" in log
    if damage != "no_sidecar":
        assert "REJECTED checkpoint at step 17" in log
    assert_identical(reference.final_state(), env.final_state())


def test_fresh_machine_restores_from_mirror(reference, tmp_path, monkeypatch):
    """The VM and its disk are gone. A new one, pointed at the same bucket, carries on exactly."""
    mirror_dir = tmp_path / "bucket"
    vm1 = Env(tmp_path, "vm1")
    assert vm1.train_inproc(mirror=str(mirror_dir), fault="stop@17", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    run_key = mirror_dir / "experiments" / "t" / "runs" / "base"
    assert json.loads((run_key / "status.json").read_text())["step"] == 17
    assert (run_key / "metrics.jsonl").exists() and (run_key / "train.log").exists()
    index = json.loads((run_key / "checkpoints" / "INDEX.json").read_text())
    assert index["checkpoints"][-1]["step"] == 17
    shutil.rmtree(vm1.work)

    vm2 = Env(tmp_path, "vm2")
    assert vm2.train_inproc(mirror=str(mirror_dir), monkeypatch=monkeypatch) == EXIT_OK
    assert "RESUMED from directory mirror" in vm2.log() and "at step 17/40" in vm2.log()
    assert_identical(reference.final_state(), vm2.final_state())
    # The run's HISTORY must survive the change of machine too. The metrics file and the log are
    # mirrored whole, so a new machine that simply started fresh ones would wipe everything before
    # the resume point from the bucket -- and the learning curve with it.
    for where in (vm2.run_dir(), run_key):
        clean = dedupe_metrics(read_jsonl(where / "metrics.jsonl"))
        assert [m["step"] for m in clean if m["kind"] == "val"] == [0, 10, 20, 30, 40], where
        assert [m["step"] for m in clean if m["kind"] == "train"] == list(range(1, 41)), where
        log = (where / "train.log").read_text()
        assert log.count("run 'base' of experiment 't'") == 2, "both sessions, the old machine's and the new one's"
    assert "restored earlier metrics.jsonl and train.log" in vm2.log()
    assert_same_metrics(reference, vm2)
    # The finished run is fully on the mirror too.
    assert json.loads((run_key / "result.json").read_text())["status"] == "complete"
    assert json.loads((run_key / "checkpoints" / "INDEX.json").read_text())["checkpoints"][-1]["step"] == 40


def test_mirror_is_used_when_it_is_ahead_of_local_disk(reference, env, tmp_path, monkeypatch):
    mirror_dir = tmp_path / "bucket"
    assert env.train_inproc(mirror=str(mirror_dir), fault="stop@10", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    snapshot = tmp_path / "old-disk"
    shutil.copytree(env.run_dir(), snapshot)
    assert env.train_inproc(mirror=str(mirror_dir), fault="stop@27", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    shutil.rmtree(env.run_dir())
    shutil.copytree(snapshot, env.run_dir())  # roll the local disk back to step 10

    assert env.train_inproc(mirror=str(mirror_dir), monkeypatch=monkeypatch) == EXIT_OK
    assert "at step 27/40" in env.log().split("RESUMED")[-1]
    assert_identical(reference.final_state(), env.final_state())


def test_corrupt_mirror_copy_is_rejected(reference, tmp_path, monkeypatch):
    mirror_dir = tmp_path / "bucket"
    vm1 = Env(tmp_path, "vm1")
    assert vm1.train_inproc(mirror=str(mirror_dir), fault="stop@17", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    remote = mirror_dir / "experiments" / "t" / "runs" / "base" / "checkpoints"
    victim = remote / "ckpt_000000017.pt"
    raw = bytearray(victim.read_bytes())
    raw[100] ^= 0xFF
    victim.write_bytes(bytes(raw))
    shutil.rmtree(vm1.work)

    vm2 = Env(tmp_path, "vm2")
    assert vm2.train_inproc(mirror=str(mirror_dir), monkeypatch=monkeypatch) == EXIT_OK
    assert "is corrupt" in vm2.log() and "at step 15/40" in vm2.log()
    assert_identical(reference.final_state(), vm2.final_state())


def test_missing_dataset_is_a_clear_failure(tmp_path):
    env = Env(tmp_path)
    shutil.rmtree(env.paths.data_dir)
    out = env.train()
    assert out.returncode == EXIT_FAILURE
    assert "no dataset at" in env.log()


# ---------------------------------------------------------------------------
# Things that must stop the run (and say why)
# ---------------------------------------------------------------------------


def test_nan_stops_before_touching_the_weights(reference, env):
    out = env.train(fault="nan@13")
    assert out.returncode == EXIT_NONFINITE
    failure = read_json(env.run_dir() / "last_failure.json")
    assert failure["kind"] == "non-finite" and "weights were not updated" in failure["error"]
    assert env.status()["state"] == "failed"
    state = env.final_state()
    assert state["step"] == 10 and all(torch.isfinite(v).all() for v in state["model"].values())
    # Nothing was poisoned: without the fault the run finishes and matches the reference.
    assert env.train().returncode == EXIT_OK
    assert_identical(reference.final_state(), env.final_state())


def test_changed_config_refuses_to_resume(env, monkeypatch):
    assert env.train_inproc(fault="stop@12", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    env.write(experiment_dict(max_lr=0.01))
    out = env.train()
    assert out.returncode == EXIT_CONFIG
    failure = read_json(env.run_dir() / "last_failure.json")
    assert "train.max_lr: checkpoint has 0.003, config has 0.01" in failure["error"]
    # Mechanics may change freely between sessions.
    env.write(experiment_dict(micro_batch_size=4, log_interval=7, eval_sequences=8))
    assert env.train().returncode == EXIT_OK


def test_bad_arguments_exit_with_config_code(env):
    assert env.train(run="no-such-run").returncode == EXIT_CONFIG
    out = subprocess.run([sys.executable, "-m", "mgpt.train", "--experiment", "/nope.yaml", "--run", "x"],
                         cwd=REPO, capture_output=True, text=True, timeout=60)
    assert out.returncode == EXIT_CONFIG and "cannot read" in out.stderr


def test_cuda_requested_but_absent_is_a_config_error(env):
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    env.write(experiment_dict(device="cuda"))
    out = env.train()
    assert out.returncode == EXIT_CONFIG
    assert "cannot see a GPU" in read_json(env.run_dir() / "last_failure.json")["error"]


def test_hang_is_detected_and_killed(reference, env):
    # 5 s, not 1 s: on a slow shared CI machine ordinary start-up can pause for over a second, and
    # the watchdog would (correctly, by its lights) fire there instead of at the injected hang.
    env.write(experiment_dict(hang_timeout_s=5.0))
    t0 = time.monotonic()
    out = env.train(fault="hang@8", timeout=120)
    assert out.returncode == EXIT_HANG
    assert time.monotonic() - t0 < 90, "it must not wait out the hang itself (which sleeps for minutes)"
    log = env.log()
    assert "watchdog: no progress" in log and "dumping stacks" in log
    assert "_inject_faults" in log, "the stack dump should show where it was stuck"
    assert env.status()["state"] == "hung"
    # hang_timeout is mechanics, not identity: restore it and the run resumes and matches.
    env.write(experiment_dict())
    assert env.train().returncode == EXIT_OK
    assert_identical(reference.final_state(), env.final_state())


def test_second_trainer_on_the_same_run_is_refused(env):
    lock = env.run_dir() / "LOCK"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        out = env.train(extra_env={"MGPT_LOCK_WAIT_S": "1"})
        assert out.returncode == EXIT_FAILURE
        assert "another process is training this run" in out.stdout
    assert env.train().returncode == EXIT_OK  # lock released -> fine


def test_repeated_checkpoint_failures_stop_the_run(env, monkeypatch):
    """One failed save is tolerated; three in a row means the disk is gone and continuing is pointless."""
    import mgpt.train as train_mod
    from mgpt.checkpoint import CheckpointError

    real = train_mod.save_checkpoint
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise CheckpointError("disk hiccup")
        return real(*a, **k)

    monkeypatch.setattr(train_mod, "save_checkpoint", flaky)
    assert env.train_inproc(monkeypatch=monkeypatch) == EXIT_OK
    assert "CHECKPOINT FAILED (1 in a row)" in env.log()

    env2 = Env(env.root, "vm-dead-disk")

    def dead(*a, **k):
        raise CheckpointError("No space left on device")

    monkeypatch.setattr(train_mod, "save_checkpoint", dead)
    assert env2.train_inproc(monkeypatch=monkeypatch) == EXIT_FAILURE
    assert "CHECKPOINT FAILED (3 in a row)" in env2.log()
    assert env2.status()["step"] == 15, "stops at the third failed save (steps 5, 10, 15)"


# ---------------------------------------------------------------------------
# Things that must NOT stop the run
# ---------------------------------------------------------------------------


def test_out_of_memory_halves_the_micro_batch_and_carries_on(reference, env):
    out = env.train(fault="oom@6")
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert "OUT OF MEMORY during step 6 at micro_batch_size=2 -> retrying with 1" in env.log()
    assert env.result()["micro_batch_size"] == 1
    # Same data, same step, only the float summation order differs.
    assert env.result()["val_loss"] == pytest.approx(reference.result()["val_loss"], abs=2e-3)


def test_mirror_outage_during_training_does_not_stop_training(reference, env, fake_gcloud):
    out = env.train(mirror="gs://bucket/exp", extra_env={"FAKE_GCLOUD_FAIL_MATCH": "storage"})
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    status = env.status()
    assert status["mirror"]["failures"] > 0 and "503" in status["mirror"]["last_error"]
    assert "MIRROR job" in env.log() and "training continues" in env.log()
    assert_identical(reference.final_state(), env.final_state())


def test_real_runs_refuse_to_start_blind_when_the_mirror_is_down(env, fake_gcloud):
    """require_mirror + unreachable bucket + no local checkpoint: we cannot know if progress exists. Do not guess."""
    exp = experiment_dict()
    exp["orchestration"] = {"require_mirror": True}
    env.write(exp)
    out = env.train(mirror="gs://bucket/exp", extra_env={"FAKE_GCLOUD_FAIL_MATCH": "storage"})
    # Its own exit code: an outage, not a fault of this run. The run queue waits it out instead of
    # counting it, so one bad half-hour of cloud storage cannot mark every remaining run as failed.
    assert out.returncode == EXIT_MIRROR_DOWN
    assert "NOT STARTED" in env.log() and "starting new ones here would replace that history" in env.log()
    assert not list_checkpoints(env.run_dir() / "checkpoints")
    assert not (env.run_dir() / "status.json").exists() and not (env.run_dir() / "last_failure.json").exists()


def test_mirror_down_with_a_local_checkpoint_carries_on_from_it(reference, env, fake_gcloud, monkeypatch):
    """With progress on this disk there is nothing to guess: train on, and say the mirror is down."""
    exp = experiment_dict()
    exp["orchestration"] = {"require_mirror": True}
    env.write(exp)
    assert env.train(mirror="gs://bucket/exp", fault="stop@17").returncode == EXIT_PREEMPTED
    out = env.train(mirror="gs://bucket/exp", extra_env={"FAKE_GCLOUD_FAIL_MATCH": "storage"})
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert "mirror unavailable while restoring" in env.log()
    assert_identical(reference.final_state(), env.final_state())


def test_full_run_through_fake_gcs(reference, tmp_path, fake_gcloud, monkeypatch):
    """Same fresh-machine scenario as above, but through the GCS code path (gcloud CLI stand-in)."""
    monkeypatch.setattr("mgpt.utils.time.sleep", lambda s: None)
    vm1 = Env(tmp_path, "vm1")
    assert vm1.train(mirror="gs://bucket/mgpt", fault="stop@22").returncode == EXIT_PREEMPTED
    remote = fake_gcloud / "bucket" / "mgpt" / "experiments" / "t" / "runs" / "base"
    assert json.loads((remote / "checkpoints" / "INDEX.json").read_text())["checkpoints"][-1]["step"] == 22
    shutil.rmtree(vm1.work)
    vm2 = Env(tmp_path, "vm2")
    done = vm2.train(mirror="gs://bucket/mgpt")
    assert done.returncode == EXIT_OK, done.stdout + done.stderr
    assert "RESUMED from GCS mirror gs://bucket/mgpt at step 22/40" in vm2.log()
    assert_identical(reference.final_state(), vm2.final_state())
    assert json.loads((remote / "result.json").read_text())["status"] == "complete"
    assert not list((fake_gcloud / "bucket" / "mgpt" / "_probe").glob("*")), "probe objects are cleaned up"


def test_compile_falls_back_gracefully_or_works(reference, env):
    """compile=true must never be the reason a run dies: it either works or falls back to eager."""
    env.write(experiment_dict(compile=True))
    out = env.train(timeout=600)
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert env.result()["compiled"] or "FALLING BACK TO UNCOMPILED" in env.log()
    assert env.result()["val_loss"] == pytest.approx(reference.result()["val_loss"], abs=2e-3)


def test_a_dry_run_leaves_a_half_finished_runs_records_alone(env, monkeypatch):
    """The preflight dry-runs every unfinished run at each boot. It must not stamp 'step 0' over the
    status of a run that is 40% done (the status feeds the cost projection and the crash-loop guard)."""
    assert env.train_inproc(fault="stop@17", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    before = {name: (env.run_dir() / name).read_bytes() for name in ("status.json", "metrics.jsonl")}
    assert env.status()["step"] == 17 and env.status()["last_checkpoint_step"] == 17
    out = env.train(args=("--benchmark", "4"))
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    assert {name: (env.run_dir() / name).read_bytes() for name in before} == before
    assert not (env.run_dir() / "last_failure.json").exists()


def test_a_failed_dry_run_leaves_no_failure_record(env):
    out = env.train(args=("--benchmark", "4"), fault="benchcrash@0")
    assert out.returncode == EXIT_FAILURE
    assert not (env.run_dir() / "last_failure.json").exists() and not (env.run_dir() / "status.json").exists()


def test_stop_signal_during_startup_exits_at_once_and_changes_nothing(env, monkeypatch):
    """A preemption can arrive while the trainer is still loading. It must leave promptly (the VM has
    30 seconds) and must not overwrite what the run's records say about its real progress."""
    assert env.train_inproc(fault="stop@17", monkeypatch=monkeypatch) == EXIT_PREEMPTED
    before = (env.run_dir() / "status.json").read_bytes()
    trainer = Trainer(env.exp, env.exp.get_run("base"), env.paths, NullMirror())
    trainer.stop.requested = True  # the signal is already pending when start-up begins
    t0 = time.monotonic()
    assert trainer.execute() == EXIT_PREEMPTED
    assert time.monotonic() - t0 < 20, "no training, no compiling: just load, notice the signal, leave"
    assert "during start-up, before anything was changed" in env.log()
    assert (env.run_dir() / "status.json").read_bytes() == before
    assert [s for s, _ in list_checkpoints(env.run_dir() / "checkpoints")] == [15, 17]


# ---------------------------------------------------------------------------
# Benchmark mode
# ---------------------------------------------------------------------------


def test_benchmark_measures_without_side_effects(env):
    out = env.train(run="mla", args=("--benchmark", "6"))
    assert out.returncode == EXIT_OK, out.stdout + out.stderr
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("BENCHMARK_RESULT "))
    bench = json.loads(line.removeprefix("BENCHMARK_RESULT "))
    assert bench["run"] == "mla" and bench["tok_per_s"] > 0 and bench["projected_train_hours"] > 0
    assert bench["tokens_per_run"] == 2560 and bench["micro_batch_size"] == 2
    assert read_json(env.run_dir("mla") / "benchmark.json") == bench
    assert not (env.run_dir("mla") / "checkpoints").exists() and not (env.run_dir("mla") / "result.json").exists()
    # A benchmark must not make the real run think it has already started.
    assert env.train(run="mla").returncode == EXIT_OK
