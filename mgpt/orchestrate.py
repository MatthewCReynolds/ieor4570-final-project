"""Run a whole experiment unattended: data, preflight, every run in order, report.

    uv run python -m mgpt.orchestrate --experiment configs/smoke.yaml --work-dir work

This is the process the cloud VM starts on every boot. It is written so that
running it again is always the right thing to do:

* finished runs are skipped (locally or, on a fresh machine, by looking at the mirror);
* an interrupted run resumes from its last checkpoint;
* a run that keeps crashing is marked failed after a bounded number of tries
  and the queue moves on -- nothing loops forever;
* a spending guard stops everything cleanly when the budget is reached;
* when there is nothing left to do it writes FINISHED.json, which is what tells
  the VM to shut down and the watcher on your laptop to stop restarting it.

Each run trains in its own subprocess, so a crash, an out-of-memory kill or a
poisoned GPU context in one run cannot take the queue down with it.

Exit codes: 0 all done, 10 done but some runs failed, 20 stopped by the budget
guard, 30 gave up after repeated sessions without progress, 75 stopped by a
signal (resumable), 2 configuration problem (preflight failed), 1 anything
else (worth another try: includes "the mirror is unreachable").
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from mgpt import preflight as pf
from mgpt.checkpoint import list_checkpoints
from mgpt.config import ConfigError, Experiment, Paths, RunSpec, identity_hash, load_experiment
from mgpt.data import DataError, TokenData, ensure_dataset, load_manifest, manifest_fingerprint
from mgpt.mirror import Mirror, MirrorError, make_mirror, push_checkpoint, remote_latest_step
from mgpt.train import StopFlag
from mgpt.utils import (
    EXIT_BUDGET,
    EXIT_CONFIG,
    EXIT_DONE_WITH_FAILURES,
    EXIT_FAILURE,
    EXIT_FATAL,
    EXIT_MIRROR_DOWN,
    EXIT_OK,
    EXIT_PREEMPTED,
    atomic_write_json,
    atomic_write_text,
    code_version,
    human_duration,
    read_json,
    setup_logging,
    utc_now,
)

STATE_FILE = "experiment_state.json"
FINISHED_FILE = "FINISHED.json"
PREFLIGHT_FILE = "preflight.json"
REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_SMALL_FILES = ("result.json", "metrics.jsonl", "config.json", "status.json", "train.log", "samples.txt",
                   "last_failure.json", "benchmark.json")


class BudgetExceeded(Exception):
    pass


class Stopped(Exception):
    pass


def _boot_identity() -> tuple[str, float | None]:
    """(boot id, seconds since boot) on Linux; a per-process stand-in elsewhere."""
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return boot_id, uptime
    except (OSError, ValueError, IndexError):
        return f"pid-{os.getpid()}-{int(time.time())}", None


class Orchestrator:
    def __init__(self, exp: Experiment, experiment_path: str, work_dir: str, mirror_spec: str, mirror: Mirror,
                 retry_failed: bool = False, retry_token: str = ""):
        self.retry_failed = retry_failed
        self.retry_token = retry_token
        self.work_dir = Path(work_dir).resolve()
        self.mirror_spec = mirror_spec
        self.mirror = mirror
        self.paths = Paths.for_experiment(self.work_dir, exp)
        self.exp_dir = self.paths.exp_dir
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        # Freeze the experiment file for this session. Every trainer subprocess re-reads it, so
        # without a snapshot, editing the YAML while the queue is running would give later runs
        # different settings than earlier ones. (Found by doing exactly that.)
        snapshot = self.exp_dir / "experiment.yaml"
        atomic_write_text(snapshot, Path(experiment_path).read_text(encoding="utf-8"))
        self.experiment_path = str(snapshot)
        self.exp = exp = load_experiment(snapshot)
        # On a machine that has never seen this experiment, bring the earlier log over first: the
        # log is mirrored whole, so starting a fresh one here would replace the history in the bucket.
        log_path = self.exp_dir / "orchestrator.log"
        if mirror.enabled and not log_path.exists():
            try:
                mirror.download(f"{self.paths.exp_key}/orchestrator.log", log_path)
            except MirrorError:
                pass  # the state check in _load_state decides whether the mirror is usable at all
        self.log = setup_logging(log_path)
        self.stop = StopFlag()
        orch = exp.orchestration
        self.usd_per_hour = float(os.environ.get("MGPT_USD_PER_HOUR", "") or orch.usd_per_hour)
        self.max_usd = float(os.environ.get("MGPT_MAX_USD", "") or orch.max_usd)
        self._session_t0 = time.monotonic()
        self._boot_id, _ = _boot_identity()
        self._last_state_mirror = 0.0
        self.state: dict = {}

    # --- state ----------------------------------------------------------------

    def _load_state(self) -> None:
        local = read_json(self.exp_dir / STATE_FILE)
        remote = None
        if self.mirror.enabled:
            try:
                if not isinstance(local, dict):
                    # No local record (fresh machine). "The mirror has none either" is only believed
                    # from a mirror that provably works right now.
                    self.mirror.probe()
                remote = self.mirror.read_json(f"{self.paths.exp_key}/{STATE_FILE}")
            except MirrorError as e:
                if not isinstance(local, dict):
                    # Starting a blank state here would later overwrite the real one in the bucket:
                    # spend so far, crash counters and failed-run records would all be forgotten.
                    raise MirrorError(
                        f"cannot read the experiment state from the mirror and there is none on this disk; "
                        f"refusing to start a blank one ({e})"
                    ) from e
                self.log.warning("could not read experiment state from the mirror (using the local copy): %s", e)
        # Whichever copy has seen more of the experiment wins (a fresh VM has no local copy at all).
        candidates = [s for s in (local, remote) if isinstance(s, dict) and s.get("experiment") == self.exp.name]
        state = max(candidates, key=lambda s: (s.get("sessions", 0), s.get("billed_seconds", 0.0)), default=None)
        if state is None:
            state = {"experiment": self.exp.name, "created_utc": utc_now(), "sessions": 0, "crashes": 0,
                     "billed_seconds": 0.0, "billing": {}, "dirty": False, "progress_marker": -1,
                     "outcome": None, "phase": "new", "runs": {}}
        for run in self.exp.runs:
            state["runs"].setdefault(run.name, {"status": "pending", "attempts": 0, "failures": 0})
            state["runs"][run.name]["enabled"] = run.enabled
        self.state = state

    def _billing(self) -> tuple[float, float]:
        """(machine seconds, estimated dollars) this experiment has used, across every boot and restart.

        Time is counted in segments. A new segment starts at each boot and whenever the hourly price
        changes, and each segment is priced at its own rate -- so an hour on the cheap CPU machine
        (data stage) is not later re-priced at the GPU rate.

        On Linux the clock is the machine's uptime, so time survives orchestrator restarts within a
        boot. The minutes a VM spends booting and installing before this process first runs are
        billed too, so up to ``MGPT_BOOT_ALLOWANCE_S`` (default 10 min) of earlier uptime is counted;
        anything older belongs to whatever the machine was doing before this experiment.
        """
        b = self.state["billing"]
        boot_id, uptime = _boot_identity()
        if uptime is None:  # not Linux: this process's lifetime stands in for a boot
            boot_id, uptime = self._boot_id, time.monotonic() - self._session_t0
        rate = self.usd_per_hour
        if b.get("boot_id") != boot_id:
            allowance = float(os.environ.get("MGPT_BOOT_ALLOWANCE_S", "600"))
            b.update(boot_id=boot_id, rate=rate, base=float(self.state.get("billed_seconds", 0.0)),
                     base_usd=float(self.state.get("billed_usd", 0.0)), offset=max(0.0, uptime - allowance))
        elif b.get("rate", rate) != rate:
            done = max(0.0, uptime - b.get("offset", 0.0))
            b.update(base=b.get("base", 0.0) + done, base_usd=b.get("base_usd", 0.0) + done / 3600.0 * b.get("rate", 0.0),
                     offset=uptime, rate=rate)
        b.setdefault("rate", rate)
        segment = max(0.0, uptime - b.get("offset", 0.0))
        return b.get("base", 0.0) + segment, b.get("base_usd", 0.0) + segment / 3600.0 * rate

    def _billed_seconds(self) -> float:
        return self._billing()[0]

    def _cost(self) -> float:
        return self._billing()[1]

    def _save_state(self, mirror: bool = False) -> None:
        self.state["billed_seconds"] = round(self._billed_seconds(), 1)
        self.state["billed_usd"] = self._cost()
        self.state["est_cost_usd"] = round(self._cost(), 2) if (self.usd_per_hour > 0 or self._cost() > 0) else None
        self.state["usd_per_hour"] = self.usd_per_hour
        self.state["max_usd"] = self.max_usd
        self.state["updated_utc"] = utc_now()
        self.state["code_version"] = code_version()
        self.state["host"] = os.uname().nodename
        atomic_write_json(self.exp_dir / STATE_FILE, self.state)
        if self.mirror.enabled and (mirror or time.monotonic() - self._last_state_mirror > 120):
            self._last_state_mirror = time.monotonic()
            try:
                # The log travels with the state: if this machine disappears, the bucket still has
                # the record of what it did and why.
                files = [self.exp_dir / STATE_FILE, self.exp_dir / "orchestrator.log", self.exp_dir / PREFLIGHT_FILE]
                self.mirror.upload_many(files, self.paths.exp_key)
            except MirrorError as e:
                self.log.warning("could not mirror the experiment state (will retry): %s", e)

    def _progress_marker(self) -> int:
        """Total optimizer steps completed across all runs -- 'has anything moved since last time?'"""
        total = 0
        for run in self.exp.enabled_runs:
            status = read_json(self.paths.run_dir(run.name) / "status.json", {})
            total += int(status.get("step", 0) or 0)
        return total

    def _check_budget(self) -> None:
        if self.max_usd > 0 and self._cost() >= self.max_usd:
            raise BudgetExceeded(f"estimated spend ${self._cost():.2f} has reached the cap of ${self.max_usd:.2f}")

    def _check_stop(self) -> None:
        if self.stop.requested:
            raise Stopped

    # --- entry point ------------------------------------------------------------

    def execute(self, stage: str = "all") -> int:
        self.stop.install()
        try:
            return self._execute(stage)
        finally:
            self.stop.uninstall()

    def _execute(self, stage: str) -> int:
        log = self.log
        log.info("#" * 78)
        log.info("experiment '%s' | stage=%s | code %s | work dir %s | mirror: %s",
                 self.exp.name, stage, code_version(), self.work_dir, self.mirror.description)
        try:
            self._load_state()
        except MirrorError as e:
            log.error("%s", e)
            log.error("If this is not a passing outage: check that the bucket exists and that this machine may "
                      "write to it (docs/RUNBOOK.md, step 3; `cloud/setup.sh` grants the access).")
            return EXIT_FAILURE  # the supervisor tries again; a transient outage heals, a real one ends in a note
        state = self.state

        try:
            self._data_fingerprint = manifest_fingerprint(load_manifest(self.paths.data_dir))
        except DataError:
            self._data_fingerprint = None  # no dataset on this disk yet
        try:
            if stage == "all" and state.get("outcome") == "complete" and all(self._run_is_done(r) for r in self.exp.enabled_runs):
                log.info("experiment already finished; re-publishing results and exiting")
                return self._finish("complete", "all runs complete (finished in an earlier session)")
        except ConfigError as e:
            log.error("cannot continue: %s", e)
            return EXIT_CONFIG

        # Starting (or continuing) work: any FINISHED marker from an earlier halt no longer applies.
        (self.exp_dir / FINISHED_FILE).unlink(missing_ok=True)
        if self.mirror.enabled:
            try:
                self.mirror.delete(f"{self.paths.exp_key}/{FINISHED_FILE}")
            except MirrorError as e:
                log.warning("could not clear an old %s on the mirror: %s", FINISHED_FILE, e)

        # Crash-loop protection: sessions that die without making progress are counted.
        marker = self._progress_marker()
        new_code = state.get("code_version") not in (None, code_version())
        # A retry token is a one-shot request from the launcher ("give failed runs another go"). The
        # VM re-reads its metadata on every boot, so it is honoured once and then remembered.
        new_token = bool(self.retry_token) and state.get("retry_token") != self.retry_token
        if new_token:
            state["retry_token"] = self.retry_token
        if new_code or self.retry_failed or new_token:
            # New code was deployed (or a retry was asked for): give everything a clean slate.
            state["crashes"] = 0
            for name, entry in state["runs"].items():
                if entry["status"] == "failed":
                    log.info("run '%s' failed earlier; it will be tried again (%s)", name,
                             "new code version" if new_code else "retry requested")
                    entry.update(status="pending", failures=0)
        if state.get("outcome") == "fatal":
            # We gave up earlier and powered off; only a deliberate relaunch gets here. Start counting afresh.
            log.info("relaunched after an earlier 'fatal' stop: crash counter reset")
            state["crashes"] = 0
            state["dirty"] = False
        # "In a row" means: without anything having moved in between.
        if marker > state.get("progress_marker", -1):
            state["crashes"] = 0
        elif state.get("dirty"):
            state["crashes"] = state.get("crashes", 0) + 1
            log.warning("the previous session ended uncleanly without progress (%d in a row)", state["crashes"])
        state["progress_marker"] = marker
        self._session_marker = marker
        if state.get("crashes", 0) >= self.exp.orchestration.max_crashes:
            return self._finish("fatal", f"{state['crashes']} sessions in a row died without making progress")
        state["sessions"] = state.get("sessions", 0) + 1
        state["dirty"] = True
        state["outcome"] = None
        self._save_state(mirror=True)

        try:
            self._check_budget()
            state["phase"] = "data"
            self._save_state()
            ensure_dataset(self.exp.data, self.paths.data_dir, self.mirror, self.paths.data_key, log)
            self._data_fingerprint = TokenData(self.paths.data_dir).fingerprint
            self._check_stop()
            if stage == "data":
                log.info("data stage complete")
                return self._clean_exit(EXIT_OK)

            state["phase"] = "preflight"
            self._save_state()
            if not self._preflight():
                log.error("preflight failed: nothing was started. Fix the FAIL lines above and launch again.")
                return self._finish("preflight_failed", "preflight failed; nothing was started (see orchestrator.log)")
            if stage == "preflight":
                log.info("preflight stage complete: everything is ready for the real run")
                self._sync_experiment_files()
                return self._clean_exit(EXIT_OK)

            state["phase"] = "runs"
            self._save_state(mirror=True)
            self._run_queue()

            state["phase"] = "reference"
            self._save_state()
            self._reference_eval()

            failed = [r.name for r in self.exp.enabled_runs if state["runs"][r.name]["status"] == "failed"]
            if failed:
                return self._finish("complete_with_failures", f"runs failed: {', '.join(failed)}")
            return self._finish("complete", "all runs complete")
        except Stopped:
            log.warning("stop signal received: state is saved; run the same command to continue")
            return self._clean_exit(EXIT_PREEMPTED)
        except BudgetExceeded as e:
            return self._finish("budget_halt", str(e))
        except ConfigError as e:
            log.error("cannot continue (configuration): %s", e)
            self._sync_experiment_files()
            return self._clean_exit(EXIT_CONFIG)
        except DataError as e:
            log.error("cannot continue (data): %s", e)
            self._save_state(mirror=True)
            return EXIT_FAILURE
        except MirrorError as e:
            log.error("cannot continue (mirror): %s", e)
            self._save_state()
            return EXIT_FAILURE
        except Exception as e:  # noqa: BLE001
            log.error("orchestrator crashed: %s: %s\n%s", type(e).__name__, e, traceback.format_exc())
            self._save_state(mirror=True)
            return EXIT_FAILURE

    def _note_progress(self) -> None:
        """Bring the crash-loop bookkeeping up to date at the end of a session that exits on purpose."""
        marker = self._progress_marker()
        if marker > getattr(self, "_session_marker", marker):
            self.state["crashes"] = 0  # this session moved things forward: earlier trouble is history
        self.state["progress_marker"] = max(marker, self.state.get("progress_marker", -1))

    def _clean_exit(self, code: int) -> int:
        self.state["dirty"] = False
        self._note_progress()
        self._save_state(mirror=True)
        return code

    # --- preflight ----------------------------------------------------------------

    def _preflight(self) -> bool:
        exp, log = self.exp, self.log
        checks = pf.check_environment(exp)
        checks.append(pf.check_mirror(exp, self.mirror))
        checks += pf.check_data(exp, self.paths)
        checks.append(pf.check_disk(exp, self.paths, data_present=True))

        data = TokenData(self.paths.data_dir)
        pending = [r for r in exp.enabled_runs if not self._run_is_done(r)]
        import torch

        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        cache_key = identity_hash({
            "code": code_version(), "device": device,
            "runs": {r.name: r.identity(data.fingerprint) for r in exp.enabled_runs},
        })
        cached = pf.cached_benchmarks(self.exp_dir / PREFLIGHT_FILE, cache_key)
        measured: dict[str, dict] = {}  # as measured: time for a whole run (this is what gets cached)
        remaining: dict[str, dict] = {}  # what is still to pay for: a run that is 75% done costs 25%
        blocking = any(c.status == pf.FAIL for c in checks)
        for run in pending:
            self._check_stop()
            if blocking:
                break  # no point exercising models on a machine that already failed the basics
            # How far along is this run already? Read BEFORE the dry run touches anything.
            status = read_json(self.paths.run_dir(run.name) / "status.json", {})
            done_frac = min(1.0, max(0.0, (status.get("last_checkpoint_step", 0) or 0) / max(1, run.train.max_steps)))
            if run.name in cached:
                bench = cached[run.name]
                checks.append(pf.Check(f"dry run: {run.name}", pf.PASS,
                                       f"{bench['tok_per_s']:,.0f} tok/s (measured on an earlier boot)"
                                       + (f"; {done_frac:.0%} of this run is already done" if done_frac > 0 else "")))
            else:
                log.info("preflight: dry run of '%s' ...", run.name)
                check, bench = pf.benchmark_run(run, self.experiment_path, self.work_dir,
                                                exp.orchestration.benchmark_micro_steps, log)
                checks.append(check)
            if bench is not None:
                measured[run.name] = bench
                remaining[run.name] = {**bench, "projected_train_hours": bench["projected_train_hours"] * (1.0 - done_frac)}
        if remaining and not blocking:
            checks.append(pf.check_budget(remaining, self.usd_per_hour, self.max_usd, self._cost()))

        ok = pf.summarise(checks, log)
        report = pf.report_dict(checks, measured, cache_key)
        atomic_write_json(self.exp_dir / PREFLIGHT_FILE, report)
        self.state["preflight"] = {"passed": ok, "utc": utc_now(),
                                   "remaining_hours": {k: v["projected_train_hours"] for k, v in remaining.items()}}
        return ok

    # --- the queue ------------------------------------------------------------------

    def _run_is_done(self, run: RunSpec) -> bool:
        """Finished here, or finished on another machine and recorded on the mirror?"""
        run_dir = self.paths.run_dir(run.name)
        result = read_json(run_dir / "result.json")
        if isinstance(result, dict) and result.get("status") == "complete":
            self._check_same_settings(run, result)
            return True
        if not self.mirror.enabled:
            return False
        try:
            remote = self.mirror.read_json(f"{self.paths.run_key(run.name)}/result.json")
        except MirrorError as e:
            self.log.warning("could not check the mirror for a finished '%s': %s", run.name, e)
            return False
        if isinstance(remote, dict) and remote.get("status") == "complete":
            self._check_same_settings(run, remote)
            self.log.info("run '%s' was already completed on another machine; fetching its records", run.name)
            for name in RUN_SMALL_FILES:
                try:
                    self.mirror.download(f"{self.paths.run_key(run.name)}/{name}", run_dir / name)
                except MirrorError:
                    pass
            return True
        return False

    def _check_same_settings(self, run: RunSpec, result: dict) -> None:
        """A finished run only counts as finished if it was trained with the settings the config has now.

        Otherwise editing the experiment file half-way (say, lowering max_tokens)
        would silently leave old and new runs side by side in one table, no
        longer comparable.
        """
        fingerprint = getattr(self, "_data_fingerprint", None)
        recorded = result.get("identity_hash")
        if fingerprint is None or recorded is None:
            return
        expected = identity_hash(run.identity(fingerprint))
        if recorded != expected:
            raise ConfigError(
                f"run '{run.name}' was already completed with different settings than the experiment file has now "
                f"(model, token budget, optimizer recipe, seed or dataset changed). Mixing them would make the "
                f"comparison meaningless. Either restore the old settings, or give the experiment a new `name:` "
                f"to start a fresh set of runs."
            )

    def _run_queue(self) -> None:
        orch = self.exp.orchestration
        for run in self.exp.enabled_runs:
            entry = self.state["runs"][run.name]
            if self._run_is_done(run):
                self._mark_done(run)
                continue
            if entry["status"] == "failed":
                self.log.warning("skipping '%s': marked failed earlier (%s)", run.name, entry.get("last_error", "?"))
                continue
            mirror_waits = 0
            while True:
                self._check_stop()
                self._check_budget()
                entry["status"] = "running"
                entry["attempts"] = entry.get("attempts", 0) + 1
                entry.setdefault("started_utc", utc_now())
                self._save_state(mirror=True)
                self.log.info(">>> run '%s' (attempt %d, %d failure(s) so far)", run.name, entry["attempts"], entry["failures"])
                saved_before = self._saved_step(run)
                code = self._launch(run)
                entry["last_exit"] = code

                if code == EXIT_OK and self._run_is_done(run):
                    self._mark_done(run)
                    break
                if code == EXIT_MIRROR_DOWN:
                    # Nothing was trained: the trainer refused to start without knowing whether the bucket
                    # holds earlier progress. That is an outage, not a fault of this run, so it is waited
                    # out rather than counted -- otherwise one bad half-hour would "fail" the whole queue.
                    mirror_waits += 1
                    entry["status"] = "pending"
                    limit = int(os.environ.get("MGPT_MIRROR_MAX_WAITS", "10"))
                    if mirror_waits <= limit:
                        pause = float(os.environ.get("MGPT_MIRROR_WAIT_S", "180"))
                        self.log.warning("the mirror is unavailable; '%s' has not started. Waiting %.0fs and trying again (%d/%d)",
                                         run.name, pause, mirror_waits, limit)
                        self._save_state()
                        self._sleep(pause)
                        continue
                    self.log.error("the mirror has been unavailable for %d attempts in a row", mirror_waits - 1)
                    raise MirrorError(f"the mirror stayed unavailable through {limit} attempts to start '{run.name}'")
                mirror_waits = 0
                if code == EXIT_PREEMPTED:
                    # The trainer was told to stop and saved its state. If the signal was meant for
                    # us too, _check_stop/_check_budget raise at the top of the loop; otherwise relaunch.
                    entry["status"] = "pending"
                    self._save_state(mirror=True)
                    time.sleep(0.5)
                    continue
                failure = read_json(self.paths.run_dir(run.name) / "last_failure.json", {})
                entry["last_error"] = failure.get("error") or f"trainer exited with code {code}"
                # Failures are counted "in a row": an attempt that got further than the last saved
                # point before dying starts the count again (a flaky run that keeps advancing is
                # slow, not broken; a run that dies at the same place twice is broken).
                if self._saved_step(run) > saved_before:
                    entry["failures"] = 0
                entry["failures"] = entry.get("failures", 0) + 1
                if code == EXIT_CONFIG or entry["failures"] >= orch.max_failures_per_run:
                    entry["status"] = "failed"
                    entry["finished_utc"] = utc_now()
                    self.log.error("XXX run '%s' FAILED for good (%s): %s -- moving on to the next run",
                                   run.name, "configuration error" if code == EXIT_CONFIG else f"{entry['failures']} failures",
                                   entry["last_error"])
                    self._save_state(mirror=True)
                    break
                self.log.warning("run '%s' exited with code %d (%s); retrying from its last checkpoint",
                                 run.name, code, entry["last_error"])
                self._save_state(mirror=True)
                time.sleep(float(os.environ.get("MGPT_RETRY_PAUSE_S", "5")))

    def _saved_step(self, run: RunSpec) -> int:
        """Step of this run's newest checkpoint on this disk (-1 if none): its durable progress."""
        ckpts = list_checkpoints(self.paths.run_dir(run.name) / "checkpoints")
        return ckpts[-1][0] if ckpts else -1

    def _sleep(self, seconds: float) -> None:
        """Sleep in small slices so a stop signal or the budget guard is noticed promptly."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._check_stop()
            self._check_budget()
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    def _mark_done(self, run: RunSpec) -> None:
        entry = self.state["runs"][run.name]
        result = read_json(self.paths.run_dir(run.name) / "result.json", {})
        first_time = entry.get("status") != "done"
        entry.update(status="done", val_loss=result.get("val_loss"), finished_utc=result.get("finished_utc"),
                     hellaswag=(result.get("hellaswag") or {}).get("accuracy"))
        self._save_state(mirror=first_time)
        if first_time:
            self.log.info("<<< run '%s' done: val loss %s", run.name,
                          f"{entry['val_loss']:.4f}" if entry.get("val_loss") is not None else "?")

    def _launch(self, run: RunSpec) -> int:
        """Start one trainer subprocess and babysit it: heartbeat, budget, stop signals."""
        cmd = [sys.executable, "-m", "mgpt.train", "--experiment", self.experiment_path, "--run", run.name,
               "--work-dir", str(self.work_dir)]
        if self.mirror_spec:
            cmd += ["--mirror", self.mirror_spec]
        env = dict(os.environ, MGPT_DIE_WITH_PARENT="1")
        if self.usd_per_hour > 0:
            env["MGPT_USD_PER_HOUR"] = str(self.usd_per_hour)
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env)
        last_beat = time.monotonic()
        reason: Exception | None = None
        try:
            while proc.poll() is None:
                time.sleep(0.2 if os.environ.get("MGPT_FAST_POLL") else 2.0)
                try:
                    self._check_stop()
                    self._check_budget()
                except (Stopped, BudgetExceeded) as e:
                    reason = e
                    self.log.warning("asking the trainer to stop (%s)", "budget" if isinstance(e, BudgetExceeded) else "signal")
                    self._terminate(proc)
                    break
                if time.monotonic() - last_beat > 30:
                    last_beat = time.monotonic()
                    self._save_state()
        except BaseException:
            self._terminate(proc)
            raise
        code = proc.wait()
        if reason is not None:
            self.state["runs"][run.name]["status"] = "pending"
            raise reason
        return code

    def _terminate(self, proc: subprocess.Popen, grace_s: float = 60.0) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            self.log.error("trainer did not stop within %.0fs; killing it", grace_s)
            proc.kill()
            proc.wait()
        except OSError:
            pass

    # --- reference model ------------------------------------------------------------

    def _reference_eval(self) -> None:
        """Score OpenAI's GPT-2 with the same eval code, for the comparison row. Never fatal."""
        if not self.exp.orchestration.reference_gpt2:
            return
        out = self.exp_dir / "reference_gpt2.json"
        if isinstance(read_json(out), dict):
            return
        self.log.info("evaluating OpenAI GPT-2 (124M) as the reference point ...")
        cmd = [sys.executable, "-m", "mgpt.evaluate", "--experiment", self.experiment_path,
               "--work-dir", str(self.work_dir), "--pretrained", "gpt2", "--out", str(out)]
        try:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=3600)
            if proc.returncode != 0:
                self.log.error("reference evaluation failed (not fatal): %s",
                               " | ".join((proc.stdout + proc.stderr).strip().splitlines()[-4:]))
        except (OSError, subprocess.SubprocessError) as e:
            self.log.error("reference evaluation failed (not fatal): %s", e)

    # --- finishing --------------------------------------------------------------------

    def _write_report(self) -> None:
        try:
            from mgpt.report import write_report

            write_report(self.exp, self.paths, self.log)
        except Exception as e:  # noqa: BLE001 - the report is a convenience; the raw results are already safe
            self.log.error("could not build the summary report (results are unaffected): %s: %s", type(e).__name__, e)

    def _sync_experiment_files(self) -> None:
        if not self.mirror.enabled:
            return
        try:
            files = [p for p in self.exp_dir.iterdir() if p.is_file() and p.name != FINISHED_FILE]
            self.mirror.upload_many(files, self.paths.exp_key)
        except (MirrorError, OSError) as e:
            self.log.error("could not mirror experiment-level files: %s", e)

    def _final_sync(self) -> bool:
        """Make sure the mirror holds every run's records and final checkpoint. Returns True if it all went."""
        if not self.mirror.enabled:
            return True
        ok = True
        for run in self.exp.enabled_runs:
            run_dir, run_key = self.paths.run_dir(run.name), self.paths.run_key(run.name)
            if not run_dir.is_dir():
                continue
            try:
                self.mirror.upload_many([run_dir / n for n in RUN_SMALL_FILES], run_key)
                ckpts = list_checkpoints(run_dir / "checkpoints")
                if ckpts and remote_latest_step(self.mirror, f"{run_key}/checkpoints") < ckpts[-1][0]:
                    self.log.info("uploading the final checkpoint of '%s'", run.name)
                    push_checkpoint(self.mirror, ckpts[-1][1], f"{run_key}/checkpoints", keep_remote=1)
            except MirrorError as e:
                ok = False
                self.log.error("final sync of '%s' failed: %s", run.name, e)
        self._sync_experiment_files()
        return ok

    def _finish(self, outcome: str, message: str) -> int:
        """Terminal state: write the report, sync everything, then publish FINISHED.json last."""
        log = self.log
        self.state["outcome"] = outcome
        self.state["phase"] = "finished"
        self.state["dirty"] = False
        if outcome != "fatal":
            self._note_progress()
        self.state["finished_utc"] = utc_now()
        self._save_state()
        if outcome != "preflight_failed":
            self._write_report()
        self._save_state(mirror=True)
        synced = self._final_sync()

        runs = self.state["runs"]
        finished = {
            "experiment": self.exp.name, "outcome": outcome, "message": message, "utc": utc_now(),
            "runs": {n: {"status": r["status"], "val_loss": r.get("val_loss")} for n, r in runs.items() if r.get("enabled")},
            "billed_hours": round(self._billed_seconds() / 3600, 2),
            "est_cost_usd": round(self._cost(), 2) if self.usd_per_hour > 0 else None,
            "mirror_synced": synced, "code_version": code_version(),
        }
        atomic_write_json(self.exp_dir / FINISHED_FILE, finished)
        if self.mirror.enabled:
            try:
                self.mirror.upload(self.exp_dir / FINISHED_FILE, f"{self.paths.exp_key}/{FINISHED_FILE}")
            except MirrorError as e:
                log.error("could not publish %s to the mirror: %s", FINISHED_FILE, e)

        log.info("=" * 78)
        log.info("EXPERIMENT %s: %s", outcome.upper().replace("_", " "), message)
        for name, r in runs.items():
            if r.get("enabled"):
                val = f"val loss {r['val_loss']:.4f}" if r.get("val_loss") is not None else r.get("last_error", "")
                log.info("  %-24s %-8s %s", name, r["status"], val)
        log.info("machine time %s%s", human_duration(self._billed_seconds()),
                 f", estimated cost ${self._cost():.2f}" if self.usd_per_hour > 0 else "")
        log.info("=" * 78)
        return {"complete": EXIT_OK, "complete_with_failures": EXIT_DONE_WITH_FAILURES,
                "budget_halt": EXIT_BUDGET, "preflight_failed": EXIT_CONFIG, "fatal": EXIT_FATAL}.get(outcome, EXIT_FAILURE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run every run of an experiment, safely and resumably.")
    parser.add_argument("--experiment", required=True, help="experiment YAML")
    parser.add_argument("--work-dir", default="work")
    parser.add_argument("--mirror", default=os.environ.get("MGPT_MIRROR", ""), help="gs://bucket/prefix or a directory")
    parser.add_argument("--stage", choices=["all", "data", "preflight"], default="all",
                        help="'data' builds the dataset only; 'preflight' also dry-runs every run and projects cost")
    parser.add_argument("--retry-failed", action="store_true",
                        help="give runs that were marked failed another full set of attempts")
    parser.add_argument("--retry-token", default=os.environ.get("MGPT_RETRY_TOKEN", ""),
                        help="like --retry-failed, but honoured only once per distinct token (set by cloud/launch.sh)")
    args = parser.parse_args(argv)
    try:
        exp = load_experiment(args.experiment)
        mirror = make_mirror(args.mirror)
    except (ConfigError, MirrorError) as e:
        print(f"CONFIG ERROR: {e}", file=sys.stderr)
        return EXIT_CONFIG
    orch = Orchestrator(exp, args.experiment, args.work_dir, args.mirror, mirror, retry_failed=args.retry_failed,
                        retry_token=args.retry_token)
    return orch.execute(args.stage)


if __name__ == "__main__":
    sys.exit(main())
