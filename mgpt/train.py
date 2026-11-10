"""Train one run of an experiment -- and survive whatever happens while doing it.

    uv run python -m mgpt.train --experiment configs/smoke.yaml --run r0-baseline --work-dir work

What this guarantees:

* **Resumable at any instant.** State is checkpointed on a wall-clock interval,
  on SIGTERM/SIGINT (spot preemption, Ctrl-C), and at the end. Batches are a
  pure function of the step number, so a resumed run continues exactly where
  it left off -- on CPU, bit for bit.
* **Two copies.** Checkpoints, metrics and logs go to local disk and, on a
  background thread, to the mirror (a GCS bucket). A fresh machine restores
  from the mirror. A damaged checkpoint falls back to the previous one.
* **Fails loudly, never silently.** NaN/inf loss or gradient, a config that
  does not match the checkpoint, a hang, a full disk: each has its own exit
  code and a written failure record. Nothing is retried forever.
* **Out-of-memory is absorbed.** The micro-batch is halved and the *same* step
  retried; the result is mathematically unchanged.

Exit codes are defined in mgpt.utils (0 done, 75 stopped-and-resumable, 2 bad
config, 3 hang, 4 non-finite, 6 mirror unreachable so nothing was started,
1 anything else).
"""

from __future__ import annotations

import argparse
import collections
import faulthandler
import fcntl
import json
import math
import os
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

from mgpt.checkpoint import (
    CheckpointError,
    clean_stale_tmp,
    load_checkpoint,
    load_latest_valid,
    rotate,
    save_checkpoint,
)
from mgpt.config import (
    ConfigError,
    Experiment,
    Paths,
    RunSpec,
    TrainConfig,
    diff_identity,
    identity_hash,
    load_experiment,
)
from mgpt.data import DataError, TokenData
from mgpt.evaluate import estimate_val_loss, evaluate_hellaswag, load_hellaswag, make_autocast
from mgpt.mirror import (
    BackgroundSync,
    Mirror,
    MirrorError,
    fetch_latest_checkpoint,
    make_mirror,
    push_checkpoint,
)
from mgpt.model import GPT, kv_cache_floats_per_token
from mgpt.utils import (
    EXIT_CONFIG,
    EXIT_FAILURE,
    EXIT_HANG,
    EXIT_MIRROR_DOWN,
    EXIT_NONFINITE,
    EXIT_OK,
    EXIT_PREEMPTED,
    JsonlWriter,
    atomic_write_json,
    atomic_write_text,
    code_version,
    human_bytes,
    human_duration,
    read_json,
    setup_logging,
    utc_now,
)

CHECKPOINT_FORMAT = 1


class StopRequested(Exception):
    """A stop signal arrived; state has been saved and the process should exit resumable."""


class NonFiniteError(RuntimeError):
    """The loss or the gradient became NaN/inf."""


class RunLockedError(RuntimeError):
    """Another process is already training this run."""


class MirrorUnavailable(RuntimeError):
    """The mirror cannot be reached, and going ahead without it could overwrite progress stored there.

    Nothing has been trained when this is raised. It is an outage, not a fault of the run.
    """


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to ``min_lr_ratio * max_lr``."""
    min_lr = cfg.max_lr * cfg.min_lr_ratio
    if step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (cfg.max_lr - min_lr)


def resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise ConfigError(
            "this run is configured for device 'cuda' but PyTorch cannot see a GPU "
            "(driver missing, wrong image, or not a GPU machine)"
        )
    if pref == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("device 'mps' requested but MPS is not available")
    return torch.device(pref)


def resolve_amp(pref: str, device: torch.device) -> bool:
    if pref == "off":
        return False
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return True
        if pref == "bf16":
            raise ConfigError("amp 'bf16' requested but this GPU does not support bfloat16")
        return False
    return pref == "bf16" and device.type == "cpu"


def _die_with_parent() -> None:
    """Ask the kernel to send us SIGTERM if the process that launched us dies (Linux only).

    Set by the orchestrator. Without it, an orchestrator that crashes would
    leave its trainer running as an orphan, and the restarted orchestrator
    would find the run locked. With it, the orphan checkpoints and exits.
    """
    if os.environ.get("MGPT_DIE_WITH_PARENT") != "1" or not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG
        if os.getppid() == 1:  # the parent was already gone before the request took effect
            os.kill(os.getpid(), signal.SIGTERM)
    except Exception:  # noqa: BLE001 - a nicety, never a reason to fail
        pass


class StopFlag:
    """Turns SIGTERM / SIGINT into a flag the training loop checks between steps."""

    def __init__(self) -> None:
        self.requested = False
        self.signal_name: str | None = None
        self._previous: dict[int, object] = {}

    def install(self) -> None:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                self._previous[sig] = signal.signal(sig, self._handle)

    def uninstall(self) -> None:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous.clear()

    def _handle(self, signum, frame) -> None:  # noqa: ARG002
        # Idempotent on purpose: a VM shutdown can deliver SIGTERM more than once.
        self.requested = True
        self.signal_name = signal.Signals(signum).name


class Watchdog:
    """Kills the process if training makes no progress for too long.

    A hung GPU, a stuck filesystem or a deadlock would otherwise burn money
    silently. The loop calls :meth:`kick` constantly; if the kicks stop for
    ``timeout_s`` the watchdog dumps every thread's stack to the log and exits
    with EXIT_HANG so the supervisor can restart from the last checkpoint.
    """

    def __init__(self, timeout_s: float, log_path: Path, on_hang=None):
        self.timeout_s = timeout_s
        self.log_path = log_path
        self.on_hang = on_hang
        self._last = time.monotonic()
        self._label = "startup"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mgpt-watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def kick(self, label: str | None = None) -> None:
        self._last = time.monotonic()
        if label is not None:
            self._label = label

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(min(5.0, max(0.05, self.timeout_s / 4))):
            idle = time.monotonic() - self._last
            if idle > self.timeout_s:
                # If the hang IS the filesystem, writing the report below would hang too. This
                # second timer exits regardless, half a minute from now.
                hard = threading.Timer(30.0, os._exit, args=(EXIT_HANG,))
                hard.daemon = True
                hard.start()
                try:
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(f"\n{utc_now()} CRITICAL watchdog: no progress for {idle:.0f}s during "
                                f"'{self._label}' -- dumping stacks and exiting with code {EXIT_HANG}\n")
                        f.flush()
                        faulthandler.dump_traceback(file=f, all_threads=True)
                    if self.on_hang is not None:
                        self.on_hang(self._label, idle)
                finally:
                    os._exit(EXIT_HANG)


class RunLock:
    """Exclusive lock on a run directory, so two trainers can never write the same run.

    Uses flock, which the kernel releases when the holder dies -- there is no
    stale lock to clean up after a crash.
    """

    def __init__(self, run_dir: Path, wait_s: float | None = None):
        self.path = Path(run_dir) / "LOCK"
        self.wait_s = float(os.environ.get("MGPT_LOCK_WAIT_S", "90")) if wait_s is None else wait_s
        self._fd: int | None = None

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + self.wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                # The previous trainer may still be writing its final checkpoint; give it a moment.
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise RunLockedError(
                        f"another process is training this run (lock {self.path} is held)"
                    ) from None
                time.sleep(1.0)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()} {socket.gethostname()} {utc_now()}\n".encode())
        self._fd = fd
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


class FaultInjector:
    """Deliberate failures for the test-suite and for rehearsals. Inert unless MGPT_FAULT is set.

        MGPT_FAULT=<kind>@<step>     kind: crash | nan | hang | stop | kill | oom | slow | benchcrash | mirrordown
        MGPT_FAULT_RUN=<run name>    only fire in this run (optional)
        MGPT_FAULT_MARKER=<path>     fire at most once ever: the file is created on firing (optional)

    ``slow@N`` is the odd one out: it adds a short sleep to every step from N on,
    so tests have time to send real signals to a toy-sized run.
    """

    def __init__(self, run_name: str):
        self.kind: str | None = None
        self.step = -1
        spec = os.environ.get("MGPT_FAULT", "")
        only = os.environ.get("MGPT_FAULT_RUN", "")
        if spec and (not only or only == run_name):
            kind, _, step = spec.partition("@")
            self.kind, self.step = kind, int(step)
        self.marker = os.environ.get("MGPT_FAULT_MARKER", "")

    def fires(self, kind: str, step: int) -> bool:
        if self.kind != kind or step != self.step:
            return False
        self.kind = None  # at most once per process
        if self.marker:
            if os.path.exists(self.marker):
                return False
            Path(self.marker).write_text(f"{kind}@{step} fired {utc_now()}\n")
        return True


# --------------------------------------------------------------------------
# The trainer
# --------------------------------------------------------------------------


class Trainer:
    def __init__(self, exp: Experiment, run: RunSpec, paths: Paths, mirror: Mirror):
        self.exp, self.run, self.paths, self.mirror = exp, run, paths, mirror
        self.cfg = run.train
        self.run_dir = paths.run_dir(run.name)
        self.run_key = paths.run_key(run.name)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_key = f"{self.run_key}/checkpoints"
        self.result_path = self.run_dir / "result.json"
        self.status_path = self.run_dir / "status.json"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.log_path = self.run_dir / "train.log"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Until real training starts this process must not write status or mirror anything: a dry run
        # (or a refused second trainer) would otherwise stamp "step 0" over a half-finished run's record.
        self._owns_run = False
        history_note = self._fetch_history()
        self.log = setup_logging(self.log_path)
        if history_note:
            self.log.info("%s", history_note)
        self.session = f"{utc_now()}-{os.getpid()}"
        self.stop = StopFlag()
        self.faults = FaultInjector(run.name)
        self.watchdog = Watchdog(self.cfg.hang_timeout_s, self.log_path, on_hang=self._on_hang)
        self.bg = BackgroundSync(self.log)
        self.usd_per_hour = float(os.environ.get("MGPT_USD_PER_HOUR", "0") or 0) or exp.orchestration.usd_per_hour
        self.require_mirror = exp.orchestration.require_mirror

        # Progress state (everything here is saved in checkpoints).
        self.step = 0
        self.tokens_seen = 0
        self.train_time_s = 0.0  # time inside optimizer steps only
        self.wall_time_s = 0.0  # all time this run has occupied a machine
        self.best_val_loss = float("inf")
        self.last_val_loss: float | None = None
        self.ema_loss: float | None = None
        self.micro_bs = self.cfg.micro_batch_size
        self.compiled_sessions: list[bool] = []  # one entry per session: did it run compiled throughout?
        self.resumed_from: str | None = None

        # Session state.
        self.state = "starting"
        self._last_error: str | None = None
        self.compiled = False
        self._session_t0 = time.monotonic()
        self._wall_base = 0.0
        self._last_ckpt_time = time.monotonic()
        self._last_ckpt_step = -1
        self._last_ckpt_utc: str | None = None
        self._last_ckpt_seconds: float | None = None  # how long the last save took
        self._ckpt_failures = 0
        self._last_small_sync = 0.0
        self._recent: collections.deque = collections.deque(maxlen=20)
        self._last_lr = 0.0
        self._last_grad_norm = 0.0
        self._last_aux = 0.0

    def _fetch_history(self) -> str | None:
        """On a machine that has never seen this run, bring its metrics and log over from the mirror.

        Both files are mirrored whole. Without this, a replacement machine would start new ones and
        the next upload would replace the earlier history in the bucket (the learning curve up to
        the resume point would be gone for good). Returns a line for the log, if there is news.
        """
        self._history_error: str | None = None
        marker = self.run_dir / ".history_checked"
        if not self.mirror.enabled or marker.exists() or self.metrics_path.exists():
            return None
        try:
            got = [name for name in ("metrics.jsonl", "train.log")
                   if self.mirror.download(f"{self.run_key}/{name}", self.run_dir / name)]
        except MirrorError as e:
            self._history_error = str(e)
            return None
        marker.touch()
        return f"restored earlier {' and '.join(got)} from {self.mirror.description}" if got else None

    # --- lifecycle ----------------------------------------------------------

    def execute(self, benchmark_micro_steps: int = 0) -> int:
        """Run to completion (or to a clean stop). Returns a process exit code."""
        self.stop.install()
        _die_with_parent()
        self._benchmarking = benchmark_micro_steps > 0
        try:
            with RunLock(self.run_dir):
                if benchmark_micro_steps > 0:
                    return self._benchmark(benchmark_micro_steps)
                done = read_json(self.result_path)
                if isinstance(done, dict) and done.get("status") == "complete":
                    self.log.info("run '%s' is already complete (val loss %.4f); nothing to do",
                                  self.run.name, done.get("val_loss", float("nan")))
                    return EXIT_OK
                self.watchdog.start()
                self._setup()
                self._stop_if_asked()
                self._restore()
                # Only now -- knowing where this run really stands -- may this process write its status.
                self._owns_run = True
                self._stop_if_asked()
                self._prepare_model()
                self._loop()
                self._finalize()
            return EXIT_OK
        except StopRequested:
            if self._owns_run:
                self.log.warning("stopped by %s at step %d/%d -- state saved, resume by running the same command",
                                 self.stop.signal_name or "request", self.step, self.cfg.max_steps)
            else:
                self.log.warning("stopped by %s during start-up, before anything was changed",
                                 self.stop.signal_name or "request")
            self._set_state("stopped")
            return EXIT_PREEMPTED
        except MirrorUnavailable as e:
            self.log.error("NOT STARTED: %s", e)
            self._owns_run = False  # nothing happened here; leave the run's records exactly as they were
            return EXIT_MIRROR_DOWN
        except ConfigError as e:
            self._record_failure("config", e)
            return EXIT_CONFIG
        except NonFiniteError as e:
            self._record_failure("non-finite", e)
            return EXIT_NONFINITE
        except RunLockedError as e:
            self.log.error("%s", e)
            return EXIT_FAILURE
        except Exception as e:  # noqa: BLE001 - last line of defence: record it, exit non-zero
            self._record_failure("crash", e)
            return EXIT_FAILURE
        finally:
            self.watchdog.stop()
            self._sync_small()
            self.bg.close(timeout=4.0 if self.stop.requested else 300.0)
            # One last local heartbeat, so the status file on disk reflects how the mirror work ended.
            self._write_status(error=self._last_error)
            self.stop.uninstall()

    def _stop_if_asked(self) -> None:
        """Honour a stop signal that arrived during start-up. Nothing has changed yet, so there is
        nothing to save -- but exiting now, rather than after a minute of compiling, is what lets a
        preempted VM shut down inside its 30 seconds."""
        if self.stop.requested:
            raise StopRequested

    def _record_failure(self, kind: str, exc: BaseException) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.log.error("RUN FAILED (%s) at step %d: %s: %s", kind, self.step, type(exc).__name__, exc)
        self.log.error("%s", tb)
        if getattr(self, "_benchmarking", False):
            return  # a failed dry run is reported by the preflight; it must leave no trace in the run's records
        fail_dir = self.run_dir / "failures"
        fail_dir.mkdir(parents=True, exist_ok=True)
        record = {"kind": kind, "step": self.step, "error": f"{type(exc).__name__}: {exc}", "traceback": tb,
                  "utc": utc_now(), "session": self.session, "code_version": code_version()}
        try:
            atomic_write_json(fail_dir / f"{self.session.replace(':', '')}.json", record)
            atomic_write_json(self.run_dir / "last_failure.json", record)
        except OSError:
            pass
        self._set_state("failed", error=record["error"])

    def _on_hang(self, label: str, idle: float) -> None:
        self.state = "hung"
        self._write_status(error=f"no progress for {idle:.0f}s during '{label}'")

    # --- setup --------------------------------------------------------------

    def _setup(self) -> None:
        cfg, run = self.cfg, self.run
        self.log.info("=" * 78)
        self.log.info("run '%s' of experiment '%s' | session %s | code %s | host %s",
                      run.name, self.exp.name, self.session, code_version(), socket.gethostname())
        self.device = resolve_device(cfg.device)
        self.amp = resolve_amp(cfg.amp, self.device)
        self.autocast = make_autocast(self.device.type, self.amp)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            self.log.info("GPU: %s, %s", torch.cuda.get_device_name(0),
                          human_bytes(torch.cuda.get_device_properties(0).total_memory))
        self.log.info("device=%s amp=%s torch=%s", self.device, "bf16" if self.amp else "off", torch.__version__)

        self.data = TokenData(self.paths.data_dir, preload=cfg.preload_data, log=self.log)
        if self.data.vocab_size > run.model.vocab_size:
            raise ConfigError(f"dataset has {self.data.vocab_size} token ids but the model only {run.model.vocab_size}")
        self.identity = run.identity(self.data.fingerprint)
        self.identity_hash = identity_hash(self.identity)
        if cfg.max_tokens > self.data.train_tokens:
            self.log.warning("token budget (%s) exceeds the training set (%s): some text will be seen more than once",
                             f"{cfg.max_tokens:,}", f"{self.data.train_tokens:,}")

        torch.manual_seed(cfg.seed)
        self.raw_model = GPT(run.model).to(self.device)
        self.model: torch.nn.Module = self.raw_model
        self.optimizer = self.raw_model.configure_optimizer(
            lr=cfg.max_lr, weight_decay=cfg.weight_decay, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
            device_type=self.device.type,
        )
        self.n_params = self.raw_model.num_params()
        self.log.info("model: %s parameters | pos=%s norm=%s mlp=%s attention=%s",
                      f"{self.n_params:,}", run.model.pos_encoding, run.model.norm, run.model.mlp, run.model.attention)
        self.log.info("budget: %s tokens = %d steps of %d x %d tokens | data fingerprint %s | identity %s",
                      f"{cfg.max_tokens:,}", cfg.max_steps, cfg.batch_size, cfg.seq_len,
                      self.data.fingerprint, self.identity_hash)
        atomic_write_json(self.run_dir / "config.json", {
            **run.to_dict(), "experiment": self.exp.name, "identity_hash": self.identity_hash,
            "data_fingerprint": self.data.fingerprint, "n_params": self.n_params,
            "param_breakdown": self.raw_model.param_breakdown(),
            "kv_cache_floats_per_token": kv_cache_floats_per_token(run.model),
            "max_steps": cfg.max_steps, "code_version": code_version(),
        })
        self.metrics = JsonlWriter(self.metrics_path)

    def _restore(self) -> None:
        """Pick up the newest valid checkpoint from local disk or the mirror, whichever is further along."""
        if self.faults.fires("mirrordown", 0):
            raise MirrorUnavailable("injected mirror outage")
        if self._history_error is not None:
            if self.require_mirror:
                raise MirrorUnavailable(
                    f"could not check the mirror for this run's earlier metrics and log ({self._history_error}); "
                    f"starting new ones here would replace that history in the bucket"
                )
            self.log.warning("could not fetch earlier metrics/log from the mirror: %s", self._history_error)
        clean_stale_tmp(self.ckpt_dir)
        state, path = load_latest_valid(self.ckpt_dir, "cpu", self.log)
        local_step = int(state["step"]) if state is not None else -1
        source = "local disk"

        if self.mirror.enabled:
            try:
                # A real round trip first: only a mirror that works right now is
                # believed when it says "there is no checkpoint here".
                self.mirror.probe()
                fetched = fetch_latest_checkpoint(self.mirror, self.ckpt_key, self.ckpt_dir, newer_than=local_step, log=self.log)
                if fetched is not None:
                    state, path = load_checkpoint(fetched, "cpu"), fetched
                    source = self.mirror.description
            except (MirrorError, CheckpointError) as e:
                if state is None and self.require_mirror:
                    raise MirrorUnavailable(
                        f"cannot reach the mirror and there is no local checkpoint, so it is impossible to know "
                        f"whether this run has earlier progress. Refusing to start from scratch. ({e})"
                    ) from e
                self.log.error("mirror unavailable while restoring (%s); continuing from %s", e,
                               "the local checkpoint" if state is not None else "scratch")

        if state is None:
            self.log.info("no checkpoint found: starting from step 0")
            return
        if state.get("format") != CHECKPOINT_FORMAT:
            raise ConfigError(f"{path} has checkpoint format {state.get('format')!r}; this code reads {CHECKPOINT_FORMAT}")
        if state["identity"] != self.identity:
            diffs = diff_identity(state["identity"], self.identity)
            raise ConfigError(
                f"the checkpoint in {self.ckpt_dir} was made with different settings than the current config; "
                f"refusing to mix them. Differences: " + "; ".join(diffs[:8]) +
                ". Use a new run name (or restore the old config)."
            )
        self.raw_model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = int(state["step"])
        self.tokens_seen = int(state["tokens_seen"])
        self.train_time_s = float(state["train_time_s"])
        self._wall_base = float(state["wall_time_s"])
        self.best_val_loss = float(state["best_val_loss"])
        self.last_val_loss = state.get("last_val_loss")
        self.ema_loss = state.get("ema_loss")
        self.micro_bs = min(self.micro_bs, int(state.get("micro_batch_size", self.micro_bs)))
        self.compiled_sessions = [bool(c) for c in state.get("compiled_sessions", [])]
        self._last_ckpt_step = self.step
        self.resumed_from = f"step {self.step} ({source})"
        self.log.info("RESUMED from %s at step %d/%d (%.1f%%), %s of training already done",
                      source, self.step, self.cfg.max_steps, 100 * self.step / self.cfg.max_steps,
                      human_duration(self.train_time_s))

    def _prepare_model(self) -> None:
        """Compile (if asked) and run one throwaway forward/backward to settle compile and memory questions.

        Nothing here changes the weights: gradients are discarded.
        """
        if self.cfg.compile:
            try:
                self.model = torch.compile(self.raw_model)
                self.compiled = True
            except Exception as e:  # noqa: BLE001
                self.log.warning("torch.compile is unavailable (%s: %s); running uncompiled", type(e).__name__, e)
        self.model.train()
        while True:
            self.watchdog.kick("warmup")
            self._stop_if_asked()
            try:
                x, y = self.data.train_batch(self.step, self.micro_bs, self.cfg.seq_len, self.cfg.seed)
                x, y = x.to(self.device), y.to(self.device)
                with self.autocast():
                    _, loss, aux = self.model(x, y)
                (loss + aux).backward()
                self.optimizer.zero_grad(set_to_none=True)
                break
            except torch.OutOfMemoryError:
                self._shrink_micro_batch("warmup")
            except Exception as e:  # noqa: BLE001
                if not self.compiled:
                    raise
                self.log.warning(
                    "torch.compile failed on first use (%s: %s). FALLING BACK TO UNCOMPILED execution: "
                    "results are unaffected but this run will be slower.", type(e).__name__, str(e)[:300])
                self.optimizer.zero_grad(set_to_none=True)
                self.model, self.compiled = self.raw_model, False
        self.compiled_sessions.append(self.compiled)
        self.log.info("ready: compiled=%s micro_batch=%d (x%d accumulation)",
                      self.compiled, self.micro_bs, self.cfg.batch_size // self.micro_bs)
        self._session_t0 = time.monotonic()
        self._last_ckpt_time = time.monotonic()

    def _shrink_micro_batch(self, where: str) -> None:
        """Out of memory: halve the micro-batch (the optimizer step stays mathematically the same)."""
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        smaller = self.micro_bs // 2
        while smaller >= 1 and self.cfg.batch_size % smaller != 0:
            smaller -= 1
        if smaller < 1 or smaller == self.micro_bs:
            raise RuntimeError(f"out of memory during {where} even at micro_batch_size={self.micro_bs}")
        self.log.warning("OUT OF MEMORY during %s at micro_batch_size=%d -> retrying with %d "
                         "(same optimizer step, just more accumulation)", where, self.micro_bs, smaller)
        self.micro_bs = smaller

    # --- the loop -------------------------------------------------------------

    def _loop(self) -> None:
        cfg = self.cfg
        self._set_state("training")
        while self.step < cfg.max_steps:
            self.watchdog.kick("train")
            if self.stop.requested or self.faults.fires("stop", self.step):
                self.stop.requested = True
                self._checkpoint("stop signal", urgent=True)
                raise StopRequested
            if self.step % cfg.eval_interval == 0:
                self._evaluate(final=False)
            self._inject_faults()

            t0 = time.perf_counter()
            loss, aux, grad_norm, lr = self._train_step()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            self.step += 1
            self.tokens_seen += cfg.tokens_per_step
            self.train_time_s += dt
            self.ema_loss = loss if self.ema_loss is None else 0.9 * self.ema_loss + 0.1 * loss
            self._recent.append((dt, cfg.tokens_per_step))
            self._last_lr, self._last_grad_norm, self._last_aux = lr, grad_norm, aux

            if self.step % cfg.log_interval == 0 or self.step == cfg.max_steps:
                self._log_step(loss)
            now = time.monotonic()
            due_time = cfg.checkpoint_interval_s > 0 and now - self._last_ckpt_time >= cfg.checkpoint_interval_s
            due_step = cfg.checkpoint_interval_steps > 0 and self.step % cfg.checkpoint_interval_steps == 0
            if (due_time or due_step) and self.step < cfg.max_steps:
                self._checkpoint("periodic")
            if now - self._last_small_sync >= cfg.mirror_interval_s:
                self._write_status()
                self._sync_small()
        # Save before the (long) final evaluation so that a crash there costs nothing.
        self._checkpoint("end of training")

    def _inject_faults(self) -> None:
        s = self.step
        if self.faults.kind == "slow" and s >= self.faults.step:
            time.sleep(0.03)
        if self.faults.fires("crash", s):
            raise RuntimeError(f"injected crash at step {s}")
        if self.faults.fires("kill", s):
            os.kill(os.getpid(), signal.SIGKILL)
        if self.faults.fires("hang", s):
            time.sleep(10 * self.cfg.hang_timeout_s + 60)

    def _train_step(self) -> tuple[float, float, float, float]:
        while True:
            try:
                return self._train_step_once()
            except torch.OutOfMemoryError:
                self._shrink_micro_batch(f"step {self.step}")

    def _train_step_once(self) -> tuple[float, float, float, float]:
        cfg = self.cfg
        if self.faults.fires("oom", self.step):
            raise torch.OutOfMemoryError("injected out-of-memory")
        # The whole step's batch is drawn at once and then split, so the data
        # does not depend on the micro-batch size.
        x_all, y_all = self.data.train_batch(self.step, cfg.batch_size, cfg.seq_len, cfg.seed)
        n_micro = cfg.batch_size // self.micro_bs
        loss_sum = torch.zeros((), device=self.device)
        aux_sum = torch.zeros((), device=self.device)
        for i in range(n_micro):
            x = x_all[i * self.micro_bs : (i + 1) * self.micro_bs].to(self.device)
            y = y_all[i * self.micro_bs : (i + 1) * self.micro_bs].to(self.device)
            with self.autocast():
                _, loss, aux = self.model(x, y)
            ((loss + aux) / n_micro).backward()
            loss_sum += loss.detach().float()
            aux_sum += aux.detach().float()
            self.watchdog.kick()
        loss_val = (loss_sum / n_micro).item()
        aux_val = (aux_sum / n_micro).item()
        if self.faults.fires("nan", self.step):
            loss_val = float("nan")
        params = [p for p in self.raw_model.parameters() if p.grad is not None]
        max_norm = cfg.grad_clip if cfg.grad_clip > 0 else float("inf")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm))
        if not (math.isfinite(loss_val) and math.isfinite(aux_val) and math.isfinite(grad_norm)):
            # Bail out BEFORE the optimizer touches the weights with garbage.
            self.optimizer.zero_grad(set_to_none=True)
            raise NonFiniteError(
                f"non-finite values at step {self.step}: loss={loss_val}, aux={aux_val}, grad_norm={grad_norm}. "
                f"The weights were not updated; the last checkpoint is intact."
            )
        lr = lr_at(self.step, cfg)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return loss_val, aux_val, grad_norm, lr

    # --- evaluation -----------------------------------------------------------

    def _evaluate(self, final: bool) -> float:
        cfg = self.cfg
        self.watchdog.kick("evaluation")
        t0 = time.monotonic()
        n_seq = cfg.final_eval_sequences if final else cfg.eval_sequences
        kwargs = dict(batch_size=self.micro_bs, seq_len=cfg.seq_len, max_sequences=n_seq, device=self.device,
                      autocast=self.autocast, on_batch=self.watchdog.kick)
        # The final pass (whole split, ragged last batch) uses the plain model so
        # the number that goes in the table never depends on the compiler.
        model = self.raw_model if final else self.model
        try:
            val_loss, n_tokens = estimate_val_loss(model, self.data, **kwargs)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:  # noqa: BLE001
            if not self.compiled or final:
                raise
            self.log.warning("compiled model failed in evaluation (%s); using the uncompiled model from here on",
                             type(e).__name__)
            self.model, self.compiled = self.raw_model, False
            if self.compiled_sessions:
                self.compiled_sessions[-1] = False
            val_loss, n_tokens = estimate_val_loss(self.raw_model, self.data, **kwargs)
        if not math.isfinite(val_loss):
            raise NonFiniteError(f"validation loss is {val_loss} at step {self.step}")
        if not final:  # "best" and "last" describe the learning curve, which is the fixed subset throughout
            self.last_val_loss = val_loss
            self.best_val_loss = min(self.best_val_loss, val_loss)
        # "val" points are always the same fixed subset, so they form one consistent curve;
        # the single "final" point is the whole split and is the number reported in tables.
        self.metrics.write({
            "kind": "final" if final else "val", "step": self.step, "val_loss": val_loss, "val_tokens": n_tokens,
            "tokens": self.tokens_seen, "train_time_s": round(self.train_time_s, 3), "utc": utc_now(),
            "session": self.session,
        })
        self.log.info("%s step %6d/%d | val loss %.4f%s | %s val tokens in %.1fs",
                      "FINAL EVAL (whole split)" if final else "eval", self.step, cfg.max_steps, val_loss,
                      "" if final else f" (best {self.best_val_loss:.4f})", f"{n_tokens:,}", time.monotonic() - t0)
        self._write_status()
        return val_loss

    # --- logging / status -----------------------------------------------------

    def _throughput(self) -> float:
        dt = sum(d for d, _ in self._recent)
        return sum(t for _, t in self._recent) / dt if dt > 0 else 0.0

    def _wall(self) -> float:
        return self._wall_base + (time.monotonic() - self._session_t0)

    def _log_step(self, loss: float) -> None:
        cfg = self.cfg
        tps = self._throughput()
        eta = (cfg.max_steps - self.step) * cfg.tokens_per_step / tps if tps > 0 else None
        self.metrics.write({
            "kind": "train", "step": self.step, "loss": loss, "aux": self._last_aux, "lr": self._last_lr,
            "grad_norm": self._last_grad_norm, "tok_per_s": round(tps, 1), "tokens": self.tokens_seen,
            "train_time_s": round(self.train_time_s, 3), "utc": utc_now(), "session": self.session,
        })
        self.log.info("step %6d/%d (%5.1f%%) | loss %.4f | lr %.2e | gnorm %.2f | %s tok/s | eta %s",
                      self.step, cfg.max_steps, 100 * self.step / cfg.max_steps, loss, self._last_lr,
                      self._last_grad_norm, f"{tps:,.0f}", human_duration(eta))

    def _set_state(self, state: str, error: str | None = None) -> None:
        self.state = state
        self._last_error = error
        self._write_status(error=error)

    def _write_status(self, state: str | None = None, error: str | None = None) -> None:
        """The heartbeat: a small JSON file that says exactly where this run is right now."""
        if not self._owns_run:
            return
        cfg = self.cfg
        tps = self._throughput()
        remaining = max(0, cfg.max_steps - self.step) * cfg.tokens_per_step
        wall = self._wall()
        status = {
            "experiment": self.exp.name, "run": self.run.name, "state": state or self.state,
            "step": self.step, "max_steps": cfg.max_steps,
            "percent": round(100 * self.step / cfg.max_steps, 2),
            "tokens_seen": self.tokens_seen, "max_tokens": cfg.max_steps * cfg.tokens_per_step,
            "train_loss_ema": self.ema_loss, "last_val_loss": self.last_val_loss,
            "best_val_loss": None if math.isinf(self.best_val_loss) else self.best_val_loss,
            "tok_per_s": round(tps, 1), "eta_s": round(remaining / tps, 1) if tps > 0 else None,
            "train_time_s": round(self.train_time_s, 1), "wall_time_s": round(wall, 1),
            "est_cost_usd": round(wall / 3600 * self.usd_per_hour, 2) if self.usd_per_hour > 0 else None,
            "last_checkpoint_step": self._last_ckpt_step, "last_checkpoint_utc": self._last_ckpt_utc,
            "last_checkpoint_seconds": self._last_ckpt_seconds,
            "micro_batch_size": self.micro_bs, "compiled": self.compiled,
            "resumed_from": self.resumed_from, "mirror": {"target": self.mirror.description, **self.bg.stats()},
            "error": error, "session": self.session, "host": socket.gethostname(), "pid": os.getpid(),
            "code_version": code_version(), "updated_utc": utc_now(),
        }
        try:
            atomic_write_json(self.status_path, status)
        except OSError as e:
            self.log.error("could not write status file: %s", e)

    def _sync_small(self) -> None:
        """Queue a copy of the small files (status, metrics, log, config, result) to the mirror."""
        self._last_small_sync = time.monotonic()
        if not self.mirror.enabled or not self._owns_run:
            return
        files = [self.status_path, self.metrics_path, self.log_path, self.run_dir / "config.json",
                 self.result_path, self.run_dir / "last_failure.json", self.run_dir / "samples.txt"]
        self.bg.submit("small-files", lambda: self.mirror.upload_many(files, self.run_key))

    # --- checkpoints ----------------------------------------------------------

    def _payload(self) -> dict:
        return {
            "format": CHECKPOINT_FORMAT, "step": self.step, "tokens_seen": self.tokens_seen,
            "train_time_s": self.train_time_s, "wall_time_s": self._wall(),
            "best_val_loss": self.best_val_loss, "last_val_loss": self.last_val_loss, "ema_loss": self.ema_loss,
            "micro_batch_size": self.micro_bs, "compiled_sessions": list(self.compiled_sessions),
            "model": self.raw_model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "identity": self.identity, "identity_hash": self.identity_hash, "run": self.run.to_dict(),
            "experiment": self.exp.name, "code_version": code_version(), "torch_version": str(torch.__version__),
            "saved_utc": utc_now(),
        }

    def _checkpoint(self, reason: str, urgent: bool = False) -> None:
        """Save locally (atomically), then hand the file to the mirror.

        ``urgent`` is the stop-signal path: the upload gets a few seconds and
        then we leave regardless -- the local copy is what a restarted VM uses.
        """
        self.watchdog.kick("checkpoint")
        t0 = time.monotonic()
        try:
            path = save_checkpoint(self.ckpt_dir, self.step, self._payload(), keep_last=self.cfg.keep_checkpoints)
        except CheckpointError as e:
            self._ckpt_failures += 1
            self.log.error("CHECKPOINT FAILED (%d in a row): %s", self._ckpt_failures, e)
            if self._ckpt_failures >= 3 or urgent:
                raise
            return
        self._ckpt_failures = 0
        self._last_ckpt_time = time.monotonic()
        self._last_ckpt_step = self.step
        self._last_ckpt_utc = utc_now()
        self._last_ckpt_seconds = round(time.monotonic() - t0, 1)
        self.log.info("checkpoint saved at step %d (%s, %s, %.1fs)", self.step, reason,
                      human_bytes(path.stat().st_size), time.monotonic() - t0)
        if self.mirror.enabled:
            self.bg.submit("checkpoint", lambda: push_checkpoint(self.mirror, path, self.ckpt_key, keep_remote=2))
        self._write_status()
        self._sync_small()
        if urgent:
            # The local checkpoint is what a restarted VM uses; the upload is a bonus. A preempted VM
            # gives the whole process tree under 30 seconds, so do not spend long hoping.
            self.bg.drain(timeout=8.0)

    # --- finishing ------------------------------------------------------------

    def _finalize(self) -> None:
        cfg = self.cfg
        self._set_state("final evaluation")
        self._evaluate(final=False)  # last point of the learning curve (same subset as all the others)
        final_val = self._evaluate(final=True)

        hellaswag = None
        hellaswag_note = None
        if cfg.hellaswag:
            path = self.data.hellaswag_path()
            if path is None:
                hellaswag_note = "HellaSwag data is not part of this dataset"
                self.log.warning("%s; skipping", hellaswag_note)
            else:
                try:
                    self.watchdog.kick("hellaswag")
                    hellaswag = evaluate_hellaswag(
                        self.raw_model, load_hellaswag(path, cfg.hellaswag_examples), device=self.device,
                        block_size=self.run.model.block_size, autocast=self.autocast, on_batch=self.watchdog.kick,
                    )
                    self.log.info("HellaSwag accuracy %.4f (%d/%d)", hellaswag["accuracy"], hellaswag["correct"], hellaswag["n"])
                except Exception as e:  # noqa: BLE001 - a secondary metric must not sink a finished run
                    hellaswag_note = f"{type(e).__name__}: {e}"
                    self.log.error("HellaSwag evaluation failed (run still counts as complete): %s", hellaswag_note)

        if cfg.sample_tokens > 0:
            try:
                self.watchdog.kick("samples")
                self._write_samples()
            except Exception as e:  # noqa: BLE001
                self.log.warning("could not write text samples: %s: %s", type(e).__name__, e)

        steps = max(self.step, 1)
        result = {
            "status": "complete", "experiment": self.exp.name, "run": self.run.name, "notes": self.run.notes,
            "val_loss": final_val, "perplexity": math.exp(final_val),
            "best_periodic_val_loss": None if math.isinf(self.best_val_loss) else self.best_val_loss,
            "hellaswag": hellaswag, "hellaswag_note": hellaswag_note,
            "steps": self.step, "tokens_seen": self.tokens_seen,
            "train_time_s": round(self.train_time_s, 1), "wall_time_s": round(self._wall(), 1),
            "tok_per_s": round(self.tokens_seen / self.train_time_s, 1) if self.train_time_s > 0 else None,
            "ms_per_step": round(1000 * self.train_time_s / steps, 2),
            "n_params": self.n_params, "param_breakdown": self.raw_model.param_breakdown(),
            "kv_cache_floats_per_token": kv_cache_floats_per_token(self.run.model),
            "model": self.run.to_dict()["model"], "train": self.run.to_dict()["train"],
            "identity_hash": self.identity_hash, "data_fingerprint": self.data.fingerprint,
            "device": str(self.device), "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
            # `compiled` is true only if EVERY session of this run ran compiled; a run that fell back to
            # eager mode for part of the way has timings that are not comparable with the others.
            "amp": self.amp, "compiled": bool(self.compiled_sessions) and all(self.compiled_sessions),
            "compiled_sessions": list(self.compiled_sessions), "micro_batch_size": self.micro_bs,
            "peak_gpu_mem_bytes": torch.cuda.max_memory_allocated() if self.device.type == "cuda" else None,
            "torch_version": str(torch.__version__), "code_version": code_version(), "finished_utc": utc_now(),
        }
        atomic_write_json(self.result_path, result)
        self._set_state("complete")
        self.watchdog.stop()  # the run is done; a slow final upload must not be mistaken for a hang
        rotate(self.ckpt_dir, keep_last=1)  # only the final checkpoint is worth keeping from here on
        self.log.info("RUN COMPLETE: val loss %.4f | %s tokens in %s of training (%s tok/s)",
                      final_val, f"{self.tokens_seen:,}", human_duration(self.train_time_s),
                      f"{result['tok_per_s']:,.0f}" if result["tok_per_s"] else "?")
        self._sync_small()
        if self.mirror.enabled and not self.bg.drain(timeout=900.0):
            self.log.error("final mirror sync did not finish in time; the orchestrator will retry it")

    def _write_samples(self) -> None:
        if self.data.manifest.get("tokenizer") != "gpt2":
            return
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        prompts = ["The meaning of life is", "In a surprising discovery, scientists found that", "Once upon a time,"]
        lines = [f"# samples from {self.run.name} at step {self.step} (temperature 0.8, top-k 50)\n"]
        self.raw_model.eval()
        try:
            for i, prompt in enumerate(prompts):
                idx = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=self.device)
                gen = torch.Generator().manual_seed(1000 + i)
                with self.autocast():
                    out = self.raw_model.generate(idx, self.cfg.sample_tokens, temperature=0.8, top_k=50, generator=gen)
                lines.append(f"--- prompt: {prompt!r}\n{enc.decode(out[0].tolist())}\n")
                self.watchdog.kick()
        finally:
            self.raw_model.train()
        atomic_write_text(self.run_dir / "samples.txt", "\n".join(lines))

    # --- benchmark ------------------------------------------------------------

    def _benchmark(self, micro_steps: int) -> int:
        """Measure training throughput for this run's exact configuration, changing nothing on disk
        except benchmark.json. Used by the preflight to project time and cost before committing."""
        self.watchdog.start()
        self._setup()
        if self.faults.fires("benchcrash", 0):
            raise RuntimeError("injected crash in the dry run")
        t_compile = time.monotonic()
        self._prepare_model()
        compile_s = time.monotonic() - t_compile
        cfg = self.cfg
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        warm = min(3, micro_steps - 1)
        times = []
        for i in range(micro_steps):
            self.watchdog.kick("benchmark")
            x, y = self.data.train_batch(i, self.micro_bs, cfg.seq_len, cfg.seed)
            t0 = time.perf_counter()
            x, y = x.to(self.device), y.to(self.device)
            with self.autocast():
                _, loss, aux = self.model(x, y)
            (loss + aux).backward()
            if (i + 1) % max(1, cfg.batch_size // self.micro_bs) == 0 or i == micro_steps - 1:
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), cfg.grad_clip or 1.0)
                for group in self.optimizer.param_groups:
                    group["lr"] = 0.0  # exercise the optimizer without moving the weights meaningfully
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            if not math.isfinite(loss.item()):
                raise NonFiniteError(f"non-finite loss in benchmark at micro-step {i}")
            if i >= warm:
                times.append(time.perf_counter() - t0)
        tok_per_s = self.micro_bs * cfg.seq_len * len(times) / sum(times)
        result = {
            "run": self.run.name, "tok_per_s": round(tok_per_s, 1), "micro_batch_size": self.micro_bs,
            "compiled": self.compiled, "amp": self.amp, "device": str(self.device),
            "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
            "peak_gpu_mem_bytes": torch.cuda.max_memory_allocated() if self.device.type == "cuda" else None,
            "gpu_mem_total_bytes": torch.cuda.get_device_properties(0).total_memory if self.device.type == "cuda" else None,
            "setup_s": round(compile_s, 1), "n_params": self.n_params, "max_steps": cfg.max_steps,
            "tokens_per_run": cfg.max_steps * cfg.tokens_per_step,
            "projected_train_hours": cfg.max_steps * cfg.tokens_per_step / tok_per_s / 3600,
            "measured_utc": utc_now(),
        }
        atomic_write_json(self.run_dir / "benchmark.json", result)
        self.log.info("benchmark %s: %s tok/s (micro_batch %d, compiled=%s) -> %.2f h for this run's budget",
                      self.run.name, f"{tok_per_s:,.0f}", self.micro_bs, self.compiled, result["projected_train_hours"])
        print("BENCHMARK_RESULT " + json.dumps(result, sort_keys=True), flush=True)
        return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one run of an experiment (resumes automatically).")
    parser.add_argument("--experiment", required=True, help="experiment YAML")
    parser.add_argument("--run", required=True, help="name of the run inside the experiment")
    parser.add_argument("--work-dir", default="work")
    parser.add_argument("--mirror", default=os.environ.get("MGPT_MIRROR", ""), help="gs://bucket/prefix or a directory")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N",
                        help="only measure throughput over N micro-steps, then exit")
    args = parser.parse_args(argv)
    try:
        exp = load_experiment(args.experiment)
        run = exp.get_run(args.run)
        paths = Paths.for_experiment(args.work_dir, exp)
        mirror = make_mirror(args.mirror)
    except (ConfigError, MirrorError) as e:
        print(f"CONFIG ERROR: {e}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        trainer = Trainer(exp, run, paths, mirror)
    except (OSError, DataError) as e:
        print(f"ERROR: could not initialise the run: {e}", file=sys.stderr)
        return EXIT_FAILURE
    return trainer.execute(benchmark_micro_steps=args.benchmark)


if __name__ == "__main__":
    sys.exit(main())
