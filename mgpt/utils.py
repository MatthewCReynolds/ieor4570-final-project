"""Small building blocks used everywhere: atomic file writes, checksums,
retries, logging, exit codes.

Everything that writes a file another step depends on goes through the atomic
helpers here, so a crash at any instant leaves either the old file or the new
file on disk -- never a half-written one.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

# --- Process exit codes -----------------------------------------------------
# The orchestrator and the VM supervisor decide what to do next from these, so
# they are part of the contract between the pieces. Do not renumber.
EXIT_OK = 0  # finished successfully
EXIT_FAILURE = 1  # unexpected error; worth retrying a bounded number of times
EXIT_CONFIG = 2  # bad configuration; retrying cannot help
EXIT_HANG = 3  # watchdog saw no progress and killed the process
EXIT_NONFINITE = 4  # loss or gradient became NaN/inf
EXIT_MIRROR_DOWN = 6  # the mirror is unreachable and starting blind would risk overwriting progress; nothing was trained
EXIT_DONE_WITH_FAILURES = 10  # experiment finished but at least one run failed
EXIT_BUDGET = 20  # stopped by the spending guard
EXIT_FATAL = 30  # gave up: sessions kept dying without making progress; a human has to look
EXIT_PREEMPTED = 75  # stopped by SIGTERM/SIGINT after saving a checkpoint


def utc_now() -> str:
    """Current UTC time as an ISO-8601 string with second precision."""
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(stamp: str) -> float:
    """Inverse of :func:`utc_now`: ISO string -> seconds since the epoch."""
    return _dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.UTC).timestamp()


# --- Atomic writes ----------------------------------------------------------


def fsync_dir(path: Path) -> None:
    """Flush a directory entry to disk so a rename survives power loss."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # some filesystems do not support fsync on directories
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so readers see the old or the new content, never a mix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    fsync_dir(path.parent)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "item"):  # numpy / torch scalars
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON file, returning ``default`` if it is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


class JsonlWriter:
    """Append-only JSON-lines log that survives crashes.

    Each record is flushed and fsynced. If a previous process died mid-line,
    the dangling partial line is terminated first so it cannot swallow the next
    record; :func:`read_jsonl` then skips it.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    with open(self.path, "ab") as g:
                        g.write(b"\n")

    def write(self, record: dict) -> None:
        line = json.dumps(record, sort_keys=True, default=_json_default) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON-lines file, silently skipping lines that are not valid JSON objects."""
    out: list[dict] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        pass
    return out


def dedupe_metrics(records: Iterable[dict]) -> list[dict]:
    """Keep the last record for each (kind, step).

    A resumed run re-logs the steps between its last checkpoint and the moment
    it died. The log itself is never rewritten; readers call this instead.
    """
    latest: dict[tuple[str, int], dict] = {}
    for rec in records:
        if "kind" in rec and "step" in rec:
            latest[(str(rec["kind"]), int(rec["step"]))] = rec
    return sorted(latest.values(), key=lambda r: (int(r["step"]), str(r["kind"])))


# --- Checksums --------------------------------------------------------------


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_bytes)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- Retry ------------------------------------------------------------------


def retry(
    fn: Callable[[], T],
    *,
    what: str,
    attempts: int = 4,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    log: logging.Logger | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn`` up to ``attempts`` times with exponential backoff and jitter."""
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    # Test hook: lets the test-suite shrink the waits inside subprocesses it cannot monkeypatch.
    scale = float(os.environ.get("MGPT_RETRY_DELAY_SCALE", "1") or 1)
    base_delay, max_delay = base_delay * scale, max_delay * scale
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except exceptions as e:
            if attempt == attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay *= 0.5 + random.random() * 0.5
            if log is not None:
                log.warning(
                    "%s failed (attempt %d/%d): %s -- retrying in %.1fs",
                    what, attempt, attempts, _one_line(e), delay,
                )
            sleep(delay)
    raise AssertionError("unreachable")


def _one_line(e: BaseException, limit: int = 300) -> str:
    text = f"{type(e).__name__}: {e}".replace("\n", " | ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --- Logging ----------------------------------------------------------------


class _UTCFormatter(logging.Formatter):
    converter = time.gmtime


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure the ``mgpt`` logger: stdout plus (optionally) an append-mode file."""
    logger = logging.getLogger("mgpt")
    logger.setLevel(level)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = _UTCFormatter("%(asctime)sZ %(levelname)-7s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("mgpt")


# --- Misc -------------------------------------------------------------------


def code_version() -> str:
    """Identify the code that is running: env var set by the VM launcher, else git."""
    env = os.environ.get("MGPT_CODE_VERSION")
    if env:
        return env
    repo = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def free_disk_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def total_ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def human_duration(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "?"
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"
