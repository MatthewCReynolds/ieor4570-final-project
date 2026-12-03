"""The mirror: a second copy of everything important, somewhere that outlives the machine.

On Google Cloud the mirror is a GCS bucket; in tests (and for anyone who just
wants a second disk) it is a directory. The training code only talks to the
small :class:`Mirror` interface.

Two rules shape this file:

1. **The mirror must never be the reason training dies.** During training all
   mirror work runs on a background thread (:class:`BackgroundSync`); failures
   are logged, counted and surfaced in the status file, and training carries on
   with its local checkpoints.

2. **"Not found" is only believed from a healthy mirror.** A flaky network
   answer that looks like "no checkpoint here" must not make a resumed run
   start from scratch and overwrite hours of work. So :meth:`Mirror.probe`
   does a real write/read round trip first, and pushing a checkpoint never
   deletes a remote checkpoint that is *newer* than the one being pushed.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from mgpt.checkpoint import sidecar_path, step_of
from mgpt.utils import atomic_write_json, read_json, retry, sha256_file, utc_now


class MirrorError(RuntimeError):
    pass


class Mirror:
    """Key/value file store. Keys are slash-separated relative paths."""

    enabled = True
    description = "mirror"

    def upload(self, local: Path, key: str) -> None:
        raise NotImplementedError

    def download(self, key: str, local: Path) -> bool:
        """Fetch ``key`` to ``local`` atomically. Returns False if the key does not exist."""
        raise NotImplementedError

    def read_text(self, key: str) -> str | None:
        """Contents of ``key``, or None if it does not exist."""
        raise NotImplementedError

    def write_text(self, key: str, text: str) -> None:
        raise NotImplementedError

    def delete(self, key: str) -> None:
        """Remove ``key``. Removing something that is already gone is not an error."""
        raise NotImplementedError

    def upload_many(self, locals_: list[Path], key_dir: str) -> None:
        """Upload several files into ``key_dir`` keeping their names. Files that do not exist are skipped."""
        for p in locals_:
            if Path(p).is_file():
                self.upload(p, f"{key_dir}/{p.name}")

    def read_json(self, key: str) -> dict | list | None:
        text = self.read_text(key)
        if text is None:
            return None
        try:
            return json.loads(text)
        except ValueError as e:
            raise MirrorError(f"{self.description}: {key} is not valid JSON: {e}") from e

    def probe(self) -> None:
        """Prove the mirror works right now: write, read back, compare, delete."""
        key = f"_probe/{uuid.uuid4().hex}.txt"
        token = f"mgpt-probe {uuid.uuid4().hex} {utc_now()}"
        self.write_text(key, token)
        got = self.read_text(key)
        if got is None or got.strip() != token:
            raise MirrorError(f"{self.description}: wrote a probe object but read back {got!r}")
        self.delete(key)
        if self.read_text(key) is not None:
            raise MirrorError(f"{self.description}: probe object still readable after delete")


class NullMirror(Mirror):
    """No mirror configured. Everything is a no-op; nothing is ever found."""

    enabled = False
    description = "no mirror"

    def upload(self, local: Path, key: str) -> None:
        pass

    def download(self, key: str, local: Path) -> bool:
        return False

    def read_text(self, key: str) -> str | None:
        return None

    def write_text(self, key: str, text: str) -> None:
        pass

    def delete(self, key: str) -> None:
        pass

    def probe(self) -> None:
        pass


class DirMirror(Mirror):
    """Mirror into another directory (a second disk, a mounted share, or a test folder)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.description = f"directory mirror {self.root}"

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root != path and self.root not in path.parents:
            raise MirrorError(f"key escapes the mirror root: {key}")
        return path

    def upload(self, local: Path, key: str) -> None:
        dst = self._path(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            shutil.copyfile(local, tmp)
            os.replace(tmp, dst)
        except OSError as e:
            raise MirrorError(f"{self.description}: upload of {local} failed: {e}") from e
        finally:
            if tmp.exists():
                tmp.unlink()

    def download(self, key: str, local: Path) -> bool:
        src = self._path(key)
        if not src.is_file():
            return False
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".partial")
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, local)
        except OSError as e:
            raise MirrorError(f"{self.description}: download of {key} failed: {e}") from e
        return True

    def read_text(self, key: str) -> str | None:
        src = self._path(key)
        if not src.is_file():
            return None
        return src.read_text(encoding="utf-8")

    def write_text(self, key: str, text: str) -> None:
        dst = self._path(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dst)

    def delete(self, key: str) -> None:
        try:
            self._path(key).unlink()
        except FileNotFoundError:
            pass


# Phrases the gcloud CLI uses when an object simply is not there. Anything
# else (timeouts, 5xx, auth problems) is an error and gets retried. Deliberately
# phrases, not the bare number "404": object names such as ckpt_000004040.pt
# contain it, and gcloud echoes the URL in unrelated error messages.
_NOT_FOUND_MARKERS = ("matched no objects", "no urls matched", "notfound", "not_found", "not found")


class GCSMirror(Mirror):
    """Mirror into a Google Cloud Storage bucket through the ``gcloud storage`` CLI.

    Uses only four long-stable commands -- ``cp``, ``cat``, ``ls``, ``rm`` --
    and relies on the CLI's built-in end-to-end checksum validation for
    transfers. Authentication is whatever gcloud already has (on a VM: the
    instance's service account).
    """

    def __init__(self, url: str, *, attempts: int = 4, timeout_s: float = 1800.0, small_timeout_s: float = 120.0):
        if not url.startswith("gs://") or len(url) <= len("gs://"):
            raise MirrorError(f"GCS mirror URL must look like gs://bucket[/prefix], got {url!r}")
        self.url = url.rstrip("/")
        self.attempts = attempts
        self.timeout_s = timeout_s
        self.small_timeout_s = small_timeout_s
        self.description = f"GCS mirror {self.url}"
        self.gcloud = shutil.which("gcloud")
        if self.gcloud is None:
            raise MirrorError("the `gcloud` CLI is not on PATH, cannot use a gs:// mirror")
        self._log = logging.getLogger("mgpt")

    def _url(self, key: str) -> str:
        if key.startswith("/") or ".." in key.split("/"):
            raise MirrorError(f"bad mirror key: {key!r}")
        return f"{self.url}/{key}"

    def _run(self, args: list[str], timeout: float) -> subprocess.CompletedProcess:
        env = dict(os.environ, CLOUDSDK_CORE_DISABLE_PROMPTS="1")
        try:
            return subprocess.run(
                [self.gcloud, "storage", *args], capture_output=True, text=True, timeout=timeout,
                env=env, stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as e:
            raise MirrorError(f"gcloud storage {args[0]} timed out after {timeout:.0f}s") from e
        except OSError as e:
            raise MirrorError(f"could not run gcloud: {e}") from e

    @staticmethod
    def _is_not_found(proc: subprocess.CompletedProcess) -> bool:
        text = (proc.stderr or "").lower()
        return proc.returncode != 0 and any(m in text for m in _NOT_FOUND_MARKERS)

    def _fail(self, what: str, proc: subprocess.CompletedProcess) -> MirrorError:
        tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
        return MirrorError(f"{what} failed (exit {proc.returncode}): {tail[:500]}")

    def _retry(self, fn: Callable, what: str):
        return retry(fn, what=what, attempts=self.attempts, exceptions=(MirrorError,), log=self._log)

    def upload(self, local: Path, key: str) -> None:
        local = Path(local)
        if not local.is_file():
            raise MirrorError(f"cannot upload {local}: no such file")
        url = self._url(key)

        def once():
            proc = self._run(["cp", str(local), url], self.timeout_s)
            if proc.returncode != 0:
                raise self._fail(f"upload {local.name} -> {url}", proc)

        self._retry(once, f"upload {local.name}")

    def upload_many(self, locals_: list[Path], key_dir: str) -> None:
        files = [str(p) for p in locals_ if Path(p).is_file()]
        if not files:
            return
        url = self._url(key_dir) + "/"

        def once():
            proc = self._run(["cp", *files, url], self.timeout_s)
            if proc.returncode != 0:
                raise self._fail(f"upload {len(files)} files -> {url}", proc)

        self._retry(once, f"upload {len(files)} files")

    def download(self, key: str, local: Path) -> bool:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".partial")
        url = self._url(key)

        def once() -> bool:
            if tmp.exists():
                tmp.unlink()
            proc = self._run(["cp", url, str(tmp)], self.timeout_s)
            if proc.returncode != 0:
                if self._is_not_found(proc):
                    return False
                raise self._fail(f"download {url}", proc)
            if not tmp.is_file():
                raise MirrorError(f"download {url} reported success but produced no file")
            os.replace(tmp, local)
            return True

        try:
            return self._retry(once, f"download {key}")
        finally:
            if tmp.exists():
                tmp.unlink()

    def read_text(self, key: str) -> str | None:
        url = self._url(key)

        def once() -> str | None:
            proc = self._run(["cat", url], self.small_timeout_s)
            if proc.returncode != 0:
                if self._is_not_found(proc):
                    return None
                raise self._fail(f"read {url}", proc)
            return proc.stdout

        return self._retry(once, f"read {key}")

    def write_text(self, key: str, text: str) -> None:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="mgpt-mirror-") as d:
            tmp = Path(d) / Path(key).name
            tmp.write_text(text, encoding="utf-8")
            self.upload(tmp, key)

    def delete(self, key: str) -> None:
        url = self._url(key)

        def once():
            proc = self._run(["rm", url], self.small_timeout_s)
            if proc.returncode != 0 and not self._is_not_found(proc):
                raise self._fail(f"delete {url}", proc)

        self._retry(once, f"delete {key}")


def make_mirror(spec: str | None) -> Mirror:
    """``gs://bucket/prefix`` -> GCS, a path -> directory mirror, empty/None -> no mirror."""
    if not spec or spec.strip().lower() in ("none", "off"):
        return NullMirror()
    spec = spec.strip()
    if spec.startswith("gs://"):
        return GCSMirror(spec)
    if "://" in spec:
        raise MirrorError(f"unsupported mirror location: {spec!r} (use gs://bucket/prefix or a directory path)")
    return DirMirror(spec)


# --------------------------------------------------------------------------
# Background worker
# --------------------------------------------------------------------------


class BackgroundSync:
    """Runs mirror jobs on one worker thread so training never waits on the network.

    Jobs are keyed; submitting a key that is still waiting replaces the waiting
    job (only the newest status file / checkpoint matters). A job that raises is
    logged and counted, never propagated.
    """

    def __init__(self, log: logging.Logger | None = None):
        self._log = log or logging.getLogger("mgpt")
        self._pending: OrderedDict[str, Callable[[], None]] = OrderedDict()
        self._cv = threading.Condition()
        self._busy = False
        self._closed = False
        self.failures = 0
        self.successes = 0
        self.consecutive_failures = 0
        self.last_success_utc: str | None = None
        self.last_error: str | None = None
        self._thread = threading.Thread(target=self._work, name="mgpt-mirror", daemon=True)
        self._thread.start()

    def submit(self, key: str, fn: Callable[[], None]) -> None:
        with self._cv:
            if self._closed:
                return
            self._pending.pop(key, None)
            self._pending[key] = fn
            self._cv.notify_all()

    def _work(self) -> None:
        while True:
            with self._cv:
                while not self._pending and not self._closed:
                    self._cv.wait()
                if not self._pending and self._closed:
                    return
                key, fn = self._pending.popitem(last=False)
                self._busy = True
            try:
                fn()
                self.successes += 1
                self.consecutive_failures = 0
                self.last_success_utc = utc_now()
            except Exception as e:  # noqa: BLE001 - by design: the mirror must never kill training
                self.failures += 1
                self.consecutive_failures += 1
                self.last_error = f"{key}: {type(e).__name__}: {e}"[:400]
                self._log.error("MIRROR job '%s' failed (training continues): %s", key, self.last_error)
            finally:
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()

    def drain(self, timeout: float | None = None) -> bool:
        """Wait until every submitted job has finished. Returns False on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while self._pending or self._busy:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cv.wait(remaining)
        return True

    def close(self, timeout: float | None = 60.0) -> bool:
        ok = self.drain(timeout)
        with self._cv:
            self._closed = True
            self._pending.clear()
            self._cv.notify_all()
        return ok

    def stats(self) -> dict:
        return {
            "failures": self.failures,
            "successes": self.successes,
            "consecutive_failures": self.consecutive_failures,
            "last_success_utc": self.last_success_utc,
            "last_error": self.last_error,
        }


# --------------------------------------------------------------------------
# Checkpoints on the mirror
# --------------------------------------------------------------------------

INDEX_NAME = "INDEX.json"


def _read_index(mirror: Mirror, key_dir: str) -> list[dict]:
    raw = mirror.read_json(f"{key_dir}/{INDEX_NAME}")
    if raw is None:
        return []
    entries = raw.get("checkpoints") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        raise MirrorError(f"{key_dir}/{INDEX_NAME} has an unexpected structure")
    return [e for e in entries if isinstance(e, dict) and {"name", "step", "sha256"} <= set(e)]


def adopt_copied_checkpoints(ckpt_dir: Path) -> tuple[list[Path], list[str]]:
    """Make checkpoints copied straight out of the bucket loadable here (used by cloud/fetch_results.sh).

    The bucket keeps checksums in ``INDEX.json``, not in per-file sidecars, and a
    checkpoint without a sidecar is treated as not existing. Each listed file is
    re-hashed against the index before its sidecar is written, so a damaged
    download still fails to load. Returns (adopted paths, problems).
    """
    ckpt_dir = Path(ckpt_dir)
    raw = read_json(ckpt_dir / INDEX_NAME)
    entries = raw.get("checkpoints") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        return [], ([f"{ckpt_dir / INDEX_NAME}: missing or unreadable"] if ckpt_dir.is_dir() else [])
    adopted, problems = [], []
    for entry in entries:
        if not (isinstance(entry, dict) and {"name", "step", "sha256"} <= set(entry)):
            continue
        path = ckpt_dir / str(entry["name"])
        if not path.is_file():
            continue  # fetched without --with-checkpoints, or rotated away since
        old = read_json(sidecar_path(path))
        if isinstance(old, dict) and old.get("sha256") == entry["sha256"] and old.get("size") == path.stat().st_size:
            adopted.append(path)
            continue
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            problems.append(f"{path}: sha256 does not match the bucket's index (damaged download; fetch again)")
            continue
        atomic_write_json(sidecar_path(path), {"sha256": digest, "size": path.stat().st_size, "step": int(entry["step"]),
                                               "saved_utc": utc_now(), "restored_from": f"copy checked against {INDEX_NAME}"})
        adopted.append(path)
    return adopted, problems


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Mirror utilities run on the laptop.")
    parser.add_argument("--adopt-checkpoints", nargs="+", metavar="CKPT_DIR", required=True,
                        help="checkpoint folders copied from the bucket: verify against INDEX.json, write sidecars")
    args = parser.parse_args(argv)
    total, failed = 0, []
    for d in args.adopt_checkpoints:
        adopted, problems = adopt_copied_checkpoints(Path(d))
        total += len(adopted)
        failed += problems
    for p in failed:
        print(f"PROBLEM: {p}")
    print(f"{total} checkpoint(s) verified against the bucket's index and ready to load")
    return 1 if failed else 0


def remote_latest_step(mirror: Mirror, key_dir: str) -> int:
    """Step of the newest checkpoint on the mirror, or -1 if there is none."""
    entries = _read_index(mirror, key_dir)
    return max((int(e["step"]) for e in entries), default=-1)


def push_checkpoint(mirror: Mirror, local_ckpt: Path, key_dir: str, keep_remote: int = 2) -> None:
    """Upload a checkpoint, then commit it by rewriting the index.

    The index is written only after the upload succeeded, so a reader never
    sees an entry for a file that is not fully there. Older remote checkpoints
    are pruned afterwards -- but never one with a *higher* step than this one.
    """
    if not mirror.enabled:
        return
    local_ckpt = Path(local_ckpt)
    meta = read_json(sidecar_path(local_ckpt))
    if not isinstance(meta, dict) or "sha256" not in meta:
        raise MirrorError(f"{local_ckpt} has no sidecar; refusing to mirror an uncommitted checkpoint")
    step = step_of(local_ckpt)
    entries = _read_index(mirror, key_dir)

    mirror.upload(local_ckpt, f"{key_dir}/{local_ckpt.name}")

    entries = [e for e in entries if e["name"] != local_ckpt.name]
    entries.append({"name": local_ckpt.name, "step": step, "sha256": meta["sha256"], "size": meta.get("size")})
    entries.sort(key=lambda e: int(e["step"]))
    older = [e for e in entries if int(e["step"]) <= step]
    newer = [e for e in entries if int(e["step"]) > step]
    keep = older[-max(1, keep_remote):] + newer
    drop = older[: -max(1, keep_remote)]
    mirror.write_text(
        f"{key_dir}/{INDEX_NAME}", json.dumps({"checkpoints": keep, "updated_utc": utc_now()}, indent=2) + "\n"
    )
    for e in drop:
        try:
            mirror.delete(f"{key_dir}/{e['name']}")
        except MirrorError:
            pass  # an orphaned object costs pennies; never fail the push over it


def fetch_latest_checkpoint(
    mirror: Mirror, key_dir: str, local_dir: Path, newer_than: int = -1, log: logging.Logger | None = None
) -> Path | None:
    """Download the newest remote checkpoint with step > ``newer_than`` that verifies.

    Falls back to older remote checkpoints if the newest fails its checksum.
    Returns the local path (with a sidecar written next to it), or None.
    """
    if not mirror.enabled:
        return None
    log = log or logging.getLogger("mgpt")
    local_dir = Path(local_dir)
    for entry in sorted(_read_index(mirror, key_dir), key=lambda e: -int(e["step"])):
        if int(entry["step"]) <= newer_than:
            break
        dst = local_dir / entry["name"]
        try:
            if not mirror.download(f"{key_dir}/{entry['name']}", dst):
                log.error("mirror index lists %s but the object is missing", entry["name"])
                continue
            digest = sha256_file(dst)
            if digest != entry["sha256"]:
                log.error("mirror copy of %s is corrupt (sha256 mismatch); trying an older one", entry["name"])
                dst.unlink()
                continue
        except MirrorError as e:
            log.error("could not fetch %s from the mirror: %s", entry["name"], e)
            continue
        atomic_write_json(
            sidecar_path(dst),
            {"sha256": digest, "size": dst.stat().st_size, "step": int(entry["step"]), "saved_utc": utc_now(),
             "restored_from": mirror.description},
        )
        return dst
    return None


if __name__ == "__main__":
    import sys

    sys.exit(main())
