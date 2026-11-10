"""Checkpoints that cannot be half-written and cannot be silently corrupt.

Guarantees:

* A checkpoint file only ever appears under its final name complete: it is
  written to a temp file, flushed to disk, then renamed.
* Every checkpoint has a sidecar with its SHA-256 and size, written *after*
  the checkpoint. A checkpoint without a sidecar is treated as not existing.
* Loading verifies the hash first. If the newest checkpoint is damaged the
  loader falls back to the one before it.
* Rotation keeps the newest ``keep_last`` and never deletes the newest one.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import torch

from mgpt.utils import (
    atomic_write_json,
    free_disk_bytes,
    fsync_dir,
    human_bytes,
    read_json,
    sha256_file,
    utc_now,
)

CKPT_RE = re.compile(r"^ckpt_(\d{9})\.pt$")


class CheckpointError(RuntimeError):
    pass


def checkpoint_name(step: int) -> str:
    return f"ckpt_{step:09d}.pt"


def sidecar_path(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def step_of(path: Path) -> int:
    m = CKPT_RE.match(Path(path).name)
    if not m:
        raise CheckpointError(f"not a checkpoint file name: {path}")
    return int(m.group(1))


def list_checkpoints(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """All committed checkpoints (those with a sidecar), oldest first."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return []
    found = []
    for p in ckpt_dir.iterdir():
        m = CKPT_RE.match(p.name)
        if m and sidecar_path(p).exists():
            found.append((int(m.group(1)), p))
    return sorted(found)


def clean_stale_tmp(ckpt_dir: Path) -> None:
    """Remove leftovers from writes that were interrupted (crash, preemption)."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return
    for p in ckpt_dir.iterdir():
        if p.name.endswith((".tmp", ".partial")) or ".tmp." in p.name:
            try:
                p.unlink()
            except OSError:
                pass


def _remove(path: Path) -> None:
    for p in (sidecar_path(path), path):  # sidecar first: a .pt without sidecar is already "not there"
        try:
            p.unlink()
        except FileNotFoundError:
            pass


def rotate(ckpt_dir: Path, keep_last: int) -> list[Path]:
    """Delete all but the newest ``keep_last`` committed checkpoints. Returns what was removed."""
    keep_last = max(1, keep_last)
    committed = list_checkpoints(ckpt_dir)
    removed = []
    for _, path in committed[:-keep_last]:
        _remove(path)
        removed.append(path)
    # Uncommitted .pt files (no sidecar) older than the newest committed one are debris.
    if committed:
        newest_step = committed[-1][0]
        for p in Path(ckpt_dir).iterdir():
            m = CKPT_RE.match(p.name)
            if m and not sidecar_path(p).exists() and int(m.group(1)) < newest_step:
                _remove(p)
                removed.append(p)
    return removed


_PLAIN_SCALARS = (str, int, float, bool, type(None))


def assert_loadable(obj: Any, where: str = "payload") -> None:
    """Refuse to save anything the safe loader would refuse to load.

    Checkpoints are read back with ``weights_only=True``, which only accepts
    tensors and plain containers/scalars. A stray rich object (even a ``str``
    subclass such as ``torch.__version__``) would produce a file that saves
    fine and then cannot be resumed from -- so it is rejected here, at save time.
    """
    if isinstance(obj, torch.Tensor) or type(obj) in _PLAIN_SCALARS:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if type(k) not in (str, int):
                raise CheckpointError(f"{where}: dict key {k!r} has unsupported type {type(k).__name__}")
            assert_loadable(v, f"{where}[{k!r}]")
        return
    if type(obj) in (list, tuple):
        for i, v in enumerate(obj):
            assert_loadable(v, f"{where}[{i}]")
        return
    raise CheckpointError(f"{where}: type {type(obj).__module__}.{type(obj).__name__} cannot be stored in a checkpoint")


def save_checkpoint(ckpt_dir: Path, step: int, payload: dict[str, Any], keep_last: int = 2) -> Path:
    """Atomically write ``payload`` as the checkpoint for ``step`` and rotate old ones."""
    assert_loadable(payload)
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clean_stale_tmp(ckpt_dir)
    final = ckpt_dir / checkpoint_name(step)
    tmp = ckpt_dir / (final.name + ".tmp")

    # Make room *before* writing if the disk is nearly full: dropping to a single
    # older checkpoint is better than failing to write the new one.
    committed = list_checkpoints(ckpt_dir)
    if committed:
        need = int(committed[-1][1].stat().st_size * 1.1)
        if free_disk_bytes(ckpt_dir) < need:
            rotate(ckpt_dir, keep_last=1)
        if free_disk_bytes(ckpt_dir) < need:
            raise CheckpointError(
                f"not enough disk space for a checkpoint in {ckpt_dir}: need about {human_bytes(need)}, "
                f"have {human_bytes(free_disk_bytes(ckpt_dir))}"
            )

    try:
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        digest = sha256_file(tmp)
        size = tmp.stat().st_size
        os.replace(tmp, final)
        atomic_write_json(sidecar_path(final), {"sha256": digest, "size": size, "step": step, "saved_utc": utc_now()})
        fsync_dir(ckpt_dir)
    except OSError as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise CheckpointError(f"failed to write checkpoint {final}: {e}") from e

    rotate(ckpt_dir, keep_last)
    return final


def verify_checkpoint(path: Path) -> tuple[bool, str]:
    """Check a checkpoint against its sidecar. Returns (ok, reason)."""
    path = Path(path)
    if not path.exists():
        return False, "file missing"
    meta = read_json(sidecar_path(path))
    if not isinstance(meta, dict) or "sha256" not in meta:
        return False, "sidecar missing or unreadable (write was interrupted)"
    size = path.stat().st_size
    if "size" in meta and size != meta["size"]:
        return False, f"size is {size}, expected {meta['size']} (truncated?)"
    if sha256_file(path) != meta["sha256"]:
        return False, "sha256 mismatch (corrupt)"
    return True, "ok"


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Verify, then load. Raises :class:`CheckpointError` if anything is off."""
    ok, reason = verify_checkpoint(path)
    if not ok:
        raise CheckpointError(f"{path}: {reason}")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as e:
        raise CheckpointError(f"{path}: passed checksum but failed to deserialise: {e}") from e
    if not isinstance(payload, dict) or "step" not in payload:
        raise CheckpointError(f"{path}: not a training checkpoint")
    return payload


def load_latest_valid(
    ckpt_dir: Path, map_location: str | torch.device = "cpu", log: logging.Logger | None = None
) -> tuple[dict[str, Any] | None, Path | None]:
    """Load the newest checkpoint that verifies, skipping (and reporting) damaged ones."""
    for step, path in reversed(list_checkpoints(ckpt_dir)):
        try:
            return load_checkpoint(path, map_location), path
        except CheckpointError as e:
            if log is not None:
                log.error("REJECTED checkpoint at step %d: %s -- falling back to an older one", step, e)
    return None, None
