"""Checkpoints: atomic, checksummed, rotated, and recoverable when damaged."""

from __future__ import annotations

import pytest
import torch

from mgpt import checkpoint as ck
from mgpt.checkpoint import (
    CheckpointError,
    checkpoint_name,
    list_checkpoints,
    load_checkpoint,
    load_latest_valid,
    save_checkpoint,
    sidecar_path,
    verify_checkpoint,
)
from mgpt.utils import read_json


def payload(step: int) -> dict:
    return {"step": step, "model": {"w": torch.full((64, 64), float(step))}, "note": "x", "nested": {"a": [1, 2.5, None, True]}}


def test_save_load_round_trip(tmp_path):
    path = save_checkpoint(tmp_path, 7, payload(7))
    assert path.name == "ckpt_000000007.pt"
    meta = read_json(sidecar_path(path))
    assert meta["step"] == 7 and meta["size"] == path.stat().st_size and len(meta["sha256"]) == 64
    got = load_checkpoint(path)
    assert got["step"] == 7 and torch.equal(got["model"]["w"], payload(7)["model"]["w"])
    assert got["nested"] == {"a": [1, 2.5, None, True]}
    assert verify_checkpoint(path) == (True, "ok")
    assert not [p for p in tmp_path.iterdir() if "tmp" in p.name], "temp files must not be left behind"


def test_rotation_keeps_newest(tmp_path):
    for step in (1, 2, 3, 4, 5):
        save_checkpoint(tmp_path, step, payload(step), keep_last=2)
    assert [s for s, _ in list_checkpoints(tmp_path)] == [4, 5]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "ckpt_000000004.pt", "ckpt_000000004.pt.sha256", "ckpt_000000005.pt", "ckpt_000000005.pt.sha256",
    ]


def test_keep_last_is_at_least_one(tmp_path):
    save_checkpoint(tmp_path, 1, payload(1), keep_last=0)
    save_checkpoint(tmp_path, 2, payload(2), keep_last=0)
    assert [s for s, _ in list_checkpoints(tmp_path)] == [2]


@pytest.mark.parametrize("damage", ["flip", "truncate", "delete_sidecar", "garbage_sidecar", "empty"])
def test_damaged_newest_checkpoint_falls_back_to_previous(tmp_path, damage, caplog):
    save_checkpoint(tmp_path, 10, payload(10))
    newest = save_checkpoint(tmp_path, 20, payload(20))
    data = newest.read_bytes()
    if damage == "flip":
        corrupted = bytearray(data)
        corrupted[len(corrupted) // 2] ^= 0x01  # a single flipped bit
        newest.write_bytes(bytes(corrupted))
    elif damage == "truncate":
        newest.write_bytes(data[: len(data) // 2])
    elif damage == "delete_sidecar":
        sidecar_path(newest).unlink()
    elif damage == "garbage_sidecar":
        sidecar_path(newest).write_text("{not json")
    elif damage == "empty":
        newest.write_bytes(b"")

    with pytest.raises(CheckpointError):
        load_checkpoint(newest)
    import logging

    with caplog.at_level(logging.ERROR, logger="mgpt"):
        got, path = load_latest_valid(tmp_path, log=logging.getLogger("mgpt"))
    assert got["step"] == 10 and path.name == checkpoint_name(10)


def test_all_checkpoints_damaged_returns_none(tmp_path):
    for step in (1, 2):
        p = save_checkpoint(tmp_path, step, payload(step))
        p.write_bytes(b"junk")
    assert load_latest_valid(tmp_path) == (None, None)
    assert load_latest_valid(tmp_path / "does-not-exist") == (None, None)


def test_interrupted_write_leaves_previous_checkpoint_intact(tmp_path, monkeypatch):
    """Simulate dying in the middle of torch.save: the old checkpoint must still be the newest valid one."""
    save_checkpoint(tmp_path, 1, payload(1))

    def boom(obj, f, *a, **k):
        f.write(b"partial bytes")
        raise KeyboardInterrupt  # stands in for the process being killed mid-write

    monkeypatch.setattr(ck.torch, "save", boom)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(tmp_path, 2, payload(2))
    monkeypatch.undo()

    assert (tmp_path / "ckpt_000000002.pt.tmp").exists()  # debris from the "crash"
    got, _ = load_latest_valid(tmp_path)
    assert got["step"] == 1
    # The next successful save cleans the debris up.
    save_checkpoint(tmp_path, 3, payload(3))
    assert not (tmp_path / "ckpt_000000002.pt.tmp").exists()
    assert [s for s, _ in list_checkpoints(tmp_path)] == [1, 3]


def test_crash_between_rename_and_sidecar_is_ignored_then_cleaned(tmp_path):
    save_checkpoint(tmp_path, 1, payload(1))
    orphan = tmp_path / checkpoint_name(2)
    torch.save(payload(2), orphan)  # renamed into place but the sidecar never got written
    assert [s for s, _ in list_checkpoints(tmp_path)] == [1]
    got, _ = load_latest_valid(tmp_path)
    assert got["step"] == 1
    save_checkpoint(tmp_path, 3, payload(3))
    assert not orphan.exists(), "an uncommitted checkpoint older than the newest should be removed"


def test_write_error_raises_checkpoint_error_and_cleans_up(tmp_path, monkeypatch):
    def enospc(obj, f, *a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ck.torch, "save", enospc)
    with pytest.raises(CheckpointError, match="No space left"):
        save_checkpoint(tmp_path, 1, payload(1))
    assert list(tmp_path.iterdir()) == []


def test_low_disk_space_drops_to_one_checkpoint_then_refuses(tmp_path, monkeypatch):
    for step in (1, 2):
        save_checkpoint(tmp_path, step, payload(step), keep_last=2)
    size = (tmp_path / checkpoint_name(2)).stat().st_size
    # Report "not enough room" until only one checkpoint is left on disk.
    monkeypatch.setattr(ck, "free_disk_bytes", lambda p: size * 10 if len(list_checkpoints(tmp_path)) <= 1 else 0)
    save_checkpoint(tmp_path, 3, payload(3), keep_last=2)
    assert [s for s, _ in list_checkpoints(tmp_path)] == [2, 3]

    monkeypatch.setattr(ck, "free_disk_bytes", lambda p: 0)
    with pytest.raises(CheckpointError, match="not enough disk space"):
        save_checkpoint(tmp_path, 4, payload(4), keep_last=2)
    got, _ = load_latest_valid(tmp_path)
    assert got["step"] == 3, "a refused save must not cost us the checkpoints we already have"


def test_unloadable_payloads_are_rejected_at_save_time(tmp_path):
    """A checkpoint that saves but cannot be loaded is the worst kind. Catch it when writing, not when resuming.

    (Found the hard way: torch.__version__ is a str *subclass* the safe loader refuses.)
    """
    from pathlib import Path

    for bad, where in [
        ({"step": 1, "v": torch.__version__}, "payload['v']"),
        ({"step": 1, "p": Path("/x")}, "payload['p']"),
        ({"step": 1, "nested": {"deep": [1, {2, 3}]}}, "payload['nested']['deep'][1]"),
        ({"step": 1, ("tuple", "key"): 1}, "dict key"),
    ]:
        with pytest.raises(CheckpointError, match="unsupported type|cannot be stored") as err:
            save_checkpoint(tmp_path, 1, bad)
        assert where in str(err.value)
    assert list(tmp_path.iterdir()) == [], "nothing may be written for a rejected payload"
    # Everything a real training payload contains is fine.
    import collections

    ok = {"step": 2, "sd": collections.OrderedDict(w=torch.ones(2)), "opt": {"groups": [{"lr": 0.1, "betas": (0.9, 0.95)}]},
          "v": str(torch.__version__), "none": None, 0: "int keys are fine"}
    assert load_checkpoint(save_checkpoint(tmp_path, 2, ok))["v"] == str(torch.__version__)


def test_non_checkpoint_files_are_ignored(tmp_path):
    (tmp_path / "notes.txt").write_text("hi")
    (tmp_path / "ckpt_12.pt").write_text("wrong name")
    save_checkpoint(tmp_path, 1, payload(1))
    assert [s for s, _ in list_checkpoints(tmp_path)] == [1]
    assert (tmp_path / "notes.txt").exists()


def test_load_refuses_arbitrary_pickles(tmp_path):
    """Checkpoints are loaded with weights_only=True: a tampered file cannot run code."""
    import pickle

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    path = tmp_path / checkpoint_name(1)
    path.write_bytes(pickle.dumps({"step": 1, "x": Evil()}, protocol=2))
    from mgpt.utils import atomic_write_json, sha256_file

    atomic_write_json(sidecar_path(path), {"sha256": sha256_file(path), "size": path.stat().st_size, "step": 1})
    with pytest.raises(CheckpointError, match="failed to deserialise"):
        load_checkpoint(path)
