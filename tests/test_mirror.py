"""The mirror: same behaviour for a directory and for (fake) GCS, and safe under failure."""

from __future__ import annotations

import threading
import time

import pytest
import torch

from mgpt.checkpoint import checkpoint_name, list_checkpoints, load_checkpoint, save_checkpoint
from mgpt.mirror import (
    BackgroundSync,
    DirMirror,
    GCSMirror,
    MirrorError,
    NullMirror,
    fetch_latest_checkpoint,
    make_mirror,
    push_checkpoint,
    remote_latest_step,
)


@pytest.fixture(params=["dir", "gcs"])
def mirror(request, tmp_path, fake_gcloud):
    if request.param == "dir":
        return DirMirror(tmp_path / "mirror")
    return GCSMirror("gs://test-bucket/prefix", attempts=3)


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch):
    monkeypatch.setattr("mgpt.utils.time.sleep", lambda s: None)


def payload(step):
    return {"step": step, "w": torch.full((32, 32), float(step))}


# ---------------------------------------------------------------------------
# Basic contract (runs against both implementations)
# ---------------------------------------------------------------------------


def test_text_round_trip_and_missing_keys(mirror):
    assert mirror.read_text("a/b/missing.txt") is None
    assert mirror.read_json("a/b/missing.json") is None
    mirror.write_text("a/b/note.txt", "hello\nworld\n")
    assert mirror.read_text("a/b/note.txt") == "hello\nworld\n"
    mirror.write_text("a/b/note.txt", "replaced")
    assert mirror.read_text("a/b/note.txt") == "replaced"
    mirror.delete("a/b/note.txt")
    assert mirror.read_text("a/b/note.txt") is None
    mirror.delete("a/b/note.txt")  # deleting something already gone is fine


def test_file_round_trip(mirror, tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(bytes(range(256)) * 1000)
    mirror.upload(src, "files/src.bin")
    dst = tmp_path / "out" / "copy.bin"
    assert mirror.download("files/src.bin", dst) is True
    assert dst.read_bytes() == src.read_bytes()
    assert mirror.download("files/nope.bin", tmp_path / "out" / "nope.bin") is False
    assert not (tmp_path / "out" / "nope.bin").exists()
    assert not list((tmp_path / "out").glob("*.partial"))


def test_upload_many(mirror, tmp_path):
    files = []
    for name in ("a.txt", "b.txt"):
        p = tmp_path / name
        p.write_text(name)
        files.append(p)
    mirror.upload_many(files + [tmp_path / "does-not-exist.txt"], "many")
    assert mirror.read_text("many/a.txt") == "a.txt" and mirror.read_text("many/b.txt") == "b.txt"


def test_probe_passes_on_a_working_mirror(mirror):
    mirror.probe()


def test_upload_of_missing_file_raises(mirror, tmp_path):
    with pytest.raises(MirrorError):
        mirror.upload(tmp_path / "ghost", "x/ghost")


def test_bad_json_raises_instead_of_looking_empty(mirror):
    mirror.write_text("x/broken.json", "{oops")
    with pytest.raises(MirrorError, match="not valid JSON"):
        mirror.read_json("x/broken.json")


# ---------------------------------------------------------------------------
# Checkpoint push / fetch
# ---------------------------------------------------------------------------


def test_checkpoints_copied_out_of_the_bucket_become_loadable_only_if_they_match(tmp_path):
    """cloud/fetch_results.sh copies the bucket's files as they are: checkpoints plus INDEX.json, no sidecars.
    Without adoption the loader treats them as absent; adoption must re-check every byte first."""
    import shutil

    from mgpt.checkpoint import load_latest_valid
    from mgpt.mirror import adopt_copied_checkpoints
    from mgpt.mirror import main as mirror_main

    bucket = DirMirror(tmp_path / "bucket")
    for step in (100, 200):
        push_checkpoint(bucket, save_checkpoint(tmp_path / "vm", step, payload(step), keep_last=3), "k", keep_remote=2)
    copied = tmp_path / "laptop" / "checkpoints"
    shutil.copytree(tmp_path / "bucket" / "k", copied)
    assert not list_checkpoints(copied), "no sidecars: nothing counts as a checkpoint yet"

    adopted, problems = adopt_copied_checkpoints(copied)
    assert problems == [] and [p.name for p in adopted] == [checkpoint_name(100), checkpoint_name(200)]
    loaded, path = load_latest_valid(copied)
    assert loaded["step"] == 200 and path.name == checkpoint_name(200)
    assert adopt_copied_checkpoints(copied)[1] == [], "running it again is harmless"

    # A damaged download is refused, and the loader falls back to the good older copy.
    damaged = tmp_path / "laptop2" / "checkpoints"
    shutil.copytree(tmp_path / "bucket" / "k", damaged)
    newest = damaged / checkpoint_name(200)
    raw = bytearray(newest.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    newest.write_bytes(bytes(raw))
    adopted, problems = adopt_copied_checkpoints(damaged)
    assert [p.name for p in adopted] == [checkpoint_name(100)] and len(problems) == 1 and "sha256" in problems[0]
    assert load_latest_valid(damaged)[0]["step"] == 100
    assert mirror_main(["--adopt-checkpoints", str(copied), str(damaged)]) == 1
    assert mirror_main(["--adopt-checkpoints", str(copied), str(tmp_path / "no-such-run")]) == 0


def test_push_then_fetch_on_a_fresh_machine(mirror, tmp_path):
    local = tmp_path / "ckpts"
    for step in (100, 200, 300):
        path = save_checkpoint(local, step, payload(step), keep_last=3)
        push_checkpoint(mirror, path, "runs/r/checkpoints", keep_remote=2)
    assert remote_latest_step(mirror, "runs/r/checkpoints") == 300
    index = mirror.read_json("runs/r/checkpoints/INDEX.json")
    assert [e["step"] for e in index["checkpoints"]] == [200, 300]
    assert mirror.read_text(f"runs/r/checkpoints/{checkpoint_name(100)}") is None, "pruned beyond keep_remote"

    fresh = tmp_path / "fresh-machine"
    got = fetch_latest_checkpoint(mirror, "runs/r/checkpoints", fresh)
    assert got.name == checkpoint_name(300)
    assert load_checkpoint(got)["step"] == 300  # sidecar was recreated and verifies
    assert [s for s, _ in list_checkpoints(fresh)] == [300]


def test_fetch_skips_when_local_is_already_as_new(mirror, tmp_path):
    path = save_checkpoint(tmp_path / "c", 50, payload(50))
    push_checkpoint(mirror, path, "k")
    assert fetch_latest_checkpoint(mirror, "k", tmp_path / "x", newer_than=50) is None
    assert fetch_latest_checkpoint(mirror, "k", tmp_path / "x", newer_than=49) is not None
    assert remote_latest_step(mirror, "empty/dir") == -1
    assert fetch_latest_checkpoint(mirror, "empty/dir", tmp_path / "y") is None


def test_push_never_deletes_a_newer_remote_checkpoint(mirror, tmp_path):
    """A machine that (wrongly) restarted from scratch must not destroy later progress on the mirror."""
    good = tmp_path / "good"
    for step in (4000, 5000):
        push_checkpoint(mirror, save_checkpoint(good, step, payload(step)), "k", keep_remote=2)
    amnesiac = tmp_path / "amnesiac"
    for step in (100, 200, 300):
        push_checkpoint(mirror, save_checkpoint(amnesiac, step, payload(step)), "k", keep_remote=2)
    assert remote_latest_step(mirror, "k") == 5000
    got = fetch_latest_checkpoint(mirror, "k", tmp_path / "restore")
    assert load_checkpoint(got)["step"] == 5000


def test_push_refuses_uncommitted_checkpoint(mirror, tmp_path):
    orphan = tmp_path / checkpoint_name(1)
    torch.save(payload(1), orphan)
    with pytest.raises(MirrorError, match="no sidecar"):
        push_checkpoint(mirror, orphan, "k")


def test_corrupt_remote_copy_falls_back_to_older(tmp_path, fake_gcloud, monkeypatch):
    mirror = GCSMirror("gs://b/p", attempts=2)
    local = tmp_path / "c"
    push_checkpoint(mirror, save_checkpoint(local, 10, payload(10)), "k")
    monkeypatch.setenv("FAKE_GCLOUD_CORRUPT_MATCH", checkpoint_name(20))
    push_checkpoint(mirror, save_checkpoint(local, 20, payload(20)), "k")
    monkeypatch.delenv("FAKE_GCLOUD_CORRUPT_MATCH")

    restore = tmp_path / "restore"
    got = fetch_latest_checkpoint(mirror, "k", restore)
    assert got.name == checkpoint_name(10), "the corrupt step-20 copy must be rejected"
    assert not (restore / checkpoint_name(20)).exists()


# ---------------------------------------------------------------------------
# GCS-specific failure handling
# ---------------------------------------------------------------------------


def test_gcs_retries_transient_failures(fake_gcloud, monkeypatch):
    mirror = GCSMirror("gs://b/p", attempts=4)
    monkeypatch.setenv("FAKE_GCLOUD_FAIL_FIRST", "2")
    mirror.write_text("k/a.txt", "made it")
    assert mirror.read_text("k/a.txt") == "made it"
    assert int((fake_gcloud / ".fail_counter").read_text()) >= 3


def test_gcs_gives_up_after_bounded_attempts(fake_gcloud, monkeypatch):
    mirror = GCSMirror("gs://b/p", attempts=3)
    monkeypatch.setenv("FAKE_GCLOUD_FAIL_FIRST", "1000")
    with pytest.raises(MirrorError, match="503"):
        mirror.write_text("k/a.txt", "x")
    assert int((fake_gcloud / ".fail_counter").read_text()) == 3


def test_gcs_transient_error_is_not_mistaken_for_missing(fake_gcloud, monkeypatch):
    """A 503 while reading must raise -- returning None would make a resume start from scratch."""
    mirror = GCSMirror("gs://b/p", attempts=2)
    mirror.write_text("k/INDEX.json", '{"checkpoints": []}')
    monkeypatch.setenv("FAKE_GCLOUD_FAIL_MATCH", "INDEX.json")
    with pytest.raises(MirrorError):
        mirror.read_text("k/INDEX.json")
    with pytest.raises(MirrorError):
        remote_latest_step(mirror, "k")
    with pytest.raises(MirrorError):
        mirror.download("k/INDEX.json", fake_gcloud / "x.json")


def test_gcs_probe_fails_loudly_when_bucket_is_broken(fake_gcloud, monkeypatch):
    mirror = GCSMirror("gs://b/p", attempts=2)
    monkeypatch.setenv("FAKE_GCLOUD_FAIL_MATCH", "_probe")
    with pytest.raises(MirrorError):
        mirror.probe()


def test_gcs_timeout_is_an_error_not_a_hang(fake_gcloud, monkeypatch):
    mirror = GCSMirror("gs://b/p", attempts=1, small_timeout_s=0.5)
    monkeypatch.setenv("FAKE_GCLOUD_SLEEP", "5")
    t0 = time.monotonic()
    with pytest.raises(MirrorError, match="timed out"):
        mirror.read_text("k/a.txt")
    assert time.monotonic() - t0 < 4


def test_gcs_url_and_key_validation(fake_gcloud):
    for bad in ("s3://x", "gs://", "/local/path"):
        with pytest.raises(MirrorError):
            GCSMirror(bad)
    mirror = GCSMirror("gs://b/p/")
    assert mirror.url == "gs://b/p"
    for bad_key in ("../escape", "/abs", "a/../../b"):
        with pytest.raises(MirrorError):
            mirror.write_text(bad_key, "x")


def test_gcs_requires_gcloud_on_path(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(MirrorError, match="not on PATH"):
        GCSMirror("gs://b/p")


def test_dir_mirror_rejects_escaping_keys(tmp_path):
    mirror = DirMirror(tmp_path / "m")
    with pytest.raises(MirrorError, match="escapes"):
        mirror.write_text("../outside.txt", "x")


def test_make_mirror(tmp_path, fake_gcloud):
    assert isinstance(make_mirror(None), NullMirror)
    assert isinstance(make_mirror(""), NullMirror)
    assert isinstance(make_mirror("none"), NullMirror)
    assert isinstance(make_mirror(str(tmp_path / "m")), DirMirror)
    assert isinstance(make_mirror("gs://bucket/x"), GCSMirror)
    with pytest.raises(MirrorError, match="unsupported"):
        make_mirror("s3://bucket/x")


def test_null_mirror_is_inert(tmp_path):
    m = NullMirror()
    m.probe()
    m.write_text("a", "b")
    assert m.read_text("a") is None and m.download("a", tmp_path / "a") is False and not m.enabled
    path = save_checkpoint(tmp_path, 1, payload(1))
    push_checkpoint(m, path, "k")
    assert fetch_latest_checkpoint(m, "k", tmp_path / "r") is None


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------


def test_background_sync_never_raises_and_counts_failures():
    bg = BackgroundSync()
    ran = []

    def bad():
        raise MirrorError("bucket on fire")

    bg.submit("a", bad)
    bg.submit("b", lambda: ran.append("b"))
    assert bg.drain(10)
    stats = bg.stats()
    assert ran == ["b"] and stats["failures"] == 1 and stats["successes"] == 1
    assert "bucket on fire" in stats["last_error"] and stats["consecutive_failures"] == 0
    assert bg.close(5)
    bg.submit("c", lambda: ran.append("c"))  # ignored after close
    assert ran == ["b"]


def test_background_sync_latest_job_wins():
    bg = BackgroundSync()
    gate = threading.Event()
    ran = []
    bg.submit("blocker", gate.wait)
    time.sleep(0.05)  # let the worker pick up the blocker
    for i in range(5):
        bg.submit("status", lambda i=i: ran.append(i))
    gate.set()
    assert bg.drain(10)
    assert ran == [4], "only the newest queued job for a key should run"
    bg.close(5)


def test_background_sync_drain_times_out_without_blocking_forever():
    bg = BackgroundSync()
    gate = threading.Event()
    bg.submit("slow", gate.wait)
    t0 = time.monotonic()
    assert bg.drain(0.2) is False
    assert time.monotonic() - t0 < 2
    gate.set()
    assert bg.close(5)
