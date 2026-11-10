"""Data: shards are verified, sampling is a pure function of (seed, step), builds are restartable."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import mgpt.prepare_data as prep
from mgpt.config import DataConfig
from mgpt.data import (
    MANIFEST,
    DataError,
    TokenData,
    build_synthetic_dataset,
    ensure_dataset,
    load_manifest,
    manifest_fingerprint,
    verify_dataset,
)
from mgpt.mirror import DirMirror, NullMirror
from mgpt.prepare_data import build_hf_dataset

LOG = logging.getLogger("mgpt")


def synth_cfg(**over) -> DataConfig:
    kw = dict(name="synth", kind="synthetic", vocab_size=64, train_tokens=20_000, val_tokens=3_000,
              shard_tokens=6_000, hellaswag=False)
    kw.update(over)
    cfg = DataConfig(**kw)
    cfg.validate()
    return cfg


@pytest.fixture
def synth(tmp_path) -> Path:
    build_synthetic_dataset(synth_cfg(), tmp_path / "data")
    return tmp_path / "data"


# ---------------------------------------------------------------------------
# Synthetic dataset + manifest
# ---------------------------------------------------------------------------


def test_synthetic_build_and_manifest(synth):
    m = load_manifest(synth)
    assert m["totals"] == {"train_tokens": 20_000, "val_tokens": 3_000}
    assert [s["n_tokens"] for s in m["shards"] if s["split"] == "train"] == [6000, 6000, 6000, 2000]
    assert verify_dataset(synth, full=True) == []
    data = TokenData(synth)
    assert max(int(a.max()) for a in data.train + data.val) < 64
    assert data.train_tokens == 20_000 and data.val_tokens == 3_000


def test_fingerprint_tracks_content(tmp_path):
    a = build_synthetic_dataset(synth_cfg(), tmp_path / "a")
    b = build_synthetic_dataset(synth_cfg(), tmp_path / "b")
    c = build_synthetic_dataset(synth_cfg(synthetic_seed=1), tmp_path / "c")
    assert manifest_fingerprint(a) == manifest_fingerprint(b)
    assert manifest_fingerprint(a) != manifest_fingerprint(c)


def test_synthetic_data_has_learnable_structure(synth):
    """Each token should have at most 4 distinct successors (that is the planted structure)."""
    data = TokenData(synth)
    succ: dict[int, set] = {}
    arr = np.concatenate(data.train)
    for a, b in zip(arr[:-1], arr[1:]):
        if a != 63 and b != 63:  # skip document boundaries
            succ.setdefault(int(a), set()).add(int(b))
    assert max(len(v) for v in succ.values()) <= 4


@pytest.mark.parametrize("damage", ["flip", "truncate", "delete"])
def test_verification_catches_damage(synth, damage):
    victim = synth / "train_000_0001.npy"
    raw = bytearray(victim.read_bytes())
    if damage == "flip":
        raw[-10] ^= 0x04
        victim.write_bytes(bytes(raw))
    elif damage == "truncate":
        victim.write_bytes(bytes(raw[:-100]))
    else:
        victim.unlink()
    problems = verify_dataset(synth, full=True)
    assert len(problems) == 1 and "train_000_0001.npy" in problems[0]
    if damage != "flip":  # the instant size/existence check is enough for these
        with pytest.raises(DataError, match="damaged"):
            TokenData(synth)


def test_missing_or_alien_manifest(tmp_path, synth):
    with pytest.raises(DataError, match="no dataset"):
        TokenData(tmp_path / "nowhere")
    (synth / MANIFEST).write_text('{"format_version": 99}')
    with pytest.raises(DataError, match="unsupported dataset format"):
        TokenData(synth)


# ---------------------------------------------------------------------------
# Training sampler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preload", [False, True])
def test_train_batch_is_a_pure_function_of_seed_and_step(synth, preload):
    data = TokenData(synth, preload=preload)
    x1, y1 = data.train_batch(step=5, batch_size=8, seq_len=16, seed=7)
    x2, y2 = TokenData(synth).train_batch(step=5, batch_size=8, seq_len=16, seed=7)  # fresh object, same answer
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert x1.shape == (8, 16) and x1.dtype == torch.int64
    assert torch.equal(x1[:, 1:], y1[:, :-1]), "targets must be inputs shifted by one"
    assert not torch.equal(x1, data.train_batch(6, 8, 16, 7)[0]), "different step, different batch"
    assert not torch.equal(x1, data.train_batch(5, 8, 16, 8)[0]), "different seed, different batch"


def test_train_batch_order_of_calls_does_not_matter(synth):
    data = TokenData(synth)
    forward = [data.train_batch(s, 4, 16, 0)[0] for s in range(6)]
    backward = [data.train_batch(s, 4, 16, 0)[0] for s in reversed(range(6))][::-1]
    assert all(torch.equal(a, b) for a, b in zip(forward, backward))


def test_train_windows_are_real_contiguous_spans_from_every_shard(synth):
    data = TokenData(synth)
    seq = 16
    hits = [0] * len(data.train)
    for step in range(60):
        x, y = data.train_batch(step, 8, seq, seed=1)
        for row_x, row_y in zip(x.numpy(), y.numpy()):
            window = np.concatenate([row_x, row_y[-1:]]).astype(np.uint16)
            found = False
            for i, shard in enumerate(data.train):
                view = np.lib.stride_tricks.sliding_window_view(shard, seq + 1)
                if (view == window).all(axis=1).any():
                    hits[i] += 1
                    found = True
                    break
            assert found, "sampled window is not a contiguous span of any shard"
    # Sampling is proportional to shard size: the 2000-token shard gets ~1/10 of the draws.
    assert all(h > 0 for h in hits)
    assert hits[3] < hits[0] and hits[3] < hits[1]


def test_train_batch_errors_when_sequences_do_not_fit(synth):
    with pytest.raises(DataError, match="longer than"):
        TokenData(synth).train_batch(0, 2, 10_000, 0)


# ---------------------------------------------------------------------------
# Validation batches
# ---------------------------------------------------------------------------


def test_val_batches_are_fixed_ordered_and_non_overlapping(synth):
    data = TokenData(synth)
    seq, bs = 16, 8
    batches = list(data.val_batches(bs, seq))
    again = list(data.val_batches(bs, seq))
    assert all(torch.equal(a[0], b[0]) for a, b in zip(batches, again))
    n_seq = data.n_val_sequences(seq)
    assert n_seq == (3000 - 1) // seq == 187
    assert [x.shape[0] for x, _ in batches] == [bs] * (n_seq // bs) + [n_seq % bs], "every sequence, last batch short"
    flat = torch.cat([x for x, _ in batches]).reshape(-1).numpy().astype(np.uint16)
    assert len(flat) == n_seq * seq
    assert np.array_equal(flat, data.val[0][: len(flat)]), "windows must tile the validation stream in order"
    x, y = batches[0]
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_val_set_does_not_depend_on_batch_size(synth):
    """Runs that fell back to a smaller micro-batch must still be scored on the very same tokens."""
    data = TokenData(synth)
    for limit in (0, 20, 64):
        reference = torch.cat([x for x, _ in data.val_batches(1, 16, limit)])
        for bs in (3, 8, 64, 500):
            assert torch.equal(torch.cat([x for x, _ in data.val_batches(bs, 16, limit)]), reference)
    assert sum(x.shape[0] for x, _ in data.val_batches(8, 16, max_sequences=20)) == 20
    with pytest.raises(DataError, match="too small"):
        list(data.val_batches(4, 5000))


# ---------------------------------------------------------------------------
# ensure_dataset: disk -> mirror -> build, always verified
# ---------------------------------------------------------------------------


def test_ensure_builds_once_then_reuses(tmp_path):
    cfg, d = synth_cfg(), tmp_path / "data"
    ensure_dataset(cfg, d, NullMirror(), "data/synth", LOG)
    stamp = (d / "train_000_0000.npy").stat().st_mtime_ns
    ensure_dataset(cfg, d, NullMirror(), "data/synth", LOG)
    assert (d / "train_000_0000.npy").stat().st_mtime_ns == stamp, "an intact dataset must not be rebuilt"


def test_ensure_mirrors_then_restores_on_a_fresh_machine(tmp_path):
    cfg = synth_cfg()
    mirror = DirMirror(tmp_path / "mirror")
    m1 = ensure_dataset(cfg, tmp_path / "vm1", mirror, "data/synth", LOG)
    assert (tmp_path / "mirror" / "data" / "synth" / MANIFEST).exists()

    # Fresh machine: make sure it really comes from the mirror, not from a rebuild.
    def no_build(*a, **k):
        raise AssertionError("should have restored from the mirror, not rebuilt")

    import mgpt.data as data_mod

    orig = data_mod.build_synthetic_dataset
    data_mod.build_synthetic_dataset = no_build
    try:
        m2 = ensure_dataset(cfg, tmp_path / "vm2", mirror, "data/synth", LOG)
    finally:
        data_mod.build_synthetic_dataset = orig
    assert manifest_fingerprint(m1) == manifest_fingerprint(m2)
    assert verify_dataset(tmp_path / "vm2", full=True) == []


def test_ensure_repairs_local_corruption_from_mirror(tmp_path):
    cfg, d = synth_cfg(), tmp_path / "data"
    mirror = DirMirror(tmp_path / "mirror")
    ensure_dataset(cfg, d, mirror, "data/synth", LOG)
    victim = d / "train_000_0002.npy"
    raw = bytearray(victim.read_bytes())
    raw[200] ^= 0xFF
    victim.write_bytes(bytes(raw))
    assert verify_dataset(d, full=True) != []
    ensure_dataset(cfg, d, mirror, "data/synth", LOG)
    assert verify_dataset(d, full=True) == []


def test_ensure_refuses_to_mix_datasets(tmp_path):
    d = tmp_path / "data"
    mirror = DirMirror(tmp_path / "mirror")
    ensure_dataset(synth_cfg(), d, mirror, "data/synth", LOG)
    other = synth_cfg(train_tokens=10_000)
    with pytest.raises(DataError, match="different settings"):
        ensure_dataset(other, d, mirror, "data/synth", LOG)
    with pytest.raises(DataError, match="different"):
        ensure_dataset(other, tmp_path / "elsewhere", mirror, "data/synth", LOG)


def test_ensure_survives_a_broken_mirror(tmp_path, monkeypatch):
    """If the mirror is down, build from source and keep going (the mirror is redundancy, not a dependency)."""
    from mgpt.mirror import MirrorError

    mirror = DirMirror(tmp_path / "mirror")

    def down(*a, **k):
        raise MirrorError("bucket unreachable")

    monkeypatch.setattr(mirror, "read_text", down)
    monkeypatch.setattr(mirror, "upload", down)
    m = ensure_dataset(synth_cfg(), tmp_path / "data", mirror, "data/synth", LOG)
    assert m["totals"]["train_tokens"] == 20_000


# ---------------------------------------------------------------------------
# Building from parquet (offline, byte-level tokenizer)
# ---------------------------------------------------------------------------


def hf_cfg(**over) -> DataConfig:
    kw = dict(name="pq", kind="hf_parquet", tokenizer="bytes", vocab_size=257, train_tokens=6_000,
              val_tokens=1_500, shard_tokens=2_048, hellaswag=False)
    kw.update(over)
    cfg = DataConfig(**kw)
    cfg.validate()
    return cfg


def make_parquet(path: Path, docs: list, column: str = "text") -> Path:
    pq.write_table(pa.table({column: docs, "id": list(range(len(docs)))}), path, row_group_size=50)
    return path


def make_docs(n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    words = ["alpha", "beta", "gamma", "delta", "épsilon", "zeta", "eta", "theta"]
    return [" ".join(rng.choice(words, size=int(rng.integers(5, 40)))) + f" #{seed}-{i}" for i in range(n)]


@pytest.fixture
def sources(tmp_path) -> tuple[list[Path], list[str]]:
    all_docs, files = [], []
    for k in range(3):
        docs = make_docs(120, seed=k)
        files.append(make_parquet(tmp_path / f"{k:03d}_00000.parquet", docs))
        all_docs += docs
    return files, all_docs


def decode_stream(tokens: np.ndarray) -> list[str]:
    """Split a byte-token stream on EOT (256) back into documents."""
    docs, cur = [], None
    for t in tokens.tolist():
        if t == 256:
            if cur is not None:
                docs.append(bytes(cur).decode("utf-8"))
            cur = []
        else:
            cur.append(t)
    if cur is not None:
        docs.append(bytes(cur).decode("utf-8", errors="ignore"))
    return docs


def test_parquet_build_reproduces_the_source_text_exactly(tmp_path, sources):
    files, all_docs = sources
    cfg = hf_cfg()
    manifest = build_hf_dataset(cfg, tmp_path / "out", LOG, workers=1, local_files=files)
    data = TokenData(tmp_path / "out")
    assert verify_dataset(tmp_path / "out", full=True) == []
    assert manifest["totals"]["train_tokens"] >= cfg.train_tokens
    assert manifest["totals"]["val_tokens"] >= cfg.val_tokens
    assert all(s["n_tokens"] <= cfg.shard_tokens for s in manifest["shards"] if s["split"] == "train")
    assert manifest["eot_token"] == 256 and manifest["tokenizer"] == "bytes"

    val_docs = decode_stream(data.val[0])
    train_docs = decode_stream(np.concatenate(data.train))
    # Validation is the first documents; training continues right after, in order, nothing lost or repeated.
    assert val_docs == all_docs[: len(val_docs)]
    n_train_full = len(train_docs) - 1  # the last train doc may be cut where the token target was hit
    assert train_docs[:n_train_full] == all_docs[len(val_docs) : len(val_docs) + n_train_full]
    assert all(arr[0] == 256 for arr in data.val), "every document starts with the EOT separator"


def test_parquet_build_parallel_equals_serial(tmp_path, sources):
    files, _ = sources
    serial = build_hf_dataset(hf_cfg(), tmp_path / "s", LOG, workers=1, local_files=files)
    parallel = build_hf_dataset(hf_cfg(), tmp_path / "p", LOG, workers=2, local_files=files)
    assert manifest_fingerprint(serial) == manifest_fingerprint(parallel)


def test_parquet_build_resumes_after_a_crash_with_identical_result(tmp_path, sources, monkeypatch):
    files, _ = sources
    cfg = hf_cfg(train_tokens=40_000)
    reference = build_hf_dataset(cfg, tmp_path / "ref", LOG, workers=1, local_files=files)
    assert len(reference["source_files"]) == 3, "test needs the build to span several source files"
    writes_for_first_file = 1 + sum(s["name"].startswith("train_000_") for s in reference["shards"])  # val + train

    calls = {"n": 0}
    real = prep.write_shard

    def flaky(path, tokens, split):
        calls["n"] += 1
        if calls["n"] == writes_for_first_file + 2:  # die part-way through the second source file
            raise KeyboardInterrupt
        return real(path, tokens, split)

    monkeypatch.setattr(prep, "write_shard", flaky)
    with pytest.raises(KeyboardInterrupt):
        build_hf_dataset(cfg, tmp_path / "out", LOG, workers=1, local_files=files)
    monkeypatch.setattr(prep, "write_shard", real)
    assert not (tmp_path / "out" / MANIFEST).exists(), "no manifest until the build is complete"

    tokenised = []
    real_tok = prep._tokenize_parquet
    monkeypatch.setattr(prep, "_tokenize_parquet", lambda path, *a: tokenised.append(path.name) or real_tok(path, *a))
    resumed = build_hf_dataset(cfg, tmp_path / "out", LOG, workers=1, local_files=files)
    assert manifest_fingerprint(resumed) == manifest_fingerprint(reference)
    assert files[0].name not in tokenised, "the finished first file must not be redone"
    assert verify_dataset(tmp_path / "out", full=True) == []


def test_parquet_build_restarts_cleanly_when_settings_change(tmp_path, sources):
    files, _ = sources
    build_hf_dataset(hf_cfg(), tmp_path / "out", LOG, workers=1, local_files=files)
    (tmp_path / "out" / MANIFEST).unlink()
    changed = build_hf_dataset(hf_cfg(shard_tokens=4_096), tmp_path / "out", LOG, workers=1, local_files=files)
    fresh = build_hf_dataset(hf_cfg(shard_tokens=4_096), tmp_path / "fresh", LOG, workers=1, local_files=files)
    assert manifest_fingerprint(changed) == manifest_fingerprint(fresh)
    assert verify_dataset(tmp_path / "out", full=True) == []
    listed = {s["name"] for s in changed["shards"]}
    on_disk = {p.name for p in (tmp_path / "out").glob("*.npy")}
    assert on_disk == listed, "stale shards from the old settings must be gone"


def test_parquet_build_skips_null_and_empty_documents(tmp_path):
    docs = ["first doc " * 30, None, "", "second doc " * 30, "third " * 50] * 10
    f = make_parquet(tmp_path / "000.parquet", docs)
    cfg = hf_cfg(train_tokens=1_500, val_tokens=600, shard_tokens=1_024)
    build_hf_dataset(cfg, tmp_path / "out", LOG, workers=1, local_files=[f])
    data = TokenData(tmp_path / "out")
    assert all(d for d in decode_stream(data.val[0])), "no empty documents in the output"


def test_parquet_build_error_cases(tmp_path, sources):
    files, _ = sources
    with pytest.raises(DataError, match="source exhausted"):
        build_hf_dataset(hf_cfg(train_tokens=10_000_000), tmp_path / "a", LOG, workers=1, local_files=files)
    bad = make_parquet(tmp_path / "bad.parquet", make_docs(10, 0), column="body")
    with pytest.raises(DataError, match="no 'text' column"):
        build_hf_dataset(hf_cfg(), tmp_path / "b", LOG, workers=1, local_files=[bad])
    small = make_parquet(tmp_path / "small.parquet", ["tiny"])
    with pytest.raises(DataError, match="before the validation split"):
        build_hf_dataset(hf_cfg(), tmp_path / "c", LOG, workers=1, local_files=[small])


def test_parquet_build_retries_an_unreadable_source_file(tmp_path, sources, monkeypatch):
    files, _ = sources
    monkeypatch.setattr("mgpt.utils.time.sleep", lambda s: None)
    real_tok = prep._tokenize_parquet
    attempts = {"n": 0}

    def flaky(path, *a):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OSError("simulated damaged download")
        return real_tok(path, *a)

    monkeypatch.setattr(prep, "_tokenize_parquet", flaky)
    m = build_hf_dataset(hf_cfg(), tmp_path / "out", LOG, workers=1, local_files=files)
    assert m["totals"]["train_tokens"] >= 6_000 and attempts["n"] >= 2


class _FakePoolContext:
    """Stands in for multiprocessing: hands out a pool whose jobs time out from the Nth call on."""

    def __init__(self, stall_from_call: int):
        self.stall_from_call = stall_from_call
        self.calls = 0
        self.terminated = False

    def Pool(self, *a, **k):
        return self

    def map_async(self, fn, chunks):
        import multiprocessing as mp

        self.calls += 1
        stalled = self.calls >= self.stall_from_call

        class Result:
            def get(self, timeout=None):
                if stalled:
                    raise mp.TimeoutError()
                return [fn(c) for c in chunks]

        return Result()

    def terminate(self):
        self.terminated = True

    def join(self):
        pass


def test_parquet_build_survives_a_worker_pool_that_never_starts(tmp_path, sources, monkeypatch, caplog):
    """Workers that die on start-up make a plain pool.map hang forever (the pool respawns them silently).
    The build must notice in its start-up self-test and finish in-process, with the same result."""
    files, _ = sources
    cfg = hf_cfg(train_tokens=40_000)
    reference = build_hf_dataset(cfg, tmp_path / "ref", LOG, workers=1, local_files=files)
    ctx = _FakePoolContext(stall_from_call=1)
    monkeypatch.setattr(prep.mp, "get_context", lambda kind: ctx)
    with caplog.at_level(logging.ERROR, logger="mgpt"):
        m = build_hf_dataset(cfg, tmp_path / "out", LOG, workers=4, local_files=files)
    assert ctx.calls == 1 and ctx.terminated, "only the self-test may touch a pool that does not answer"
    assert manifest_fingerprint(m) == manifest_fingerprint(reference)
    assert verify_dataset(tmp_path / "out", full=True) == []


def test_parquet_build_survives_a_pool_that_dies_mid_way(tmp_path, sources, monkeypatch):
    files, _ = sources
    cfg = hf_cfg(train_tokens=40_000)
    reference = build_hf_dataset(cfg, tmp_path / "ref", LOG, workers=1, local_files=files)
    ctx = _FakePoolContext(stall_from_call=3)  # answers the self-test and one batch, then goes quiet
    monkeypatch.setattr(prep.mp, "get_context", lambda kind: ctx)
    m = build_hf_dataset(cfg, tmp_path / "out", LOG, workers=4, local_files=files)
    assert ctx.calls == 3 and ctx.terminated, "after the stall the pool must not be used again"
    assert manifest_fingerprint(m) == manifest_fingerprint(reference), "nothing lost or duplicated across the fallback"


@pytest.mark.network
def test_gpt2_tokenizer_matches_known_ids(tmp_path):
    docs = ["Hello world"] + ["The quick brown fox jumps over the lazy dog. " * 40] * 30
    f = make_parquet(tmp_path / "000.parquet", docs)
    cfg = DataConfig(name="g", kind="hf_parquet", train_tokens=2_000, val_tokens=500, shard_tokens=1_024, hellaswag=False)
    build_hf_dataset(cfg, tmp_path / "out", LOG, workers=1, local_files=[f])
    data = TokenData(tmp_path / "out")
    assert data.val[0][:3].tolist() == [50256, 15496, 995]  # <|endoftext|> Hello world
    assert int(max(a.max() for a in data.train + data.val)) <= 50256
