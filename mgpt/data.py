"""Token data: checksummed shards on disk, and a batch sampler with no state.

On disk a dataset is a directory of ``.npy`` shards (uint16 token ids) plus a
``manifest.json`` that lists every shard with its length and SHA-256. The
manifest is written last, so a directory with a manifest is a complete
dataset and a directory without one is not a dataset at all.

The training sampler is a pure function: ``train_batch(step, ...)`` returns
the same sequences every time for the same ``(seed, step)``. That is what makes
resuming exact with no loader state to save -- and it means every rung of the
ladder sees precisely the same batches in the same order.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from mgpt.config import DataConfig
from mgpt.mirror import Mirror, MirrorError
from mgpt.utils import (
    atomic_write_json,
    code_version,
    human_bytes,
    read_json,
    sha256_file,
    sha256_text,
    total_ram_bytes,
    utc_now,
)

MANIFEST = "manifest.json"
FORMAT_VERSION = 1
HELLASWAG_FILE = "hellaswag_val.json"


class DataError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def write_shard(path: Path, tokens: np.ndarray, split: str) -> dict:
    """Atomically write one shard and return its manifest entry."""
    if tokens.dtype != np.uint16 or tokens.ndim != 1:
        raise DataError(f"shard must be a 1-D uint16 array, got {tokens.dtype} with shape {tokens.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.save(f, tokens)
            f.flush()
            os.fsync(f.fileno())
        digest = sha256_file(tmp)
        size = tmp.stat().st_size
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return {"name": path.name, "split": split, "n_tokens": int(tokens.shape[0]), "sha256": digest, "bytes": size}


def file_entry(path: Path) -> dict:
    return {"name": Path(path).name, "sha256": sha256_file(path), "bytes": Path(path).stat().st_size}


def write_manifest(data_dir: Path, cfg: DataConfig, shards: list[dict], extras: list[dict], info: dict) -> dict:
    """Write the manifest -- the commit point of a dataset build."""
    train = sum(s["n_tokens"] for s in shards if s["split"] == "train")
    val = sum(s["n_tokens"] for s in shards if s["split"] == "val")
    if train == 0 or val == 0:
        raise DataError(f"refusing to write a manifest with {train} train and {val} val tokens")
    manifest = {
        "format_version": FORMAT_VERSION,
        "identity": cfg.identity(),
        "vocab_size": cfg.vocab_size,
        "shards": shards,
        "extras": extras,
        "totals": {"train_tokens": train, "val_tokens": val},
        "created_utc": utc_now(),
        "code_version": code_version(),
        **info,
    }
    atomic_write_json(Path(data_dir) / MANIFEST, manifest)
    return manifest


def manifest_fingerprint(manifest: dict) -> str:
    """Short hash of exactly which tokens this dataset contains."""
    core = {
        "identity": manifest["identity"],
        "shards": [[s["name"], s["split"], s["n_tokens"], s["sha256"]] for s in manifest["shards"]],
    }
    return sha256_text(json.dumps(core, sort_keys=True))[:16]


# --------------------------------------------------------------------------
# Synthetic data (for smoke tests: learnable structure, no downloads)
# --------------------------------------------------------------------------


def build_synthetic_dataset(cfg: DataConfig, data_dir: Path) -> dict:
    """Token streams from a sparse random Markov chain.

    Every token has four equally likely successors, so the best achievable
    loss is about ln(4) = 1.39 nats against ln(vocab) for a model that has
    learned nothing -- a clear, quick signal that training really works.
    The last token id plays the role of the end-of-text separator.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.synthetic_seed)
    vocab = cfg.vocab_size
    eot = vocab - 1
    successors = rng.integers(0, vocab - 1, size=(vocab, 4))
    doc_len = 256

    def generate(n_tokens: int) -> np.ndarray:
        n_docs = -(-n_tokens // doc_len)
        docs = np.empty((n_docs, doc_len), dtype=np.uint16)
        docs[:, 0] = eot
        cur = rng.integers(0, vocab - 1, size=n_docs)
        for t in range(1, doc_len):
            docs[:, t] = cur
            cur = successors[cur, rng.integers(0, 4, size=n_docs)]
        return docs.reshape(-1)[:n_tokens]

    shards = [write_shard(data_dir / "val_000_0000.npy", generate(cfg.val_tokens), "val")]
    remaining, k = cfg.train_tokens, 0
    while remaining > 0:
        n = min(cfg.shard_tokens, remaining)
        shards.append(write_shard(data_dir / f"train_000_{k:04d}.npy", generate(n), "train"))
        remaining -= n
        k += 1
    return write_manifest(data_dir, cfg, shards, [], {"tokenizer": "synthetic", "eot_token": eot})


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def load_manifest(data_dir: Path) -> dict:
    manifest = read_json(Path(data_dir) / MANIFEST)
    if not isinstance(manifest, dict):
        raise DataError(f"no dataset at {data_dir} (missing or unreadable {MANIFEST})")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise DataError(f"{data_dir}: unsupported dataset format {manifest.get('format_version')!r}")
    for key in ("identity", "shards", "totals", "vocab_size"):
        if key not in manifest:
            raise DataError(f"{data_dir}: manifest is missing '{key}'")
    return manifest


def verify_dataset(data_dir: Path, manifest: dict | None = None, full: bool = True) -> list[str]:
    """Check every file in the manifest. Returns a list of problems (empty = all good).

    ``full=False`` checks existence and size only (instant); ``full=True`` also
    re-hashes every file.
    """
    data_dir = Path(data_dir)
    manifest = manifest or load_manifest(data_dir)
    problems = []
    for entry in list(manifest["shards"]) + list(manifest.get("extras", [])):
        path = data_dir / entry["name"]
        if not path.is_file():
            problems.append(f"{entry['name']}: missing")
            continue
        if path.stat().st_size != entry["bytes"]:
            problems.append(f"{entry['name']}: size {path.stat().st_size} != expected {entry['bytes']}")
            continue
        if full and sha256_file(path) != entry["sha256"]:
            problems.append(f"{entry['name']}: sha256 mismatch (corrupt)")
    return problems


class TokenData:
    """An opened dataset: memory-mapped (or in-RAM) shards plus the stateless samplers."""

    def __init__(self, data_dir: Path, *, preload: bool = False, log: logging.Logger | None = None):
        self.data_dir = Path(data_dir)
        self.manifest = load_manifest(self.data_dir)
        problems = verify_dataset(self.data_dir, self.manifest, full=False)
        if problems:
            raise DataError(f"dataset at {self.data_dir} is damaged: " + "; ".join(problems[:5]))
        self.fingerprint = manifest_fingerprint(self.manifest)
        self.vocab_size = int(self.manifest["vocab_size"])
        log = log or logging.getLogger("mgpt")

        total_bytes = sum(s["bytes"] for s in self.manifest["shards"])
        ram = total_ram_bytes()
        in_ram = preload and ram is not None and total_bytes < 0.4 * ram
        if preload and not in_ram:
            log.info("dataset (%s) is too large to preload comfortably; memory-mapping instead", human_bytes(total_bytes))
        self.in_ram = in_ram

        self.train: list[np.ndarray] = []
        self.val: list[np.ndarray] = []
        for entry in self.manifest["shards"]:
            path = self.data_dir / entry["name"]
            try:
                arr = np.load(path, mmap_mode=None if in_ram else "r", allow_pickle=False)
            except Exception as e:
                raise DataError(f"cannot read shard {path}: {e}") from e
            if arr.dtype != np.uint16 or arr.ndim != 1 or arr.shape[0] != entry["n_tokens"]:
                raise DataError(f"shard {path} does not match its manifest entry")
            (self.train if entry["split"] == "train" else self.val).append(arr)
        if not self.train or not self.val:
            raise DataError(f"dataset at {self.data_dir} needs both train and val shards")
        self.train_tokens = sum(a.shape[0] for a in self.train)
        self.val_tokens = sum(a.shape[0] for a in self.val)
        self._starts_cache: dict[int, np.ndarray] = {}

    # --- training batches ---------------------------------------------------

    def _cumulative_starts(self, seq_len: int) -> np.ndarray:
        """cum[i] = number of valid window start positions in train shards 0..i."""
        if seq_len not in self._starts_cache:
            starts = np.array([max(0, a.shape[0] - seq_len) for a in self.train], dtype=np.int64)
            if starts.sum() <= 0:
                raise DataError(f"no train shard is longer than seq_len+1 ({seq_len + 1}) tokens")
            self._starts_cache[seq_len] = np.cumsum(starts)
        return self._starts_cache[seq_len]

    def train_batch(self, step: int, batch_size: int, seq_len: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The batch for optimizer step ``step``: (inputs, targets), each (batch_size, seq_len) int64.

        Windows are drawn uniformly at random over the whole training set from
        a generator seeded by ``(seed, step)`` only -- no hidden state.
        """
        cum = self._cumulative_starts(seq_len)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(step)]))
        picks = rng.integers(0, int(cum[-1]), size=batch_size)
        shard_ids = np.searchsorted(cum, picks, side="right")
        offsets = picks - np.where(shard_ids > 0, cum[shard_ids - 1], 0)
        out = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        for i in range(batch_size):
            o = int(offsets[i])
            out[i] = self.train[int(shard_ids[i])][o : o + seq_len + 1]
        t = torch.from_numpy(out)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    # --- validation batches -------------------------------------------------

    def n_val_sequences(self, seq_len: int) -> int:
        return sum((a.shape[0] - 1) // seq_len for a in self.val)

    def val_batches(
        self, batch_size: int, seq_len: int, max_sequences: int = 0
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Fixed, non-overlapping validation windows in order -- identical for every run and every eval.

        The set of sequences depends only on ``seq_len`` and ``max_sequences``
        (0 = the whole split), never on ``batch_size``: the last batch is
        simply shorter. So two runs that ended up with different micro-batch
        sizes are still scored on exactly the same tokens.
        """
        total = self.n_val_sequences(seq_len)
        if max_sequences > 0:
            total = min(total, max_sequences)
        if total <= 0:
            raise DataError(f"validation split is too small for seq_len={seq_len}")

        buf = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        filled = produced = 0
        for arr in self.val:
            for k in range((arr.shape[0] - 1) // seq_len):
                if produced + filled >= total:
                    break
                buf[filled] = arr[k * seq_len : k * seq_len + seq_len + 1]
                filled += 1
                if filled == batch_size:
                    t = torch.from_numpy(buf.copy())
                    yield t[:, :-1].contiguous(), t[:, 1:].contiguous()
                    produced += filled
                    filled = 0
        if filled:
            t = torch.from_numpy(buf[:filled].copy())
            yield t[:, :-1].contiguous(), t[:, 1:].contiguous()

    # --- extras ---------------------------------------------------------------

    def hellaswag_path(self) -> Path | None:
        path = self.data_dir / HELLASWAG_FILE
        listed = any(e["name"] == HELLASWAG_FILE for e in self.manifest.get("extras", []))
        return path if listed and path.is_file() else None


# --------------------------------------------------------------------------
# Dataset <-> mirror
# --------------------------------------------------------------------------


def push_dataset(mirror: Mirror, data_dir: Path, key: str, log: logging.Logger) -> None:
    """Upload every file, then the manifest last (so a remote manifest implies a complete copy)."""
    if not mirror.enabled:
        return
    data_dir = Path(data_dir)
    manifest = load_manifest(data_dir)
    entries = list(manifest["shards"]) + list(manifest.get("extras", []))
    for i, entry in enumerate(entries, 1):
        log.info("mirroring dataset file %d/%d: %s (%s)", i, len(entries), entry["name"], human_bytes(entry["bytes"]))
        mirror.upload(data_dir / entry["name"], f"{key}/{entry['name']}")
    mirror.upload(data_dir / MANIFEST, f"{key}/{MANIFEST}")


def fetch_dataset(mirror: Mirror, key: str, data_dir: Path, cfg: DataConfig, log: logging.Logger) -> bool:
    """Download a dataset from the mirror, verifying every file. False if the mirror has none."""
    if not mirror.enabled:
        return False
    manifest = mirror.read_json(f"{key}/{MANIFEST}")
    if manifest is None:
        return False
    if not isinstance(manifest, dict) or manifest.get("identity") != cfg.identity():
        raise DataError(
            f"the mirror already holds a *different* dataset under '{key}'. "
            f"Give this one a new data.name instead of overwriting it."
        )
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    entries = list(manifest["shards"]) + list(manifest.get("extras", []))
    for i, entry in enumerate(entries, 1):
        dst = data_dir / entry["name"]
        if dst.is_file() and dst.stat().st_size == entry["bytes"] and sha256_file(dst) == entry["sha256"]:
            continue
        log.info("fetching dataset file %d/%d from mirror: %s (%s)", i, len(entries), entry["name"], human_bytes(entry["bytes"]))
        if not mirror.download(f"{key}/{entry['name']}", dst):
            raise DataError(f"mirror manifest lists {entry['name']} but the object is missing")
        if sha256_file(dst) != entry["sha256"]:
            dst.unlink()
            raise DataError(f"{entry['name']} from the mirror failed its checksum")
    atomic_write_json(data_dir / MANIFEST, manifest)
    return True


def ensure_dataset(cfg: DataConfig, data_dir: Path, mirror: Mirror, key: str, log: logging.Logger) -> dict:
    """Make sure a complete, verified copy of the dataset is on local disk.

    Tries, in order: (1) what is already on disk, (2) the mirror, (3) building
    it from the source. Whatever path is taken, every file is hash-verified
    before this returns, and a freshly built dataset is pushed to the mirror.
    """
    data_dir = Path(data_dir)

    # 1. Local copy.
    if (data_dir / MANIFEST).exists():
        manifest = load_manifest(data_dir)
        if manifest["identity"] != cfg.identity():
            raise DataError(
                f"{data_dir} holds a dataset built with different settings than this config asks for. "
                f"Change data.name (or delete that directory) -- refusing to mix them."
            )
        problems = verify_dataset(data_dir, manifest, full=True)
        if not problems:
            log.info("dataset OK on disk: %s (%s train tokens, fingerprint %s)", data_dir,
                     f"{manifest['totals']['train_tokens']:,}", manifest_fingerprint(manifest))
            _ensure_mirrored(mirror, data_dir, key, cfg, log)
            return manifest
        log.error("local dataset failed verification (%s); repairing", "; ".join(problems[:3]))
        (data_dir / MANIFEST).unlink()
        # A rebuild must not trust the record of which shards were finished.
        (data_dir / "prep_state.json").unlink(missing_ok=True)

    # 2. Mirror.
    try:
        if fetch_dataset(mirror, key, data_dir, cfg, log):
            manifest = load_manifest(data_dir)
            log.info("dataset restored from %s (fingerprint %s)", mirror.description, manifest_fingerprint(manifest))
            return manifest
    except MirrorError as e:
        log.error("could not fetch the dataset from the mirror (%s); building it from source instead", e)

    # 3. Build from source.
    if cfg.kind == "synthetic":
        log.info("building synthetic dataset in %s", data_dir)
        manifest = build_synthetic_dataset(cfg, data_dir)
    else:
        from mgpt.prepare_data import build_hf_dataset

        manifest = build_hf_dataset(cfg, data_dir, log)
    problems = verify_dataset(data_dir, manifest, full=True)
    if problems:
        raise DataError("freshly built dataset failed verification: " + "; ".join(problems[:5]))
    _ensure_mirrored(mirror, data_dir, key, cfg, log)
    return manifest


def _ensure_mirrored(mirror: Mirror, data_dir: Path, key: str, cfg: DataConfig, log: logging.Logger) -> None:
    """Push the dataset to the mirror unless an identical copy is already there. Never fatal."""
    if not mirror.enabled:
        return
    try:
        remote = mirror.read_json(f"{key}/{MANIFEST}")
        local = load_manifest(data_dir)
        if isinstance(remote, dict):
            if manifest_fingerprint(remote) == manifest_fingerprint(local):
                return
            log.error(
                "the mirror holds a different dataset under '%s'; leaving it untouched. "
                "Training will use the local copy.", key,
            )
            return
        push_dataset(mirror, data_dir, key, log)
        log.info("dataset mirrored to %s/%s", mirror.description, key)
    except (MirrorError, DataError) as e:
        log.error("could not mirror the dataset (continuing with the local copy): %s", e)
