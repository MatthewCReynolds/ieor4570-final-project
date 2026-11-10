"""Build the token dataset from a Hugging Face parquet dataset (FineWeb-edu).

The build is restartable. Source files are processed one at a time; each
file's shards are recorded in ``prep_state.json`` only once all of them are on
disk, so after an interruption the build redoes at most the file it was in the
middle of. The manifest is written last.

Can be run on its own:

    uv run python -m mgpt.prepare_data --experiment configs/ladder.yaml --work-dir work
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from mgpt.config import ConfigError, DataConfig, Paths, load_experiment
from mgpt.data import (
    HELLASWAG_FILE,
    DataError,
    build_synthetic_dataset,
    ensure_dataset,
    file_entry,
    write_manifest,
    write_shard,
)
from mgpt.mirror import MirrorError, make_mirror
from mgpt.utils import (
    EXIT_CONFIG,
    EXIT_FAILURE,
    EXIT_OK,
    atomic_write_json,
    atomic_write_text,
    free_disk_bytes,
    human_bytes,
    read_json,
    retry,
    setup_logging,
)

PREP_STATE = "prep_state.json"


class _SourceReadError(Exception):
    """A source file could not be read (probably a damaged download); worth a retry."""

# --------------------------------------------------------------------------
# Tokenizers
# --------------------------------------------------------------------------

_ENC = None  # per-process tokenizer, created by _init_worker


class _BytesEncoder:
    """UTF-8 bytes as tokens (0..255), id 256 = end of text. Offline; used by tests."""

    eot_token = 256
    n_vocab = 257

    def encode_ordinary(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


def get_encoder(name: str):
    if name == "bytes":
        return _BytesEncoder()
    if name == "gpt2":
        import tiktoken

        return retry(lambda: tiktoken.get_encoding("gpt2"), what="load GPT-2 tokenizer", attempts=4)
    raise DataError(f"unknown tokenizer '{name}'")


def _init_worker(name: str) -> None:
    global _ENC
    _ENC = get_encoder(name)


def _encode_batch(texts: list[str]) -> list[np.ndarray]:
    """Tokenise documents; each becomes [EOT, tok, tok, ...] as uint16."""
    eot = _ENC.eot_token
    out = []
    for text in texts:
        ids = _ENC.encode_ordinary(text)
        arr = np.empty(len(ids) + 1, dtype=np.uint16)
        arr[0] = eot
        arr[1:] = ids
        out.append(arr)
    return out


class _Tokenizer:
    """Tokenises batches of documents on a pool of worker processes -- and never waits on it forever.

    A worker pool can stall without raising anything: if workers die while
    starting up (for example because the launching script cannot be re-imported
    by the child processes), the pool quietly respawns them in a loop and a
    plain ``pool.map`` blocks for good. So every wait here has a timeout, the
    pool is tested with a real job before it is trusted, and on any trouble the
    work continues in this process: slower, but it finishes.
    """

    def __init__(self, name: str, workers: int, log: logging.Logger, timeout_s: float = 600.0, selftest_s: float = 120.0):
        self.name, self.log, self.timeout_s = name, log, timeout_s
        self.pool = None
        _init_worker(name)  # the parent always has a tokenizer: for the fallback, and to fail fast if it cannot load
        self.eot_token = _ENC.eot_token
        if workers > 1:
            try:
                self.pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(name,))
                probe = self.pool.map_async(_encode_batch, [["tokenizer self-test"]] * workers).get(timeout=selftest_s)
                if len(probe) != workers:
                    raise RuntimeError("worker pool returned an incomplete answer")
            except Exception as e:  # noqa: BLE001
                self._degrade(f"worker pool failed its start-up test ({type(e).__name__}: {e})")
        self.workers = workers if self.pool is not None else 1

    def _degrade(self, why: str) -> None:
        self.log.error("TOKENIZER: %s. Continuing in a single process: slower, but it will finish.", why)
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None
        self.workers = 1

    def encode(self, chunks: list[list[str]]) -> list[list[np.ndarray]]:
        """Tokenise each chunk of documents; results are in the same order as the input."""
        if self.pool is not None:
            try:
                return self.pool.map_async(_encode_batch, chunks).get(timeout=self.timeout_s)
            except Exception as e:  # noqa: BLE001 - includes multiprocessing.TimeoutError
                self._degrade(f"worker pool stopped responding ({type(e).__name__}: {e})")
        return [_encode_batch(chunk) for chunk in chunks]

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def _tokenize_parquet(path: Path, text_column: str, tok: _Tokenizer) -> Iterator[np.ndarray]:
    """Yield one token array per document, in file order, with bounded memory."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    if text_column not in pf.schema_arrow.names:
        raise DataError(f"{path.name} has no '{text_column}' column (columns: {pf.schema_arrow.names})")
    window: list[list[str]] = []
    for batch in pf.iter_batches(batch_size=256, columns=[text_column]):
        texts = [t for t in batch.column(0).to_pylist() if isinstance(t, str) and t]
        if texts:
            window.append(texts)
        if len(window) >= max(1, tok.workers) * 4:
            for result in tok.encode(window):
                yield from result
            window = []
    for result in tok.encode(window):
        yield from result


# --------------------------------------------------------------------------
# Shard writer
# --------------------------------------------------------------------------


class _ShardWriter:
    """Accumulates tokens and writes fixed-size shards ``<prefix>_<k>.npy``."""

    def __init__(self, data_dir: Path, prefix: str, shard_tokens: int, split: str):
        self.data_dir, self.prefix, self.split = data_dir, prefix, split
        self.buf = np.empty(shard_tokens, dtype=np.uint16)
        self.fill = 0
        self.entries: list[dict] = []
        self.total = 0

    def add(self, tokens: np.ndarray) -> None:
        pos = 0
        while pos < len(tokens):
            n = min(len(tokens) - pos, len(self.buf) - self.fill)
            self.buf[self.fill : self.fill + n] = tokens[pos : pos + n]
            self.fill += n
            pos += n
            if self.fill == len(self.buf):
                self._flush()
        self.total += len(tokens)

    def _flush(self) -> None:
        if self.fill == 0:
            return
        name = f"{self.prefix}_{len(self.entries):04d}.npy"
        self.entries.append(write_shard(self.data_dir / name, self.buf[: self.fill].copy(), self.split))
        self.fill = 0

    def close(self) -> list[dict]:
        self._flush()
        return self.entries


# --------------------------------------------------------------------------
# Source files
# --------------------------------------------------------------------------


def list_source_files(cfg: DataConfig) -> list[str]:
    from huggingface_hub import HfApi

    def once() -> list[str]:
        files = HfApi().list_repo_files(cfg.repo, repo_type="dataset", revision=cfg.revision)
        prefix = cfg.prefix.strip("/") + "/" if cfg.prefix else ""
        return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))

    files = retry(once, what=f"list files of {cfg.repo}", attempts=5)
    if not files:
        raise DataError(f"no parquet files under '{cfg.prefix}' in {cfg.repo}@{cfg.revision[:12]}")
    return files


def download_source_file(cfg: DataConfig, filename: str, cache_dir: Path, log: logging.Logger) -> Path:
    from huggingface_hub import hf_hub_download

    def once() -> Path:
        return Path(
            hf_hub_download(cfg.repo, filename, repo_type="dataset", revision=cfg.revision, local_dir=str(cache_dir))
        )

    return retry(once, what=f"download {filename}", attempts=5, base_delay=5.0, log=log)


# --------------------------------------------------------------------------
# HellaSwag
# --------------------------------------------------------------------------


def build_hellaswag(cfg: DataConfig, data_dir: Path, cache_dir: Path, log: logging.Logger) -> dict | None:
    """Tokenise the HellaSwag validation set once, so evaluation needs no network and no tokenizer.

    Returns the manifest entry, or None if the download fails -- HellaSwag is a
    nice-to-have metric and must never block training.
    """
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        src = retry(
            lambda: hf_hub_download(
                cfg.hellaswag_repo, cfg.hellaswag_file, repo_type="dataset",
                revision=cfg.hellaswag_revision, local_dir=str(cache_dir / "hellaswag"),
            ),
            what="download HellaSwag", attempts=4, base_delay=5.0, log=log,
        )
        table = pq.read_table(src, columns=["ctx", "endings", "label"]).to_pylist()
        enc = get_encoder("gpt2")
        examples = []
        for row in table:
            endings = list(row["endings"])
            label = int(row["label"])
            if len(endings) != 4 or not 0 <= label < 4:
                raise DataError(f"unexpected HellaSwag row: {row!r}")
            examples.append({
                "ctx": enc.encode(row["ctx"]),
                "endings": [enc.encode(" " + e) for e in endings],
                "label": label,
            })
        if len(examples) < 1000:
            raise DataError(f"HellaSwag validation has only {len(examples)} rows; expected ~10,042")
        out = data_dir / HELLASWAG_FILE
        atomic_write_text(out, json.dumps({"source": f"{cfg.hellaswag_repo}@{cfg.hellaswag_revision}", "examples": examples}))
        log.info("HellaSwag: tokenised %d validation examples", len(examples))
        return file_entry(out)
    except Exception as e:  # noqa: BLE001 - deliberately broad, see docstring
        log.error("HellaSwag is unavailable (%s: %s). Continuing without it; runs will report validation loss only.",
                  type(e).__name__, e)
        return None


# --------------------------------------------------------------------------
# The build
# --------------------------------------------------------------------------


def build_hf_dataset(
    cfg: DataConfig,
    data_dir: Path,
    log: logging.Logger,
    *,
    workers: int | None = None,
    local_files: list[Path] | None = None,
) -> dict:
    """Tokenise source parquet files into shards until ``cfg.train_tokens`` is reached.

    ``local_files`` replaces the Hugging Face download (used by tests).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = data_dir / "_source_cache"
    identity = cfg.identity()

    state = read_json(data_dir / PREP_STATE)
    if not isinstance(state, dict) or state.get("identity") != identity:
        if isinstance(state, dict):
            log.warning("found a partial build with different settings in %s; starting over", data_dir)
        for p in list(data_dir.glob("*.npy")) + list(data_dir.glob("*.npy.tmp")):
            p.unlink()
        state = {"identity": identity, "val": None, "files": {}}
        atomic_write_json(data_dir / PREP_STATE, state)

    need_bytes = 2 * (cfg.train_tokens + cfg.val_tokens) + 3 * 2**30  # shards + one source file at a time
    if local_files is None and free_disk_bytes(data_dir) < need_bytes:
        raise DataError(
            f"not enough disk space to build the dataset in {data_dir}: need about {human_bytes(need_bytes)}, "
            f"have {human_bytes(free_disk_bytes(data_dir))}"
        )

    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    source_names = [p.name for p in local_files] if local_files is not None else list_source_files(cfg)
    log.info("building dataset '%s': target %s train + %s val tokens from %d source file(s), %d worker(s)",
             cfg.name, f"{cfg.train_tokens:,}", f"{cfg.val_tokens:,}", len(source_names), workers)

    tok = _Tokenizer(cfg.tokenizer, workers, log)
    eot = tok.eot_token

    def train_total() -> int:
        return sum(s["n_tokens"] for f in state["files"].values() for s in f["shards"])

    def process_file(fi: int, name: str) -> None:
        """Tokenise one source file into shards and commit it to the state file."""
        # Remove debris from an interrupted attempt at this file.
        for p in data_dir.glob(f"train_{fi:03d}_*.npy*"):
            p.unlink()
        t0 = time.monotonic()
        path = local_files[fi] if local_files is not None else download_source_file(cfg, name, cache_dir, log)

        writer = _ShardWriter(data_dir, f"train_{fi:03d}", cfg.shard_tokens, "train")
        val_entry = state["val"]
        val_parts: list[np.ndarray] | None = [] if val_entry is None else None
        val_count = n_docs = 0
        already = train_total()
        truncated = False
        try:
            for doc in _tokenize_parquet(path, cfg.text_column, tok):
                n_docs += 1
                if val_parts is not None:
                    # The first documents of the first file become the validation split.
                    val_parts.append(doc)
                    val_count += len(doc)
                    if val_count >= cfg.val_tokens:
                        for p in data_dir.glob("val_*.npy*"):
                            p.unlink()
                        val_entry = write_shard(data_dir / "val_000_0000.npy", np.concatenate(val_parts), "val")
                        val_parts = None
                    continue
                writer.add(doc)
                if already + writer.total >= cfg.train_tokens:
                    truncated = True
                    break
        except DataError:
            raise
        except Exception as e:
            # Most likely a damaged download: drop it so the retry fetches a fresh copy.
            if local_files is None:
                path.unlink(missing_ok=True)
            raise _SourceReadError(f"could not read {name}: {type(e).__name__}: {e}") from e
        if val_parts is not None:
            raise DataError(
                f"{name} ran out after {val_count:,} tokens, before the validation split ({cfg.val_tokens:,}) was full"
            )
        entries = writer.close()
        state["val"] = val_entry
        state["files"][name] = {"shards": entries, "docs": n_docs, "truncated": truncated}
        atomic_write_json(data_dir / PREP_STATE, state)  # commit this source file
        dt = time.monotonic() - t0
        log.info("  %s: %s docs -> %s train tokens in %.0fs (%.1fM tok/s) | total %s / %s",
                 name, f"{n_docs:,}", f"{writer.total:,}", dt, writer.total / max(dt, 1e-9) / 1e6,
                 f"{train_total():,}", f"{cfg.train_tokens:,}")
        if local_files is None:
            path.unlink(missing_ok=True)  # free ~2 GB before fetching the next source file

    try:
        for fi, name in enumerate(source_names):
            if name in state["files"]:
                continue
            if train_total() >= cfg.train_tokens:
                break
            try:
                retry(lambda fi=fi, name=name: process_file(fi, name), what=f"tokenise {name}", attempts=3,
                      base_delay=5.0, exceptions=(_SourceReadError,), log=log)
            except _SourceReadError as e:
                raise DataError(str(e)) from e
    finally:
        tok.close()

    if state["val"] is None or train_total() < cfg.train_tokens:
        raise DataError(
            f"source exhausted: got {train_total():,} of the requested {cfg.train_tokens:,} train tokens "
            f"from {len(source_names)} file(s). Lower data.train_tokens."
        )

    shards = [state["val"]] + [s for name in source_names if name in state["files"] for s in state["files"][name]["shards"]]
    top = max(int(np.load(data_dir / s["name"], mmap_mode="r").max()) for s in shards)
    if top >= cfg.vocab_size:
        raise DataError(f"token id {top} found but vocab_size is {cfg.vocab_size}")

    extras = []
    if cfg.hellaswag:
        entry = build_hellaswag(cfg, data_dir, cache_dir, log)
        if entry is not None:
            extras.append(entry)

    manifest = write_manifest(
        data_dir, cfg, shards, extras,
        {"tokenizer": cfg.tokenizer, "eot_token": int(eot),
         "source_files": [n for n in source_names if n in state["files"]]},
    )
    import shutil

    shutil.rmtree(cache_dir, ignore_errors=True)
    log.info("dataset complete: %s train / %s val tokens in %d shards",
             f"{manifest['totals']['train_tokens']:,}", f"{manifest['totals']['val_tokens']:,}", len(shards))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build (or verify) the token dataset for an experiment.")
    parser.add_argument("--experiment", required=True, help="experiment YAML")
    parser.add_argument("--work-dir", default="work")
    parser.add_argument("--mirror", default=os.environ.get("MGPT_MIRROR", ""), help="gs://bucket/prefix or a directory")
    args = parser.parse_args(argv)
    log = setup_logging()
    try:
        exp = load_experiment(args.experiment)
        paths = Paths.for_experiment(args.work_dir, exp)
        mirror = make_mirror(args.mirror)
        manifest = ensure_dataset(exp.data, paths.data_dir, mirror, paths.data_key, log)
    except (ConfigError, MirrorError) as e:
        log.error("configuration problem: %s", e)
        return EXIT_CONFIG
    except DataError as e:
        log.error("data build failed: %s", e)
        return EXIT_FAILURE
    log.info("dataset ready at %s: %s", paths.data_dir, json.dumps(manifest["totals"]))
    return EXIT_OK


__all__ = ["build_hf_dataset", "build_synthetic_dataset", "build_hellaswag", "get_encoder", "main"]

if __name__ == "__main__":
    sys.exit(main())
