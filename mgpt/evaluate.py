"""Evaluation: validation loss, HellaSwag, and OpenAI's GPT-2 as a reference point.

The same functions score our runs and the original GPT-2 weights, so the
comparison in the final table is apples to apples. Loading the original
weights into our baseline architecture is also the strongest correctness check
we have: if our model reproduces the published HellaSwag number with OpenAI's
weights, the architecture and the evaluation code are both right.

    uv run python -m mgpt.evaluate --experiment configs/ladder.yaml --work-dir work --pretrained gpt2
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F

from mgpt.config import ConfigError, ModelConfig, Paths, load_experiment
from mgpt.data import DataError, TokenData
from mgpt.model import GPT
from mgpt.utils import EXIT_CONFIG, EXIT_FAILURE, EXIT_OK, atomic_write_json, retry, setup_logging, utc_now

GPT2_REPO = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
# OpenAI's checkpoint stores these as Conv1D weights, i.e. transposed relative to nn.Linear.
_TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")

AutocastFactory = Callable[[], contextlib.AbstractContextManager]


def no_autocast() -> contextlib.AbstractContextManager:
    return contextlib.nullcontext()


def make_autocast(device_type: str, amp: bool) -> AutocastFactory:
    if amp:
        return lambda: torch.autocast(device_type=device_type, dtype=torch.bfloat16)
    return no_autocast


# --------------------------------------------------------------------------
# Validation loss
# --------------------------------------------------------------------------


@torch.no_grad()
def estimate_val_loss(
    model: torch.nn.Module,
    data: TokenData,
    *,
    batch_size: int,
    seq_len: int,
    max_sequences: int,
    device: torch.device,
    autocast: AutocastFactory = no_autocast,
    on_batch: Callable[[], None] | None = None,
) -> tuple[float, int]:
    """Mean next-token cross-entropy (nats) over a fixed set of validation windows.

    Returns ``(loss, n_tokens)``. Leaves the model in training mode.
    """
    was_training = model.training
    model.eval()
    total, n_seq = 0.0, 0
    try:
        for x, y in data.val_batches(batch_size, seq_len, max_sequences):
            x, y = x.to(device), y.to(device)
            with autocast():
                _, loss, _ = model(x, y)
            total += loss.float().item() * x.shape[0]
            n_seq += x.shape[0]
            if on_batch is not None:
                on_batch()
    finally:
        model.train(was_training)
    return total / max(n_seq, 1), n_seq * seq_len


# --------------------------------------------------------------------------
# HellaSwag
# --------------------------------------------------------------------------


def load_hellaswag(path: Path, limit: int = 0) -> list[dict]:
    """All examples, or ``limit`` of them spread evenly through the file.

    Evenly, not "the first N": the validation file is sorted by source (3,243
    ActivityNet items, then 6,799 WikiHow items), and models score very
    differently on the two. With this code OpenAI's GPT-2 scores 34.3% on the
    first 1,500 items but 28.9% on 2,500 spread evenly (published figure for
    all 10,042: 29.6%), so a head-of-file subset would flatter every model.
    """
    with open(path, encoding="utf-8") as f:
        examples = json.load(f)["examples"]
    if limit <= 0 or limit >= len(examples):
        return examples
    return [examples[(i * len(examples)) // limit] for i in range(limit)]


@torch.no_grad()
def evaluate_hellaswag(
    model: torch.nn.Module,
    examples: list[dict],
    *,
    device: torch.device,
    block_size: int,
    autocast: AutocastFactory = no_autocast,
    logit_budget_bytes: int = 2 * 2**30,
    on_batch: Callable[[], None] | None = None,
) -> dict:
    """HellaSwag accuracy by completion likelihood.

    Each example is a context with four candidate endings. The model's choice
    is the ending with the lowest *average* per-token loss given the context
    (the standard "acc_norm" scoring for models that are not fine-tuned).
    """
    if not examples:
        raise ValueError("no HellaSwag examples")
    was_training = model.training
    model.eval()
    correct = total = 0
    try:
        longest = max(len(ex["ctx"]) + max(len(e) for e in ex["endings"]) for ex in examples)
        longest = min(longest, block_size)
        vocab = model.cfg.vocab_size if hasattr(model, "cfg") else 50257
        # Each scored row materialises (length x vocab) float32 logits; keep a batch inside the budget.
        per_batch = max(1, min(64, logit_budget_bytes // (4 * longest * vocab * 4)))
        for start in range(0, len(examples), per_batch):
            chunk = examples[start : start + per_batch]
            rows, masks = [], []
            for ex in chunk:
                for ending in ex["endings"]:
                    toks = list(ex["ctx"]) + list(ending)
                    mask = [0] * len(ex["ctx"]) + [1] * len(ending)
                    if len(toks) > block_size:  # keep the ending, trim the oldest context
                        toks, mask = toks[-block_size:], mask[-block_size:]
                    rows.append(toks)
                    masks.append(mask)
            width = max(len(r) for r in rows)
            tokens = torch.zeros((len(rows), width), dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.float32)
            for i, (r, m) in enumerate(zip(rows, masks)):
                tokens[i, : len(r)] = torch.tensor(r, dtype=torch.long)
                mask[i, : len(m)] = torch.tensor(m, dtype=torch.float32)
            tokens, mask = tokens.to(device), mask.to(device)
            with autocast():
                logits, _, _ = model(tokens)
            logits = logits[:, :-1].float()
            targets = tokens[:, 1:]
            losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
            losses = losses.view(targets.shape) * mask[:, 1:]
            avg = losses.sum(dim=1) / mask[:, 1:].sum(dim=1).clamp(min=1)
            pred = avg.view(len(chunk), 4).argmin(dim=1).cpu()
            labels = torch.tensor([ex["label"] for ex in chunk])
            correct += int((pred == labels).sum())
            total += len(chunk)
            if on_batch is not None:
                on_batch()
    finally:
        model.train(was_training)
    acc = correct / total
    return {"accuracy": acc, "correct": correct, "n": total, "stderr": math.sqrt(acc * (1 - acc) / total)}


# --------------------------------------------------------------------------
# OpenAI's GPT-2 weights in our architecture
# --------------------------------------------------------------------------


def convert_gpt2_state_dict(theirs: dict[str, torch.Tensor], ours: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map an OpenAI/Hugging Face GPT-2 state dict onto our parameter names. Strict: every tensor must land."""
    mapped: dict[str, torch.Tensor] = {}
    for key, value in theirs.items():
        if key.endswith((".attn.bias", ".attn.masked_bias")) or key == "lm_head.weight":
            continue  # causal-mask buffers / the tied output head
        name = key if key.startswith("transformer.") else f"transformer.{key}"
        if key.endswith(_TRANSPOSED):
            value = value.t()
        if name not in ours:
            raise ValueError(f"unexpected tensor in GPT-2 checkpoint: {key}")
        if tuple(ours[name].shape) != tuple(value.shape):
            raise ValueError(f"shape mismatch for {key}: {tuple(value.shape)} vs ours {tuple(ours[name].shape)}")
        mapped[name] = value.contiguous()
    mapped["lm_head.weight"] = mapped["transformer.wte.weight"]
    missing = sorted(set(ours) - set(mapped))
    if missing:
        raise ValueError(f"GPT-2 checkpoint is missing tensors we need: {missing[:5]}")
    return mapped


def load_pretrained_gpt2(log: logging.Logger | None = None) -> GPT:
    """OpenAI's GPT-2 small (124M) loaded into our baseline model."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = retry(
        lambda: hf_hub_download(GPT2_REPO, "model.safetensors", revision=GPT2_REVISION),
        what="download GPT-2 weights", attempts=4, base_delay=5.0, log=log,
    )
    model = GPT(ModelConfig())  # the defaults are GPT-2 small
    model.load_state_dict(convert_gpt2_state_dict(load_file(path), model.state_dict()), strict=True)
    return model


def load_run_checkpoint(path: Path) -> tuple[GPT, dict]:
    """Rebuild a model from one of our training checkpoints. Returns (model, checkpoint payload)."""
    from mgpt.checkpoint import load_checkpoint

    payload = load_checkpoint(path)
    model = GPT(ModelConfig(**payload["run"]["model"]))
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def pick_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise ConfigError("device 'cuda' requested but no CUDA GPU is available")
    if pref == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("device 'mps' requested but MPS is not available")
    return torch.device(pref)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a model on the experiment's validation split and HellaSwag.")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--work-dir", default="work")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pretrained", choices=["gpt2"], help="evaluate OpenAI's GPT-2 small weights")
    group.add_argument("--checkpoint", help="evaluate one of our checkpoints (.pt)")
    parser.add_argument("--out", help="write the result JSON here")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-sequences", type=int, default=0, help="validation sequences to score (0 = all)")
    parser.add_argument("--hellaswag-examples", type=int, default=0, help="0 = all")
    args = parser.parse_args(argv)
    log = setup_logging()
    try:
        exp = load_experiment(args.experiment)
        paths = Paths.for_experiment(args.work_dir, exp)
        device = pick_device(args.device)
        data = TokenData(paths.data_dir)
        if args.pretrained:
            model, label = load_pretrained_gpt2(log), "openai-gpt2-124M"
            if data.vocab_size > model.cfg.vocab_size:
                raise ConfigError("dataset vocabulary is larger than GPT-2's")
        else:
            model, payload = load_run_checkpoint(Path(args.checkpoint))
            label = f"{payload['run']['name']}@step{payload['step']}"
    except (ConfigError, DataError) as e:
        log.error("%s", e)
        return EXIT_CONFIG
    except Exception as e:  # noqa: BLE001
        log.error("could not set up evaluation: %s: %s", type(e).__name__, e)
        return EXIT_FAILURE

    model.to(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = make_autocast(device.type, amp)
    seq_len = min(model.cfg.block_size, 1024)
    log.info("evaluating %s on %s (%d params)", label, device, model.num_params())
    val_loss, n_tokens = estimate_val_loss(
        model, data, batch_size=args.batch_size, seq_len=seq_len, max_sequences=args.max_sequences,
        device=device, autocast=autocast,
    )
    result = {
        "model": label, "params": model.num_params(), "val_loss": val_loss, "val_tokens": n_tokens,
        "data_fingerprint": data.fingerprint, "hellaswag": None, "evaluated_utc": utc_now(),
    }
    log.info("validation loss %.4f over %s tokens", val_loss, f"{n_tokens:,}")
    hs_path = data.hellaswag_path()
    if hs_path is not None:
        hs = evaluate_hellaswag(
            model, load_hellaswag(hs_path, args.hellaswag_examples), device=device,
            block_size=model.cfg.block_size, autocast=autocast,
        )
        result["hellaswag"] = hs
        log.info("HellaSwag accuracy %.4f (%d/%d)", hs["accuracy"], hs["correct"], hs["n"])
    else:
        log.warning("no HellaSwag file in the dataset; skipping")
    if args.out:
        atomic_write_json(Path(args.out), result)
    print("EVAL_RESULT " + json.dumps(result, sort_keys=True))
    return EXIT_OK


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
