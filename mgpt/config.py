"""Configuration: one source of truth for every knob, validated up front.

An *experiment* is a YAML file that lists runs. Each run is a full model
config plus a full training config. Everything is checked when the file is
loaded -- unknown keys, wrong types, impossible combinations -- so a typo in
the fifth run is caught before the first run starts, not four GPU-hours later.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import math
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mgpt.utils import sha256_text


class ConfigError(ValueError):
    """The configuration is invalid. Retrying will not help; a human must fix it."""


_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")

# The four switches that make up the ladder, and what each may be set to.
MODEL_CHOICES: dict[str, tuple[str, ...]] = {
    "pos_encoding": ("learned", "rope"),
    "norm": ("layernorm", "rmsnorm"),
    "mlp": ("gelu", "swiglu", "moe"),
    "attention": ("mha", "mla"),
}


# --------------------------------------------------------------------------
# Generic dict -> dataclass loading with strict key and type checking
# --------------------------------------------------------------------------


def _coerce(where: str, name: str, value: Any, typ: Any) -> Any:
    """Check ``value`` against the annotated type, converting only where it is unambiguous."""
    origin = typing.get_origin(typ)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(typ) if a is not type(None)]
        if value is None:
            return None
        if len(args) != 1:
            raise ConfigError(f"{where}.{name}: unsupported annotation {typ!r}")
        typ = args[0]
    if value is None:
        raise ConfigError(f"{where}.{name}: must not be null")

    if typ is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{where}.{name}: expected true/false, got {value!r}")
    if typ is int:
        if isinstance(value, bool):
            raise ConfigError(f"{where}.{name}: expected an integer, got {value!r}")
        if isinstance(value, int):
            return value
        # YAML reads `2e9` as a string and `2.0e9` as a float; accept both when integral.
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}.{name}: expected an integer, got {value!r}") from None
        if not math.isfinite(as_float) or as_float != int(as_float):
            raise ConfigError(f"{where}.{name}: expected an integer, got {value!r}")
        return int(as_float)
    if typ is float:
        if isinstance(value, bool):
            raise ConfigError(f"{where}.{name}: expected a number, got {value!r}")
        try:
            out = float(value)  # also handles YAML's string reading of `6e-4`
        except (TypeError, ValueError):
            raise ConfigError(f"{where}.{name}: expected a number, got {value!r}") from None
        if not math.isfinite(out):
            raise ConfigError(f"{where}.{name}: must be finite, got {value!r}")
        return out
    if typ is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"{where}.{name}: expected text, got {value!r}")
    raise ConfigError(f"{where}.{name}: unsupported annotation {typ!r}")


def _from_dict(cls: type, raw: Any, where: str) -> Any:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(raw).__name__}")
    hints = typing.get_type_hints(cls)
    valid = {f.name for f in dataclasses.fields(cls)}
    kwargs = {}
    for key, value in raw.items():
        if key not in valid:
            near = difflib.get_close_matches(str(key), sorted(valid), n=1)
            hint = f" (did you mean '{near[0]}'?)" if near else ""
            raise ConfigError(f"{where}: unknown key '{key}'{hint}. Valid keys: {', '.join(sorted(valid))}")
        kwargs[key] = _coerce(where, key, value, hints[key])
    obj = cls(**kwargs)
    obj.validate(where)
    return obj


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    """Architecture. The defaults are exactly GPT-2 small (124M)."""

    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True

    # --- the ladder: each switch replaces one GPT-2 component with a modern one
    pos_encoding: str = "learned"  # learned | rope
    norm: str = "layernorm"  # layernorm | rmsnorm
    mlp: str = "gelu"  # gelu | swiglu | moe
    attention: str = "mha"  # mha | mla

    rope_base: float = 10000.0
    # SwiGLU hidden width. Default 8/3 * n_embd, which matches the parameter
    # count of GPT-2's 4x GELU MLP (2 * 4d * d == 3 * (8d/3) * d).
    swiglu_hidden: int | None = None

    # Multi-head latent attention (DeepSeek-V2). Defaults follow the paper's
    # ratios: KV latent = 4 * head_dim, rotary dims per head = head_dim / 2.
    mla_kv_latent: int | None = None
    mla_q_latent: int | None = None
    mla_rope_dim: int | None = None

    # Mixture of experts (stretch goal): shared + routed SwiGLU experts.
    moe_n_shared: int = 1
    moe_n_routed: int = 8
    moe_top_k: int = 2
    moe_expert_hidden: int | None = None
    moe_balance_coef: float = 0.01

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def swiglu_hidden_dim(self) -> int:
        return self.swiglu_hidden if self.swiglu_hidden is not None else (8 * self.n_embd) // 3

    @property
    def mla_kv_latent_dim(self) -> int:
        return self.mla_kv_latent if self.mla_kv_latent is not None else 4 * self.head_dim

    @property
    def mla_q_latent_dim(self) -> int:
        return self.mla_q_latent if self.mla_q_latent is not None else self.n_embd // 2

    @property
    def mla_rope_dim_(self) -> int:
        if self.mla_rope_dim is not None:
            return self.mla_rope_dim
        half = self.head_dim // 2
        return half - (half % 2)

    @property
    def moe_expert_hidden_dim(self) -> int:
        if self.moe_expert_hidden is not None:
            return self.moe_expert_hidden
        # Per-token active width (shared + top-k experts) ~= one dense SwiGLU.
        return max(1, self.swiglu_hidden_dim // (self.moe_n_shared + self.moe_top_k))

    def validate(self, where: str = "model") -> None:
        for key, choices in MODEL_CHOICES.items():
            value = getattr(self, key)
            _require(value in choices, f"{where}.{key}: '{value}' is not one of {list(choices)}")
        for key in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            _require(getattr(self, key) >= 1, f"{where}.{key}: must be >= 1")
        _require(self.vocab_size <= 65536, f"{where}.vocab_size: token shards are uint16, so at most 65536")
        _require(self.n_embd % self.n_head == 0, f"{where}: n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        _require(0.0 <= self.dropout < 1.0, f"{where}.dropout: must be in [0, 1)")
        _require(self.rope_base > 1.0, f"{where}.rope_base: must be > 1")
        if self.pos_encoding == "rope" and self.attention == "mha":
            _require(self.head_dim % 2 == 0, f"{where}: rope needs an even head dim, got {self.head_dim}")
        if self.mlp in ("swiglu", "moe"):
            _require(self.swiglu_hidden_dim >= 1, f"{where}.swiglu_hidden: must be >= 1")
        if self.attention == "mla":
            _require(
                self.pos_encoding == "rope",
                f"{where}: attention=mla requires pos_encoding=rope (MLA's position signal is its decoupled rotary key)",
            )
            _require(self.mla_kv_latent_dim >= 1, f"{where}.mla_kv_latent: must be >= 1")
            _require(self.mla_q_latent_dim >= 1, f"{where}.mla_q_latent: must be >= 1")
            _require(
                self.mla_rope_dim_ >= 2 and self.mla_rope_dim_ % 2 == 0,
                f"{where}.mla_rope_dim: must be a positive even number, got {self.mla_rope_dim_}",
            )
        if self.mlp == "moe":
            _require(self.moe_n_shared >= 0, f"{where}.moe_n_shared: must be >= 0")
            _require(self.moe_n_routed >= 2, f"{where}.moe_n_routed: must be >= 2")
            _require(
                1 <= self.moe_top_k <= self.moe_n_routed,
                f"{where}.moe_top_k: must be between 1 and moe_n_routed ({self.moe_n_routed})",
            )
            _require(self.moe_expert_hidden_dim >= 1, f"{where}.moe_expert_hidden: must be >= 1")
            _require(self.moe_balance_coef >= 0, f"{where}.moe_balance_coef: must be >= 0")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation recipe and run mechanics. Identical for every rung of the ladder."""

    # The fixed compute budget: every run trains on (at least) this many tokens.
    max_tokens: int = 2_000_000_000
    batch_size: int = 256  # sequences per optimizer step
    # Sequences per forward/backward pass. Purely a memory knob: the step is
    # mathematically the same for any value that divides batch_size, and the
    # trainer halves it automatically if the GPU runs out of memory.
    micro_batch_size: int = 64
    seq_len: int = 1024

    max_lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 400
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    seed: int = 1337

    eval_interval: int = 250  # steps between validation passes
    eval_sequences: int = 1280  # validation sequences per periodic eval
    final_eval_sequences: int = 0  # 0 = the whole validation split
    hellaswag: bool = True
    hellaswag_examples: int = 0  # 0 = all 10,042 validation examples
    sample_tokens: int = 64  # length of the text samples written at the end (0 = none)

    log_interval: int = 10
    checkpoint_interval_s: float = 600.0  # wall-clock seconds between checkpoints
    checkpoint_interval_steps: int = 0  # additionally every N steps (0 = off)
    keep_checkpoints: int = 2
    mirror_interval_s: float = 120.0  # how often logs/status are copied off the machine

    device: str = "auto"  # auto | cuda | mps | cpu
    amp: str = "auto"  # auto (bf16 on CUDA, off elsewhere) | bf16 | off
    compile: bool = True  # torch.compile; falls back to eager with a loud warning
    preload_data: bool = True  # read token shards into RAM when they fit comfortably
    hang_timeout_s: float = 1500.0  # no progress for this long => dump stacks and exit

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.seq_len

    @property
    def max_steps(self) -> int:
        return max(1, math.ceil(self.max_tokens / self.tokens_per_step))

    def validate(self, where: str = "train") -> None:
        for key in ("max_tokens", "batch_size", "micro_batch_size", "seq_len", "eval_interval",
                    "eval_sequences", "log_interval", "keep_checkpoints"):
            _require(getattr(self, key) >= 1, f"{where}.{key}: must be >= 1")
        _require(
            self.batch_size % self.micro_batch_size == 0,
            f"{where}: batch_size ({self.batch_size}) must be a multiple of micro_batch_size ({self.micro_batch_size})",
        )
        _require(self.seq_len >= 2, f"{where}.seq_len: must be >= 2")
        _require(self.max_lr > 0, f"{where}.max_lr: must be > 0")
        _require(0 <= self.min_lr_ratio <= 1, f"{where}.min_lr_ratio: must be in [0, 1]")
        _require(self.warmup_steps >= 0, f"{where}.warmup_steps: must be >= 0")
        _require(
            self.warmup_steps < self.max_steps,
            f"{where}.warmup_steps ({self.warmup_steps}) must be smaller than the run length ({self.max_steps} steps)",
        )
        _require(self.weight_decay >= 0, f"{where}.weight_decay: must be >= 0")
        _require(0 <= self.beta1 < 1 and 0 <= self.beta2 < 1, f"{where}: betas must be in [0, 1)")
        _require(self.eps > 0, f"{where}.eps: must be > 0")
        _require(self.grad_clip >= 0, f"{where}.grad_clip: must be >= 0 (0 disables clipping)")
        _require(self.final_eval_sequences >= 0, f"{where}.final_eval_sequences: must be >= 0")
        _require(self.hellaswag_examples >= 0, f"{where}.hellaswag_examples: must be >= 0")
        _require(self.sample_tokens >= 0, f"{where}.sample_tokens: must be >= 0")
        _require(self.checkpoint_interval_s >= 0, f"{where}.checkpoint_interval_s: must be >= 0")
        _require(self.checkpoint_interval_steps >= 0, f"{where}.checkpoint_interval_steps: must be >= 0")
        _require(
            self.checkpoint_interval_s > 0 or self.checkpoint_interval_steps > 0,
            f"{where}: set checkpoint_interval_s and/or checkpoint_interval_steps; running with no periodic checkpoints is not allowed",
        )
        _require(self.mirror_interval_s > 0, f"{where}.mirror_interval_s: must be > 0")
        _require(self.device in ("auto", "cuda", "mps", "cpu"), f"{where}.device: must be auto, cuda, mps or cpu")
        _require(self.amp in ("auto", "bf16", "off"), f"{where}.amp: must be auto, bf16 or off")
        _require(self.hang_timeout_s > 0, f"{where}.hang_timeout_s: must be > 0")


# Fields that define *what is being computed*. A checkpoint may only be resumed
# by a config that agrees on all of them. Everything else (logging cadence,
# micro-batch size, device, ...) can change between sessions without changing
# the result.
TRAIN_IDENTITY_FIELDS = (
    "max_tokens", "batch_size", "seq_len", "max_lr", "min_lr_ratio", "warmup_steps",
    "weight_decay", "beta1", "beta2", "eps", "grad_clip", "seed",
)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DataConfig:
    """Where the training tokens come from."""

    name: str = "fineweb-edu-3b"  # directory name under <work>/data/
    kind: str = "hf_parquet"  # hf_parquet | synthetic

    # hf_parquet: a Hugging Face dataset of parquet files with a text column.
    repo: str = "HuggingFaceFW/fineweb-edu"
    revision: str = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"  # pinned commit
    prefix: str = "sample/10BT"
    text_column: str = "text"
    tokenizer: str = "gpt2"  # gpt2 (tiktoken BPE) | bytes (offline, tests only)

    train_tokens: int = 3_000_000_000
    val_tokens: int = 10_000_000
    shard_tokens: int = 100_000_000
    vocab_size: int = 50257

    # HellaSwag validation set, tokenised once at data-prep time.
    hellaswag: bool = True
    hellaswag_repo: str = "Rowan/hellaswag"
    hellaswag_revision: str = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
    hellaswag_file: str = "data/validation-00000-of-00001.parquet"

    synthetic_seed: int = 0  # synthetic: seed of the generating Markov chain

    def validate(self, where: str = "data") -> None:
        _require(bool(_NAME_RE.match(self.name)), f"{where}.name: use lowercase letters, digits, '-' and '_' (got '{self.name}')")
        _require(self.kind in ("hf_parquet", "synthetic"), f"{where}.kind: must be hf_parquet or synthetic")
        _require(self.train_tokens >= 1, f"{where}.train_tokens: must be >= 1")
        _require(self.val_tokens >= 1, f"{where}.val_tokens: must be >= 1")
        _require(self.shard_tokens >= 1024, f"{where}.shard_tokens: must be >= 1024")
        _require(2 <= self.vocab_size <= 65536, f"{where}.vocab_size: must be in [2, 65536]")
        _require(self.tokenizer in ("gpt2", "bytes"), f"{where}.tokenizer: must be gpt2 or bytes")
        if self.kind == "hf_parquet":
            expected = 50257 if self.tokenizer == "gpt2" else 257
            _require(self.vocab_size == expected, f"{where}.vocab_size: the {self.tokenizer} tokenizer has {expected} tokens")
            _require(bool(self.repo) and bool(self.revision), f"{where}: repo and revision are required")
            _require(not (self.hellaswag and self.tokenizer != "gpt2"), f"{where}.hellaswag: needs the gpt2 tokenizer")
        if self.kind == "synthetic":
            _require(not self.hellaswag, f"{where}.hellaswag: must be false for synthetic data")

    def identity(self) -> dict:
        """The fields that determine the token content of the dataset."""
        keys = ["kind", "train_tokens", "val_tokens", "shard_tokens", "vocab_size"]
        if self.kind == "hf_parquet":
            keys += ["repo", "revision", "prefix", "text_column", "tokenizer"]
        else:
            keys += ["synthetic_seed"]
        return {k: getattr(self, k) for k in keys}


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OrchestrationConfig:
    """How the queue of runs behaves when things go wrong, and the spending guard."""

    max_failures_per_run: int = 2  # crashes tolerated per run before it is marked failed
    max_crashes: int = 6  # orchestrator-level crashes tolerated before giving up for good
    # Spending guard. Both are overridden by MGPT_USD_PER_HOUR / MGPT_MAX_USD,
    # which the cloud launcher sets from cloud/config.env. 0 disables.
    usd_per_hour: float = 0.0
    max_usd: float = 0.0
    benchmark_micro_steps: int = 12  # preflight throughput measurement per run
    require_cuda: bool = False  # real experiments set this so a missing GPU is fatal
    require_mirror: bool = False  # real experiments set this so a broken bucket is fatal
    reference_gpt2: bool = False  # also evaluate OpenAI's GPT-2 weights with the same code

    def validate(self, where: str = "orchestration") -> None:
        _require(self.max_failures_per_run >= 1, f"{where}.max_failures_per_run: must be >= 1")
        _require(self.max_crashes >= 1, f"{where}.max_crashes: must be >= 1")
        _require(self.usd_per_hour >= 0, f"{where}.usd_per_hour: must be >= 0")
        _require(self.max_usd >= 0, f"{where}.max_usd: must be >= 0")
        _require(self.benchmark_micro_steps >= 2, f"{where}.benchmark_micro_steps: must be >= 2")


# --------------------------------------------------------------------------
# Experiment = data + list of runs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    name: str
    model: ModelConfig
    train: TrainConfig
    enabled: bool = True
    notes: str = ""

    def identity(self, data_fingerprint: str) -> dict:
        """Everything that must match for a checkpoint to be resumed."""
        train = {k: getattr(self.train, k) for k in TRAIN_IDENTITY_FIELDS}
        if self.model.mlp == "moe":
            # The expert-balance loss is computed per forward pass, so for MoE (only) the
            # micro-batch size is not purely a memory knob: it changes the objective very slightly.
            train["micro_batch_size"] = self.train.micro_batch_size
        return {
            "model": dataclasses.asdict(self.model),
            "train": train,
            "data_fingerprint": data_fingerprint,
        }

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "notes": self.notes,
            "model": dataclasses.asdict(self.model),
            "train": dataclasses.asdict(self.train),
        }


def identity_hash(identity: dict) -> str:
    return sha256_text(json.dumps(identity, sort_keys=True))[:16]


def diff_identity(a: dict, b: dict, prefix: str = "") -> list[str]:
    """Human-readable differences between two identity dicts."""
    out: list[str] = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, "<missing>"), b.get(key, "<missing>")
        if isinstance(va, dict) and isinstance(vb, dict):
            out += diff_identity(va, vb, f"{prefix}{key}.")
        elif va != vb:
            out.append(f"{prefix}{key}: checkpoint has {va!r}, config has {vb!r}")
    return out


@dataclass(frozen=True)
class Experiment:
    name: str
    data: DataConfig
    orchestration: OrchestrationConfig
    runs: tuple[RunSpec, ...] = field(default_factory=tuple)
    source_path: str = ""

    @property
    def enabled_runs(self) -> tuple[RunSpec, ...]:
        return tuple(r for r in self.runs if r.enabled)

    def get_run(self, name: str) -> RunSpec:
        for run in self.runs:
            if run.name == name:
                return run
        raise ConfigError(f"no run named '{name}' in experiment '{self.name}' (have: {', '.join(r.name for r in self.runs)})")


_TOP_KEYS = {"name", "data", "defaults", "runs", "orchestration"}
_RUN_KEYS = {"name", "model", "train", "enabled", "notes"}


def _merge(base: Any, override: Any, where: str) -> dict:
    for label, part in (("defaults", base), (where, override)):
        if part is not None and not isinstance(part, dict):
            raise ConfigError(f"{label}: expected a mapping, got {type(part).__name__}")
    return {**(base or {}), **(override or {})}


def parse_experiment(raw: Any, source_path: str = "") -> Experiment:
    if not isinstance(raw, dict):
        raise ConfigError("experiment file must be a YAML mapping")
    unknown = set(raw) - _TOP_KEYS
    _require(not unknown, f"experiment: unknown top-level key(s) {sorted(unknown)}. Valid: {sorted(_TOP_KEYS)}")
    name = raw.get("name")
    _require(isinstance(name, str) and bool(_NAME_RE.match(name)), f"experiment.name: use lowercase letters, digits, '-' and '_' (got {name!r})")

    data = _from_dict(DataConfig, raw.get("data"), "data")
    orch = _from_dict(OrchestrationConfig, raw.get("orchestration"), "orchestration")

    defaults = raw.get("defaults") or {}
    _require(isinstance(defaults, dict), "defaults: expected a mapping")
    unknown = set(defaults) - {"model", "train"}
    _require(not unknown, f"defaults: unknown key(s) {sorted(unknown)}. Valid: ['model', 'train']")

    raw_runs = raw.get("runs")
    _require(isinstance(raw_runs, list) and len(raw_runs) > 0, "runs: must be a non-empty list")
    runs: list[RunSpec] = []
    seen: set[str] = set()
    for i, r in enumerate(raw_runs):
        _require(isinstance(r, dict), f"runs[{i}]: expected a mapping")
        unknown = set(r) - _RUN_KEYS
        _require(not unknown, f"runs[{i}]: unknown key(s) {sorted(unknown)}. Valid: {sorted(_RUN_KEYS)}")
        rname = r.get("name")
        _require(isinstance(rname, str) and bool(_NAME_RE.match(rname)), f"runs[{i}].name: use lowercase letters, digits, '-' and '_' (got {rname!r})")
        _require(rname not in seen, f"runs[{i}].name: duplicate run name '{rname}'")
        seen.add(rname)
        where = f"runs[{rname}]"
        model = _from_dict(ModelConfig, _merge(defaults.get("model"), r.get("model"), f"{where}.model"), f"{where}.model")
        train = _from_dict(TrainConfig, _merge(defaults.get("train"), r.get("train"), f"{where}.train"), f"{where}.train")
        enabled = r.get("enabled", True)
        _require(isinstance(enabled, bool), f"{where}.enabled: expected true/false")
        notes = r.get("notes", "")
        _require(isinstance(notes, str), f"{where}.notes: expected text")

        _require(train.seq_len <= model.block_size, f"{where}: train.seq_len ({train.seq_len}) exceeds model.block_size ({model.block_size})")
        _require(data.vocab_size <= model.vocab_size, f"{where}: data.vocab_size ({data.vocab_size}) exceeds model.vocab_size ({model.vocab_size})")
        _require(data.val_tokens > train.seq_len, f"{where}: data.val_tokens must exceed train.seq_len")
        if train.hellaswag:
            _require(data.hellaswag, f"{where}: train.hellaswag is on but data.hellaswag is off")
        runs.append(RunSpec(name=rname, model=model, train=train, enabled=enabled, notes=notes))

    _require(any(r.enabled for r in runs), "runs: every run is disabled")
    return Experiment(name=name, data=data, orchestration=orch, runs=tuple(runs), source_path=source_path)


def load_experiment(path: str | Path) -> Experiment:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read experiment file {path}: {e}") from None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from None
    return parse_experiment(raw, source_path=str(path))


# --------------------------------------------------------------------------
# Filesystem layout
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Paths:
    """Where everything lives under the work directory, and the matching mirror keys."""

    work_dir: Path
    experiment: str
    data_name: str

    @property
    def data_dir(self) -> Path:
        return self.work_dir / "data" / self.data_name

    @property
    def data_key(self) -> str:
        return f"data/{self.data_name}"

    @property
    def exp_dir(self) -> Path:
        return self.work_dir / "experiments" / self.experiment

    @property
    def exp_key(self) -> str:
        return f"experiments/{self.experiment}"

    def run_dir(self, run: str) -> Path:
        return self.exp_dir / "runs" / run

    def run_key(self, run: str) -> str:
        return f"{self.exp_key}/runs/{run}"

    @classmethod
    def for_experiment(cls, work_dir: str | Path, exp: Experiment) -> Paths:
        return cls(work_dir=Path(work_dir).resolve(), experiment=exp.name, data_name=exp.data.name)
