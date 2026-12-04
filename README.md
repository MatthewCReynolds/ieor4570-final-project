# What does a modern transformer buy you? A GPT-2 modernization ladder

IEOR 4570 final project (Matthew Reynolds and Rachel Wong).

We train a vanilla GPT-2 small (124M) baseline, then add the components that
separate it from a 2025 model one at a time, and measure what each one buys at
a fixed training budget.

| Run | Adds | Replaces |
|---|---|---|
| `r0-baseline` | (nothing: this is GPT-2) | |
| `r1-rope` | rotary position embeddings | learned absolute positions |
| `r2-rmsnorm` | RMSNorm | LayerNorm |
| `r3-swiglu` | SwiGLU feed-forward, parameter-matched | GELU MLP |
| `r4-mla` | multi-head latent attention (DeepSeek-V2) | standard multi-head attention |
| `x2-moe` (stretch) | DeepSeekMoE-style mixture of experts | dense feed-forward |

Every run sees the same 3 billion training tokens in the same order with the
same optimizer settings; only the architecture differs. We report validation
loss, HellaSwag, throughput, how many tokens each rung needs to match the
baseline, and (for MLA) inference cache size, next to OpenAI's released GPT-2
scored with the same code.

- **[DESIGN.md](DESIGN.md)**: the design doc.
- **[docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md)**: the experiment. What is held fixed, what is measured, and what the results can and cannot tell you.
- **[docs/RUNBOOK.md](docs/RUNBOOK.md)**: how to run it on Google Cloud, step by step.
- **[RESEARCH_LOG.md](RESEARCH_LOG.md)**: running notes: what we tried, what broke, what we found.

## Status

| | |
|---|---|
| Model, data pipeline, trainer, run queue, report | written and tested locally (CPU) |
| Baseline is really GPT-2 | verified: OpenAI's weights loaded into our model match the reference implementation's logits |
| Real data path (FineWeb-edu download, GPT-2 tokenizer, HellaSwag) | verified locally at small scale |
| The locked Linux environment the VM installs (CUDA 12.6 build of PyTorch) | installs and passes the test-suite in CI, on CPU |
| Cloud scripts | every stage run on real Google Cloud (2026-12-01 to 12-03), including 13 spot preemptions and restarts |
| The experiment itself | **done** (2026-12-03): five rungs plus a second baseline seed, 3B tokens each, on a spot A100. Results in [results/experiments/ladder/summary.md](results/experiments/ladder/summary.md); checkpoints are not in git |

## Try it on a laptop

Needs [uv](https://docs.astral.sh/uv/). No GPU, no downloads, about a minute:

```bash
uv sync
uv run python -m mgpt.orchestrate --experiment configs/smoke.yaml --work-dir work
```

That runs the whole ladder on toy models and synthetic data through exactly
the code path the real experiment uses, and leaves a results table in
`work/experiments/smoke/summary.md`. The numbers are meaningless; the point is
that everything from data shards to the final report works.

```bash
uv run pytest                                  # the test-suite (~5 min)
uv run python -m mgpt.status --experiment configs/smoke.yaml --work-dir work
```

## How it is built

The experiment runs unattended for most of a day on a rented GPU that can be
taken away at any moment, on a budget with no slack for a wasted run. So the
code is organised around one idea: **running it again is always safe, and
always the right thing to do.**

- **Resumable at any instant.** State is saved on a timer, on any stop signal, and at the end. Batches are a
  pure function of the step number, so there is no data-loader state to lose. A resumed run is not
  "approximately" the run it would have been: the tests kill training at arbitrary points (politely, with
  `kill -9`, by deleting the machine) and require the final weights to be bit-identical to an undisturbed run.
- **Two copies of everything.** Checkpoints, metrics and logs are written atomically to local disk with a
  SHA-256, and mirrored to a storage bucket in the background. A corrupt file falls back to the previous
  one; a lost machine restores from the bucket.
- **Find problems before they cost money.** Config files are validated strictly at load (a typo is an error,
  not a silently ignored key). Before the first run starts, a preflight builds *every* run's model on the
  real GPU, pushes real batches through it, measures throughput and projects the cost against the budget.
- **Nothing loops forever, nothing fails silently.** NaN, hang, out-of-memory, crash loops and overspending
  each have a specific, bounded response and leave a written explanation. See the table at the end of the runbook.
- **The comparison is protected, not just the process.** A test fails if any rung of the ladder differs from
  the previous one by more than its one component. The run queue refuses to continue if settings change half-way.

## Layout

```
mgpt/
  model.py          GPT-2 with four switches: pos_encoding, norm, mlp, attention
  config.py         every knob, validated; the experiment file format
  train.py          one run: resume, stop signals, watchdog, out-of-memory fallback
  orchestrate.py    the queue of runs: retries, failure budget, spending guard
  checkpoint.py     atomic, checksummed, rotated checkpoints
  mirror.py         the off-machine copy (bucket or directory) and its background worker
  data.py           token shards + stateless batch sampler
  prepare_data.py   FineWeb-edu -> shards (restartable); HellaSwag
  evaluate.py       validation loss, HellaSwag, OpenAI GPT-2 loader
  preflight.py      the checks that run before anything is trained
  status.py         "where is it now?"         report.py   table (with tokens-to-match and noise floor) and figures
  position_loss.py  loss by position in the context window, and RoPE rungs past the trained length
configs/
  ladder.yaml       the real experiment
  smoke.yaml        laptop-sized, synthetic data
  rehearsal.yaml    cloud dry run: toy models, real data path, real bucket
cloud/              scripts you run from your laptop, and the two that run on the VM
tests/              ~350 tests, including a fake gcloud for the cloud code
docs/               EXPERIMENT_DESIGN.md, RUNBOOK.md
```

## Common commands

```bash
# local
uv run python -m mgpt.orchestrate --experiment configs/smoke.yaml --work-dir work
uv run python -m mgpt.train --experiment configs/smoke.yaml --run r1-rope --work-dir work     # one run
uv run python -m mgpt.report --experiment configs/smoke.yaml --work-dir work
uv run python -m mgpt.position_loss --experiment configs/smoke.yaml --work-dir work --extrapolate 2   # needs checkpoints
uv run python -m mgpt.evaluate --experiment <exp.yaml> --work-dir work --pretrained gpt2      # needs real data

# cloud (see docs/RUNBOOK.md)
cloud/doctor.sh                 # is everything ready? (read-only)
cloud/launch.sh rehearsal       # then: data, gpu-check, full
cloud/watch.sh                  # babysit; restarts a preempted spot VM
cloud/status.sh                 # where is it now?
cloud/fetch_results.sh          # results -> results/
cloud/teardown.sh               # delete the VMs when done
```
