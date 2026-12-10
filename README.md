# What does a modern transformer buy you? A GPT-2 modernization ladder

IEOR 4570 final project (Matthew Reynolds and Rachel Wong).

We train a vanilla GPT-2 small (124M) baseline, then add the components that
separate it from a 2025 model one at a time, and measure what each one buys at
a fixed training budget.

**Live demo:** [Talk to r4-mla](https://gpt2-ladder-demo.cloud.run/), the top rung of the ladder, running on Cloud Run.

| Run | Adds | Replaces |
|---|---|---|
| `r0-baseline` | (nothing: this is GPT-2) | |
| `r1-rope` | rotary position embeddings | learned absolute positions |
| `r2-rmsnorm` | RMSNorm | LayerNorm |
| `r3-swiglu` | SwiGLU feed-forward, parameter-matched | GELU MLP |
| `r4-mla` | multi-head latent attention (DeepSeek-V2) | standard multi-head attention |
| `x2-moe` (stretch, not run) | DeepSeekMoE-style mixture of experts | dense feed-forward |

Every run sees the same 3 billion training tokens in the same order with the
same optimizer settings; only the architecture differs. We report validation
loss, HellaSwag, throughput, how many tokens each rung needs to match the
baseline, and (for MLA) inference cache size, next to OpenAI's released GPT-2
scored with the same code.

- **[DESIGN.md](DESIGN.md)**: the design doc.
- **[docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md)**: the experiment. What is held fixed, what is measured, and what the results can and cannot tell you.
- **[docs/RUNBOOK.md](docs/RUNBOOK.md)**: how to run it on Google Cloud, step by step.
- **[RESEARCH_LOG.md](RESEARCH_LOG.md)**: running notes: what we tried, what broke, what we found.
- **[demo/README.md](demo/README.md)**: the web page for talking to a trained model, and how it is deployed on Cloud Run. Live at https://gpt2-ladder-demo.cloud.run/.

**About deployment.** This is an approved **Moonshot**, a training experiment rather than an agent. The training ran on Google Cloud Compute Engine (one spot A100), driven by the scripts in cloud/. The finished top rung, r4-mla, is deployed on Cloud Run as a browser demo: [gpt2-ladder-demo.cloud.run](https://gpt2-ladder-demo.cloud.run/). It is a base language model, so expect fluent but unreliable text.

## Results

Six runs of 3B tokens each, 32h57m of spot A100 time. Full table:
[results/experiments/ladder/summary.md](results/experiments/ladder/summary.md).

| run | val loss | vs previous rung | HellaSwag | tokens/s |
|---|---:|---:|---:|---:|
| r0-baseline | 3.2300 | | 28.2% | 182.8k |
| r1-rope | 3.1662 | −0.0638 | 29.3% | 172.3k |
| r2-rmsnorm | 3.1668 | +0.0006 | 29.3% | 174.5k |
| r3-swiglu | 3.1662 | −0.0007 | 29.6% | 170.7k |
| r4-mla | 3.1798 | +0.0137 | 28.6% | 142.9k |
| x1-baseline-seed2 | 3.2371 | +0.0071 vs r0 | 28.0% | 183.4k |
| OpenAI GPT-2 124M | 3.2898 | | 29.5% | |

- **Noise floor: 0.0071 nats**, the gap between two seeds of the same baseline.
- **RoPE is the whole gain:** −0.064 nats, about 9x the noise floor. It reaches the baseline's
  final loss with 30% fewer tokens. The gain builds over the first ~32 tokens of context and is flat after that.
  It does not extend past the trained length: on 2,048-token windows, every RoPE rung's loss holds
  for about 7% past position 1,024 and then degrades sharply.
- **RMSNorm and SwiGLU tie** at this scale.
- **MLA trades quality for memory:** +0.014 nats and 16% slower to train, for a KV cache 5.3x smaller.

## Three things to try

Task 1 needs only a browser. Tasks 2 and 3 run on a laptop with [uv](https://docs.astral.sh/uv/) installed, from the repo root.

**1. Talk to the trained model.** Open https://gpt2-ladder-demo.cloud.run/, choose **Continue**, type
`The meaning of life is` and send it. The header should read r4-mla, 118.6M parameters, validation loss
3.180. The reply streams in word by word and is different every time, but it should read like this sample
from the same model at the same settings (temperature 0.8, top-k 50), taken from
`results/experiments/ladder/runs/r4-mla/samples.txt`:

> The meaning of life is dependent on the quality of it. One thing that is known as life is that it’s a
> mystery to man. Life is not something which you can’t know.

That is what a 118M-parameter base model trained on 3B tokens is expected to produce: fluent and grammatical, but it wanders and contradicts itself. It continues text; nothing taught it to answer questions, so Ask mode gives confident answers that are often wrong. 

Asked Why the sky is blue? in Ask mode, the deployed model replied:

> 1. Some may say that the sky will be a good place to find light at night, but dark may be the best choice.

A well-formed sentence that doesn’t answer the question. The first message after a quiet spell can take a few extra seconds while the service starts.

**2. Run the whole ladder on toy models (few minutes after install).**

```bash
uv sync
uv run python -m mgpt.orchestrate --experiment configs/smoke.yaml --work-dir work
```

You should see the six smoke runs (`r0-baseline` to `r4-mla`, plus `x2-moe`) train one after
another in the log, ending with a line that the report was written. Open
`work/experiments/smoke/summary.md`: it has one row per run, with val loss, change from the previous
rung, tokens/s and KV-cache size. The numbers are meaningless (tiny models, synthetic data);
the point is that the same code path as the real experiment runs end to end.

**3. Break the model down by position in the context window.** Run this after task 2.

```bash
uv run python -m mgpt.position_loss --experiment configs/smoke.yaml --work-dir work --extrapolate 2
```

You should see a table of loss by context-position bucket for each run, paired against the
baseline, plus the RoPE rungs scored on windows twice their trained length (the learned-position
baseline is listed as unable to run there). It is written to
`work/experiments/smoke/position_loss/position_loss.md`, with a CSV, JSON and two figures next to
it. Each run's mean over positions must
equal its reported validation loss; a mismatch is printed as `MISMATCH`.

## Concepts from class, and where they live

| Concept | Where |
|---|---|
| Offline eval suite with deterministic checks (gold data: HellaSwag's 10,042 labelled items; our GPT-2 baseline checked against OpenAI's weights) | `mgpt/evaluate.py`, `tests/test_evaluate.py` (`test_baseline_architecture_is_exactly_gpt2`, run with `-m heavy`) |
| Guardrails (strict config validation, a spending guard that stops at the budget cap, preflight checks before any paid run) | `mgpt/config.py`, `mgpt/orchestrate.py` (`BudgetExceeded`), `mgpt/preflight.py` |
| State that survives interruption (atomic, checksummed checkpoints; exact resume) | `mgpt/checkpoint.py`, `mgpt/train.py`, `mgpt/mirror.py` |
| KV-cache size (MLA shrinks the cache 5.3x; computed for every rung and reported in the results table) | `mgpt/model.py` (`kv_cache_floats_per_token`) |

## Status

| | |
|---|---|
| Model, data pipeline, trainer, run queue, report | written and tested locally (CPU) |
| Baseline is really GPT-2 | verified: OpenAI's weights loaded into our model match the reference implementation's logits |
| Real data path (FineWeb-edu download, GPT-2 tokenizer, HellaSwag) | verified locally at small scale |
| The locked Linux environment the VM installs (CUDA 12.6 build of PyTorch) | installs and passes the test-suite in CI, on CPU |
| Cloud scripts | every stage run on real Google Cloud (2026-12-01 to 12-03), including 13 spot preemptions and restarts |
| The experiment itself | **done** (2026-12-03): five rungs plus a second baseline seed, 3B tokens each, on a spot A100. Results in [results/experiments/ladder/summary.md](results/experiments/ladder/summary.md); checkpoints are not in git |
| Browser demo of a trained model ([demo/](demo/README.md)) | **deployed** on Cloud Run, CPU only: https://gpt2-ladder-demo.cloud.run/ |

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
  status.py         "where is it now?"
  report.py         table (with tokens-to-match and noise floor) and figures
  position_loss.py  loss by position in the context window, and RoPE rungs past the trained length
configs/
  ladder.yaml       the real experiment
  smoke.yaml        laptop-sized, synthetic data
  rehearsal.yaml    cloud dry run: toy models, real data path, real bucket
cloud/              scripts you run from your laptop, and the two that run on the VM
demo/               a web page for talking to a trained model; the Dockerfile in the repo root packages it
tests/              ~420 tests, including a fake gcloud for the cloud code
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
uv run pytest -m "not slow and not network and not heavy"   # fast tests, under a minute
uv run pytest                                                  # full suite with fault tests, about 5 minutes
uv run python -m demo.server --weights demo/weights/r4-mla.pt  # the demo on a laptop (http://127.0.0.1:8765)

# cloud (see docs/RUNBOOK.md)
cloud/doctor.sh                 # is everything ready? (read-only)
cloud/launch.sh rehearsal       # then: data, gpu-check, full
cloud/watch.sh                  # babysit; restarts a preempted spot VM
cloud/status.sh                 # where is it now?
cloud/fetch_results.sh          # results -> results/
cloud/teardown.sh               # delete the VMs when done
```
