# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this is

IEOR 4570 final project (Matthew Reynolds, GitHub MatthewCReynolds; Rachel Wong, GitHub rchelwng): train a vanilla GPT-2
small baseline, add modern components one at a time (RoPE, RMSNorm, SwiGLU,
DeepSeek-style multi-head latent attention; MoE as a stretch), and measure what
each buys at a fixed training-token budget. Experiment design: `docs/EXPERIMENT_DESIGN.md`. Cloud
procedure: `docs/RUNBOOK.md`. Running notes: `RESEARCH_LOG.md`.

## Commands

Everything runs from the repo root through uv (no install step beyond `uv sync`).

```bash
uv sync                                   # create .venv from uv.lock
uv run pytest                             # default suite (~5 min; skips 'network' and 'heavy')
uv run pytest -m "not slow"               # fast subset (~40 s): model, config, data, checkpoints, mirror
uv run pytest -m "not heavy"              # what CI runs (adds the tokenizer download)
uv run pytest -m heavy                    # downloads OpenAI GPT-2 (~550 MB) and checks our baseline against it
uv run pytest tests/test_train.py -k sigkill   # one test

uv run python -m mgpt.orchestrate --experiment configs/smoke.yaml --work-dir work   # whole toy ladder, ~40 s on CPU
uv run python -m mgpt.status      --experiment configs/smoke.yaml --work-dir work
uv run python -m mgpt.report      --experiment configs/smoke.yaml --work-dir work
uv run ruff check .
```

## Layout

- `mgpt/model.py` the architecture with its four switches; `mgpt/config.py` every knob, validated at load.
- `mgpt/train.py` one run (resume, signals, watchdog, OOM fallback); `mgpt/orchestrate.py` the queue of runs.
- `mgpt/checkpoint.py`, `mgpt/mirror.py` atomic checksummed checkpoints and their off-machine copy.
- `mgpt/data.py`, `mgpt/prepare_data.py` token shards and the stateless batch sampler.
- `mgpt/preflight.py`, `mgpt/status.py`, `mgpt/report.py`, `mgpt/evaluate.py`.
- `mgpt/position_loss.py` post-hoc analysis of final checkpoints: loss by context position, paired against the
  baseline, and RoPE rungs scored past `block_size`. Read-only on runs; never part of a run's identity.
- `demo/` a web page for talking to a trained model: `demo.server` (stdlib HTTP, streams replies),
  `demo.export_weights` (checkpoint to a weights-only file), and the root `Dockerfile` / `.gcloudignore` that
  package it for Cloud Run. Read-only on runs. Deployed by hand, by a person: `demo/README.md`, whose
  "what has been verified" section must stay honest (the image had never been built as of 2026-12-09).
- `configs/ladder.yaml` the real experiment; `smoke.yaml` laptop; `rehearsal.yaml` cloud dry run.
- `cloud/` bash scripts the user runs from their laptop, plus `startup.sh` / `supervisor.sh` that run on the VM.
- `tests/fake_gcloud.py` a stand-in `gcloud` so mirror code and cloud scripts are testable offline.

## Things that must stay true

- **The ladder changes one thing per rung.** `tests/test_config.py::test_ladder_changes_exactly_one_switch_per_rung`
  enforces it for all three config files. If you add a rung, extend that test rather than loosening it.
- **Resume is exact.** The fault tests in `tests/test_train.py` and `tests/test_orchestrate.py` compare final
  weights bit for bit with an undisturbed run. Do not relax them to tolerances; a real state-restore bug hides
  easily behind `approx`. They rely on one CPU thread (set in `tests/conftest.py`) because float results
  depend on thread count.
- **Checkpoints hold only tensors and plain containers.** They are loaded with `weights_only=True`;
  `checkpoint.assert_loadable` rejects anything else at save time. Convert rich objects (`str(torch.__version__)`) first.
- **Identity vs mechanics.** `config.TRAIN_IDENTITY_FIELDS` plus the model config and data fingerprint decide
  whether a checkpoint or finished run belongs to the current config. New knobs that change results go in
  that list; knobs that only change how a run executes stay out.
- **Reported loss is plain cross-entropy.** Auxiliary losses (MoE balance) are optimised but never reported.
- **The mirror never kills training,** and "not found" is only believed after `Mirror.probe()` succeeded.
- Fault injection (`MGPT_FAULT=...`, see `train.FaultInjector`) is how failures are tested. It is inert unless the variable is set.

## Working here

- This folder is its own git repo inside a home directory that is *also* a git repo. Run git from inside
  this folder; `cloud/launch.sh` refuses to ship anything if the repo root is not this folder.
- The Google Cloud side is run by the user, by hand, following `docs/RUNBOOK.md`. Do not create, start or
  delete cloud resources. A real rehearsal passed on 2026-12-01 (after two fixes the fake gcloud could not
  have predicted); the data stage and the GPU check passed the same day. The full ladder finished on
  2026-12-03 through 13 spot preemptions, all restarted by the watcher. Not seen working: the checkpoint
  save at preemption (every resume used the 10-minute checkpoint); cause unknown. Keep the runbook's
  "what has been verified" paragraph honest.
- `cloud/launch.sh` ships the last **commit**, not the working tree.
- Keep `RESEARCH_LOG.md` current as work lands: two tracks (method/tooling vs findings about the models),
  negative results included.
- bash scripts must run on macOS's bash 3.2 (no `mapfile`, no associative arrays).
