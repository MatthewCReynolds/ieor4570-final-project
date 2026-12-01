# Research log

Running notes, newest entry first. Two tracks are kept apart on purpose:

- **Method**: what we learned about the tooling and the way of working (the pipeline, the tests, the cloud
  setup). Useful for anyone doing this again.
- **Findings**: what we learned about the models. This is what the report will be about.

Negative results and dead ends go in. A discarded idea that is written down does not get tried twice.

---

## 2026-12-01 — Real Google Cloud: first launch blocked by an organisation policy; fixed with Cloud NAT

### Method

**Account state (set up 2026-11-26, checked today).**

- Project `mgpt-mcr2235` sits under the columbia.edu organisation, on "Billing Account for Education".
- The course credit is $100.00 (IEOR-4570), unused, valid for any service, and expires 2027-09-21.
- `cloud/setup.sh` was the first script ever run against real Google Cloud, and it worked first time.
- Quota:
  - `GPUS_ALL_REGIONS` = 1 and `PREEMPTIBLE_NVIDIA_A100_GPUS` (us-central1) = 1 were approved within minutes.
  - Regular `NVIDIA_A100_GPUS` is still 0, so we run Spot only.
- **Quota requests need `--billing-project`.** `gcloud quotas preferences create` and the billing API need
  `--billing-project=mgpt-mcr2235`. Without it they bill the call to gcloud's shared client project, which
  hit its daily limit (HTTP 429).
- **Price.** The Spot price of `a2-highgpu-1g` in us-central1 is $2.21/h, read from the console's
  Create-VM estimate. Regular is $3.67/h.
  - Spot is a 40% discount here, not the 60-70% we assumed. The discount covers the whole machine, but the
    machine's own 12 vCPUs and 85 GB are a big share of the price.
  - Estimate for the five rungs: ~16 h, ~$36. All seven runs: ~$55, under the $85 cap.
- **The console's Create-VM quota warning is misleading for Spot.** With Spot selected it still checked
  the regular A100 quota (0/0) and warned. Spot VMs draw on the separate preemptible quota.
- **Image.** `IMAGE_FAMILY` is pinned to `common-cu129-ubuntu-2204-nvidia-580` in `config.env`. Auto-detection
  timed out once in `doctor.sh`, and a pinned family removes that dependency from every launch.

**First real launch (rehearsal) failed before creating anything.** The error was:

> `Constraint constraints/compute.vmExternalIpAccess violated`

Columbia's organisation forbids VMs with a public IP. We are project owners but cannot override an
organisation policy. The fake `gcloud` never modelled this, so 80+ passing cloud-script tests could not
catch it. This is exactly why the rehearsal exists.

The fix: the VMs now get no public IP (`--no-address`). `setup.sh` adds two things:

- Private Google Access on the subnet, so the VMs reach the bucket for free.
- A Cloud NAT gateway (`mgpt-router` / `mgpt-nat`, 2048 ports per VM), so they reach PyPI and Hugging Face.

The other scripts check for these:

- `doctor.sh` checks both.
- `launch.sh` refuses to create a VM while the NAT is missing. Without it the VM would boot, fail to install
  PyTorch and power off.
- `teardown.sh --network` removes the gateway at the end.

The fake `gcloud` now refuses public-IP VMs when `FAKE_EXTERNAL_IP_POLICY=1`, and models routers, NATs and
subnets. New tests cover setup, doctor, launch and teardown.

**Still unproven:** that NAT plus Private Google Access actually works on this project. The rehearsal will
show it.

**Second real launch: setup.sh built the NAT fine; the VM was refused again.**

> `e2 instances do not support onHostMaintenance=TERMINATE unless they are preemptible`

We had passed `--maintenance-policy TERMINATE` to every VM. GPU VMs require it, because they cannot be
live-migrated. The CPU VM (e2, standard) must not have it. `launch.sh` now passes it only for GPU stages.
The fake `gcloud` enforces the same rule, and the stage tests check both cases. This is the second real-cloud
rule that a fake could only learn from the real thing.

**Third launch: the rehearsal passed end to end (code `63f6be6`).** It ran 18:11–19:00 UTC: 48m41s of machine
time, estimated $0.24.

- **Install, ~9 min.** uv pulled every package through the NAT. torch (829 MB) took ~15 s, though a few small
  wheels trickled in. This proves NAT plus Private Google Access on the real project.
- **Dataset and HellaSwag, ~1 min.** Three million real FineWeb-edu tokens came from Hugging Face at the
  pinned revision and were mirrored to the bucket.
- **Preflight passed** (12 checks; one expected warning, no GPU).
- **Five toy runs, ~7 min each:** 5–6 min of training at ~1,650–2,000 tok/s on 8 vCPUs, plus evaluation.
- **Shutdown.** The VM wrote its exit note and powered itself off. The watcher saw the note and exited.

The runbook's rehearsal estimate (20 min, $0.10) was wrong by 2.5x. It ignored how slowly a CPU trains even a
3M-parameter model. The cost is trivial, so the estimate was corrected rather than the config shortened.

No warnings or retries appeared beyond the expected missing GPU.

The preemption drill was **not** done. A restart after a VM stop is still unproven on the real cloud, though
locally it is tested down to kill -9.

**Toy numbers, again meaningless.** Validation loss was 7.12–7.26 for every rung, roughly unigram level
(ln 50257 = 10.8). HellaSwag was 26–28% ±4.4, which is chance. The ordering between rungs is noise at 300
steps on a 3M-parameter model. Every table column, plot, sample file and the "tokens to match" analysis was
produced, which is what this stage checks.

**Data stage passed (code `5f6071f`), 19:11–19:22 UTC, 12m26s of machine time, about $0.06.**

- The full dataset `fineweb-edu-3b` is built: 3,000,000,953 training tokens and 10,000,241 validation tokens.
- It has 34 shards with SHA-256 checksums (6.05 GB), plus HellaSwag.
- It used four complete source parquet files and a sliver of a fifth, at the pinned revision.
- Tokenising ran at ~6.5M tok/s with 7 workers, about 2 min per ~750M-token file. Mirroring took 2 min.
- The runbook's estimate of one hour was 5x too slow and is corrected.
- It finished too fast for the planned preemption drill, so a restart on the real cloud is still unproven. We
  chose not to pay for a separate test: spot preemptions on the GPU will exercise it, and a failed restart
  leaves the VM off, which costs time but not money.

**Repo hygiene.** Committing the rehearsal results put `results/` into the code bundle that `launch.sh` ships.
`test_launch_full_creates_the_right_vm_and_ships_the_commit` caught it, and the launch refused to start. The
fix is `.gitattributes` `results/ export-ignore`: results stay in git but are never shipped to the VM.

**GPU check passed (code `75a493b`), spot `a2-highgpu-1g`, 19:35–19:58 UTC, 28m48s, about $0.67.**

- **Spot quota works.** The console's "0/0 quota" warning was indeed irrelevant.
- **Install, ~15 min.** The CUDA wheels came through the NAT at roughly one large library per 1–2 min. This
  repeats only when the code changes; a restart after preemption reuses the venv on disk.
- **The rest passed with 13 PASS, 0 WARN, 0 FAIL:**
  - the dataset downloaded and all checksums verified;
  - A100-SXM4-40GB, CUDA 12.6 runtime, bf16;
  - `compiled=True` and micro-batch 32 on every rung, with peak memory 21.6–23.3 GB of 39.5.

Measured throughput, 2B tokens per rung:

| rung | tok/s | training time |
|---|---:|---:|
| r0-baseline | 176.5k | 3h08m |
| r1-rope | 164.6k | 3h22m |
| r2-rmsnorm | 167.2k | 3h19m |
| r3-swiglu | 163.4k | 3h23m |
| r4-mla | 136.7k | 4h03m |

The projection with evals is 18h41m and $41.32 for the five rungs, about $42 in total. That is well under
the $85 cap.

**Decision (Matthew, after the GPU check): 3.0B tokens per run, the seed-2 baseline on, no MoE.**

- **Why 3B over 2B:** it uses the whole dataset, and longer training separates the rungs more cleanly.
- **Exposure:** windows are drawn with replacement, so each token is seen about once on average. Every rung
  sees exactly the same windows.
- **Projection:** the five rungs come to about 28h and $62, and `x1-baseline-seed2` to about 5h and $11.
  With ~$1 already spent, the total is ~$74 before preemption losses, against the $85 cap.
- **Why x1 runs last:** if preemptions eat the margin and the spending guard stops training, what is lost is
  the noise-floor run, not a rung of the ladder.
- **MoE is dropped.** It was never speed-tested, would run without torch.compile, and the budget no longer
  has room for it.

**Minor, unexplained.** While checking a flaky test against the unmodified code via `git stash` / `stash pop`,
git's index ended up empty: every file showed as staged-deleted and untracked. Working files and history
were intact, and `git reset` (mixed) restored it. The cause is unknown, so stash is avoided in this repo.

The flaky test is `test_supervisor_does_not_start_a_new_attempt_after_a_stop_arrives_between_attempts`. It
has a 10-second timing bound, failed once under full-suite load and passed alone every time.

### Findings

No trained results yet. The first real measurement is speed, from the GPU dry runs (one A100, bf16,
torch.compile, about 20 steps each, so roughly ±2%):

- **RoPE costs about 7% throughput** against learned positions (164.6k vs 176.5k tok/s). The rotation is
  applied to q and k in every layer; learned positions are one embedding add.
- **RMSNorm and SwiGLU are speed-neutral** within noise (+1.5%, -2%).
- **MLA is about 16% slower than the rung before it** (136.7k vs 163.4k tok/s). It adds 4.5 extra hours of A100
  time over the ladder. Its point is a 1.8x smaller KV cache at inference (144 vs 256 floats per token per
  layer here), which training speed does not reward.
  - So the report must compare MLA at equal *time* as well as equal tokens. The "loss @ equal time" column
    exists for this.
  - Part of the slowdown may be our implementation (separate latent projections, decoupled RoPE) rather than
    the method.

---

## 2026-11-22: Loss-by-position analysis added

### Method

**New: `mgpt/position_loss.py`.** It runs after training and only reads the runs. For each finished run it loads
the final checkpoint and scores the whole validation split, keeping every token's loss at its position instead of
averaging. Outputs go to `<experiment>/position_loss/`: a table by position bucket (1, 2-4, 5-16, 17-64, 65-256,
257-1024), differences from the baseline paired by window, a CSV, and two figures.

- *Self-check.* The mean over positions is the validation loss, so each run's number is compared with its own
  `result.json`. On the smoke ladder all six runs match to four decimals. A mismatch is printed in the table as
  MISMATCH rather than hidden.
- *Paired error bars.* Window *i* is the same text for every run, so a rung-vs-baseline difference is averaged
  over per-window differences. That is far tighter than comparing two means. It covers evaluation noise only;
  training noise still needs `x1-baseline-seed2`.
- *Past the trained length (`--extrapolate 2`).* RoPE rungs are rebuilt with longer rotary tables (the weights do
  not depend on length) and scored on 2x-long windows. Inside vs beyond is compared on the same windows. The
  baseline cannot run there (it has no learned position embeddings past 1024) and is listed as such. A test
  checks that a stretched model gives the same logits as the original on the first `block_size` positions,
  for both standard attention and MLA.
- Needs checkpoints locally: `cloud/fetch_results.sh --with-checkpoints`, or run it on the VM after the queue.

### Findings

None yet on real data. The smoke ladder only proves the plumbing. Its synthetic language is first-order Markov,
so context past one token cannot help and the curves are flat after position 1, as they should be. The spike at
the last position of each window is a quirk of that data (fixed 256-token synthetic documents), not a model effect.

**Prediction to check:** r1-rope's advantage over r0 should be largest at long positions if it
comes from relative-position generalisation, and roughly uniform if it is just an optimisation effect.
Extrapolation to 2048 without any fine-tuning should degrade, gently or sharply; either outcome is reportable.

---

## 2026-11-10 — Day 0: pipeline built and verified locally; nothing trained for real yet

### Method

**What exists now.** The full pipeline: model with four switches (plus MoE), restartable data build,
trainer, run queue, preflight, status, report, and the cloud scripts. Experiment design in `docs/EXPERIMENT_DESIGN.md`, cloud
procedure in `docs/RUNBOOK.md`.

**What is verified, and how.**

- The baseline is GPT-2, not something GPT-2-shaped: OpenAI's released weights load into our model with no
  missing or unexpected tensors, and its logits match the reference implementation (max abs diff under 2e-3
  on random tokens; identical top-20 next-token ranking on a real prompt). Parameter count 124,439,808.
- Parameter counts of all five rungs match numbers worked out by hand before running the code.
- Every rung: causal (changing token *t* changes nothing before *t*), uses position information, gives
  every parameter a non-zero gradient, can memorise a batch, runs under bf16 autocast, and traces through
  `torch.compile`'s front end as a single graph with zero graph breaks.
- Resume is exact. Training stopped by a flag, by a real SIGTERM, by `kill -9`, by an injected crash, with
  its newest checkpoint corrupted, or with its whole disk deleted (restored from the mirror) ends with
  weights bit-identical to an undisturbed run. Same through the run queue, including "machine destroyed in
  the middle of run 2, new machine finishes the experiment".
- The HellaSwag scorer agrees with the published number for OpenAI's GPT-2: 28.9% ± 0.9 on 2,500 items
  spread evenly through the validation set, against 29.6% published for all 10,042. (The full set was not
  run locally, it takes too long on a laptop; the real run scores GPT-2 on all of it as a reference row.)
  On 49k tokens of FineWeb-edu validation text the same weights give a loss of 3.20 nats/token.
- The real data path works end to end at small scale on a laptop: FineWeb-edu file listing and download at
  the pinned commit, GPT-2 tokenisation, HellaSwag (10,042 items), five toy rungs trained on real text.
  Tokenising runs at about 3.4M tokens/s on a 10-core laptop, so the 3B-token build is minutes there and
  should be well under an hour on the 8-vCPU cloud machine. (The cloud figure is an estimate.)

**What is NOT verified.** Being exact about this matters more than the list above.

- **Nothing has run on Google Cloud.** The cloud scripts are tested against a stand-in `gcloud`, and their
  flags were checked against the real CLI's help text. `cloud/startup.sh` in particular has never executed
  anywhere. The rehearsal stage exists to close this gap for ten cents and must not be skipped.
- **Nothing has run on a GPU.** bf16 on CUDA, fused AdamW, flash attention, real `torch.compile` code
  generation, and memory use at 64 x 1024 are all untested. The GPU-check stage is where these get tested.
- **All throughput and cost figures for the real run are estimates** (roughly 150-190k tokens/s on an A100,
  from published nanoGPT-style numbers, not from our code).
- Exactness of resume is proven on CPU with one thread. On a GPU expect "numerically very close", not
  bit-identical.

**Things that went wrong today, and what they changed.** Mostly found by tests, which is the argument for
having written them first.

1. *A checkpoint that saves but cannot be loaded.* `torch.__version__` is a `str` subclass; the safe loader
   (`weights_only=True`) refuses it. Every checkpoint would have written fine and failed on the first
   resume. Caught by the first resume test. Fix: store `str(...)`, and `save_checkpoint` now refuses any
   payload the loader would refuse (`assert_loadable`), so this class of bug fails at save time.
2. *CPU results depend on the number of threads.* Runs with 1, 2 and 4 threads differ in the last bit of the
   loss at roughly one step in ten, and the weights drift apart from there. Interrupted and uninterrupted
   runs are identical *at the same thread count*. The exactness tests are pinned to one thread. One
   unexplained event: a single bit-level mismatch at two threads, early on, that did not reproduce when
   the same test sequence was re-run. Not chased further; with one thread, six consecutive passes of the
   21 interruption tests were clean.
3. *HellaSwag's usual download location is gone.* The GitHub repository returns HTTP 451 (DMCA takedown,
   2026-09-14). We use the Hugging Face copy at a pinned commit, tokenise it once, and keep it in our
   bucket. HellaSwag is now treated as optional everywhere: if it cannot be fetched, runs report
   validation loss only instead of failing.
4. *Default PyTorch needs a newer driver than cloud images may have.* The current PyPI build for Linux
   bundles CUDA 13. We pin torch 2.14.1 with the CUDA 12.6 build, which runs on any driver from 525 up.
5. *`torch.compile` cannot generate code on this laptop* (compiler too old), so real compilation is untested
   locally. The fallback to eager mode was therefore exercised for real, and the result file records
   `compiled: true/false` per run so a silent fallback on the GPU cannot go unnoticed.
6. *Editing the experiment file while the queue was running changed later runs.* Done by accident during
   the local rehearsal: the last rung trained 300 steps where the others had trained 100, and nothing
   complained. Two fixes: the orchestrator freezes a copy of the file at launch and gives that to every
   run, and it refuses to treat a run as finished if it was trained under different settings than the
   file has now.
7. *A worker pool that hangs forever without an error.* A tokenisation benchmark launched from a script
   on stdin sat at zero progress for ten minutes: the worker processes could not re-import the launching
   script, died at start-up, and the pool silently respawned them in a loop. The real entry points are not
   affected, but the failure mode is real, so the tokeniser now tests its pool with a real job before
   trusting it, puts a timeout on every wait, and falls back to tokenising in-process.
8. *A wrong test, not a wrong model.* A sanity check assumed GPT-2 small continues "The capital of France
   is" with " Paris". It says " the". The check now compares against the reference model's ranking.
9. *"The first N examples" is not a sample.* A quick HellaSwag check on the first 1,500 items gave GPT-2
   34.3%, five points above the published figure. The scorer was fine: the file is sorted by source, and
   the first 3,243 items are all ActivityNet, which is the easier half. Subsets are now taken evenly
   through the file. Worth remembering for any "let's just evaluate on a slice" shortcut later.

**Independent review.** After the suite was green, two reviewers who had not written the code read it
cold: one the cloud scripts, one the Python failure paths and the model maths. Both were asked for defects
with a concrete failure scenario, not opinions. The model maths came back clean (RoPE, MLA against the
paper's equations, MoE dispatch against a dense reference, initialisation, autocast). Every real finding
was in restart and failure handling, i.e. exactly where the author's own tests share the author's blind
spots. All are fixed and now have tests. The ones worth remembering:

- *A time limit that silently carried over.* The GPU check created the VM with a 3-hour limit; the full run
  restarts the same VM, and Google re-arms the stored limit at every start. The full run would have been
  cut off every three hours, looking like preemptions. The launcher now resets the limit on restart.
- *A replacement machine erased the interrupted run's history.* Checkpoints were restored from the bucket,
  but the metrics file and logs were started fresh and then mirrored over the old ones: the learning curve
  before the resume point would have been gone. History is now fetched before anything is written.
- *The cost projection charged finished work again at every restart*, and the dry run was stamping "step 0"
  over a half-finished run's status. Near the end of the budget, a restart could have failed its own
  preflight. Fixed both; the projection now only counts what is left.
- *"Sessions without progress in a row" was not in a row.* The counter only reset in one code path, so a
  few unlucky hard kills spread over a whole experiment would have added up to "fatal", and "fatal" could
  not be cleared from the laptop. It now resets on any progress, and relaunching clears it.
- *A storage outage at the wrong moment would have failed the whole queue.* Every run starts with no
  checkpoint, so "mirror unreachable, refusing to start blind" hit each run in turn and marked them all
  failed within minutes. It is now a wait-and-retry that is not counted against the run.
- *A blank experiment record could overwrite the real one* after a single failed read on a fresh machine,
  resetting the spending guard's memory of what had been spent. A failed read is no longer "no record".
- *Cost was priced per boot, not per price.* Harmless in production, but it meant a test passed on macOS
  and would have failed on Linux. Billing now starts a new segment whenever the boot or the price changes.
- *The watcher gave up after 80 minutes of "no capacity"*, although the runbook promised it would keep
  trying. Failed starts no longer count towards its restart limit.
- *A piped installer hid a failed download* (`curl | sh` reports success when curl fails).

What this says about method: the fault-injection suite was good at "does resume give the same weights" and
blind to "does the bookkeeping around the weights survive a change of machine". The second kind is now
tested the same way (kill the machine, throw the disk away, compare what is in the bucket afterwards).

**Predictions about the GPU, to be confirmed or corrected at the GPU check.** Reasoned, not measured.

- *Memory.* The output logits are 1024 x 50,257 numbers per sequence. With bf16 activations and a float32
  loss, a micro-batch of 64 sequences works out to well over 40 GB, so the default is 32 (eight passes per
  optimizer step). If even that is wrong, the trainer halves it by itself and the preflight says so.
- *MLA may run on a slower attention kernel.* Its queries and keys are 96 wide per head and its values 64.
  PyTorch's fastest fused attention path wants all three the same width, so MLA will probably take the
  other fused path, or in the worst case the plain one that materialises the full attention matrix (much
  more memory, noticeably slower). The dry run's tokens/s and peak memory for `r4-mla` will show which.
  This matters for the equal-compute-time comparison: a slowdown here is partly PyTorch's kernel coverage,
  not the idea.

**Working notes.**

- The test-suite takes about five minutes because the fault tests launch real training subprocesses. The
  fast subset (`-m "not slow"`) is about 40 seconds and is what `cloud/launch.sh` runs before every launch.
- Fault injection (`MGPT_FAULT=crash@12` and friends) turned out to be the most useful single piece of
  test tooling: it makes "kill it at step 23 and check the result" a one-line test.

### Findings

**No real results yet.** No rung has been trained at real size on real data.

What we do know about the objects under study, from counting rather than training:

| Run | Parameters | of which attention | KV-cache numbers per token |
|---|---:|---:|---:|
| r0-baseline | 124,439,808 | 28,348,416 | 18,432 |
| r1-rope | 123,653,376 | 28,348,416 | 18,432 |
| r2-rmsnorm | 123,634,176 | 28,348,416 | 18,432 |
| r3-swiglu | 123,646,464 | 28,348,416 | 18,432 |
| r4-mla | 118,612,992 | 23,314,944 | 3,456 |
| x2-moe | 231,938,928 | 23,314,944 | 3,456 |

- The first four rungs are within 0.7% of each other in size, so loss differences among them are not a
  parameter-count effect. MLA is 4% smaller and has a 5.3x smaller cache; it should be judged on "how much
  loss, if any, does that cost", not on loss alone.
- SwiGLU at width 8/3 matches the GELU MLP's weight count exactly (3 x 768 x 2048 = 2 x 768 x 3072).

**Toy numbers, recorded only so nobody mistakes them for evidence.** The laptop smoke run (137k-parameter
models, a synthetic Markov-chain "language", 150 steps, one seed) ended at validation losses of 2.50
(baseline), 2.42 (+RoPE), 2.41 (+RMSNorm), 2.14 (+SwiGLU), 2.15 (+MLA), against a floor of 1.39. The
rehearsal on real text (3.3M-parameter models, 100 steps) put every rung between 7.6 and 7.8 with HellaSwag
at chance. These say the pipeline learns and the plumbing works. They say nothing about GPT-2-sized models
on real text.

**Open questions to settle before or during the real run.**

- Token budget per run. 2.0B is the default; the GPU check prints what that costs. More tokens means
  cleaner separation between rungs; fewer leaves money for the second seed.
- Is there budget for `x1-baseline-seed2`? Without it we have no measured noise floor, and any gap between
  rungs smaller than "a few hundredths of a nat" will have to be reported as inconclusive.
- Write down what we expect each rung to do **before** seeing results, so the write-up can say which
  outcomes were surprises. (To do: both of us, a sentence each per rung.)

**Next.**

1. Request GPU quota (it has a waiting time). Then RUNBOOK steps 1-6.
2. Rehearsal on a CPU VM; record here what broke, because something will.
3. Send the one-paragraph proposal by the second-to-last class.
4. GPU check; fix the token budget; full run.
