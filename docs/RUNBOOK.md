# Runbook: running the experiment on Google Cloud

Follow the steps in order. Each one says what to type, what you should see,
and what to do if you see something else. Nothing here needs you to log in to
the VM or edit code.

> **Emergency stop, any time.** This halts all GPU spending within about a minute and loses nothing
> (training saves its state when the VM is stopped):
>
> ```bash
> gcloud compute instances stop mgpt-gpu --zone us-central1-a --project YOUR_PROJECT_ID
> ```
>
> If `cloud/watch.sh` is running, press Ctrl-C in its window **first**, or it will start the VM again.
> When in doubt, the VM list in the console (Compute Engine -> VM instances) shows everything that is
> running, with a Stop button.

## How this is meant to work

You run a handful of scripts from your laptop. They ship the last git commit to
a storage bucket and start a VM. The VM installs the exact Python environment
from `uv.lock`, runs the experiment, copies every checkpoint, log and result to
the bucket as it goes, and powers itself off when it is done. Your laptop is
only needed to launch, to look, and (for spot VMs) to restart the VM after a
preemption.

The launch is split into four stages so that each kind of mistake is found at
the cheapest possible point:

| Stage | Command | Machine | Finds | Time | Cost |
|---|---|---|---|---|---|
| 1. Rehearsal | `cloud/launch.sh rehearsal` | 8-vCPU, no GPU | anything wrong with your project, bucket, permissions, startup, resume, shutdown | ~50 min | ~$0.25 |
| 2. Data | `cloud/launch.sh data` | 8-vCPU, no GPU | (builds the real 3-billion-token dataset into the bucket) | ~15 min | ~$0.06 |
| 3. GPU check | `cloud/launch.sh gpu-check` | the GPU VM | GPU, driver, memory; dry-runs every rung; prints time and cost | ~20 min | ~$1 |
| 4. Full | `cloud/launch.sh full` | the GPU VM | (the real experiment) | ~15-20 h | see step 9 |

Times and costs are estimates until you have run the stage once.

**What has and has not been verified.** The training code is covered by a
test-suite that kills it, corrupts its files and takes its storage away, and
checks the result is bit-identical to an undisturbed run. The cloud scripts are
tested against a stand-in for `gcloud`.

**Real Google Cloud (2026-12-01 to 2026-12-03):** every stage has now run for real.

- **Full run (stage 4), proven 2026-12-03.** All six enabled runs of `configs/ladder.yaml` finished on a spot
  A100: 3B tokens each, 32h57m of machine time, ~$72 by the guard's estimate, no failures or crashes.
- **Restart after preemption, proven.** Google preempted the VM 13 times. Each time the watcher restarted it
  within 20 s to 2 min, and the run resumed from its last checkpoint on the VM's disk. Every run finished.
- **Not seen working: the checkpoint save at preemption.** In all 13 preemptions the run resumed from the
  regular 10-minute checkpoint, never from a save made at the stop. Each preemption therefore redid up to
  ten minutes of steps: 2,855 steps in total, about 70 minutes, ~$2.60. The cause is not known yet (see
  `RESEARCH_LOG.md`, 2026-12-03). Results are unaffected, because resume is exact from any checkpoint.
- **Earlier stages, proven 2026-12-01:** setup, the rehearsal (stage 1) and the data stage (stage 2: the
  full 3.0B-token dataset is in the bucket, built in 12 minutes for about $0.06), and the GPU check (stage 3:
  spot A100 with quota, driver, torch.compile, and every rung's dry run all passed, in 29 minutes for about
  $0.67, of which about 15 minutes was installing CUDA packages). The rehearsal ran end to end on
  the real cloud: VM creation, package installation through the NAT gateway, the dataset download, five toy
  runs mirrored to the bucket, and a clean self-shutdown. It took 49 minutes and cost about $0.24.
- **Took two fixes first:** the organisation's ban on public IPs, and a maintenance-policy rule for e2
  machines.
- **Laptop login expires mid-run.** The columbia.edu account forced a new `gcloud` sign-in after about 13
  hours, and the watcher stopped after 30 failed checks. Training is not affected (the VM has its own
  credentials), but nothing restarts a preempted VM until you sign in again (Troubleshooting).

---

## Do these two things today

They have waiting times you do not control.

1. **Request GPU quota** (step 4). Approval can take from minutes to several days.
2. **Make sure your course credits are attached to a project you can use** (step 2).

---

## Step 1. Laptop setup (10 minutes, once)

You need three tools:

```bash
gcloud --version     # Google Cloud CLI.  Install: https://cloud.google.com/sdk/docs/install
uv --version         # Python env manager. Install: https://docs.astral.sh/uv/getting-started/installation/
git --version
```

Then, in this repository:

```bash
uv sync              # creates .venv with exactly the versions in uv.lock
uv run pytest        # ~5 minutes
```

**You should see** the test run end with a line like `NNN passed, N skipped` and no failures.
**If tests fail**, stop here and fix that first; the cloud will not make it better.

Optional but satisfying: the whole experiment in miniature on your laptop, no cloud involved.

```bash
uv run python -m mgpt.orchestrate --experiment configs/smoke.yaml --work-dir work
```

## Step 2. A Google Cloud project with your credits (10 minutes, once)

```bash
gcloud auth login                       # opens a browser; use the account that holds the course credits
gcloud projects list                    # do you already have a project you want to use?
```

If you need a new project (pick your own id; ids are global and permanent):

```bash
gcloud projects create mgpt-YOURUNI --name "LM final project"
gcloud billing accounts list            # find the account that holds the credits; copy its ACCOUNT_ID
gcloud billing projects link mgpt-YOURUNI --billing-account ACCOUNT_ID
```

**You should see** `billingEnabled: true` in the output of the last command.
**If `gcloud billing accounts list` is empty**, the credits have not been redeemed on this Google account yet;
redeem the course coupon first (it creates the billing account).

Do **not** reuse a project that is scheduled for deletion; step 6 checks for this.

## Step 3. Settings and bucket (5 minutes, once)

```bash
cp cloud/config.env.example cloud/config.env
```

Open `cloud/config.env` and fill in the two required values:

- `PROJECT_ID` is the project id from step 2.
- `BUCKET` is a name for your storage bucket, for example `mgpt-YOURUNI`. Bucket names are global, so make it distinctive.

Leave everything else for now. Then:

```bash
cloud/setup.sh
```

**You should see** five steps and `Setup complete.` It enables two APIs, creates the bucket, lets the
VM's service account write to it, and builds the VMs' route to the internet (below). It is safe to run again.

**Why steps 4 and 5 exist.** The VMs are created without a public IP address. Columbia's Google Cloud
organisation forbids public IPs on VMs (`constraints/compute.vmExternalIpAccess`). The first real launch,
on 2026-12-01, failed on exactly this. Nothing ever needs to connect *in* to our VMs. They only reach *out*:

- to the bucket, through **Private Google Access** (step 4, free);
- to PyPI and Hugging Face, through a **Cloud NAT gateway** `mgpt-nat` on router `mgpt-router` (step 5).
  NAT costs about $0.045 per GB it carries (a few GB per VM for PyTorch and the dataset, so a dollar or two
  in all) plus a fraction of a cent per VM-hour. The NAT's IP address may bill a few cents a day even when
  no VM is running: remove the gateway at the end of the project (step 11).
**If it says the project has no billing account**, go back to step 2.
**If it says the bucket name is taken**, pick another `BUCKET` and run it again.

## Step 4. GPU quota (5 minutes to request; minutes to days to be granted)

A new project may create zero GPUs until you ask. You need **two** quotas, both set to at least 1:

| Quota | Console name | Scope |
|---|---|---|
| `GPUS_ALL_REGIONS` | "GPUs (all regions)" | global |
| `PREEMPTIBLE_NVIDIA_A100_GPUS` if `PROVISIONING="SPOT"`; `NVIDIA_A100_GPUS` if `"STANDARD"` | "Preemptible NVIDIA A100 GPUs" / "NVIDIA A100 GPUs" | region `us-central1` |

Request both A100 quotas (spot *and* standard) so you can switch without waiting again.

1. Open <https://console.cloud.google.com/iam-admin/quotas> and select your project at the top.
2. In the filter box type the console name from the table, tick the row (for the A100 rows, the one whose
   region is `us-central1`), click **Edit** (or **Edit quotas**), enter `1`, and submit. Repeat for each quota.
3. If it asks for a justification, something like: *"Graduate course project (Columbia IEOR 4570): training a
   124M-parameter language model, single GPU, about 20 GPU-hours in total."*

You will get an email when each request is decided. `cloud/doctor.sh` (step 6) shows the current values.

**If the A100 request is denied or drags on**, you have options that need less-contested quota; see
"Using a different GPU" at the end. The code does not care which GPU it gets.

## Step 5. Price and budget (5 minutes)

Every cost estimate, and the spending guard that stops training at `MAX_USD`, multiplies machine time by
`USD_PER_HOUR` in `cloud/config.env`. Put the real number there.

1. Decide spot or standard (`PROVISIONING`):
   - **SPOT** (the default): typically 50-70% cheaper. Google can stop the VM at any moment; training loses at
     most ten minutes each time and continues on restart. You need to keep `cloud/watch.sh` running on your
     laptop to do the restarting. Spot capacity for A100s is sometimes simply unavailable for a while.
   - **STANDARD**: never preempted, full price. The watcher is then a convenience rather than a necessity
     (it still restarts the VM after a rare host failure, and tells you when the run is done).
2. Look up the hourly price of `a2-highgpu-1g` in `us-central1` for the model you chose. The most reliable
   place is the console itself: Compute Engine -> Create instance -> choose the machine type (and "Spot" under
   provisioning model) and read the hourly estimate on the right, then cancel. The on-demand price was about
   $3.67/hour when this was written; spot prices move, so do not trust a number in a document.
3. Set `USD_PER_HOUR` to that number and `MAX_USD` to what you are willing to spend on the GPU VM in total
   (the default 85 leaves room under $100 for the bucket, the rehearsal and the disk).
4. Create a billing alert as a last line of defence that does not depend on any of this code:
   <https://console.cloud.google.com/billing/budgets> -> Create budget -> amount `$100` -> alerts at 50%, 90%, 100%.
   (An alert only emails you. It does not stop anything.)

## Step 6. Preflight check from your laptop (1 minute, free, repeat any time)

```bash
cloud/doctor.sh
```

**You should see** only `[ OK ]` lines and `All checks passed. You can launch.`

It changes nothing. Every `[FAIL]` line is followed by `->` and what to do. Typical ones:

| FAIL line | Meaning | Do |
|---|---|---|
| `gcloud is not logged in` | login expired | `gcloud auth login` |
| `project ... is DELETE_REQUESTED` / `not accessible` | wrong or dying project | fix `PROJECT_ID` (step 2) |
| `billing is NOT enabled` | credits not linked | step 2 |
| `bucket ... does not exist` | setup not run | `cloud/setup.sh` |
| `GPU quota ... is 0` | quota not granted yet | step 4, then wait |
| `uv.lock is out of date` | dependencies changed | `uv lock`, commit |

`[WARN] there are uncommitted changes` matters: **the VM runs your last git commit**, not the files on your disk.
Commit before launching.

You can do steps 7 and 8 while still waiting for GPU quota: they do not use a GPU.

## Step 7. Rehearsal (about 50 minutes, about $0.25). Do not skip.

Toy models, but the real bucket, the real startup script, the real data download and the real shutdown.

```bash
cloud/launch.sh rehearsal
```

It shows what it is about to create and asks you to type `yes`. Then, in the same terminal:

```bash
cloud/watch.sh --stage rehearsal
```

**You should see**, over about 50 minutes (measured on the first real rehearsal, 2026-12-01: ~10 min
installing, ~3 min data and preflight, ~7 min per toy run, because a CPU trains even toy models slowly):

1. `VM is running` lines every 2 minutes, and every ~10 minutes a status table that says `phase: not started`
   for the first ~10 minutes (the VM is installing Python and PyTorch).
2. The table filling in: runs going from `pending` to `training` to `done`, one after another.
3. Finally:
   ```
   The VM has turned itself off on purpose:
     | Reason: experiment complete: every run finished
   ```
   and the watcher exits by itself.

Then:

```bash
cloud/fetch_results.sh --stage rehearsal
```

**You should see** a results table with five rows (`r0-baseline` ... `r4-mla`), each with a validation loss
around 7 and a HellaSwag column near 25%. Those numbers mean nothing (toy models, a minute of training);
the point is that every column is filled.

**Recommended: practise a preemption during this rehearsal.** Each toy run takes a couple of minutes, so
there is time. While the watcher's table shows a run as `training`, pull the plug from a second terminal:

```bash
gcloud compute instances stop mgpt-gpu-rehearsal --zone us-central1-a --project YOUR_PROJECT_ID
```

Within a few minutes the watcher should print `VM is stopped but left no note: preempted or interrupted.
Restarting it`, and the rehearsal should then finish as if nothing had happened. Afterwards
`results/experiments/rehearsal/runs/<that run>/train.log` contains a line starting `RESUMED from`. That is
the spot-preemption path, proven on your own project before any GPU money is at stake.

(Missed the window because it finished too quickly? To run the rehearsal from scratch again, delete its VM
with `cloud/teardown.sh` and its folder with `gcloud storage rm -r gs://YOUR_BUCKET/mgpt/experiments/rehearsal --project YOUR_PROJECT_ID`,
then launch it again. Simply re-launching a finished rehearsal does nothing, by design.)

**If the rehearsal does not get this far**, see Troubleshooting. Do not go on to the GPU until it does.

## Step 8. Build the dataset (about 15 minutes, about $0.06)

```bash
cloud/launch.sh data
cloud/watch.sh --stage data
```

This reuses the rehearsal VM. It downloads four FineWeb-edu files (8.6 GB), tokenises 3.0 billion tokens
into about 6 GB of checksummed shards, tokenises HellaSwag, and stores it all in the bucket.

**You should see** the watcher end with `Reason: stage 'data' finished successfully`.

You can skip this step: the GPU VM builds the dataset itself if the bucket does not have it. Doing it here
just means those minutes are billed at CPU prices instead of GPU prices. (First real run, 2026-12-01:
~2 minutes per source file at ~6.5M tokens/s with 7 workers, 12 minutes of machine time in all. That was
too fast to do the preemption drill during it.)

## Step 9. GPU check (20 minutes, about $1). Needs the quota from step 4.

```bash
cloud/doctor.sh                  # the quota lines must be OK now
cloud/launch.sh gpu-check
cloud/watch.sh --stage gpu-check
```

The GPU VM boots, verifies the GPU, pulls the dataset from the bucket, then builds every rung of the ladder
on the real GPU and pushes real batches through it. Nothing is trained. It ends with
`Reason: stage 'preflight' finished successfully` and powers off.

Now read the result:

```bash
cloud/status.sh --logs
```

**You should see** a block like this near the end (numbers will differ):

```
PREFLIGHT
  [PASS] GPU                          NVIDIA A100-SXM4-40GB, 39.4 GB, CUDA runtime 12.6
  [PASS] bf16 autocast                supported
  [PASS] mirror                       GCS mirror gs://...: write / read / delete round trip OK
  [PASS] dataset                      3,0xx,xxx,xxx train / 10,xxx,xxx val tokens, fingerprint ..., all checksums verified
  [PASS] dry run: r0-baseline         124,439,808 params, 17x,xxx tok/s, micro-batch 32, compiled=True -> 3h10m of training
  [PASS] dry run: r1-rope             ...
  ...
  [PASS] cost projection              remaining runs: ~16h x $1.60/h = $26; already spent $0.40; projected total $27 of the $85 cap
PREFLIGHT RESULT: PASSED
```

Check four things:

1. **Every line is PASS.** A `WARN` is worth reading; a `FAIL` means the full run would not have started.
2. **`compiled=True`** on each dry run. `compiled=False` means `torch.compile` fell back to the slow path: the
   results would be right but slower and more expensive, and timings would not be comparable between rungs.
3. **`micro-batch 32`** on each dry run. A smaller number (with a WARN) means that rung ran out of GPU
   memory at 32 and was automatically halved. That is fine (the maths is identical), just somewhat slower.
4. **The cost projection** is comfortably under your cap.

**This is the moment to choose the token budget.** The projection is for `train.max_tokens: 2000000000` per
run. If you want a bigger or smaller experiment, edit that one number in `configs/ladder.yaml`
(must stay at or below `data.train_tokens`, 3 billion), commit, and run the gpu-check again to see the new
projection. Once the full run has started, the budget is fixed for that experiment.

If you also want the optional runs (`x1-baseline-seed2`, strongly recommended if the money allows, and
`x2-moe`), set their `enabled: true` now or later; see "Adding runs afterwards".

## Step 10. The full run

```bash
git status                       # must be clean: the VM runs the last commit
cloud/launch.sh full
caffeinate -i cloud/watch.sh     # macOS: `caffeinate -i` keeps the laptop awake while the watcher runs
```

With `PROVISIONING="SPOT"`, **keep the watcher running**; it is what restarts the VM after a preemption. If
your laptop sleeps or you close the lid, nothing breaks: a preempted VM just stays off (and stops costing
money) until the watcher is running again. With `STANDARD` the watcher is not essential, but without it a
rare host failure leaves the VM stopped until you notice (`cloud/status.sh` says `VM ...: stopped`).

What normal looks like:

- The watcher prints `VM is running` every two minutes and a status table every ten.
- In the table, one run at a time is `training`, with its step count, tokens/s, an ETA, and a checkpoint
  that is never more than about ten minutes old. Next to it is how long that checkpoint took to save
  (`took 6s`). A preempted VM gets about 30 seconds to save, so anything under ~15 s should be
  comfortable. In practice (13 preemptions on the real run, saves taking ~14 s) no save at the stop ever
  landed, and each preemption cost up to ten minutes of work; nothing worse.
- On spot, now and then: `VM is stopped but left no note ... Restarting it (restart n of at most 40)`. A few minutes later the
  same run continues from its last checkpoint. Each preemption costs up to ten minutes of work plus a reboot.
- `could not start it (usually no spare capacity ...)` means Google has no spot A100 free right now. The
  watcher keeps trying. If this goes on for hours, see Troubleshooting.

Check in whenever you like, from any terminal:

```bash
cloud/status.sh                  # one screen: what is done, what is running, ETA, cost so far
cloud/status.sh --logs           # plus the last 60 lines of the orchestrator's log
cloud/fetch_results.sh           # partial results are fine: gives you curves so far
```

It ends the same way the rehearsal did: the VM leaves its note, powers off, and the watcher exits.

| The note says | Meaning | Do |
|---|---|---|
| `experiment complete: every run finished` | done | step 11 |
| `experiment finished, but at least one run failed` | the queue completed; a run died twice at the same point and was skipped | step 11, then read that run's `train.log`. To try the failed runs once more: `RETRY_FAILED=1 cloud/launch.sh full` |
| `stopped by the spending guard` | estimated cost reached `MAX_USD`; everything is saved | raise `MAX_USD` in `cloud/config.env` and `cloud/launch.sh full` again to continue, or stop here |
| `preflight or configuration check failed` | nothing trained | `cloud/status.sh --logs`, fix the FAIL lines, launch again |
| `the orchestrator failed 4 times in a row` | usually the bucket (unreachable or not writable), otherwise a bug | `cloud/status.sh --logs --serial`: the last lines say which. For the bucket: `cloud/doctor.sh`, `cloud/setup.sh`, launch again |
| `gave up: several sessions in a row ended without any progress` | the VM kept dying before training could advance | `cloud/status.sh --logs --serial`. Launching again starts the count afresh |

## Step 11. Collect results and clean up

```bash
cloud/fetch_results.sh                      # tables, curves, logs  -> results/experiments/ladder/
cloud/fetch_results.sh --with-checkpoints   # optional: also the final model of each run (~1.5 GB each)
```

Open `results/experiments/ladder/summary.md` (the table), `val_loss_vs_tokens.png`,
`val_loss_vs_time.png` and `final_val_loss.png`. Each run's folder has its full `metrics.jsonl`, `train.log`
and `samples.txt`. `docs/EXPERIMENT_DESIGN.md` explains how to read the table and what it cannot tell you.

Loss by position (`mgpt.position_loss`) runs on the laptop, from the checkpoints and a local copy of the
dataset (6 GB; about $0.70 of download from the bucket). On an M-series Mac it takes about 3.5 hours for the
full ladder:

```bash
cloud/fetch_results.sh --with-checkpoints     # checks each checkpoint against the bucket and makes it loadable
gcloud storage rsync --recursive gs://<bucket>/mgpt/data/fineweb-edu-3b results/data/fineweb-edu-3b
caffeinate -i uv run python -m mgpt.position_loss --experiment configs/ladder.yaml --work-dir results --device mps --extrapolate 2
```

Output goes to `results/experiments/ladder/position_loss/`. Do this before deleting the bucket.

When you are sure you have what you need:

```bash
cloud/teardown.sh                # deletes the VMs (asks first). The bucket is kept.
cloud/teardown.sh --network      # also deletes the NAT gateway and router once no more launches are planned
```

A stopped VM costs nothing for CPU or GPU, but its 150 GB disk costs about 50 cents a day. The bucket
(roughly 15 GB at the end) costs about a cent a day; keep it until the course is graded.

---

## Adding runs afterwards

Finished runs are never repeated, so adding to an experiment is cheap.

1. In `configs/ladder.yaml`, set `enabled: true` on `x1-baseline-seed2` and/or `x2-moe` (or add a run of your own).
2. Commit.
3. `cloud/launch.sh full`, then the watcher as before. Only the new runs train.

What you may **not** do is change the settings of runs that already finished (token budget, learning rate,
model size, dataset) and continue under the same experiment name: the orchestrator refuses, because old
and new runs would no longer be comparable. To change those, also change `name:` at the top of the YAML,
which starts a fresh experiment in its own folder in the bucket.

## Changing machine, zone or provisioning model mid-experiment

Allowed, and nothing is lost: the dataset, every checkpoint and all results are in the bucket.

```bash
gcloud compute instances stop mgpt-gpu --zone us-central1-a --project YOUR_PROJECT_ID   # if it is running
cloud/teardown.sh                 # type delete; this removes the VM, not the bucket
# edit cloud/config.env (ZONE, PROVISIONING, GPU_MACHINE_TYPE, USD_PER_HOUR)
cloud/doctor.sh
cloud/launch.sh full
```

The new VM restores the dataset and the in-flight run's checkpoint from the bucket and carries on.
(Losses stay comparable across GPU types. Tokens-per-second figures do not, so do not mix GPU types if you
care about the equal-compute-time comparison.)

## Using a different GPU

The pipeline measures whatever it is given and tells you the cost before you commit, so these are
starting points, not promises.

| Machine type | GPU | Quota to request | Notes |
|---|---|---|---|
| `a2-highgpu-1g` | A100 40 GB | `NVIDIA_A100_GPUS` | the default |
| `g2-standard-8` | L4 24 GB | `NVIDIA_L4_GPUS` | several times slower but several times cheaper per hour; usually much easier to get quota for. Expect smaller micro-batches (automatic) |
| `a2-ultragpu-1g` | A100 80 GB | `NVIDIA_A100_80GB_GPUS` | no real benefit here over 40 GB |

For spot, the quota name gets a `PREEMPTIBLE_` prefix. Set `GPU_MACHINE_TYPE`, `ZONE` (one that offers the
type; `cloud/doctor.sh` checks) and `USD_PER_HOUR`, then start again from step 6. If the gpu-check projects
more than you want to spend, lower `train.max_tokens`.

## Troubleshooting

First, always: `cloud/status.sh --logs --serial`. It prints the VM state, the experiment status, the note the
VM left (if any), the end of the orchestrator log and the end of the VM's boot console.

| What you see | Cause | Fix |
|---|---|---|
| `launch.sh`: `Quota '...GPUS' exceeded` | no GPU quota yet | step 4. Nothing was created. |
| `launch.sh`: `Quota 'SSD_TOTAL_GB' exceeded` | not enough disk quota for both VMs at once | delete the CPU VM first (`cloud/teardown.sh`; its work is in the bucket), or lower `BOOT_DISK_GB`. Nothing was created. |
| `launch.sh`: `ZONE_RESOURCE_POOL_EXHAUSTED` or `does not have enough resources` | no capacity in that zone right now | try again later; or another `ZONE`; or `PROVISIONING="STANDARD"`. Nothing was created. |
| `launch.sh`: `Constraint constraints/compute.vmExternalIpAccess violated` | code older than 2026-12-01 asked for a public IP | update the code; it now creates VMs without one. Run `cloud/setup.sh`, then launch again. Nothing was created. |
| `launch.sh`: `the NAT gateway mgpt-nat ... does not exist` | `cloud/setup.sh` not run since the network steps were added (or `teardown.sh --network` was) | `cloud/setup.sh`, then launch again. Nothing was created. |
| `launch.sh`: `you have uncommitted changes` | the VM would not get them | `git add -A && git commit -m "..."` |
| `launch.sh`: `the local tests FAIL` | the code you are about to launch is broken | `uv run pytest -x`, fix, commit |
| `launch.sh`: `VM ... is already RUNNING` | a previous launch is still going | `cloud/status.sh`; stop it first if you really want to relaunch |
| `launch.sh`: `could not auto-detect a GPU image` | Google renamed its image families | run the `gcloud compute images list ...` command it prints, pick a family whose name contains `cu` and `nvidia`, set `IMAGE_FAMILY` |
| Status says `phase: not started` for more than 15 minutes while the VM is RUNNING | startup is failing before training | `cloud/status.sh --serial` and read the `mgpt-startup` lines; the last one says where it stopped |
| Note: `could not download .../code/....tar.gz` | VM cannot read the bucket | `cloud/setup.sh` again (grants access); then `cloud/launch.sh ...` again |
| Note: `no working NVIDIA driver after 20 minutes` | the image has no usable driver | set `IMAGE_FAMILY` to a different Deep Learning VM family; `cloud/teardown.sh`; launch again (the image is only chosen when a VM is created) |
| Note: `PyTorch cannot use the GPU` | driver older than 525 | same as above, pick a newer image |
| Note: `uv sync failed` / `could not install uv` | network trouble installing packages, or the NAT gateway is missing | `cloud/doctor.sh` (checks the NAT); `cloud/setup.sh` if it fails; launch the same stage again |
| Preflight `[FAIL] cost projection` | the plan costs more than `MAX_USD` | lower `train.max_tokens` (commit) or raise `MAX_USD` |
| Preflight `[WARN] dry run ... compiled=False` | `torch.compile` unavailable on this image | results are still correct. To get the speed back, try another `IMAGE_FAMILY`; or accept the slower run |
| Status: `run '...' failed for good: NonFiniteError` | training diverged (NaN) for that rung | read its `train.log`. The other rungs are unaffected. A fix (for example a lower learning rate) must be applied to *all* rungs, as a new experiment `name:` |
| Watcher: `could not read the bucket ... Reauthentication failed. cannot prompt during non-interactive execution`, then it exits | your laptop's `gcloud` sign-in expired (the columbia.edu account forces this after about 13 hours) | training carries on. `gcloud auth login`, then `caffeinate -i cloud/watch.sh` again; a VM preempted in the meantime is restarted on its first check |
| Watcher: `could not start it` for hours | no spot capacity | wait; or switch to `STANDARD` or another zone (see "Changing machine ...") |
| Status: `no heartbeat for ...` while the VM is RUNNING | hung or still booting | wait 25 minutes (the built-in watchdog kills a hung trainer and it resumes). If still stale, stop the VM and `cloud/launch.sh full` again |
| Status: `the last N mirror uploads failed` | bucket trouble | training continues on the VM's disk. If it persists for an hour, stop the VM, run `cloud/doctor.sh`, relaunch |
| `already completed with different settings` | you edited the experiment after runs finished | restore the settings, or change `name:` to start a fresh experiment |
| The watcher says `SPENDING BRAKE` | the VM ran longer than the whole budget allows | it has stopped the VM. `cloud/status.sh --logs` to see why before launching again |

### Looking inside the VM

Rarely needed, but nothing stops you (the VM must be running):

```bash
gcloud compute ssh mgpt-gpu --zone us-central1-a --project YOUR_PROJECT_ID
sudo tail -f /var/log/mgpt-supervisor.log     # live training output
sudo tail -n 100 /var/log/mgpt-startup.log    # what happened at boot
nvidia-smi                                     # is the GPU busy?
sudo systemctl status mgpt                     # the training service
```

To keep a VM up for inspection after a stage ends instead of powering off: `KEEP_ALIVE=1 cloud/launch.sh gpu-check`.
**It then bills until you stop it yourself.**

## What protects you, in layers

| If this happens | This catches it |
|---|---|
| Spot preemption, `stop` from the console, Ctrl-C | Training gets SIGTERM, saves a checkpoint within seconds, exits; the next boot resumes. (On the real spot run this save never landed in 13 preemptions; the 10-minute checkpoint in the next row carried every resume.) |
| Power loss, kernel panic, the process is killed outright | Checkpoint every 10 minutes on disk and in the bucket; the next boot resumes from the newest one that passes its checksum |
| A checkpoint file is corrupted | SHA-256 mismatch; falls back to the previous checkpoint, then to the bucket's copy |
| The VM or its disk is deleted | A new VM restores dataset, progress and finished results from the bucket |
| The bucket is unreachable for a while | Training continues on local disk; uploads resume; status shows a warning |
| The bucket is unreachable just as a run is about to start | That run waits and retries (up to half an hour) instead of starting blind; no run is marked failed for it |
| A rung runs out of GPU memory | Micro-batch halved, same step retried; mathematically identical |
| A rung hits NaN | Stopped before the weights are touched; retried once; then marked failed and the queue moves on |
| A rung cannot even take a step | Found by the dry run in the GPU check, before any money is spent on run 1 |
| Training hangs | Watchdog: no progress for 25 minutes, dump stacks, exit, resume |
| The code crashes in a loop | Bounded retries at three levels (run, orchestrator, VM), then the VM powers off with a note |
| You forget it is running | It powers itself off when done. Spending guard at `MAX_USD`. Google's own per-boot time limit. The watcher's brake. Your billing alert |
| You edit the config half-way | Refused if it would mix incomparable runs |
