#!/bin/bash
# Start (or continue) a stage on Google Cloud.
#
#   cloud/launch.sh rehearsal    toy models on a cheap CPU VM: proves bucket, startup, resume and shutdown work  (~$0.10)
#   cloud/launch.sh data         build the real token dataset on a cheap CPU VM and store it in the bucket       (~$0.25)
#   cloud/launch.sh gpu-check    GPU VM: dry-run every rung on the real GPU, print time and cost, then stop      (~$1)
#   cloud/launch.sh full         GPU VM: the real experiment
#
# Add --yes to skip the confirmation question. Running a stage again is always
# safe: finished work is skipped and interrupted work resumes.
#
#   RETRY_FAILED=1 cloud/launch.sh full    also give runs that were marked "failed" another go
#
# What it does: ships the last git COMMIT to the bucket, then creates the VM
# (or restarts it if it already exists and is stopped). The VM does the rest
# and powers itself off when the stage is done.

set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/lib.sh"

STAGE_ARG="${1:-}"
ASSUME_YES=0
[ "${2:-}" = "--yes" ] && ASSUME_YES=1
case "$STAGE_ARG" in
  rehearsal|data|gpu-check|full) ;;
  *) die "usage: cloud/launch.sh <rehearsal|data|gpu-check|full> [--yes]" ;;
esac

load_config
need_tool git "Install git."
need_tool uv "Install uv: https://docs.astral.sh/uv/getting-started/installation/"
require_gcloud_login

stage_vars "$STAGE_ARG"

# A GPU VM with no price or no cap would run with the spending guard switched off. Never by accident.
if [ "$NEEDS_GPU" = "1" ] && [ "${NO_BUDGET_GUARD:-0}" != "1" ]; then
  if awk -v r="$RATE" -v m="$CAP" 'BEGIN { exit !(r <= 0 || m <= 0) }'; then
    die "USD_PER_HOUR and MAX_USD must both be set (above 0) in cloud/config.env before launching a GPU VM:
  they drive every cost estimate and the guard that stops training at your budget (docs/RUNBOOK.md, step 5).
  (To launch without any spending guard on purpose: NO_BUDGET_GUARD=1 cloud/launch.sh $STAGE_ARG)"
  fi
fi

# --- 1. what exactly are we shipping? -------------------------------------------
cd "$REPO_DIR"
top=$(git rev-parse --show-toplevel 2>/dev/null || true)
[ "$top" = "$(pwd -P)" ] || die "this folder is not its own git repository (git reports '$top').
  launch.sh ships the last commit of THIS folder; run 'git init' and commit first."
git rev-parse --verify HEAD >/dev/null 2>&1 || die "there are no commits yet; commit your work first."
if [ -n "$(git status --porcelain)" ] && [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  git status --short >&2
  die "you have uncommitted changes (listed above). The VM runs the last COMMIT, so commit first.
  (To deliberately launch the last commit anyway: ALLOW_DIRTY=1 cloud/launch.sh $STAGE_ARG)"
fi
SHA=$(git rev-parse --short=12 HEAD)
EXP_NAME=$(experiment_name "$EXP") || die "experiment file $EXP is not valid (see the message above)"

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  say "Running the quick test-suite before spending anything (skip with SKIP_TESTS=1) ..."
  uv run --quiet pytest -q -x -m "not slow and not network and not heavy" -p no:cacheprovider >/dev/null 2>&1 \
    || die "the local tests FAIL. Do not launch broken code: run 'uv run pytest -x' and fix it first."
  ok "quick tests pass"
fi

# --- 2. is the cloud side ready? ---------------------------------------------------
gc storage buckets describe "gs://$BUCKET" --format='value(name)' >/dev/null 2>&1 \
  || die "bucket gs://$BUCKET does not exist or is not accessible. Run cloud/setup.sh first."
# Without the NAT gateway the VM boots, cannot download PyTorch, and powers itself off: refuse up front.
nat_exists || die "the NAT gateway $NAT_NAME (router $NAT_ROUTER, $REGION) does not exist or cannot be read.
  The VM has no public IP and could not download anything without it. Run cloud/setup.sh, then launch again."
STATUS=$(instance_status "$VM")
case "$STATUS" in
  NOT_FOUND|TERMINATED) ;;
  RUNNING|PROVISIONING|STAGING)
    die "VM '$VM' is already $STATUS. See what it is doing with cloud/status.sh.
  To start over with new code or a different stage, stop it first:
    gcloud compute instances stop $VM --zone $ZONE --project $PROJECT_ID" ;;
  *) die "VM '$VM' is in state $STATUS; wait a minute and run this again." ;;
esac
FAMILY=""
if [ "$STATUS" = "NOT_FOUND" ]; then
  FAMILY=$(resolve_image_family)
fi

# --- 3. confirm -----------------------------------------------------------------------
say ""
say "About to launch stage '$STAGE_ARG':"
say "  experiment   $EXP  (name: $EXP_NAME, orchestrator stage: $ORCH_STAGE)"
say "  code         commit $SHA"
say "  VM           $VM  ($MACHINE, $PROV, zone $ZONE)$([ "$STATUS" = "TERMINATED" ] && printf '  -- exists, will be restarted')"
[ -n "$FAMILY" ] && say "  image        $FAMILY"
say "  bucket       $MIRROR"
say "  cost         about \$$RATE per hour while it runs; guard stops at \$$CAP; Google hard-stops each boot after ${HOURS}h"
say ""
if [ "$ASSUME_YES" != "1" ] && [ "${DRY_RUN:-0}" != "1" ]; then
  printf 'Type yes to continue: '
  read -r answer
  [ "$answer" = "yes" ] || die "cancelled; nothing was created."
fi

# --- 4. ship the code -------------------------------------------------------------------
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
if object_exists "$MIRROR/code/$SHA.tar.gz"; then
  ok "code $SHA is already in the bucket"
else
  git archive --format=tar.gz -o "$TMP/$SHA.tar.gz" HEAD
  run gc storage cp "$TMP/$SHA.tar.gz" "$MIRROR/code/$SHA.tar.gz"
  ok "uploaded code $SHA"
fi
# A note left by an earlier boot ("I turned myself off on purpose") no longer applies.
if object_exists "$MIRROR/experiments/$EXP_NAME/VM_EXIT.txt"; then
  run gc storage rm "$MIRROR/experiments/$EXP_NAME/VM_EXIT.txt"
fi

# --- 5. create or restart the VM ----------------------------------------------------------
cp "$CLOUD_DIR/startup.sh" "$TMP/startup.sh"   # a path without spaces for gcloud's KEY=FILE syntax
META="install-nvidia-driver=True,mgpt-bucket=$BUCKET,mgpt-prefix=$BUCKET_PREFIX,mgpt-code=$SHA"
META="$META,mgpt-experiment=$EXP,mgpt-exp-name=$EXP_NAME,mgpt-stage=$ORCH_STAGE,mgpt-needs-gpu=$NEEDS_GPU"
META="$META,mgpt-usd-per-hour=$RATE,mgpt-max-usd=$CAP,mgpt-keep-alive=${KEEP_ALIVE:-0}"
# RETRY_FAILED=1: give runs that were marked failed another go. Sent as a fresh token so that it is
# acted on once, not again at every reboot of the VM.
# (When not asked for, the key is simply not sent: an older token still stored on the VM has already
# been used up, so it does nothing.)
if [ "${RETRY_FAILED:-0}" = "1" ]; then
  META="$META,mgpt-retry-token=retry-$(date +%s)"
fi

if [ "$STATUS" = "NOT_FOUND" ]; then
  args=(compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE"
        --image-family "$FAMILY" --image-project "$IMAGE_PROJECT"
        --boot-disk-size "${DISK_GB}GB" --boot-disk-type "$BOOT_DISK_TYPE"
        --provisioning-model "$PROV" --instance-termination-action STOP --max-run-duration "${HOURS}h"
        --no-restart-on-failure
        --network "$NETWORK" --subnet "$SUBNET" --no-address
        --scopes cloud-platform
        --metadata "$META" --metadata-from-file "startup-script=$TMP/startup.sh")
  if [ "$NEEDS_GPU" = "1" ]; then
    # GPU VMs cannot live-migrate, so Google requires TERMINATE. The CPU VM must NOT get it: e2 machines
    # reject it unless they are spot ("e2 instances do not support onHostMaintenance=TERMINATE unless they
    # are preemptible", seen on the first real rehearsal launch); they keep the default, live migration.
    args+=(--maintenance-policy TERMINATE)
    if [ -n "$GPU_ACCELERATOR" ]; then
      args+=(--accelerator "$GPU_ACCELERATOR")
    fi
  fi
  if ! run gc "${args[@]}"; then
    die "the VM could not be created. Read the gcloud message above; the common ones:
  - 'Quota ...GPUS... exceeded'     you do not have GPU quota here yet (docs/RUNBOOK.md, step 4)
  - 'Quota SSD_TOTAL_GB exceeded'   not enough disk quota: delete the rehearsal VM (cloud/teardown.sh) or lower BOOT_DISK_GB
  - 'does not have enough resources' / 'ZONE_RESOURCE_POOL_EXHAUSTED'
                                     no capacity in $ZONE right now: try again later, another ZONE,
                                     or PROVISIONING=STANDARD
  Nothing is running and nothing is billing."
  fi
else
  run gc compute instances add-metadata "$VM" --zone "$ZONE" --metadata "$META" --metadata-from-file "startup-script=$TMP/startup.sh"
  # The per-boot time limit is stored on the VM and re-armed at every start. A VM created by an
  # earlier stage (gpu-check: 3h) must not carry that short limit into the full run.
  run gc compute instances set-scheduling "$VM" --zone "$ZONE" --max-run-duration "${HOURS}h" --instance-termination-action STOP \
    || die "could not set the VM's time limit to ${HOURS}h. Nothing was started.
  If this keeps failing, delete the VM (cloud/teardown.sh) and launch again: it will be created with the right limit."
  if ! run gc compute instances start "$VM" --zone "$ZONE"; then
    die "the VM could not be started (often: no $PROV capacity in $ZONE right now). Try again in a few minutes.
  Nothing is running and nothing is billing."
  fi
fi

say ""
say "Launched. The VM is now setting itself up (first boot: 5-10 minutes before training output appears)."
say ""
say "  Progress, any time:        cloud/status.sh$([ "$VM" = "$REHEARSAL_VM" ] && printf ' --stage %s' "$STAGE_ARG")"
if [ "$PROV" = "SPOT" ]; then
  say "  KEEP THIS RUNNING (spot):  cloud/watch.sh      <- restarts the VM after preemptions until the experiment is done"
else
  say "  Optional babysitter:       cloud/watch.sh      <- prints progress and tells you when it is done"
fi
say "  When it is done:           cloud/fetch_results.sh$([ "$VM" = "$REHEARSAL_VM" ] && printf ' --stage %s' "$STAGE_ARG")"
say "  Emergency stop:            gcloud compute instances stop $VM --zone $ZONE --project $PROJECT_ID"
