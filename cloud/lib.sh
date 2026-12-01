#!/bin/bash
# Shared helpers for the cloud/ scripts. Sourced, never run directly.
# Written for the bash 3.2 that ships with macOS.

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$CLOUD_DIR/.." && pwd)"

say()  { printf '%s\n' "$*"; }
ok()   { printf '  [ OK ] %s\n' "$*"; }
warn() { printf '  [WARN] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# Print a command, then run it (unless DRY_RUN=1). Everything that changes
# something in the cloud goes through here, so you always see exactly what ran.
run() {
  # Shown in a form you could paste into a terminal: `gc` is our wrapper for `gcloud --project ...`.
  if [ "$1" = "gc" ]; then
    printf '+ gcloud --project %q' "$PROJECT_ID" >&2
    printf ' %q' "${@:2}" >&2
  else
    printf '+' >&2
    printf ' %q' "$@" >&2
  fi
  printf '\n' >&2
  if [ "${DRY_RUN:-0}" = "1" ]; then
    return 0
  fi
  "$@"
}

need_tool() {
  command -v "$1" >/dev/null 2>&1 || die "'$1' is not installed or not on your PATH. $2"
}

load_config() {
  local cfg="${MGPT_CLOUD_CONFIG:-$CLOUD_DIR/config.env}"
  [ -f "$cfg" ] || die "missing $cfg
  Copy cloud/config.env.example to cloud/config.env and fill in PROJECT_ID and BUCKET."
  # shellcheck disable=SC1090
  . "$cfg"

  REGION="${REGION:-us-central1}"
  ZONE="${ZONE:-us-central1-a}"
  BUCKET_PREFIX="${BUCKET_PREFIX:-mgpt}"
  VM_NAME="${VM_NAME:-mgpt-gpu}"
  GPU_MACHINE_TYPE="${GPU_MACHINE_TYPE:-a2-highgpu-1g}"
  GPU_ACCELERATOR="${GPU_ACCELERATOR:-}"
  PROVISIONING="${PROVISIONING:-SPOT}"
  USD_PER_HOUR="${USD_PER_HOUR:-0}"
  MAX_USD="${MAX_USD:-0}"
  MAX_RUN_HOURS="${MAX_RUN_HOURS:-}"
  BOOT_DISK_GB="${BOOT_DISK_GB:-150}"
  CPU_BOOT_DISK_GB="${CPU_BOOT_DISK_GB:-80}"
  BOOT_DISK_TYPE="${BOOT_DISK_TYPE:-pd-balanced}"
  IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"
  IMAGE_FAMILY="${IMAGE_FAMILY:-}"
  EXPERIMENT="${EXPERIMENT:-configs/ladder.yaml}"
  CPU_MACHINE_TYPE="${CPU_MACHINE_TYPE:-e2-standard-8}"
  CPU_USD_PER_HOUR="${CPU_USD_PER_HOUR:-0.30}"
  # The VMs get no public IP (many organisations, Columbia's included, forbid them by policy). They reach
  # the internet (PyPI, Hugging Face) through a Cloud NAT gateway that cloud/setup.sh creates, and the
  # bucket through Private Google Access.
  NETWORK="${NETWORK:-default}"
  SUBNET="${SUBNET:-$NETWORK}"
  NAT_ROUTER="${NAT_ROUTER:-mgpt-router}"
  NAT_NAME="${NAT_NAME:-mgpt-nat}"

  [ -n "${PROJECT_ID:-}" ] || die "PROJECT_ID is empty in $cfg"
  [ -n "${BUCKET:-}" ] || die "BUCKET is empty in $cfg"
  case "$BUCKET" in
    gs://*) die "BUCKET in $cfg should be just the name, without gs://" ;;
  esac
  printf '%s' "$BUCKET" | grep -Eq '^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$' \
    || die "BUCKET='$BUCKET' is not a valid bucket name (lowercase letters, digits, '-', '_', '.'; 3-63 characters)"
  printf '%s' "$BUCKET_PREFIX" | grep -Eq '^[A-Za-z0-9][A-Za-z0-9._/-]*$' \
    || die "BUCKET_PREFIX='$BUCKET_PREFIX' must be a simple path like 'mgpt'"
  printf '%s' "$VM_NAME" | grep -Eq '^[a-z]([-a-z0-9]{0,50}[a-z0-9])?$' \
    || die "VM_NAME='$VM_NAME' must be lowercase letters, digits and '-', starting with a letter"
  case "$ZONE" in
    "$REGION"-*) ;;
    *) die "ZONE='$ZONE' is not in REGION='$REGION' (a zone looks like ${REGION}-a)" ;;
  esac
  case "$PROVISIONING" in
    SPOT|STANDARD) ;;
    *) die "PROVISIONING must be SPOT or STANDARD, got '$PROVISIONING'" ;;
  esac
  local v
  for v in USD_PER_HOUR MAX_USD BOOT_DISK_GB CPU_BOOT_DISK_GB CPU_USD_PER_HOUR; do
    printf '%s' "${!v}" | grep -Eq '^[0-9]+(\.[0-9]+)?$' || die "$v must be a number, got '${!v}'"
  done
  [ -z "$MAX_RUN_HOURS" ] || printf '%s' "$MAX_RUN_HOURS" | grep -Eq '^[0-9]+$' || die "MAX_RUN_HOURS must be a whole number or empty"
  [ -f "$REPO_DIR/$EXPERIMENT" ] || die "EXPERIMENT='$EXPERIMENT' does not exist in the repo"

  MIRROR="gs://$BUCKET/$BUCKET_PREFIX"
  REHEARSAL_VM="$VM_NAME-rehearsal"
}

# gcloud with the project always pinned, so nothing depends on `gcloud config`.
gc() {
  gcloud --project "$PROJECT_ID" "$@"
}

# Does the NAT gateway that gives our IP-less VMs internet access exist?
nat_exists() {
  gc compute routers nats describe "$NAT_NAME" --router "$NAT_ROUTER" --region "$REGION" --format='value(name)' >/dev/null 2>&1
}

# Is Private Google Access on for our subnet? Prints True / False, or nothing if the subnet cannot be read.
private_google_access() {
  gc compute networks subnets describe "$SUBNET" --region "$REGION" --format='value(privateIpGoogleAccess)' 2>/dev/null
}

require_gcloud_login() {
  need_tool gcloud "Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install"
  if ! gcloud auth print-access-token >/dev/null 2>&1; then
    die "gcloud is not logged in (or the login expired). Run:  gcloud auth login"
  fi
}

# Name of an experiment file's experiment (also proves the file is valid).
experiment_name() {
  (cd "$REPO_DIR" && uv run --quiet python -c '
import sys
from mgpt.config import ConfigError, load_experiment
try:
    print(load_experiment(sys.argv[1]).name)
except ConfigError as e:
    sys.exit(f"CONFIG ERROR in {sys.argv[1]}: {e}")
' "$1")
}

# Prints the VM status (RUNNING, TERMINATED, ...) or NOT_FOUND. Any other
# failure (network, auth) aborts rather than being mistaken for "no VM".
instance_status() {
  local out
  if out=$(gc compute instances describe "$1" --zone "$ZONE" --format='value(status)' 2>&1); then
    printf '%s\n' "$out"
  elif printf '%s' "$out" | grep -qi 'was not found\|not found\|notFound'; then
    printf 'NOT_FOUND\n'
  else
    die "could not query VM '$1': $out"
  fi
}

# 0 if the object exists, 1 if it does not, abort on any other error.
object_exists() {
  local out
  if out=$(gc storage ls "$1" 2>&1); then
    return 0
  elif printf '%s' "$out" | grep -qi 'matched no objects\|not found\|No URLs matched'; then
    return 1
  else
    die "could not check $1: $out"
  fi
}

# Whole hours of the per-boot hard cutoff: explicit, else enough for the whole budget plus 15%.
max_run_hours() {
  if [ -n "$MAX_RUN_HOURS" ]; then
    printf '%s\n' "$MAX_RUN_HOURS"
  else
    awk -v m="$MAX_USD" -v r="$1" 'BEGIN { if (m <= 0 || r <= 0) { print 48; exit } h = m / r * 1.15; n = int(h); if (h > n) n++; if (n < 1) n = 1; if (n > 168) n = 168; print n }'
  fi
}

# Which VM image to boot. IMAGE_FAMILY from config.env if set (and verified to
# exist); otherwise the most recently built Deep Learning VM "common" GPU image.
# Only the NVIDIA driver on the image matters: Python and PyTorch come from uv.lock.
resolve_image_family() {
  local fam
  if [ -n "$IMAGE_FAMILY" ]; then
    gcloud compute images describe-from-family "$IMAGE_FAMILY" --project "$IMAGE_PROJECT" --format='value(name)' >/dev/null 2>&1 \
      || die "IMAGE_FAMILY='$IMAGE_FAMILY' was not found in project '$IMAGE_PROJECT'.
  List what exists:  gcloud compute images list --project $IMAGE_PROJECT --no-standard-images --format='value(family)' | sort -u
  Or set IMAGE_FAMILY=\"\" in cloud/config.env to auto-detect."
    printf '%s\n' "$IMAGE_FAMILY"
    return 0
  fi
  fam=$(gcloud compute images list --project "$IMAGE_PROJECT" --no-standard-images \
    --filter="family~'^common-cu[0-9]+' AND NOT family~'arm64|notebooks|container'" \
    --sort-by='~creationTimestamp' --limit=1 --format='value(family)' 2>/dev/null) || fam=""
  if [ -z "$fam" ]; then
    for fam in pytorch-latest-gpu common-gpu; do
      if gcloud compute images describe-from-family "$fam" --project "$IMAGE_PROJECT" --format='value(name)' >/dev/null 2>&1; then
        break
      fi
      fam=""
    done
  fi
  [ -n "$fam" ] || die "could not auto-detect a GPU image in project '$IMAGE_PROJECT'.
  List what exists:  gcloud compute images list --project $IMAGE_PROJECT --no-standard-images --format='value(family)' | sort -u
  Pick a family whose name contains 'cu' (CUDA) and set IMAGE_FAMILY in cloud/config.env."
  printf '%s\n' "$fam"
}

# The quota metric that governs the configured GPU machine (empty if unknown).
gpu_quota_metric() {
  local metric=""
  case "$GPU_MACHINE_TYPE" in
    a2-highgpu-*|a2-megagpu-*) metric="NVIDIA_A100_GPUS" ;;
    a2-ultragpu-*) metric="NVIDIA_A100_80GB_GPUS" ;;
    g2-*) metric="NVIDIA_L4_GPUS" ;;
    a3-*) metric="NVIDIA_H100_GPUS" ;;
    *)
      case "$GPU_ACCELERATOR" in
        *nvidia-tesla-t4*) metric="NVIDIA_T4_GPUS" ;;
        *nvidia-tesla-v100*) metric="NVIDIA_V100_GPUS" ;;
        *nvidia-tesla-p100*) metric="NVIDIA_P100_GPUS" ;;
        *nvidia-l4*) metric="NVIDIA_L4_GPUS" ;;
      esac
      ;;
  esac
  if [ -n "$metric" ] && [ "$PROVISIONING" = "SPOT" ]; then
    metric="PREEMPTIBLE_$metric"
  fi
  printf '%s\n' "$metric"
}

# Reads `gcloud ... describe --format=json` on stdin and prints "<limit> <usage>" for a quota metric.
quota_from_json() {
  (cd "$REPO_DIR" && uv run --quiet python -c '
import json, sys
metric = sys.argv[1]
try:
    quotas = json.load(sys.stdin).get("quotas", [])
except ValueError:
    sys.exit(2)
for q in quotas:
    if q.get("metric") == metric:
        print(q.get("limit", 0), q.get("usage", 0))
        break
else:
    sys.exit(3)
' "$1")
}

# The four stages and what each one means. Sets:
#   VM MACHINE EXP ORCH_STAGE NEEDS_GPU RATE CAP PROV HOURS DISK_GB
stage_vars() {
  case "$1" in
    rehearsal)
      VM="$REHEARSAL_VM"; MACHINE="$CPU_MACHINE_TYPE"; EXP="configs/rehearsal.yaml"; ORCH_STAGE="all"
      NEEDS_GPU=0; RATE="$CPU_USD_PER_HOUR"; CAP="3"; PROV="STANDARD"; HOURS="3"; DISK_GB="$CPU_BOOT_DISK_GB" ;;
    data)
      VM="$REHEARSAL_VM"; MACHINE="$CPU_MACHINE_TYPE"; EXP="$EXPERIMENT"; ORCH_STAGE="data"
      NEEDS_GPU=0; RATE="$CPU_USD_PER_HOUR"; CAP="3"; PROV="STANDARD"; HOURS="4"; DISK_GB="$CPU_BOOT_DISK_GB" ;;
    gpu-check)
      VM="$VM_NAME"; MACHINE="$GPU_MACHINE_TYPE"; EXP="$EXPERIMENT"; ORCH_STAGE="preflight"
      NEEDS_GPU=1; RATE="$USD_PER_HOUR"; CAP="$MAX_USD"; PROV="$PROVISIONING"; HOURS="3"; DISK_GB="$BOOT_DISK_GB" ;;
    full)
      VM="$VM_NAME"; MACHINE="$GPU_MACHINE_TYPE"; EXP="$EXPERIMENT"; ORCH_STAGE="all"
      NEEDS_GPU=1; RATE="$USD_PER_HOUR"; CAP="$MAX_USD"; PROV="$PROVISIONING"; HOURS="$(max_run_hours "$USD_PER_HOUR")"; DISK_GB="$BOOT_DISK_GB" ;;
    *) die "unknown stage '$1' (use rehearsal, data, gpu-check or full)" ;;
  esac
}

# For the read-only scripts: `--stage <name>` anywhere in the arguments, default "full".
stage_from_args() {
  local stage="full"
  while [ "$#" -gt 0 ]; do
    if [ "$1" = "--stage" ]; then
      [ "$#" -ge 2 ] || die "--stage needs a value (rehearsal, data, gpu-check or full)"
      stage="$2"
      shift
    fi
    shift
  done
  printf '%s\n' "$stage"
}

has_flag() {  # has_flag --name "$@"
  local want="$1" a
  shift
  for a in "$@"; do
    [ "$a" = "$want" ] && return 0
  done
  return 1
}
