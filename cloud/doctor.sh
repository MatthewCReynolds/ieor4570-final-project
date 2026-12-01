#!/bin/bash
# Checks everything a launch depends on, and changes nothing. Run it before
# every launch; it is free. Each line is OK, WARN (read it) or FAIL (fix it).
#
#   cloud/doctor.sh

set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/lib.sh"

FAILS=0
fail() { bad "$1"; [ -n "${2:-}" ] && printf '         -> %s\n' "$2"; FAILS=$((FAILS + 1)); }
note() { warn "$1"; [ -n "${2:-}" ] && printf '         -> %s\n' "$2"; return 0; }

say "Local tools"
for tool in gcloud git uv; do
  if command -v "$tool" >/dev/null 2>&1; then ok "$tool is installed"; else fail "$tool is not installed"; fi
done
[ "$FAILS" = "0" ] || { say ""; say "Install the missing tools first."; exit 1; }

load_config
ok "cloud/config.env is filled in (project $PROJECT_ID, bucket $BUCKET, $GPU_MACHINE_TYPE $PROVISIONING in $ZONE)"

say ""
say "This repository"
top=$(cd "$REPO_DIR" && git rev-parse --show-toplevel 2>/dev/null || true)
if [ "$top" != "$(cd "$REPO_DIR" && pwd -P)" ]; then
  fail "this folder is not its own git repository" "run 'git init' here; launch.sh ships exactly what is committed"
elif [ -n "$(cd "$REPO_DIR" && git status --porcelain)" ]; then
  note "there are uncommitted changes" "launch.sh ships the last COMMIT; commit first or your edits will not be on the VM"
else
  ok "git tree is clean at $(cd "$REPO_DIR" && git rev-parse --short=12 HEAD)"
fi
if (cd "$REPO_DIR" && uv lock --check >/dev/null 2>&1); then
  ok "uv.lock matches pyproject.toml"
else
  fail "uv.lock is out of date" "run 'uv lock' and commit the result"
fi
for exp in "$EXPERIMENT" configs/rehearsal.yaml; do
  if name=$(experiment_name "$exp" 2>&1); then ok "$exp is valid (experiment '$name')"; else fail "$exp does not load: $name"; fi
done

say ""
say "Google Cloud account"
if ! gcloud auth print-access-token >/dev/null 2>&1; then
  fail "gcloud is not logged in (or the login expired)" "run: gcloud auth login"
  say ""
  say "Cannot check the cloud side without a login. $FAILS problem(s) so far."
  exit 1
fi
ok "logged in as $(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null | head -1)"

state=$(gcloud projects describe "$PROJECT_ID" --format='value(lifecycleState)' 2>/dev/null || true)
if [ "$state" = "ACTIVE" ]; then
  ok "project $PROJECT_ID is active"
else
  fail "project '$PROJECT_ID' is ${state:-not accessible}" "check the id with 'gcloud projects list'; a project pending deletion cannot be used"
fi

billing=$(gcloud billing projects describe "$PROJECT_ID" --format='value(billingEnabled)' 2>/dev/null || true)
case "$billing" in
  True|true) ok "billing is enabled" ;;
  False|false) fail "billing is NOT enabled on this project" "link your credits: https://console.cloud.google.com/billing/linkedaccount?project=$PROJECT_ID" ;;
  *) note "could not read the billing status" "confirm at https://console.cloud.google.com/billing/linkedaccount?project=$PROJECT_ID" ;;
esac

enabled=$(gc services list --enabled --format='value(config.name)' 2>/dev/null || true)
for api in compute.googleapis.com storage.googleapis.com; do
  if printf '%s\n' "$enabled" | grep -qx "$api"; then ok "API enabled: $api"; else fail "API not enabled: $api" "run cloud/setup.sh"; fi
done

say ""
say "Bucket"
loc=$(gc storage buckets describe "gs://$BUCKET" --format='value(location)' 2>/dev/null || true)
if [ -n "$loc" ]; then
  ok "gs://$BUCKET exists (location $loc)"
  probe="$MIRROR/_doctor/probe-$$.txt"
  tmp=$(mktemp)
  echo "doctor $(date -u +%FT%TZ)" > "$tmp"
  if gc storage cp "$tmp" "$probe" >/dev/null 2>&1 && gc storage cat "$probe" >/dev/null 2>&1 && gc storage rm "$probe" >/dev/null 2>&1; then
    ok "you can write, read and delete under $MIRROR"
  else
    fail "cannot write to $MIRROR with your account" "check you own the bucket, or pick another BUCKET name and run cloud/setup.sh"
  fi
  rm -f "$tmp"
else
  fail "bucket gs://$BUCKET does not exist (or is not yours)" "run cloud/setup.sh"
fi

say ""
say "Network (the VMs have no public IP)"
pga=$(private_google_access) || true
case "$pga" in
  True|true) ok "Private Google Access is on for subnet $SUBNET in $REGION" ;;
  False|false) fail "Private Google Access is off for subnet $SUBNET in $REGION: the VMs could not reach the bucket" "run cloud/setup.sh" ;;
  *) fail "cannot read subnet $SUBNET in $REGION (network $NETWORK)" "run cloud/setup.sh; it explains what to do if the subnet does not exist" ;;
esac
if nat_exists; then
  ok "NAT gateway $NAT_NAME on router $NAT_ROUTER: the VMs can reach PyPI and Hugging Face"
else
  fail "no NAT gateway $NAT_NAME on router $NAT_ROUTER in $REGION: the VMs could not download anything" "run cloud/setup.sh"
fi

say ""
say "GPU machine"
if gc compute machine-types describe "$GPU_MACHINE_TYPE" --zone "$ZONE" --format='value(name)' >/dev/null 2>&1; then
  ok "$GPU_MACHINE_TYPE is offered in $ZONE"
else
  fail "$GPU_MACHINE_TYPE is not offered in $ZONE" "pick a zone that has it: gcloud compute machine-types list --filter='name=$GPU_MACHINE_TYPE' --format='value(zone)'"
fi

all=$(gc compute project-info describe --format=json 2>/dev/null | quota_from_json GPUS_ALL_REGIONS 2>/dev/null || true)
limit=${all%% *}
case "$limit" in
  "") note "could not read the GPUS_ALL_REGIONS quota" "check it in the console: IAM & Admin -> Quotas" ;;
  0|0.0) fail "GPU quota 'GPUS_ALL_REGIONS' is 0: this project may not create any GPU yet" "request an increase to 1 (docs/RUNBOOK.md, step 4). It can take days -- do it now." ;;
  *) ok "global GPU quota GPUS_ALL_REGIONS = $limit" ;;
esac

metric=$(gpu_quota_metric)
if [ -n "$metric" ]; then
  regional=$(gc compute regions describe "$REGION" --format=json 2>/dev/null | quota_from_json "$metric" 2>/dev/null || true)
  limit=${regional%% *}
  case "$limit" in
    "") note "could not read the $metric quota for $REGION" "check it in the console: IAM & Admin -> Quotas, filter '$metric'" ;;
    0|0.0) fail "quota '$metric' in $REGION is 0" "request 1 (docs/RUNBOOK.md, step 4), or switch PROVISIONING / GPU_MACHINE_TYPE to one you have quota for" ;;
    *) ok "regional quota $metric in $REGION = $limit" ;;
  esac
else
  note "do not know which quota governs $GPU_MACHINE_TYPE" "check IAM & Admin -> Quotas for your GPU type in $REGION"
fi

ssd=$(gc compute regions describe "$REGION" --format=json 2>/dev/null | quota_from_json SSD_TOTAL_GB 2>/dev/null || true)
if [ -n "$ssd" ]; then
  free=$(printf '%s\n' "$ssd" | awk '{ printf "%d", $1 - $2 }')
  need=$(awk -v a="$BOOT_DISK_GB" -v b="$CPU_BOOT_DISK_GB" 'BEGIN { printf "%d", a + b }')
  if [ "$free" -lt "$need" ]; then
    note "only $free GB of SSD disk quota is free in $REGION; the GPU VM and the CPU VM together need $need GB" \
      "delete the CPU VM (cloud/teardown.sh) before creating the GPU VM, or lower BOOT_DISK_GB / CPU_BOOT_DISK_GB"
  else
    ok "disk quota: $free GB of SSD free in $REGION ($need GB needed for both VMs)"
  fi
fi

if fam=$(resolve_image_family 2>&1); then
  ok "VM image: $fam (from $IMAGE_PROJECT)"
else
  fail "no usable VM image" "$fam"
fi

say ""
say "Budget settings"
if [ "$USD_PER_HOUR" = "0" ] || [ "$MAX_USD" = "0" ]; then
  note "USD_PER_HOUR or MAX_USD is 0: the spending guard is OFF" "set both in cloud/config.env"
else
  hours=$(awk -v m="$MAX_USD" -v r="$USD_PER_HOUR" 'BEGIN { printf "%.1f", m / r }')
  ok "spending guard: \$$MAX_USD at \$$USD_PER_HOUR/h = $hours machine-hours; hard per-boot cutoff $(max_run_hours "$USD_PER_HOUR")h"
  say "         (confirm \$$USD_PER_HOUR/h is the current $PROVISIONING price of $GPU_MACHINE_TYPE in $REGION -- RUNBOOK step 5)"
fi

say ""
if [ "$FAILS" = "0" ]; then
  say "All checks passed. You can launch."
  exit 0
fi
say "$FAILS check(s) FAILED. Fix them (each line says how) and run cloud/doctor.sh again."
exit 1
