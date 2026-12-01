#!/bin/bash
# Delete the VMs so nothing keeps costing money. Your results stay in the bucket.
#
#   cloud/teardown.sh                 delete the GPU VM and the rehearsal VM (asks first)
#   cloud/teardown.sh --network       ALSO delete the NAT gateway and its router (when the project is over)
#   cloud/teardown.sh --purge-bucket  ALSO delete everything under the bucket prefix (asks again, by name)
#
# A stopped VM does not bill for CPU/GPU, but its disk does (a 150 GB disk is
# roughly $15 a month), so run this when you are done. Fetch your results first:
# cloud/fetch_results.sh --with-checkpoints

set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/lib.sh"
load_config
require_gcloud_login

found=""
for vm in "$VM_NAME" "$REHEARSAL_VM"; do
  status=$(instance_status "$vm")
  if [ "$status" = "NOT_FOUND" ]; then
    say "VM $vm: does not exist"
  else
    say "VM $vm: $status"
    found="$found $vm"
  fi
done

if [ -n "$found" ]; then
  say ""
  say "This permanently deletes:$found (including their disks)."
  say "Everything important is in $MIRROR -- but check cloud/status.sh shows your runs as done first."
  printf 'Type delete to continue: '
  read -r answer
  if [ "$answer" = "delete" ]; then
    for vm in $found; do
      run gc compute instances delete "$vm" --zone "$ZONE" --quiet || warn "could not delete $vm"
    done
  else
    say "Nothing deleted."
  fi
fi

if has_flag --network "$@"; then
  say ""
  if gc compute routers describe "$NAT_ROUTER" --region "$REGION" --format='value(name)' >/dev/null 2>&1; then
    say "This deletes the router $NAT_ROUTER and its NAT gateway $NAT_NAME. VMs launched afterwards cannot reach"
    say "the internet until you run cloud/setup.sh again."
    printf 'Type delete to continue: '
    read -r answer
    if [ "$answer" = "delete" ]; then
      run gc compute routers delete "$NAT_ROUTER" --region "$REGION" --quiet || warn "could not delete $NAT_ROUTER"
    else
      say "Router left in place."
    fi
  else
    say "Router $NAT_ROUTER: does not exist"
  fi
fi

if has_flag --purge-bucket "$@"; then
  say ""
  say "PURGE: this deletes ALL data under $MIRROR -- datasets, checkpoints, results, logs. It cannot be undone."
  printf 'Type the bucket name (%s) to confirm: ' "$BUCKET"
  read -r answer
  if [ "$answer" = "$BUCKET" ]; then
    run gc storage rm --recursive "$MIRROR" || warn "could not delete $MIRROR (already empty?)"
  else
    say "Bucket left untouched."
  fi
else
  say ""
  say "The bucket was left alone: $MIRROR"
  say "Storage costs about \$0.02 per GB per month. To see what is there:  gcloud storage du -s $MIRROR --project $PROJECT_ID"
fi
