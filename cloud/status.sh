#!/bin/bash
# Where is the experiment right now? Read-only; run it as often as you like.
#
#   cloud/status.sh                       the real experiment (stages gpu-check / full)
#   cloud/status.sh --stage rehearsal     the rehearsal
#   cloud/status.sh --logs                also show the end of the orchestrator's log
#   cloud/status.sh --serial              also show the end of the VM's boot console (when it never got as far as training)

set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/lib.sh"
load_config
require_gcloud_login
stage_vars "$(stage_from_args "$@")"
EXP_NAME=$(experiment_name "$EXP") || exit 1
KEY="$MIRROR/experiments/$EXP_NAME"

STATUS=$(instance_status "$VM")
case "$STATUS" in
  RUNNING) say "VM $VM: RUNNING (billing about \$$RATE/hour)" ;;
  TERMINATED) say "VM $VM: stopped (not billing for compute; its disk still costs a little until teardown)" ;;
  NOT_FOUND) say "VM $VM: does not exist" ;;
  *) say "VM $VM: $STATUS" ;;
esac
say ""

(cd "$REPO_DIR" && uv run --quiet python -m mgpt.status --experiment "$EXP" --mirror "$MIRROR") \
  || say "(could not read the experiment status from $MIRROR)"

if note=$(gc storage cat "$KEY/VM_EXIT.txt" 2>/dev/null); then
  say ""
  say "Note left by the VM:"
  printf '%s\n' "$note" | sed 's/^/  | /'
fi

if has_flag --logs "$@"; then
  say ""
  say "--- end of orchestrator.log ---"
  gc storage cat "$KEY/orchestrator.log" 2>/dev/null | tail -n 60 || say "(no orchestrator log in the bucket yet)"
fi

if has_flag --serial "$@"; then
  say ""
  say "--- end of the VM serial console ---"
  if [ "$STATUS" = "NOT_FOUND" ]; then
    say "(no VM)"
  else
    gc compute instances get-serial-port-output "$VM" --zone "$ZONE" 2>/dev/null | grep -E 'mgpt|startup-script' | tail -n 80 \
      || say "(no console output available)"
  fi
fi
