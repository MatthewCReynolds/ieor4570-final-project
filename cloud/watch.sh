#!/bin/bash
# Babysit a launched stage from your laptop until it is done.
#
#   cloud/watch.sh                     the real experiment
#   cloud/watch.sh --stage rehearsal   the rehearsal
#
# Every couple of minutes it checks the VM. If the VM was stopped by something
# other than itself -- a spot preemption, a host failure -- it starts it again,
# and training resumes from the last checkpoint. It stops watching when the VM
# leaves its "I turned myself off on purpose" note (experiment finished, budget
# reached, or a failure that restarting cannot fix).
#
# Safe to interrupt (Ctrl-C) and start again at any time: it holds no state
# that matters. While it is NOT running, a preempted VM simply stays off (and
# costs nothing but its disk) until you start the watcher again.
#
# It is also an independent spending brake: if the VM has been observed running
# for longer than the whole budget allows, it stops the VM and exits.

set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/lib.sh"
load_config
require_gcloud_login
stage_vars "$(stage_from_args "$@")"
EXP_NAME=$(experiment_name "$EXP") || exit 1
KEY="$MIRROR/experiments/$EXP_NAME"

INTERVAL="${WATCH_INTERVAL:-120}"
MAX_RESTARTS="${MAX_RESTARTS:-40}"
# Total running time this watcher will tolerate: the budget's worth of hours plus 25%.
MAX_SECONDS=$(awk -v m="$CAP" -v r="$RATE" 'BEGIN { if (m <= 0 || r <= 0) { print 0; exit } printf "%d", m / r * 1.25 * 3600 }')

stamp() { date '+%H:%M:%S'; }
show_status() {
  (cd "$REPO_DIR" && uv run --quiet python -m mgpt.status --experiment "$EXP" --mirror "$MIRROR" 2>/dev/null) | sed 's/^/    /' || true
}

say "Watching VM '$VM' / experiment '$EXP_NAME'. Checking every ${INTERVAL}s. Ctrl-C to stop watching (the VM is not affected)."
restarts=0
running_seconds=0
polls=0
failures=0
while :; do
  # 1. Did the VM finish on purpose? Only "the note is definitely not there" lets us go on to restart
  #    anything; if the bucket cannot be read right now, skip this round rather than guess.
  if note=$(gc storage cat "$KEY/VM_EXIT.txt" 2>&1); then
    have_note=1
  elif printf '%s' "$note" | grep -qi 'matched no objects\|No URLs matched'; then
    have_note=0
  else
    failures=$((failures + 1))
    say "[$(stamp)] could not read the bucket ($failures in a row); will try again. (${note%%$'\n'*})"
    [ "$failures" -lt 30 ] || die "the bucket has been unreadable for 30 checks in a row. Check your network / login (gcloud auth login), then start the watcher again."
    sleep "$INTERVAL"
    continue
  fi
  if [ "$have_note" = "1" ]; then
    say ""
    say "[$(stamp)] The VM has turned itself off on purpose:"
    printf '%s\n' "$note" | sed 's/^/  | /'
    say ""
    show_status
    say ""
    say "Done watching. Next: cloud/fetch_results.sh$([ "$VM" = "$REHEARSAL_VM" ] && printf ' --stage %s' "$(stage_from_args "$@")")"
    exit 0
  fi

  # 2. What is the VM doing?
  if ! status=$(gc compute instances describe "$VM" --zone "$ZONE" --format='value(status)' 2>&1); then
    if printf '%s' "$status" | grep -qi 'was not found\|not found'; then
      die "VM '$VM' does not exist. Launch it with cloud/launch.sh."
    fi
    failures=$((failures + 1))
    say "[$(stamp)] could not reach Google Cloud ($failures in a row); will try again. (${status%%$'\n'*})"
    [ "$failures" -lt 30 ] || die "Google Cloud has been unreachable for 30 checks in a row. Check your network / login, then start the watcher again."
    sleep "$INTERVAL"
    continue
  fi
  failures=0

  case "$status" in
    RUNNING)
      running_seconds=$((running_seconds + INTERVAL))
      if [ "$MAX_SECONDS" -gt 0 ] && [ "$running_seconds" -gt "$MAX_SECONDS" ]; then
        say "[$(stamp)] SPENDING BRAKE: the VM has been running for $((running_seconds / 3600))h while watched, more than the budget allows."
        say "            Stopping it now. Progress is saved; investigate with cloud/status.sh --logs before launching again."
        run gc compute instances stop "$VM" --zone "$ZONE" || true
        exit 2
      fi
      say "[$(stamp)] VM is running"
      ;;
    TERMINATED)
      # Only restarts that actually happened count towards the limit. Failing to start (no spare
      # capacity) costs nothing, so that is retried for as long as the watcher runs.
      if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
        die "the VM has been restarted $MAX_RESTARTS times and is stopped again. Something is wrong:
  look at  cloud/status.sh --logs --serial  before launching again."
      fi
      say "[$(stamp)] VM is stopped but left no note: preempted or interrupted. Restarting it (restart $((restarts + 1)) of at most $MAX_RESTARTS) ..."
      if run gc compute instances start "$VM" --zone "$ZONE" >/dev/null 2>&1; then
        restarts=$((restarts + 1))
        say "[$(stamp)] restarted; training resumes from the last checkpoint in a few minutes"
      else
        say "[$(stamp)] could not start it (usually no spare capacity in $ZONE right now); will retry in ${INTERVAL}s"
      fi
      ;;
    *)
      say "[$(stamp)] VM is $status"
      ;;
  esac

  polls=$((polls + 1))
  if [ $((polls % 5)) -eq 1 ]; then
    show_status
  fi
  sleep "$INTERVAL"
done
