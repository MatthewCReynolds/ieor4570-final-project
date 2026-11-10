#!/bin/bash
# Runs ON THE VM as the systemd unit "mgpt" (started by cloud/startup.sh on every boot).
#
# It runs the orchestrator and then decides what the machine should do:
#
#   experiment finished / budget reached / preflight failed  -> leave a note in the bucket, power off
#   orchestrator crashed                                     -> try again a few times, then note + power off
#   the VM is being stopped or preempted (SIGTERM)           -> just exit; training already saved its state,
#                                                               and the next boot continues from there
#
# The note is experiments/<name>/VM_EXIT.txt. It means "this VM turned itself
# off on purpose": cloud/watch.sh sees it and does not restart the VM.

set -uo pipefail

ROOT="${MGPT_ROOT:?}"
CODE_DIR="${MGPT_CODE_DIR:?}"
MIRROR="${MGPT_MIRROR:?}"
EXPERIMENT="${MGPT_EXPERIMENT:?}"
EXP_NAME="${MGPT_EXP_NAME:?}"
STAGE="${MGPT_STAGE:-all}"
LOG="${MGPT_SUPERVISOR_LOG:-/var/log/mgpt-supervisor.log}"
PY="$CODE_DIR/.venv/bin/python"
MAX_CRASHES=4
RETRY_SLEEP="${MGPT_SUPERVISOR_RETRY_SLEEP:-30}"

# Everything (ours and the orchestrator's output) goes to the log file. Our own few lines also go to the
# serial console, which you can read from your laptop even when the bucket is unreachable. Deliberately no
# `tee` pipe here: at shutdown every process gets SIGTERM at once, and a pipe whose reader has just died
# would hit the writers with SIGPIPE in the very seconds they need to save a checkpoint.
exec >> "$LOG" 2>&1
trap '' PIPE

log() {
  local line
  line="[mgpt-supervisor $(date -u +%H:%M:%S)] $*"
  echo "$line"
  if [ -w /dev/console ]; then
    echo "$line" > /dev/console 2>/dev/null || true
  fi
}

STOPPING=0
CHILD=""
on_term() {
  STOPPING=1
  log "stop signal received; waiting for training to save its state"
  if [ -n "$CHILD" ]; then
    kill -TERM "$CHILD" 2>/dev/null || true
  fi
}
trap on_term TERM INT

run_orchestrator() {
  # MGPT_RETRY_TOKEN (set by `RETRY_FAILED=1 cloud/launch.sh ...`) reaches the orchestrator through the environment.
  "$PY" -m mgpt.orchestrate --experiment "$EXPERIMENT" --work-dir "$ROOT/work" --mirror "$MIRROR" --stage "$STAGE" &
  CHILD=$!
  local rc=0
  while :; do
    wait "$CHILD"
    rc=$?
    # `wait` also returns when a trapped signal arrives; only stop waiting once the child is really gone.
    if ! kill -0 "$CHILD" 2>/dev/null; then
      break
    fi
  done
  CHILD=""
  return "$rc"
}

leave_note_and_power_off() {
  local reason="$1"
  log "$reason"
  {
    echo "The VM '$(hostname)' turned itself off on purpose at $(date -u +%FT%TZ)."
    echo "Stage: $STAGE"
    echo "Reason: $reason"
  } > "$ROOT/VM_EXIT.txt"
  # Without this note the watcher would restart a VM that is done, so it is worth a few tries.
  local attempt
  for attempt in 1 2 3; do
    if gcloud storage cp "$ROOT/VM_EXIT.txt" "$MIRROR/experiments/$EXP_NAME/VM_EXIT.txt"; then
      break
    fi
    log "WARNING: could not upload VM_EXIT.txt (attempt $attempt/3)"
    sleep 5
  done
  gcloud storage cp /var/log/mgpt-startup.log "$LOG" "$MIRROR/experiments/$EXP_NAME/vm-logs/" || true
  if [ "${MGPT_KEEP_ALIVE:-0}" = "1" ]; then
    log "keep-alive is set: NOT powering off. This VM is still billing -- stop it yourself when done."
    exit 0
  fi
  log "powering off"
  shutdown -h now || poweroff
  exit 0
}

cd "$CODE_DIR" || { echo "cannot enter $CODE_DIR"; exit 1; }
export MGPT_CODE_VERSION MGPT_USD_PER_HOUR MGPT_MAX_USD MGPT_MIRROR MGPT_RETRY_TOKEN
log "=== supervisor start: experiment=$EXPERIMENT stage=$STAGE code=${MGPT_CODE_VERSION:-?} ==="

# Sleep that a stop signal can interrupt (a plain `sleep` would hold the trap until it finished).
pause() {
  sleep "$1" &
  wait $! 2>/dev/null || true
}

stopped() {
  if [ "$(systemctl is-system-running 2>/dev/null)" = "stopping" ]; then
    log "the machine is shutting down; state is saved. The next boot continues automatically."
  else
    log "stopped by a signal while the machine is NOT shutting down (someone ran 'systemctl stop mgpt'?)."
    log "Training state is saved. THIS VM IS STILL RUNNING AND BILLING: stop it, or reboot it to continue."
  fi
  exit 0
}

crashes=0
while :; do
  if [ "$STOPPING" = "1" ]; then
    stopped  # a stop arrived between two attempts: do not start anything new
  fi
  run_orchestrator
  rc=$?
  log "orchestrator exited with code $rc"

  if [ "$STOPPING" = "1" ]; then
    stopped
  fi

  case "$rc" in
    0)
      if [ "$STAGE" = "all" ]; then
        leave_note_and_power_off "experiment complete: every run finished"
      else
        leave_note_and_power_off "stage '$STAGE' finished successfully"
      fi
      ;;
    10) leave_note_and_power_off "experiment finished, but at least one run failed (see summary.md and orchestrator.log)" ;;
    20) leave_note_and_power_off "stopped by the spending guard: the estimated cost reached MAX_USD. Progress is saved; raise MAX_USD and launch again to continue." ;;
    2) leave_note_and_power_off "preflight or configuration check failed: nothing was trained (see orchestrator.log for the FAIL lines)" ;;
    30) leave_note_and_power_off "gave up: several sessions in a row ended without any progress (see orchestrator.log). Launching again starts the count afresh." ;;
    75)
      log "orchestrator was stopped by a signal that did not reach the supervisor; restarting it"
      pause "$RETRY_SLEEP"
      ;;
    *)
      crashes=$((crashes + 1))
      if [ "$crashes" -ge "$MAX_CRASHES" ]; then
        tail -n 6 "$LOG" | grep -v 'mgpt-supervisor' | while IFS= read -r line; do log "  | $line"; done
        leave_note_and_power_off "the orchestrator failed $crashes times in a row (last exit code $rc); giving up so the VM does not bill for nothing. See orchestrator.log, or cloud/status.sh --serial if the bucket is unreachable."
      fi
      log "unexpected exit; restart $crashes/$MAX_CRASHES in ${RETRY_SLEEP}s. Its last lines were:"
      # Also to the serial console: if the bucket is the thing that is broken, this is the only place
      # the reason can be read from outside the VM (cloud/status.sh --serial).
      tail -n 6 "$LOG" | grep -v 'mgpt-supervisor' | while IFS= read -r line; do log "  | $line"; done
      pause "$RETRY_SLEEP"
      ;;
  esac
done
