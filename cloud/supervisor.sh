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

# Log to a file and to the serial console (readable from your laptop even if the bucket is unreachable).
if [ -w /dev/console ]; then
  exec > >(tee -a "$LOG" /dev/console) 2>&1
else
  exec >> "$LOG" 2>&1
fi

log() { echo "[mgpt-supervisor $(date -u +%H:%M:%S)] $*"; }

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
  gcloud storage cp "$ROOT/VM_EXIT.txt" "$MIRROR/experiments/$EXP_NAME/VM_EXIT.txt" || log "WARNING: could not upload VM_EXIT.txt"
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
export MGPT_CODE_VERSION MGPT_USD_PER_HOUR MGPT_MAX_USD MGPT_MIRROR
log "=== supervisor start: experiment=$EXPERIMENT stage=$STAGE code=${MGPT_CODE_VERSION:-?} ==="

crashes=0
while :; do
  run_orchestrator
  rc=$?
  log "orchestrator exited with code $rc"

  if [ "$STOPPING" = "1" ]; then
    log "the machine is stopping; state is saved. The next boot continues automatically."
    exit 0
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
    75)
      log "orchestrator was stopped by a signal that did not reach the supervisor; restarting it"
      sleep "$RETRY_SLEEP"
      ;;
    *)
      crashes=$((crashes + 1))
      if [ "$crashes" -ge "$MAX_CRASHES" ]; then
        leave_note_and_power_off "the orchestrator crashed $crashes times in a row (last exit code $rc); giving up so the VM does not bill for nothing"
      fi
      log "unexpected exit; restart $crashes/$MAX_CRASHES in ${RETRY_SLEEP}s"
      sleep "$RETRY_SLEEP"
      ;;
  esac
done
