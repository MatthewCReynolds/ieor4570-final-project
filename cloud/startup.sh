#!/bin/bash
# Google Compute Engine startup script. Runs as root on EVERY boot of the VM
# (first boot, restart after a spot preemption, restart by cloud/launch.sh).
#
# Its whole job: put the pinned code and Python environment on the machine,
# make sure the GPU is usable, then hand over to cloud/supervisor.sh under
# systemd. Everything it does is safe to repeat.
#
# You never run this by hand; cloud/launch.sh attaches it to the VM.

set -uo pipefail
# The MGPT_TEST_* variables exist only so tests/test_cloud_scripts.py can run this script on a laptop
# with stand-ins for curl, gcloud, uv, nvidia-smi and systemd. They are never set on a real VM.
export HOME="${MGPT_TEST_HOME:-/root}"
ROOT="${MGPT_TEST_ROOT:-/opt/mgpt}"
export PATH="${MGPT_TEST_BIN:+$MGPT_TEST_BIN:}$ROOT/bin:/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin"
LOG="${MGPT_TEST_LOG:-/var/log/mgpt-startup.log}"
UV_VERSION="0.12.19"
GPU_WAIT_TRIES="${MGPT_TEST_GPU_TRIES:-120}"   # x 10 s = 20 minutes

mkdir -p "$ROOT"
exec > >(tee -a "$LOG") 2>&1

log() { echo "[mgpt-startup $(date -u +%H:%M:%S)] $*"; }

md() {
  curl -sf --retry 8 --retry-delay 2 --retry-connrefused -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" 2>/dev/null || true
}

retry() {  # retry <attempts> <sleep-seconds> <command...>
  local n=$1 s=$2 i=1
  shift 2
  until "$@"; do
    if [ "$i" -ge "$n" ]; then
      return 1
    fi
    log "  attempt $i/$n failed: $* -- retrying in ${s}s"
    [ -n "${MGPT_TEST_ROOT:-}" ] || sleep "$s"
    i=$((i + 1))
  done
}

# A VM that cannot start the experiment must not sit there billing. Say why
# (in the bucket, where cloud/status.sh and cloud/watch.sh look), then power off.
halt() {
  log "FATAL: $*"
  if [ -n "${MIRROR:-}" ] && [ -n "${EXP_NAME:-}" ]; then
    {
      echo "The VM '$(hostname)' turned itself off during startup at $(date -u +%FT%TZ)."
      echo "Reason: $*"
      echo
      echo "--- last lines of the startup log ---"
      tail -n 60 "$LOG"
    } > "$ROOT/VM_EXIT.txt"
    gcloud storage cp "$ROOT/VM_EXIT.txt" "$MIRROR/experiments/$EXP_NAME/VM_EXIT.txt" || true
    gcloud storage cp "$LOG" "$MIRROR/experiments/$EXP_NAME/vm-logs/mgpt-startup.log" || true
  fi
  log "powering off in 1 minute (cancel with: sudo shutdown -c)"
  shutdown -h +1 || poweroff
  exit 1
}

log "=== boot $(date -u +%FT%TZ) on $(hostname) ==="

BUCKET=$(md mgpt-bucket)
PREFIX=$(md mgpt-prefix)
CODE=$(md mgpt-code)
EXPERIMENT=$(md mgpt-experiment)
EXP_NAME=$(md mgpt-exp-name)
STAGE=$(md mgpt-stage)
NEEDS_GPU=$(md mgpt-needs-gpu)
USD_PER_HOUR=$(md mgpt-usd-per-hour)
MAX_USD=$(md mgpt-max-usd)
KEEP_ALIVE=$(md mgpt-keep-alive)
RETRY_TOKEN=$(md mgpt-retry-token)

if [ -z "$BUCKET" ] || [ -z "$CODE" ] || [ -z "$EXPERIMENT" ] || [ -z "$EXP_NAME" ]; then
  log "this VM has no mgpt metadata (bucket/code/experiment); nothing to do"
  exit 0
fi
MIRROR="gs://$BUCKET/${PREFIX:-mgpt}"
STAGE="${STAGE:-all}"
log "code=$CODE experiment=$EXPERIMENT ($EXP_NAME) stage=$STAGE mirror=$MIRROR needs_gpu=${NEEDS_GPU:-0}"

command -v gcloud >/dev/null 2>&1 || halt "the gcloud CLI is not installed on this image"

# --- 1. code ------------------------------------------------------------------
CODE_DIR="$ROOT/code-$CODE"
if [ ! -f "$CODE_DIR/.extracted" ]; then
  log "fetching code $CODE"
  rm -rf "$CODE_DIR" "$ROOT/code.tgz"
  retry 6 10 gcloud storage cp "$MIRROR/code/$CODE.tar.gz" "$ROOT/code.tgz" \
    || halt "could not download $MIRROR/code/$CODE.tar.gz (bucket permissions? see docs/RUNBOOK.md troubleshooting)"
  mkdir -p "$CODE_DIR"
  tar -xzf "$ROOT/code.tgz" -C "$CODE_DIR" || halt "could not unpack the code archive"
  touch "$CODE_DIR/.extracted"
fi
[ -f "$CODE_DIR/$EXPERIMENT" ] || halt "experiment file $EXPERIMENT is not in the code archive"

# --- 2. Python environment (exactly the versions in uv.lock) --------------------
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv $UV_VERSION"
  # Download first, then run: piping curl straight into sh would hide a failed download (sh happily
  # runs an empty script and reports success).
  install_uv() {
    curl -LsSf -o "$ROOT/uv-install.sh" "https://astral.sh/uv/$UV_VERSION/install.sh" \
      && env UV_INSTALL_DIR="$ROOT/bin" UV_NO_MODIFY_PATH=1 sh "$ROOT/uv-install.sh"
  }
  retry 4 10 install_uv \
    || retry 2 10 sh -c "python3 -m pip install --quiet uv==$UV_VERSION || python3 -m pip install --quiet --break-system-packages uv==$UV_VERSION" \
    || halt "could not install uv"
fi
command -v uv >/dev/null 2>&1 || halt "uv was installed but is not on PATH"
export UV_PYTHON_INSTALL_DIR="$ROOT/python" UV_CACHE_DIR="$ROOT/uv-cache" UV_LINK_MODE=copy
cd "$CODE_DIR" || halt "cannot enter $CODE_DIR"
PY="$CODE_DIR/.venv/bin/python"
if [ ! -f "$CODE_DIR/.env-ready" ]; then
  log "installing the Python environment (first boot with this code: a few minutes)"
  retry 3 30 uv sync --frozen --no-dev || halt "uv sync failed (could not install the Python environment)"
  touch "$CODE_DIR/.env-ready"
fi
"$PY" -c "import torch, mgpt; print('python env ok: torch', torch.__version__)" \
  || halt "the Python environment is broken (cannot import torch / mgpt)"

# --- 3. GPU ---------------------------------------------------------------------
if [ "${NEEDS_GPU:-0}" = "1" ]; then
  log "waiting for the NVIDIA driver"
  gpu_ok=0
  i=0
  while [ "$i" -lt "$GPU_WAIT_TRIES" ]; do  # up to 20 minutes: some images install the driver on first boot
    if nvidia-smi >/dev/null 2>&1; then
      gpu_ok=1
      break
    fi
    if [ "$i" -eq 36 ] && [ -x /opt/deeplearning/install-driver.sh ]; then
      log "driver still missing after 6 minutes; running the image's own installer"
      timeout 900 /opt/deeplearning/install-driver.sh || true
    fi
    [ -n "${MGPT_TEST_ROOT:-}" ] || sleep 10
    i=$((i + 1))
  done
  [ "$gpu_ok" = "1" ] || halt "no working NVIDIA driver after 20 minutes (nvidia-smi fails). Try another IMAGE_FAMILY."
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  "$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('torch sees CUDA:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" \
    || halt "the NVIDIA driver works but PyTorch cannot use the GPU (driver too old for the CUDA 12.6 build?)"
fi

# --- 4. hand over to the supervisor ------------------------------------------------
systemctl reset-failed mgpt.service >/dev/null 2>&1 || true
if systemctl is-active --quiet mgpt.service; then
  log "mgpt.service is already running; leaving it alone"
  exit 0
fi
log "starting the experiment supervisor (systemd unit: mgpt)"
start_supervisor() {  # start_supervisor [extra systemd-run options...]
  systemd-run --unit=mgpt --description="mgpt experiment supervisor" \
    --property=KillMode=control-group --property=KillSignal=SIGTERM --property=TimeoutStopSec=28 \
    "$@" \
    --setenv=HOME="$HOME" --setenv=PATH="$PATH" \
    --setenv=MGPT_ROOT="$ROOT" --setenv=MGPT_CODE_DIR="$CODE_DIR" --setenv=MGPT_CODE_VERSION="$CODE" \
    --setenv=MGPT_MIRROR="$MIRROR" --setenv=MGPT_EXPERIMENT="$EXPERIMENT" --setenv=MGPT_EXP_NAME="$EXP_NAME" \
    --setenv=MGPT_STAGE="$STAGE" --setenv=MGPT_USD_PER_HOUR="${USD_PER_HOUR:-0}" --setenv=MGPT_MAX_USD="${MAX_USD:-0}" \
    --setenv=MGPT_KEEP_ALIVE="${KEEP_ALIVE:-0}" --setenv=MGPT_RETRY_TOKEN="${RETRY_TOKEN:-}" \
    /bin/bash "$CODE_DIR/cloud/supervisor.sh"
}
# Preferred: with three extra safety properties.
#   OOMPolicy=continue      one process killed for memory must not make systemd stop the whole unit
#                           (the supervisor would mistake that for a shutdown and leave the VM idle)
#   Restart=on-failure      if the supervisor itself is killed, start it again; training resumes
#   After=network-online    at shutdown, stop us BEFORE the network, so the last upload can finish
# If this systemd does not accept one of them, fall back to the essential set rather than not start.
if ! start_supervisor --property=OOMPolicy=continue --property=Restart=on-failure --property=RestartSec=30 \
      --property=After=network-online.target; then
  log "systemd-run refused the extended options; starting with the basic set"
  systemctl reset-failed mgpt.service >/dev/null 2>&1 || true
  start_supervisor || halt "could not start the supervisor with systemd-run"
fi
log "startup complete; follow progress with cloud/status.sh from your laptop"
