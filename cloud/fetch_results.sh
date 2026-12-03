#!/bin/bash
# Copy an experiment's results from the bucket to this laptop and rebuild the report.
#
#   cloud/fetch_results.sh                      the real experiment -> results/experiments/<name>/
#   cloud/fetch_results.sh --stage rehearsal    the rehearsal
#   cloud/fetch_results.sh --with-checkpoints   also download the final model checkpoints (~1.5 GB per run),
#                                               checked against the bucket's checksums and ready to load locally
#
# Read-only on the cloud side. Can be run while training is still going
# (you get whatever has been mirrored so far) and re-run later.

set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/lib.sh"
load_config
require_gcloud_login
stage_vars "$(stage_from_args "$@")"
EXP_NAME=$(experiment_name "$EXP") || exit 1
SRC="$MIRROR/experiments/$EXP_NAME"
RESULTS_DIR="${RESULTS_DIR:-$REPO_DIR/results}"
DEST="$RESULTS_DIR/experiments/$EXP_NAME"

object_exists "$SRC/experiment_state.json" \
  || die "nothing found at $SRC yet (has the experiment started? see cloud/status.sh$([ "$VM" = "$REHEARSAL_VM" ] && printf ' --stage %s' "$(stage_from_args "$@")"))"

mkdir -p "$DEST"
if has_flag --with-checkpoints "$@"; then
  run gc storage rsync --recursive "$SRC" "$DEST"
  # The bucket records checksums in each INDEX.json, not in the sidecar files the loader requires: check
  # every copied checkpoint against its index and write the sidecar, so mgpt.position_loss can load it here.
  (cd "$REPO_DIR" && uv run --quiet python -m mgpt.mirror --adopt-checkpoints "$DEST"/runs/*/checkpoints) \
    || die "some downloaded checkpoints do not match the bucket's checksums (listed above). Run this again to re-fetch."
else
  run gc storage rsync --recursive --exclude '.*\.pt$' "$SRC" "$DEST"
fi

say ""
(cd "$REPO_DIR" && uv run --quiet python -m mgpt.report --experiment "$EXP" --work-dir "$RESULTS_DIR" >/dev/null) \
  || warn "could not rebuild the report locally (the downloaded files are still there)"
say "Results are in:  $DEST/"
say "  summary.md                the results table"
say "  val_loss_vs_tokens.png    learning curves"
say "  runs/<run>/               per-run metrics.jsonl, train.log, result.json, samples.txt"
say ""
if [ -f "$DEST/summary.md" ]; then
  sed -n '1,22p' "$DEST/summary.md"
fi
