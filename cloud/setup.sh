#!/bin/bash
# One-time Google Cloud setup: enable the two APIs, create the bucket, and let
# the VM's service account write to it. Safe to run as many times as you like.
#
#   cloud/setup.sh

set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/lib.sh"
load_config
require_gcloud_login

say "Project: $PROJECT_ID    Bucket: gs://$BUCKET    Region: $REGION"
say ""

state=$(gcloud projects describe "$PROJECT_ID" --format='value(lifecycleState)' 2>&1) \
  || die "cannot access project '$PROJECT_ID': $state
  Check the id (gcloud projects list) and that you are logged in with the right account."
[ "$state" = "ACTIVE" ] || die "project '$PROJECT_ID' is in state '$state' (not ACTIVE). Use a different project."

say "1/3  Enabling the Compute Engine and Cloud Storage APIs (can take a minute) ..."
run gc services enable compute.googleapis.com storage.googleapis.com \
  || die "could not enable the APIs. The usual cause is that the project has no billing account:
  https://console.cloud.google.com/billing/linkedaccount?project=$PROJECT_ID"

say "2/3  Bucket ..."
if gc storage buckets describe "gs://$BUCKET" --format='value(name)' >/dev/null 2>&1; then
  ok "gs://$BUCKET already exists"
else
  run gc storage buckets create "gs://$BUCKET" --location "$REGION" --uniform-bucket-level-access \
    || die "could not create gs://$BUCKET. Bucket names are global: if someone else already has
  this name, pick another one in cloud/config.env and run this script again."
  ok "created gs://$BUCKET in $REGION"
fi

say "3/3  Letting the VM's service account read and write the bucket ..."
number=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
sa="$number-compute@developer.gserviceaccount.com"
granted=0
for attempt in 1 2 3 4 5 6; do
  if run gc storage buckets add-iam-policy-binding "gs://$BUCKET" \
      --member "serviceAccount:$sa" --role roles/storage.objectAdmin >/dev/null; then
    granted=1
    break
  fi
  say "     (the service account may still be being created; retrying in 15s, attempt $attempt/6)"
  sleep 15
done
[ "$granted" = "1" ] || die "could not grant $sa access to the bucket."
ok "$sa can write to gs://$BUCKET"

say ""
say "Setup complete. Next:  cloud/doctor.sh"
