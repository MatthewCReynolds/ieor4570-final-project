#!/bin/bash
# One-time Google Cloud setup: enable the two APIs, create the bucket, let the
# VM's service account write to it, and give IP-less VMs a way out to the
# internet (Private Google Access + a Cloud NAT gateway). Safe to run as many
# times as you like.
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

say "1/5  Enabling the Compute Engine and Cloud Storage APIs (can take a minute) ..."
run gc services enable compute.googleapis.com storage.googleapis.com \
  || die "could not enable the APIs. The usual cause is that the project has no billing account:
  https://console.cloud.google.com/billing/linkedaccount?project=$PROJECT_ID"

say "2/5  Bucket ..."
if gc storage buckets describe "gs://$BUCKET" --format='value(name)' >/dev/null 2>&1; then
  ok "gs://$BUCKET already exists"
else
  run gc storage buckets create "gs://$BUCKET" --location "$REGION" --uniform-bucket-level-access \
    || die "could not create gs://$BUCKET. Bucket names are global: if someone else already has
  this name, pick another one in cloud/config.env and run this script again."
  ok "created gs://$BUCKET in $REGION"
fi

say "3/5  Letting the VM's service account read and write the bucket ..."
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

# The VMs are created without a public IP address: Columbia's organisation policy
# (constraints/compute.vmExternalIpAccess) forbids them, and they are not needed -- nothing ever
# connects IN to the VM. What it does need is to reach OUT: PyPI and Hugging Face through a NAT
# gateway, and the bucket through Private Google Access (which keeps that traffic off the NAT bill).
say "4/5  Private Google Access on subnet '$SUBNET' in $REGION (VMs reach the bucket without a public IP) ..."
pga=$(private_google_access) || true
case "$pga" in
  True|true) ok "already on" ;;
  False|false)
    run gc compute networks subnets update "$SUBNET" --region "$REGION" --enable-private-ip-google-access \
      || die "could not turn on Private Google Access for subnet '$SUBNET' in $REGION."
    ok "turned on" ;;
  *) die "cannot read subnet '$SUBNET' in $REGION of network '$NETWORK'.
  New projects normally have a network called 'default' with a subnet in every region. If yours does not,
  create one, or set NETWORK / SUBNET in cloud/config.env to one that exists:
    gcloud compute networks subnets list --project $PROJECT_ID --filter='region:$REGION'" ;;
esac

say "5/5  NAT gateway '$NAT_NAME' (VMs reach PyPI and Hugging Face without a public IP) ..."
if gc compute routers describe "$NAT_ROUTER" --region "$REGION" --format='value(name)' >/dev/null 2>&1; then
  ok "router $NAT_ROUTER already exists"
else
  run gc compute routers create "$NAT_ROUTER" --network "$NETWORK" --region "$REGION" \
    || die "could not create the router $NAT_ROUTER in $REGION."
  ok "created router $NAT_ROUTER"
fi
if nat_exists; then
  ok "NAT gateway $NAT_NAME already exists"
else
  # 2048 ports per VM: uv and the dataset download open many connections at once, and the default (64)
  # would make some of them wait or fail.
  run gc compute routers nats create "$NAT_NAME" --router "$NAT_ROUTER" --region "$REGION" \
      --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges --min-ports-per-vm 2048 \
    || die "could not create the NAT gateway $NAT_NAME. If the message mentions an organisation policy,
  your organisation forbids it as well, and the VMs cannot download anything: ask its administrators."
  ok "created NAT gateway $NAT_NAME"
fi

say ""
say "Setup complete. Next:  cloud/doctor.sh"
