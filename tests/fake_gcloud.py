#!/usr/bin/env python3
"""A stand-in for the `gcloud` CLI, for tests.

Storage: gs://bucket/key is stored as $FAKE_GCLOUD_ROOT/bucket/key, and missing
objects are reported with the same wording the real CLI uses.

Compute: VMs are JSON files in $FAKE_GCLOUD_ROOT/.instances/. `create` and
`start` set the status to RUNNING, `stop` to TERMINATED.

Failure injection (environment variables, read on every call):

    FAKE_GCLOUD_FAIL_FIRST=N      the first N calls fail with a 503-style error
    FAKE_GCLOUD_FAIL_MATCH=text   any call whose arguments contain `text` fails
    FAKE_GCLOUD_SLEEP=seconds     sleep before doing anything (to trigger timeouts)
    FAKE_GCLOUD_CORRUPT_MATCH=t   uploads whose destination contains `t` are stored corrupted
    FAKE_GCLOUD_NO_AUTH=1         behave as if nobody is logged in
    FAKE_PROJECT_STATE=...        lifecycle state reported for the project (default ACTIVE)
    FAKE_BILLING=True|False       billing status (default True)
    FAKE_GPU_QUOTA=n              GPUS_ALL_REGIONS and the regional GPU quotas (default 1)
    FAKE_IMAGE_FAMILY=name        what image auto-detection finds (default a plausible family; empty = none)
    FAKE_CREATE_ERROR=text        `compute instances create` fails with this message
    FAKE_START_ERROR=text         `compute instances start` fails with this message
    FAKE_START_NOOP=1             `start` succeeds but the VM is still TERMINATED afterwards
    FAKE_SSD_QUOTA=n              regional SSD_TOTAL_GB quota (default 500)
    FAKE_NO_SUBNET=1              `compute networks subnets ...` reports the subnet as missing
    FAKE_EXTERNAL_IP_POLICY=1     creating a VM WITH a public IP fails, as under constraints/compute.vmExternalIpAccess

Network: routers, NAT gateways and Private Google Access are files in $FAKE_GCLOUD_ROOT/.network/
(nothing exists until created).

Every call is appended to $FAKE_GCLOUD_ROOT/.calls.log (one line, arguments separated by spaces).
"""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["FAKE_GCLOUD_ROOT"])
INSTANCES = ROOT / ".instances"
NETWORK = ROOT / ".network"
BOOL_FLAGS = {"--quiet", "--recursive", "--no-standard-images", "--enabled", "--uniform-bucket-level-access",
              "--no-restart-on-failure", "--long", "--no-address", "--enable-private-ip-google-access",
              "--auto-allocate-nat-external-ips", "--nat-all-subnet-ip-ranges"}


def to_path(url: str) -> Path:
    assert url.startswith("gs://"), url
    return ROOT / url[len("gs://"):]


def fail(cmd: str, message: str, code: int = 1):
    sys.stderr.write(f"ERROR: (gcloud.{cmd}) {message}\n")
    sys.exit(code)


def parse(argv: list[str]) -> tuple[list[str], dict]:
    """Split into positionals and flags, accepting both `--flag value` and `--flag=value`."""
    pos, flags = [], {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            if "=" in a:
                k, v = a.split("=", 1)
                flags[k] = v
            elif a in BOOL_FLAGS or i + 1 >= len(argv):
                flags[a] = True
            else:
                flags[a] = argv[i + 1]
                i += 1
        else:
            pos.append(a)
        i += 1
    return pos, flags


def storage(pos: list[str], flags: dict) -> None:
    cmd, args = pos[0], pos[1:]
    if cmd == "buckets":
        sub, url = args[0], args[1]
        path = to_path(url)
        if sub == "describe":
            if not path.is_dir():
                fail("storage.buckets.describe", f"{url} not found: 404.")
            print("US-CENTRAL1" if "location" in str(flags.get("--format", "")) else url[len("gs://"):])
        elif sub == "create":
            if path.exists():
                fail("storage.buckets.create", "HTTPError 409: Your previous request to create the named bucket succeeded and you already own it.")
            path.mkdir(parents=True)
        elif sub == "add-iam-policy-binding":
            if not path.is_dir():
                fail("storage.buckets.add-iam-policy-binding", f"{url} not found: 404.")
        else:
            fail("storage.buckets", f"unsupported: {sub}", 2)
        return
    full = f"storage.{cmd}"
    if cmd == "cp":
        *sources, dest = args
        if dest.startswith("gs://"):
            for src in sources:
                if not Path(src).is_file():
                    fail(full, f"The following URLs matched no objects or files:\n{src}")
                target = to_path(dest + Path(src).name) if dest.endswith("/") else to_path(dest)
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + f".up{os.getpid()}")
                shutil.copyfile(src, tmp)
                corrupt = os.environ.get("FAKE_GCLOUD_CORRUPT_MATCH")
                if corrupt and corrupt in str(target):
                    data = bytearray(tmp.read_bytes())
                    data[len(data) // 2] ^= 0xFF
                    tmp.write_bytes(bytes(data))
                os.replace(tmp, target)
        else:
            (src,) = sources
            path = to_path(src)
            if not path.is_file():
                fail(full, f"The following URLs matched no objects or files:\n{src}")
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    elif cmd == "cat":
        path = to_path(args[0])
        if not path.is_file():
            fail(full, f"The following URLs matched no objects or files:\n{args[0]}")
        sys.stdout.write(path.read_text())
    elif cmd == "ls":
        path = to_path(args[0])
        if path.is_file():
            print(args[0])
        elif path.is_dir() and any(path.iterdir()):
            for child in sorted(path.iterdir()):
                print(args[0].rstrip("/") + "/" + child.name + ("/" if child.is_dir() else ""))
        else:
            fail(full, "One or more URLs matched no objects.")
    elif cmd == "rm":
        path = to_path(args[0])
        if flags.get("--recursive") and path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
        else:
            fail(full, f"The following URLs matched no objects or files:\n{args[0]}")
    elif cmd == "rsync":
        src, dest = to_path(args[0]), Path(args[1])
        if not src.is_dir():
            fail(full, f"The following URLs matched no objects or files:\n{args[0]}")
        exclude = re.compile(flags["--exclude"]) if "--exclude" in flags else None
        for f in sorted(p for p in src.rglob("*") if p.is_file()):
            rel = f.relative_to(src)
            if exclude and exclude.match(str(rel)):
                continue
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest / rel)
    else:
        fail("storage", f"unsupported storage command: {cmd}", 2)


def compute(pos: list[str], flags: dict) -> None:
    group = pos[0]
    quota = float(os.environ.get("FAKE_GPU_QUOTA", "1"))
    if group == "instances":
        action, name = pos[1], pos[2]
        INSTANCES.mkdir(exist_ok=True)
        record = INSTANCES / f"{name}.json"
        if action == "create":
            if os.environ.get("FAKE_CREATE_ERROR"):
                fail("compute.instances.create", os.environ["FAKE_CREATE_ERROR"])
            if record.exists():
                fail("compute.instances.create", f"The resource 'projects/p/zones/z/instances/{name}' already exists")
            # Real rule, met on the first real rehearsal: e2 machines refuse TERMINATE unless spot.
            if (str(flags.get("--machine-type", "")).startswith("e2-") and flags.get("--maintenance-policy") == "TERMINATE"
                    and flags.get("--provisioning-model") != "SPOT"):
                fail("compute.instances.create", "Could not fetch resource:\n - e2 instances do not support "
                     "onHostMaintenance=TERMINATE unless they are preemptible.")
            if os.environ.get("FAKE_EXTERNAL_IP_POLICY") and "--no-address" not in flags:
                fail("compute.instances.create", "Could not fetch resource:\n - Constraint constraints/compute.vmExternalIpAccess "
                     f"violated for project 1. Add instance projects/p/zones/z/instances/{name} to the constraint to use external IP with it.")
            startup = flags.get("--metadata-from-file", "")
            if startup.startswith("startup-script=") and not Path(startup.split("=", 1)[1]).is_file():
                fail("compute.instances.create", f"Unable to read file [{startup.split('=', 1)[1]}]")
            record.write_text(json.dumps({"status": "RUNNING", "flags": flags}))
            return
        if not record.exists():
            fail(f"compute.instances.{action}", f"Could not fetch resource:\n - The resource 'projects/p/zones/z/instances/{name}' was not found")
        data = json.loads(record.read_text())
        if action == "describe":
            print(data["status"])
        elif action == "start":
            if os.environ.get("FAKE_START_ERROR"):
                fail("compute.instances.start", os.environ["FAKE_START_ERROR"])
            if not os.environ.get("FAKE_START_NOOP"):  # NOOP: "started", but found stopped again at the next look
                data["status"] = "RUNNING"
            record.write_text(json.dumps(data))
        elif action == "set-scheduling":
            if data["status"] != "TERMINATED":
                fail("compute.instances.set-scheduling", "Instance must be stopped (TERMINATED) to change its scheduling")
            data.setdefault("flags", {}).update({k: v for k, v in flags.items() if k != "--zone"})
            record.write_text(json.dumps(data))
        elif action == "stop":
            data["status"] = "TERMINATED"
            record.write_text(json.dumps(data))
        elif action == "delete":
            record.unlink()
        elif action == "add-metadata":
            data.setdefault("flags", {}).update({k: v for k, v in flags.items() if k.startswith("--metadata")})
            record.write_text(json.dumps(data))
        elif action == "get-serial-port-output":
            print("mgpt-startup: fake serial console line")
        else:
            fail("compute.instances", f"unsupported: {action}", 2)
    elif group == "images":
        family = os.environ.get("FAKE_IMAGE_FAMILY", "common-cu128-ubuntu-2204-nvidia-570")
        if pos[1] == "list":
            if family:
                print(family)
        elif pos[1] == "describe-from-family":
            if pos[2] != family:
                fail("compute.images.describe-from-family", f"The resource 'projects/x/global/images/family/{pos[2]}' was not found")
            print(f"{family}-v20261101")
    elif group == "machine-types":
        if os.environ.get("FAKE_NO_MACHINE_TYPE"):
            fail("compute.machine-types.describe", f"The resource '{pos[2]}' was not found")
        print(pos[2])
    elif group == "project-info":
        print(json.dumps({"quotas": [{"metric": "GPUS_ALL_REGIONS", "limit": quota, "usage": 0.0}]}))
    elif group == "regions":
        metrics = ["NVIDIA_A100_GPUS", "PREEMPTIBLE_NVIDIA_A100_GPUS", "NVIDIA_L4_GPUS", "PREEMPTIBLE_NVIDIA_L4_GPUS"]
        quotas = [{"metric": m, "limit": quota, "usage": 0.0} for m in metrics]
        quotas.append({"metric": "SSD_TOTAL_GB", "limit": float(os.environ.get("FAKE_SSD_QUOTA", "500")), "usage": 0.0})
        print(json.dumps({"quotas": quotas}))
    elif group == "routers":
        NETWORK.mkdir(exist_ok=True)
        if pos[1] == "nats":
            action, name, kind = pos[2], pos[3], "nats"
            record = NETWORK / f"nat-{flags.get('--router')}-{name}.json"
        else:
            action, name, kind = pos[1], pos[2], "routers"
            record = NETWORK / f"router-{name}.json"
        label = f"compute.routers.{'nats.' if kind == 'nats' else ''}{action}"
        if action == "describe":
            if not record.exists():
                fail(label, f"Could not fetch resource:\n - The resource '{name}' was not found")
            print(name)
        elif action == "create":
            if record.exists():
                fail(label, f"The resource '{name}' already exists")
            if kind == "nats" and not (NETWORK / f"router-{flags.get('--router')}.json").exists():
                fail(label, f"The resource 'routers/{flags.get('--router')}' was not found")
            record.write_text(json.dumps(flags))
        elif action == "delete":
            if not record.exists():
                fail(label, f"The resource '{name}' was not found")
            record.unlink()
            if kind == "routers":  # deleting a router deletes its NAT gateways
                for nat in NETWORK.glob(f"nat-{name}-*.json"):
                    nat.unlink()
        else:
            fail("compute.routers", f"unsupported: {action}", 2)
    elif group == "networks" and pos[1] == "subnets":
        action, name = pos[2], pos[3]
        if os.environ.get("FAKE_NO_SUBNET"):
            fail(f"compute.networks.subnets.{action}", f"The resource 'subnetworks/{name}' was not found")
        NETWORK.mkdir(exist_ok=True)
        pga = NETWORK / f"pga-{name}-{flags.get('--region')}"
        if action == "describe":
            print("True" if pga.exists() else "False")
        elif action == "update":
            if flags.get("--enable-private-ip-google-access"):
                pga.touch()
        else:
            fail("compute.networks.subnets", f"unsupported: {action}", 2)
    else:
        fail("compute", f"unsupported: {group}", 2)


def main(argv: list[str]) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / ".calls.log", "a") as f:
        f.write(" ".join(argv) + "\n")

    if os.environ.get("FAKE_GCLOUD_SLEEP"):
        time.sleep(float(os.environ["FAKE_GCLOUD_SLEEP"]))

    pos, flags = parse(argv)
    flags.pop("--project", None)
    if not pos:
        sys.exit(2)
    top = pos[0]
    label = ".".join(pos[:2])

    fail_first = int(os.environ.get("FAKE_GCLOUD_FAIL_FIRST", "0"))
    if fail_first:
        counter = ROOT / ".fail_counter"
        seen = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(seen + 1))
        if seen < fail_first:
            fail(label, "HTTPError 503: Service Unavailable. Please try again.")
    match = os.environ.get("FAKE_GCLOUD_FAIL_MATCH")
    if match and match in " ".join(argv):
        fail(label, "HTTPError 503: Service Unavailable. Please try again.")

    if top == "auth":
        if os.environ.get("FAKE_GCLOUD_NO_AUTH"):
            fail("auth", "You do not currently have an active account selected.")
        print("ya29.fake-token" if pos[1] == "print-access-token" else "tester@example.com")
    elif top == "projects":
        state = os.environ.get("FAKE_PROJECT_STATE", "ACTIVE")
        if state == "MISSING":
            fail("projects.describe", f"[tester@example.com] does not have permission to access projects instance [{pos[2]}] (or it may not exist)")
        print("123456789" if "projectNumber" in str(flags.get("--format", "")) else state)
    elif top == "billing":
        print(os.environ.get("FAKE_BILLING", "True"))
    elif top == "services":
        if pos[1] == "list":
            print("compute.googleapis.com\nstorage.googleapis.com" if not os.environ.get("FAKE_NO_APIS") else "")
    elif top == "storage":
        storage(pos[1:], flags)
    elif top == "compute":
        compute(pos[1:], flags)
    else:
        sys.stderr.write(f"fake gcloud: unsupported command: {' '.join(argv)}\n")
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
