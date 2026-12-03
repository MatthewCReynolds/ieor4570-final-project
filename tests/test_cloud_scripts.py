"""The cloud/ shell scripts, exercised against a stand-in gcloud.

These cannot prove Google Cloud behaves as expected -- only a real launch can
(that is what `cloud/launch.sh rehearsal` is for). They do prove the scripts'
own logic: the right commands with the right flags, the refusals, the restart
and shutdown decisions, and that paths with spaces survive.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import stat
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
CLOUD = REPO / "cloud"
SCRIPTS = sorted(CLOUD.glob("*.sh"))

HAS_COMMIT = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "HEAD"], capture_output=True).returncode == 0
IS_OWN_REPO = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip() == str(REPO.resolve())
needs_commit = pytest.mark.skipif(not (HAS_COMMIT and IS_OWN_REPO), reason="needs this folder to be a git repo with at least one commit")


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_scripts_parse_and_are_executable(script):
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True).returncode == 0
    if script.name != "lib.sh":
        assert script.stat().st_mode & stat.S_IXUSR, f"{script.name} must be executable"
    text = script.read_text()
    assert text.startswith("#!/bin/bash\n")
    # Things that do not exist in the bash 3.2 that macOS ships.
    for modern in ("mapfile", "readarray", "declare -A", "${!", "&>>", "|&"):
        if modern == "${!":
            continue  # indirect expansion ${!var} is fine in 3.2
        assert modern not in text, f"{script.name} uses '{modern}', which bash 3.2 lacks"


class Cloud:
    """A fake Google Cloud plus a config.env pointing at it."""

    def __init__(self, tmp_path: Path, fake_root: Path, **config):
        self.root = fake_root
        self.tmp = tmp_path
        values = dict(PROJECT_ID="my-proj", BUCKET="my-bucket", REGION="us-central1", ZONE="us-central1-a",
                      BUCKET_PREFIX="mgpt", VM_NAME="mgpt-gpu", GPU_MACHINE_TYPE="a2-highgpu-1g", PROVISIONING="SPOT",
                      USD_PER_HOUR="1.50", MAX_USD="60", EXPERIMENT="configs/ladder.yaml")
        values.update(config)
        self.config = tmp_path / "config.env"
        self.config.write_text("".join(f'{k}="{v}"\n' for k, v in values.items()))
        self.bucket = fake_root / values["BUCKET"]
        self.prefix = self.bucket / values["BUCKET_PREFIX"]

    def make_bucket(self) -> None:
        self.bucket.mkdir(parents=True, exist_ok=True)

    def make_network(self) -> None:
        """What cloud/setup.sh leaves behind: Private Google Access on, a router with a NAT gateway."""
        net = self.root / ".network"
        net.mkdir(exist_ok=True)
        (net / "router-mgpt-router.json").write_text("{}")
        (net / "nat-mgpt-router-mgpt-nat.json").write_text("{}")
        (net / "pga-default-us-central1").touch()

    def run(self, script: str, *args: str, stdin: str = "", timeout: float = 180, **env) -> subprocess.CompletedProcess:
        full_env = dict(os.environ, MGPT_CLOUD_CONFIG=str(self.config), ALLOW_DIRTY="1", SKIP_TESTS="1")
        full_env.update({k: str(v) for k, v in env.items()})
        return subprocess.run(["bash", str(CLOUD / script), *args], cwd=self.tmp, env=full_env, input=stdin,
                              capture_output=True, text=True, timeout=timeout)

    def calls(self) -> list[str]:
        log = self.root / ".calls.log"
        return log.read_text().splitlines() if log.exists() else []

    def vm(self, name: str = "mgpt-gpu") -> dict | None:
        f = self.root / ".instances" / f"{name}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def set_vm(self, name: str, status: str) -> None:
        d = self.root / ".instances"
        d.mkdir(exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps({"status": status, "flags": {}}))


@pytest.fixture
def cloud(tmp_path, fake_gcloud) -> Cloud:
    c = Cloud(tmp_path, fake_gcloud)
    c.make_bucket()
    c.make_network()
    return c


def head_sha() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------------------
# config validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override,message",
    [
        ({"PROJECT_ID": ""}, "PROJECT_ID is empty"),
        ({"BUCKET": "gs://my-bucket"}, "without gs://"),
        ({"BUCKET": "Has_Caps"}, "not a valid bucket name"),
        ({"ZONE": "europe-west4-a"}, "is not in REGION"),
        ({"PROVISIONING": "PREEMPTIBLE"}, "must be SPOT or STANDARD"),
        ({"USD_PER_HOUR": "cheap"}, "USD_PER_HOUR must be a number"),
        ({"EXPERIMENT": "configs/nope.yaml"}, "does not exist"),
        ({"VM_NAME": "Bad_Name"}, "VM_NAME"),
    ],
)
def test_bad_config_is_rejected_before_anything_happens(tmp_path, fake_gcloud, override, message):
    c = Cloud(tmp_path, fake_gcloud, **override)
    out = c.run("launch.sh", "full", "--yes")
    assert out.returncode != 0 and message in out.stderr
    assert not any("instances create" in line for line in c.calls())


def test_missing_config_file_explains_what_to_do(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud)
    c.config.unlink()
    out = c.run("launch.sh", "full", "--yes")
    assert out.returncode != 0 and "config.env.example" in out.stderr


# ---------------------------------------------------------------------------
# launch.sh
# ---------------------------------------------------------------------------


@needs_commit
def test_launch_full_creates_the_right_vm_and_ships_the_commit(cloud):
    # FAKE_EXTERNAL_IP_POLICY: like Columbia's organisation, refuse any VM that asks for a public IP.
    out = cloud.run("launch.sh", "full", "--yes", FAKE_EXTERNAL_IP_POLICY="1")
    assert out.returncode == 0, out.stdout + out.stderr
    sha = head_sha()

    # The code in the bucket is exactly the commit, and contains what the VM needs.
    archive = cloud.prefix / "code" / f"{sha}.tar.gz"
    with tarfile.open(archive) as tar:
        names = set(tar.getnames())
    assert {"mgpt/train.py", "mgpt/orchestrate.py", "uv.lock", "pyproject.toml", "cloud/supervisor.sh",
            "cloud/startup.sh", "configs/ladder.yaml", "configs/rehearsal.yaml", ".python-version"} <= names
    assert not any(n.startswith((".venv", "work", "results")) for n in names)

    flags = cloud.vm()["flags"]
    assert flags["--machine-type"] == "a2-highgpu-1g" and flags["--zone"] == "us-central1-a"
    assert flags["--provisioning-model"] == "SPOT" and flags["--instance-termination-action"] == "STOP"
    assert flags["--max-run-duration"] == "46h"  # ceil(60 / 1.50 * 1.15)
    assert flags["--maintenance-policy"] == "TERMINATE" and flags["--no-restart-on-failure"] is True
    assert flags["--scopes"] == "cloud-platform", "without this the VM cannot write to the bucket"
    assert flags["--no-address"] is True, "no public IP: forbidden by policy in many organisations, and never needed"
    assert flags["--network"] == "default" and flags["--subnet"] == "default"
    assert flags["--image-family"] == "common-cu128-ubuntu-2204-nvidia-570"
    assert flags["--boot-disk-size"] == "150GB"
    meta = dict(kv.split("=", 1) for kv in flags["--metadata"].split(","))
    assert meta == {
        "install-nvidia-driver": "True", "mgpt-bucket": "my-bucket", "mgpt-prefix": "mgpt", "mgpt-code": sha,
        "mgpt-experiment": "configs/ladder.yaml", "mgpt-exp-name": "ladder", "mgpt-stage": "all",
        "mgpt-needs-gpu": "1", "mgpt-usd-per-hour": "1.50", "mgpt-max-usd": "60", "mgpt-keep-alive": "0",
    }
    assert flags["--metadata-from-file"].startswith("startup-script=")
    assert "cloud/watch.sh" in out.stdout and "KEEP THIS RUNNING" in out.stdout


@needs_commit
@pytest.mark.parametrize(
    "stage,vm,machine,prov,orch_stage,exp_name,needs_gpu",
    [
        ("rehearsal", "mgpt-gpu-rehearsal", "e2-standard-8", "STANDARD", "all", "rehearsal", "0"),
        ("data", "mgpt-gpu-rehearsal", "e2-standard-8", "STANDARD", "data", "ladder", "0"),
        ("gpu-check", "mgpt-gpu", "a2-highgpu-1g", "SPOT", "preflight", "ladder", "1"),
    ],
)
def test_launch_other_stages(cloud, stage, vm, machine, prov, orch_stage, exp_name, needs_gpu):
    out = cloud.run("launch.sh", stage, "--yes")
    assert out.returncode == 0, out.stdout + out.stderr
    flags = cloud.vm(vm)["flags"]
    assert flags["--machine-type"] == machine and flags["--provisioning-model"] == prov
    meta = dict(kv.split("=", 1) for kv in flags["--metadata"].split(","))
    assert (meta["mgpt-stage"], meta["mgpt-exp-name"], meta["mgpt-needs-gpu"]) == (orch_stage, exp_name, needs_gpu)
    if stage in ("rehearsal", "data"):
        assert meta["mgpt-max-usd"] == "3" and meta["mgpt-usd-per-hour"] == "0.30", "CPU stages get their own small budget"
        assert flags["--boot-disk-size"] == "80GB", "and a smaller disk"
        assert "--maintenance-policy" not in flags, "e2 machines reject TERMINATE unless spot"
    else:
        assert flags["--maintenance-policy"] == "TERMINATE", "GPU VMs cannot live-migrate"
    assert flags["--max-run-duration"] in ("3h", "4h")


@needs_commit
def test_launch_asks_first_and_can_be_cancelled(cloud):
    out = cloud.run("launch.sh", "full", stdin="no\n")
    assert out.returncode != 0 and "cancelled; nothing was created" in out.stderr
    assert "about $1.50 per hour" in out.stdout and "guard stops at $60" in out.stdout
    assert cloud.vm() is None and not (cloud.prefix / "code").exists()
    out = cloud.run("launch.sh", "full", stdin="yes\n")
    assert out.returncode == 0 and cloud.vm()["status"] == "RUNNING"


@needs_commit
def test_launch_refuses_when_already_running(cloud):
    cloud.set_vm("mgpt-gpu", "RUNNING")
    out = cloud.run("launch.sh", "full", "--yes")
    assert out.returncode != 0 and "already RUNNING" in out.stderr and "cloud/status.sh" in out.stderr
    assert not any("instances create" in c or "instances start" in c for c in cloud.calls())


@needs_commit
def test_launch_restarts_a_stopped_vm_with_fresh_metadata(cloud):
    cloud.set_vm("mgpt-gpu", "TERMINATED")
    note = cloud.prefix / "experiments" / "ladder" / "VM_EXIT.txt"
    note.parent.mkdir(parents=True)
    note.write_text("stopped by the spending guard")
    out = cloud.run("launch.sh", "full", "--yes")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "exists, will be restarted" in out.stdout
    vm = cloud.vm()
    assert vm["status"] == "RUNNING" and f"mgpt-code={head_sha()}" in vm["flags"]["--metadata"]
    assert not note.exists(), "the old 'I turned myself off' note must be cleared or the watcher would stop at once"
    assert not any("instances create" in c for c in cloud.calls())
    # The VM may have been created by `gpu-check` with a 3-hour limit. Google re-arms the stored limit at
    # every start, so the full run must overwrite it or it would be cut off every three hours.
    assert vm["flags"]["--max-run-duration"] == "46h" and vm["flags"]["--instance-termination-action"] == "STOP"
    calls = cloud.calls()
    sched = next(i for i, c in enumerate(calls) if "instances set-scheduling mgpt-gpu" in c)
    start = next(i for i, c in enumerate(calls) if "instances start mgpt-gpu" in c)
    assert sched < start, "the limit must be set while the VM is still stopped"


@needs_commit
def test_gpu_check_then_full_on_the_same_vm_gets_the_long_time_limit(cloud):
    assert cloud.run("launch.sh", "gpu-check", "--yes").returncode == 0
    assert cloud.vm()["flags"]["--max-run-duration"] == "3h"
    cloud.set_vm("mgpt-gpu", "TERMINATED")  # the gpu-check finished and powered the VM off
    out = cloud.run("launch.sh", "full", "--yes")
    assert out.returncode == 0, out.stdout + out.stderr
    vm = cloud.vm()
    assert vm["flags"]["--max-run-duration"] == "46h" and "mgpt-stage=all" in vm["flags"]["--metadata"]


@needs_commit
def test_launch_explains_quota_and_capacity_failures(cloud):
    out = cloud.run("launch.sh", "full", "--yes", FAKE_CREATE_ERROR="Quota 'PREEMPTIBLE_NVIDIA_A100_GPUS' exceeded. Limit: 0.0 in region us-central1.")
    assert out.returncode != 0
    assert "Quota 'PREEMPTIBLE_NVIDIA_A100_GPUS' exceeded" in out.stderr and "RUNBOOK.md, step 4" in out.stderr
    assert "nothing is billing" in out.stderr


def test_launch_needs_login_bucket_and_valid_stage(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud)
    assert "usage:" in c.run("launch.sh", "everything").stderr
    out = c.run("launch.sh", "full", "--yes", FAKE_GCLOUD_NO_AUTH="1")
    assert out.returncode != 0 and "gcloud auth login" in out.stderr
    if HAS_COMMIT and IS_OWN_REPO:
        out = c.run("launch.sh", "full", "--yes")  # bucket was never created
        assert out.returncode != 0 and "Run cloud/setup.sh first" in out.stderr


@needs_commit
def test_launch_refuses_uncommitted_changes_by_default(cloud):
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    out = cloud.run("launch.sh", "full", "--yes", ALLOW_DIRTY="0")
    if dirty:
        assert out.returncode != 0 and "uncommitted changes" in out.stderr and cloud.vm() is None
    else:
        assert out.returncode == 0


@pytest.mark.parametrize("override", [{"USD_PER_HOUR": "0"}, {"MAX_USD": "0"}])
def test_launch_refuses_a_gpu_vm_without_a_spending_guard(tmp_path, fake_gcloud, override):
    c = Cloud(tmp_path, fake_gcloud, **override)
    c.make_bucket()
    c.make_network()
    out = c.run("launch.sh", "full", "--yes")
    assert out.returncode != 0 and "USD_PER_HOUR and MAX_USD must both be set" in out.stderr
    assert c.vm() is None and not any("instances create" in x for x in c.calls())
    if HAS_COMMIT and IS_OWN_REPO:
        # The CPU stages carry their own small fixed budget, and an explicit opt-out exists.
        assert c.run("launch.sh", "rehearsal", "--yes").returncode == 0
        assert c.run("launch.sh", "full", "--yes", NO_BUDGET_GUARD="1").returncode == 0


@needs_commit
def test_launch_prints_commands_you_could_paste(cloud):
    out = cloud.run("launch.sh", "full", "--yes")
    line = next(ln for ln in out.stderr.splitlines() if "compute instances create" in ln)
    assert line.startswith("+ gcloud --project my-proj compute instances create mgpt-gpu --zone us-central1-a")


@needs_commit
def test_launch_refuses_when_the_nat_gateway_is_missing(cloud):
    """An IP-less VM without NAT boots, cannot download PyTorch and powers off: catch it before creating anything."""
    for f in (cloud.root / ".network").glob("nat-*"):
        f.unlink()
    out = cloud.run("launch.sh", "rehearsal", "--yes")
    assert out.returncode != 0 and "NAT gateway mgpt-nat" in out.stderr and "Run cloud/setup.sh" in out.stderr
    assert cloud.vm("mgpt-gpu-rehearsal") is None and not (cloud.prefix / "code").exists()


@needs_commit
def test_launch_can_ask_for_failed_runs_to_be_retried_once(cloud):
    import re

    assert cloud.run("launch.sh", "full", "--yes", RETRY_FAILED="1").returncode == 0
    meta = dict(kv.split("=", 1) for kv in cloud.vm()["flags"]["--metadata"].split(","))
    assert re.fullmatch(r"retry-\d{9,}", meta["mgpt-retry-token"]), "a fresh token: honoured once, not at every reboot"


@needs_commit
def test_launch_fails_cleanly_when_no_image_can_be_found(cloud):
    out = cloud.run("launch.sh", "full", "--yes", FAKE_IMAGE_FAMILY="")
    assert out.returncode != 0 and "could not auto-detect a GPU image" in out.stderr and cloud.vm() is None


# ---------------------------------------------------------------------------
# setup.sh / doctor.sh
# ---------------------------------------------------------------------------


def test_setup_creates_bucket_and_grants_access_and_is_repeatable(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud)
    for _ in range(2):
        out = c.run("setup.sh")
        assert out.returncode == 0, out.stdout + out.stderr
    assert c.bucket.is_dir()
    calls = c.calls()
    assert sum("storage buckets create gs://my-bucket" in x for x in calls) == 1
    assert any("add-iam-policy-binding gs://my-bucket" in x and "serviceAccount:123456789-compute@developer.gserviceaccount.com" in x
               and "roles/storage.objectAdmin" in x for x in calls)
    assert any("services enable compute.googleapis.com storage.googleapis.com" in x for x in calls)
    # The way out for IP-less VMs: created on the first run, left alone on the second.
    assert sum("networks subnets update default --region us-central1 --enable-private-ip-google-access" in x for x in calls) == 1
    assert sum("compute routers create mgpt-router --network default --region us-central1" in x for x in calls) == 1
    nats = [x for x in calls if "routers nats create mgpt-nat" in x]
    assert len(nats) == 1 and "--router mgpt-router" in nats[0] and "--auto-allocate-nat-external-ips" in nats[0]
    assert "--nat-all-subnet-ip-ranges" in nats[0] and "--min-ports-per-vm 2048" in nats[0]
    assert "already exists" in out.stdout and "already on" in out.stdout
    # ...and what it built is exactly what doctor and launch look for.
    c.make_bucket()
    assert "NAT gateway mgpt-nat on router mgpt-router" in c.run("doctor.sh").stdout


def test_setup_explains_a_missing_subnet(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud)
    out = c.run("setup.sh", FAKE_NO_SUBNET="1")
    assert out.returncode != 0 and "cannot read subnet 'default' in us-central1" in out.stderr
    assert "NETWORK / SUBNET" in out.stderr and not any("routers" in x for x in c.calls())


def test_setup_refuses_a_project_that_is_being_deleted(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud)
    out = c.run("setup.sh", FAKE_PROJECT_STATE="DELETE_REQUESTED")
    assert out.returncode != 0 and "DELETE_REQUESTED" in out.stderr and not c.bucket.exists()


def test_doctor_all_green(cloud):
    out = cloud.run("doctor.sh")
    assert "FAIL" not in out.stdout, out.stdout
    assert out.returncode == 0 and "All checks passed" in out.stdout
    for expected in ("project my-proj is active", "billing is enabled", "you can write, read and delete",
                     "GPUS_ALL_REGIONS = 1", "PREEMPTIBLE_NVIDIA_A100_GPUS in us-central1 = 1",
                     "VM image: common-cu128-ubuntu-2204-nvidia-570", "spending guard: $60 at $1.50/h = 40.0 machine-hours",
                     "disk quota: 500 GB of SSD free in us-central1 (230 GB needed for both VMs)",
                     "Private Google Access is on for subnet default in us-central1",
                     "NAT gateway mgpt-nat on router mgpt-router"):
        assert expected in out.stdout, expected
    assert not list((cloud.prefix / "_doctor").glob("*")), "the probe object must be cleaned up"
    assert not any("instances create" in c or "buckets create" in c or " create " in c or " update " in c
                   for c in cloud.calls()), "doctor must change nothing"


def test_doctor_fails_without_the_network_setup(cloud):
    for f in (cloud.root / ".network").iterdir():
        f.unlink()
    out = cloud.run("doctor.sh")
    assert out.returncode == 1
    assert "Private Google Access is off for subnet default" in out.stdout
    assert "no NAT gateway mgpt-nat on router mgpt-router" in out.stdout and "run cloud/setup.sh" in out.stdout


@pytest.mark.parametrize(
    "env,expected",
    [
        ({"FAKE_GPU_QUOTA": "0"}, "GPU quota 'GPUS_ALL_REGIONS' is 0"),
        ({"FAKE_PROJECT_STATE": "DELETE_REQUESTED"}, "project 'my-proj' is DELETE_REQUESTED"),
        ({"FAKE_BILLING": "False"}, "billing is NOT enabled"),
        ({"FAKE_NO_APIS": "1"}, "API not enabled: compute.googleapis.com"),
        ({"FAKE_NO_MACHINE_TYPE": "1"}, "a2-highgpu-1g is not offered in us-central1-a"),
        ({"FAKE_IMAGE_FAMILY": ""}, "no usable VM image"),
        ({"FAKE_GCLOUD_NO_AUTH": "1"}, "gcloud is not logged in"),
    ],
)
def test_doctor_reports_each_problem_and_how_to_fix_it(cloud, env, expected):
    out = cloud.run("doctor.sh", **env)
    assert out.returncode == 1, out.stdout
    assert expected in out.stdout and "->" in out.stdout
    assert "All checks passed" not in out.stdout


def test_doctor_warns_when_disk_quota_cannot_hold_both_vms(cloud):
    out = cloud.run("doctor.sh", FAKE_SSD_QUOTA="200")
    assert out.returncode == 0, "a warning, not a failure: deleting the CPU VM first is a fine way to proceed"
    assert "[WARN] only 200 GB of SSD disk quota is free" in out.stdout and "cloud/teardown.sh" in out.stdout


def test_doctor_checks_the_quota_that_matches_the_provisioning_model(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud, PROVISIONING="STANDARD", GPU_MACHINE_TYPE="g2-standard-8")
    c.make_bucket()
    out = c.run("doctor.sh")
    assert "regional quota NVIDIA_L4_GPUS in us-central1 = 1" in out.stdout and "PREEMPTIBLE" not in out.stdout


def test_doctor_without_a_bucket_points_at_setup(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud)
    out = c.run("doctor.sh")
    assert out.returncode == 1 and "bucket gs://my-bucket does not exist" in out.stdout and "run cloud/setup.sh" in out.stdout


# ---------------------------------------------------------------------------
# watch.sh
# ---------------------------------------------------------------------------


def _exit_note(cloud: Cloud, exp: str = "ladder") -> Path:
    note = cloud.prefix / "experiments" / exp / "VM_EXIT.txt"
    note.parent.mkdir(parents=True, exist_ok=True)
    return note


def test_watch_restarts_a_preempted_vm_and_stops_when_the_vm_says_done(cloud):
    cloud.set_vm("mgpt-gpu", "TERMINATED")  # preempted: stopped, and no note
    note = _exit_note(cloud)

    def finish_later():
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if (cloud.vm() or {}).get("status") == "RUNNING":  # the watcher restarted it
                time.sleep(1.5)
                cloud.set_vm("mgpt-gpu", "TERMINATED")
                note.write_text("Reason: experiment complete: every run finished\n")
                return
            time.sleep(0.1)

    t = threading.Thread(target=finish_later)
    t.start()
    out = cloud.run("watch.sh", WATCH_INTERVAL="1", timeout=120)
    t.join()
    assert out.returncode == 0, out.stdout + out.stderr
    assert "preempted or interrupted. Restarting it (restart 1 of at most" in out.stdout
    assert "turned itself off on purpose" in out.stdout and "experiment complete" in out.stdout
    assert "cloud/fetch_results.sh" in out.stdout
    assert sum("compute instances start mgpt-gpu" in c for c in cloud.calls()) == 1


def test_watch_does_not_restart_a_vm_that_stopped_on_purpose(cloud):
    cloud.set_vm("mgpt-gpu", "TERMINATED")
    _exit_note(cloud).write_text("Reason: stopped by the spending guard\n")
    out = cloud.run("watch.sh", WATCH_INTERVAL="1", timeout=60)
    assert out.returncode == 0 and "spending guard" in out.stdout
    assert not any("instances start" in c for c in cloud.calls())


def test_watch_gives_up_when_the_vm_keeps_dying_after_real_restarts(cloud):
    cloud.set_vm("mgpt-gpu", "TERMINATED")
    out = cloud.run("watch.sh", WATCH_INTERVAL="0", MAX_RESTARTS="3", FAKE_START_NOOP="1", timeout=120)
    assert out.returncode != 0 and "restarted 3 times" in out.stderr
    assert sum("compute instances start mgpt-gpu" in c for c in cloud.calls()) == 3


def test_watch_keeps_trying_through_a_capacity_shortage(cloud):
    """No spare spot capacity can last hours. Failed starts cost nothing and must not use up the restart limit."""
    cloud.set_vm("mgpt-gpu", "TERMINATED")
    note = _exit_note(cloud)

    def capacity_returns_later():
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if sum("compute instances start mgpt-gpu" in c for c in cloud.calls()) >= 6:
                note.write_text("Reason: experiment complete: every run finished\n")  # stands in for "it ran and finished"
                return
            time.sleep(0.05)

    t = threading.Thread(target=capacity_returns_later)
    t.start()
    out = cloud.run("watch.sh", WATCH_INTERVAL="0", MAX_RESTARTS="2", FAKE_START_ERROR="ZONE_RESOURCE_POOL_EXHAUSTED", timeout=120)
    t.join()
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("could not start it") >= 6, "far more attempts than MAX_RESTARTS, and still going"
    assert "restart 1 of at most 2" in out.stdout and "restart 2 of" not in out.stdout


def test_watch_does_not_restart_anything_while_the_bucket_is_unreadable(cloud):
    """'Cannot read the note' is not 'there is no note'. Restarting a finished GPU VM on a network blip costs money."""
    cloud.set_vm("mgpt-gpu", "TERMINATED")
    _exit_note(cloud).write_text("Reason: experiment complete: every run finished\n")
    out = cloud.run("watch.sh", WATCH_INTERVAL="0", FAKE_GCLOUD_FAIL_MATCH="VM_EXIT.txt", timeout=120)
    assert out.returncode != 0 and "unreadable for 30 checks" in out.stderr
    assert out.stdout.count("could not read the bucket") == 30
    assert not any("instances start" in c for c in cloud.calls())


def test_watch_spending_brake_stops_a_vm_that_runs_past_the_budget(tmp_path, fake_gcloud):
    c = Cloud(tmp_path, fake_gcloud, USD_PER_HOUR="3600", MAX_USD="1")  # the whole budget is 1.25 seconds
    c.make_bucket()
    c.set_vm("mgpt-gpu", "RUNNING")
    out = c.run("watch.sh", WATCH_INTERVAL="1", timeout=120)
    assert out.returncode == 2 and "SPENDING BRAKE" in out.stdout
    assert c.vm()["status"] == "TERMINATED"


def test_watch_without_a_vm_says_so(cloud):
    out = cloud.run("watch.sh", WATCH_INTERVAL="1", timeout=60)
    assert out.returncode != 0 and "does not exist" in out.stderr


def test_watch_rehearsal_uses_the_rehearsal_vm_and_experiment(cloud):
    cloud.set_vm("mgpt-gpu-rehearsal", "TERMINATED")
    _exit_note(cloud, "rehearsal").write_text("Reason: experiment complete: every run finished\n")
    out = cloud.run("watch.sh", "--stage", "rehearsal", WATCH_INTERVAL="1", timeout=60)
    assert out.returncode == 0 and "fetch_results.sh --stage rehearsal" in out.stdout


# ---------------------------------------------------------------------------
# status.sh / fetch_results.sh / teardown.sh
# ---------------------------------------------------------------------------


def _fake_finished_experiment(cloud: Cloud, name: str = "ladder") -> Path:
    exp = cloud.prefix / "experiments" / name
    run = exp / "runs" / "r0-baseline"
    (run / "checkpoints").mkdir(parents=True)
    (exp / "experiment_state.json").write_text(json.dumps({
        "experiment": name, "phase": "finished", "outcome": "complete", "updated_utc": "2026-11-10T00:00:00Z",
        "billed_seconds": 7200, "est_cost_usd": 3.0, "usd_per_hour": 1.5, "max_usd": 60,
        "runs": {"r0-baseline": {"status": "done", "attempts": 1, "failures": 0}}}))
    (exp / "FINISHED.json").write_text(json.dumps({"outcome": "complete", "message": "all runs complete"}))
    (exp / "orchestrator.log").write_text("line one\nEXPERIMENT COMPLETE: all runs complete\n")
    (run / "result.json").write_text(json.dumps({"status": "complete", "val_loss": 3.4}))
    (run / "status.json").write_text(json.dumps({"state": "complete", "step": 7630, "percent": 100.0}))
    (run / "checkpoints" / "ckpt_000007630.pt").write_bytes(b"x" * 1000)
    (run / "checkpoints" / "INDEX.json").write_text(json.dumps({"checkpoints": [
        {"name": "ckpt_000007630.pt", "step": 7630, "sha256": hashlib.sha256(b"x" * 1000).hexdigest(), "size": 1000}]}))
    return exp


def test_status_shows_vm_state_progress_and_the_vm_note(cloud):
    exp = _fake_finished_experiment(cloud)
    (exp / "VM_EXIT.txt").write_text("Reason: experiment complete: every run finished\n")
    cloud.set_vm("mgpt-gpu", "TERMINATED")
    out = cloud.run("status.sh", "--logs", "--serial")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "VM mgpt-gpu: stopped" in out.stdout
    assert "FINISHED: complete" in out.stdout and "r0-baseline" in out.stdout and "3.4000" in out.stdout
    assert "Note left by the VM" in out.stdout and "every run finished" in out.stdout
    assert "EXPERIMENT COMPLETE" in out.stdout and "fake serial console line" in out.stdout


def test_status_before_anything_exists(cloud):
    out = cloud.run("status.sh")
    assert out.returncode == 0 and "VM mgpt-gpu: does not exist" in out.stdout and "not started" in out.stdout


def test_fetch_results_skips_checkpoints_unless_asked(cloud, tmp_path):
    _fake_finished_experiment(cloud)
    results = tmp_path / "my results"  # a space on purpose
    dest = results / "experiments" / "ladder"
    out = cloud.run("fetch_results.sh", RESULTS_DIR=results)
    assert out.returncode == 0, out.stdout + out.stderr
    assert (dest / "runs" / "r0-baseline" / "result.json").exists() and (dest / "experiment_state.json").exists()
    assert (dest / "runs" / "r0-baseline" / "checkpoints" / "INDEX.json").exists()
    assert not (dest / "runs" / "r0-baseline" / "checkpoints" / "ckpt_000007630.pt").exists()
    assert "3.4000" in (dest / "summary.md").read_text(), "the report is rebuilt locally from what was fetched"
    assert "Results: ladder" in out.stdout
    out = cloud.run("fetch_results.sh", "--with-checkpoints", RESULTS_DIR=results)
    ckpts = dest / "runs" / "r0-baseline" / "checkpoints"
    assert out.returncode == 0, out.stdout + out.stderr
    assert (ckpts / "ckpt_000007630.pt").exists()
    # Checked against the bucket's INDEX.json and given the sidecar the loader requires.
    assert json.loads((ckpts / "ckpt_000007630.pt.sha256").read_text())["step"] == 7630
    assert "1 checkpoint(s) verified" in out.stdout


def test_fetch_results_refuses_checkpoints_that_do_not_match_the_bucket_index(cloud, tmp_path):
    exp = _fake_finished_experiment(cloud)
    (exp / "runs" / "r0-baseline" / "checkpoints" / "ckpt_000007630.pt").write_bytes(b"y" * 1000)
    results = tmp_path / "results"
    out = cloud.run("fetch_results.sh", "--with-checkpoints", RESULTS_DIR=results)
    assert out.returncode != 0 and "do not match" in out.stderr
    assert not (results / "experiments" / "ladder" / "runs" / "r0-baseline" / "checkpoints"
                / "ckpt_000007630.pt.sha256").exists()


def test_fetch_results_with_nothing_there(cloud):
    out = cloud.run("fetch_results.sh")
    assert out.returncode != 0 and "nothing found" in out.stderr


def test_teardown_asks_before_deleting_and_leaves_the_bucket(cloud):
    _fake_finished_experiment(cloud)
    cloud.set_vm("mgpt-gpu", "TERMINATED")
    cloud.set_vm("mgpt-gpu-rehearsal", "TERMINATED")
    out = cloud.run("teardown.sh", stdin="nope\n")
    assert "Nothing deleted" in out.stdout and cloud.vm() is not None
    out = cloud.run("teardown.sh", stdin="delete\n")
    assert cloud.vm() is None and cloud.vm("mgpt-gpu-rehearsal") is None
    assert (cloud.prefix / "experiments" / "ladder" / "FINISHED.json").exists(), "results stay in the bucket"
    # Purging needs the bucket name typed out.
    out = cloud.run("teardown.sh", "--purge-bucket", stdin="yes\n")
    assert "Bucket left untouched" in out.stdout and cloud.prefix.exists()
    out = cloud.run("teardown.sh", "--purge-bucket", stdin="my-bucket\n")
    assert not cloud.prefix.exists()


def test_teardown_removes_the_nat_gateway_only_when_asked(cloud):
    network = cloud.root / ".network"
    cloud.run("teardown.sh")
    assert (network / "nat-mgpt-router-mgpt-nat.json").exists(), "plain teardown leaves the network alone"
    out = cloud.run("teardown.sh", "--network", stdin="no\n")
    assert "Router left in place" in out.stdout and (network / "router-mgpt-router.json").exists()
    out = cloud.run("teardown.sh", "--network", stdin="delete\n")
    assert not (network / "router-mgpt-router.json").exists() and not (network / "nat-mgpt-router-mgpt-nat.json").exists()
    assert "does not exist" in cloud.run("teardown.sh", "--network").stdout


# ---------------------------------------------------------------------------
# supervisor.sh (the on-VM loop), with a stand-in for the orchestrator
# ---------------------------------------------------------------------------


class Vm:
    """Just enough of the VM for supervisor.sh: a code dir whose 'python' is a script we control."""

    def __init__(self, tmp_path: Path, fake_root: Path):
        self.tmp, self.fake_root = tmp_path, fake_root
        self.code = tmp_path / "code dir"  # a space on purpose
        (self.code / ".venv" / "bin").mkdir(parents=True)
        self.python = self.code / ".venv" / "bin" / "python"
        self.calls = tmp_path / "orchestrator-calls.txt"
        self.log = tmp_path / "supervisor.log"
        (fake_root / "bucket").mkdir(exist_ok=True)
        self.note = fake_root / "bucket" / "mgpt" / "experiments" / "ladder" / "VM_EXIT.txt"
        self.system_state("running")

    def system_state(self, state: str) -> None:
        """What `systemctl is-system-running` answers ('stopping' while the VM shuts down)."""
        stub = Path(os.environ["PATH"].split(os.pathsep)[0]) / "systemctl"
        stub.write_text(f"#!/bin/sh\necho {state}\n")
        stub.chmod(0o755)

    def orchestrator_exits(self, *codes: int, sleep: float = 0.0) -> None:
        """Successive invocations exit with these codes (the last one repeats)."""
        plan = self.tmp / "plan.txt"
        plan.write_text("\n".join(str(c) for c in codes) + "\n")
        self.python.write_text(f"""#!/bin/bash
echo "$@" >> "{self.calls}"
n=$(wc -l < "{self.calls}" | tr -d ' ')
code=$(sed -n "${{n}}p" "{plan}")
[ -n "$code" ] || code=$(tail -n 1 "{plan}")
trap 'exit 75' TERM
sleep {sleep} &
wait $!
exit "$code"
""")
        self.python.chmod(0o755)

    def env(self, **extra) -> dict:
        env = dict(os.environ, MGPT_ROOT=str(self.tmp / "root"), MGPT_CODE_DIR=str(self.code),
                   MGPT_MIRROR="gs://bucket/mgpt", MGPT_EXPERIMENT="configs/ladder.yaml", MGPT_EXP_NAME="ladder",
                   MGPT_STAGE="all", MGPT_KEEP_ALIVE="1",  # never really power off the test machine
                   MGPT_SUPERVISOR_LOG=str(self.log), MGPT_SUPERVISOR_RETRY_SLEEP="0")
        env.update({k: str(v) for k, v in extra.items()})
        (self.tmp / "root").mkdir(exist_ok=True)
        return env

    def run(self, timeout: float = 60, **extra) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(CLOUD / "supervisor.sh")], env=self.env(**extra), capture_output=True, text=True, timeout=timeout)

    def n_calls(self) -> int:
        return len(self.calls.read_text().splitlines()) if self.calls.exists() else 0


@pytest.fixture
def vm(tmp_path, fake_gcloud) -> Vm:
    return Vm(tmp_path, fake_gcloud)


@pytest.mark.parametrize(
    "code,stage,phrase",
    [
        (0, "all", "experiment complete: every run finished"),
        (0, "preflight", "stage 'preflight' finished successfully"),
        (10, "all", "at least one run failed"),
        (20, "all", "spending guard"),
        (2, "all", "preflight or configuration check failed"),
        (30, "all", "gave up: several sessions in a row ended without any progress"),
    ],
)
def test_supervisor_terminal_outcomes_leave_a_note_and_do_not_retry(vm, code, stage, phrase):
    vm.orchestrator_exits(code)
    out = vm.run(MGPT_STAGE=stage)
    assert out.returncode == 0, out.stdout + out.stderr
    assert vm.n_calls() == 1
    assert phrase in vm.note.read_text() and f"Stage: {stage}" in vm.note.read_text()
    assert "keep-alive is set: NOT powering off" in vm.log.read_text()
    call = vm.calls.read_text()
    assert f"--mirror gs://bucket/mgpt --stage {stage}" in call and "--experiment configs/ladder.yaml" in call


def test_supervisor_retries_crashes_then_succeeds(vm):
    vm.orchestrator_exits(1, 139, 0)
    assert vm.run().returncode == 0
    assert vm.n_calls() == 3 and "experiment complete" in vm.note.read_text()


def test_supervisor_gives_up_after_repeated_crashes(vm):
    vm.orchestrator_exits(1)
    assert vm.run().returncode == 0
    assert vm.n_calls() == 4
    assert "failed 4 times in a row" in vm.note.read_text()


def _sigterm_supervisor_mid_run(vm: Vm, **env) -> str:
    proc = subprocess.Popen(["bash", str(CLOUD / "supervisor.sh")], env=vm.env(**env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + 30
    while vm.n_calls() == 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)
    assert proc.returncode == 0
    return vm.log.read_text()


def test_supervisor_on_sigterm_waits_for_training_and_leaves_no_note(vm):
    """Preemption: the supervisor must exit quietly so the next boot simply continues."""
    vm.orchestrator_exits(0, sleep=30)
    vm.system_state("stopping")
    log = _sigterm_supervisor_mid_run(vm)
    assert "stop signal received" in log and "The next boot continues automatically" in log
    assert not vm.note.exists(), "a preempted VM must NOT say it stopped on purpose, or the watcher would not restart it"
    assert vm.n_calls() == 1


def test_supervisor_stopped_by_hand_says_the_vm_is_still_billing(vm):
    vm.orchestrator_exits(0, sleep=30)
    vm.system_state("running")  # SIGTERM, but the machine is not shutting down: `systemctl stop mgpt`
    log = _sigterm_supervisor_mid_run(vm)
    assert "NOT shutting down" in log and "STILL RUNNING AND BILLING" in log
    assert not vm.note.exists() and vm.n_calls() == 1


def test_supervisor_does_not_start_a_new_attempt_after_a_stop_arrives_between_attempts(vm):
    """A stop signal during the pause between retries must end the loop, not launch another orchestrator
    that would then be killed without ever being told to save."""
    vm.orchestrator_exits(1)  # crashes at once, then the supervisor pauses before retrying
    vm.system_state("stopping")
    proc = subprocess.Popen(["bash", str(CLOUD / "supervisor.sh")], env=vm.env(MGPT_SUPERVISOR_RETRY_SLEEP="20"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + 30
    while "unexpected exit; restart 1/4" not in (vm.log.read_text() if vm.log.exists() else "") and time.monotonic() < deadline:
        time.sleep(0.05)
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)
    assert proc.returncode == 0
    assert time.monotonic() - t0 < 10, "the pause must be interruptible"
    assert vm.n_calls() == 1, "no second orchestrator may be started once a stop has arrived"
    assert not vm.note.exists()


def test_supervisor_retries_the_note_upload(vm, fake_gcloud):
    vm.orchestrator_exits(0)
    out = vm.run(FAKE_GCLOUD_FAIL_FIRST="2")
    assert out.returncode == 0
    assert "experiment complete" in vm.note.read_text()
    assert vm.log.read_text().count("could not upload VM_EXIT.txt") == 2


# ---------------------------------------------------------------------------
# startup.sh (what the VM runs on every boot), with stand-ins for everything it calls
# ---------------------------------------------------------------------------


class Boot:
    """A pretend VM boot: stub curl (metadata), uv, nvidia-smi, systemd-run, systemctl, shutdown; fake gcloud."""

    SHA = "abc123def456"

    def __init__(self, tmp_path: Path, fake_root: Path):
        self.tmp, self.fake_root = tmp_path, fake_root
        self.root = tmp_path / "opt mgpt"  # a space on purpose
        self.bin = tmp_path / "stubs"
        self.bin.mkdir()
        self.record = tmp_path / "record"
        self.record.mkdir()
        self.meta = {
            "mgpt-bucket": "bucket", "mgpt-prefix": "mgpt", "mgpt-code": self.SHA,
            "mgpt-experiment": "configs/ladder.yaml", "mgpt-exp-name": "ladder", "mgpt-stage": "all",
            "mgpt-needs-gpu": "0", "mgpt-usd-per-hour": "1.5", "mgpt-max-usd": "60", "mgpt-keep-alive": "0",
        }
        (fake_root / "bucket").mkdir(exist_ok=True)
        self.note = fake_root / "bucket" / "mgpt" / "experiments" / "ladder" / "VM_EXIT.txt"
        gcloud = Path(os.environ["PATH"].split(os.pathsep)[0]) / "gcloud"  # the fake, from the fixture
        self._stub("gcloud", f'exec "{gcloud}" "$@"')
        # Metadata server: the last path component of the URL is the attribute name.
        self._stub("curl", f'''
url=""; for a in "$@"; do url="$a"; done
f="{self.record}/meta/${{url##*/}}"
[ -f "$f" ] && cat "$f" || exit 22''')
        # `uv sync` creates the venv; its python reports torch/CUDA according to the test's wishes.
        self._stub("uv", f'''
echo "uv $*" >> "{self.record}/uv.log"
[ -f "{self.record}/uv-fails" ] && exit 1
if [ "$1" = "sync" ]; then
  mkdir -p .venv/bin
  printf '#!/bin/bash\\ncase "$*" in *cuda*) [ -f "{self.record}/no-cuda" ] && exit 1 ;; esac\\nexit 0\\n' > .venv/bin/python
  chmod +x .venv/bin/python
fi''')
        self._stub("nvidia-smi", f'[ -f "{self.record}/no-gpu" ] && exit 9; echo "A100, 40960 MiB, 570.0"')
        self._stub("systemd-run", f'''
echo call >> "{self.record}/systemd-run.calls"
case "$*" in *OOMPolicy*) [ -f "{self.record}/old-systemd" ] && {{ echo "Unknown assignment: OOMPolicy=continue" >&2; exit 1; }} ;; esac
printf "%s\\n" "$@" > "{self.record}/systemd-run.args"''')
        self._stub("systemctl", f'echo "$*" >> "{self.record}/systemctl.log"; case "$1" in is-active) [ -f "{self.record}/unit-active" ] && exit 0 || exit 3 ;; esac; exit 0')
        self._stub("shutdown", f'echo "$*" >> "{self.record}/shutdown.log"')
        self.write_meta()

    def _stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text("#!/bin/bash\n" + body.strip() + "\n")
        path.chmod(0o755)

    def write_meta(self) -> None:
        d = self.record / "meta"
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        d.mkdir(exist_ok=True)
        for k, v in self.meta.items():
            (d / k).write_text(v)

    def flag(self, name: str, on: bool = True) -> None:
        f = self.record / name
        f.touch() if on else f.unlink(missing_ok=True)

    def put_code(self, files: dict[str, str] | None = None) -> None:
        files = files if files is not None else {"configs/ladder.yaml": "name: ladder\n", "cloud/supervisor.sh": "#!/bin/bash\n"}
        src = self.tmp / "src"
        for rel, text in files.items():
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_text(text)
        dest = self.fake_root / "bucket" / "mgpt" / "code"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest / f"{self.SHA}.tar.gz", "w:gz") as tar:
            for rel in files:
                tar.add(src / rel, arcname=rel)

    def run(self, timeout: float = 120) -> subprocess.CompletedProcess:
        env = dict(os.environ, MGPT_TEST_ROOT=str(self.root), MGPT_TEST_BIN=str(self.bin), MGPT_TEST_HOME=str(self.tmp),
                   MGPT_TEST_LOG=str(self.tmp / "startup.log"), MGPT_TEST_GPU_TRIES="3")
        return subprocess.run(["bash", str(CLOUD / "startup.sh")], env=env, capture_output=True, text=True, timeout=timeout)

    def read(self, name: str) -> str:
        f = self.record / name
        return f.read_text() if f.exists() else ""

    @property
    def code_dir(self) -> Path:
        return self.root / f"code-{self.SHA}"


@pytest.fixture
def boot(tmp_path, fake_gcloud) -> Boot:
    return Boot(tmp_path, fake_gcloud)


def test_startup_happy_path_installs_once_and_hands_over_to_systemd(boot):
    boot.put_code()
    out = boot.run()
    assert out.returncode == 0, out.stdout + out.stderr
    assert (boot.code_dir / "configs" / "ladder.yaml").exists() and (boot.code_dir / "cloud" / "supervisor.sh").exists()
    assert boot.read("uv.log").count("uv sync --frozen --no-dev") == 1
    args = boot.read("systemd-run.args").splitlines()
    assert "--unit=mgpt" in args and "--property=KillMode=control-group" in args and "--property=TimeoutStopSec=28" in args
    for prop in ("OOMPolicy=continue", "Restart=on-failure", "After=network-online.target"):
        assert f"--property={prop}" in args, prop
    for expected in ("--setenv=MGPT_MIRROR=gs://bucket/mgpt", "--setenv=MGPT_EXPERIMENT=configs/ladder.yaml",
                     "--setenv=MGPT_EXP_NAME=ladder", "--setenv=MGPT_STAGE=all", f"--setenv=MGPT_CODE_VERSION={boot.SHA}",
                     "--setenv=MGPT_USD_PER_HOUR=1.5", "--setenv=MGPT_MAX_USD=60", f"--setenv=MGPT_ROOT={boot.root}",
                     f"--setenv=MGPT_CODE_DIR={boot.code_dir}"):
        assert expected in args, expected
    assert args[-2:] == ["/bin/bash", str(boot.code_dir / "cloud" / "supervisor.sh")]
    assert not boot.note.exists() and not boot.read("shutdown.log")
    assert "startup complete" in out.stdout

    # Second boot (after a preemption): nothing is downloaded or installed again; the supervisor is started again.
    (boot.fake_root / "bucket" / "mgpt" / "code" / f"{boot.SHA}.tar.gz").unlink()  # would fail if it tried to re-fetch
    (boot.record / "systemd-run.args").unlink()
    out = boot.run()
    assert out.returncode == 0, out.stdout + out.stderr
    assert boot.read("uv.log").count("uv sync") == 1
    assert "--unit=mgpt" in boot.read("systemd-run.args")


def test_startup_falls_back_to_basic_systemd_options_on_an_old_systemd(boot):
    boot.put_code()
    boot.flag("old-systemd")
    out = boot.run()
    assert out.returncode == 0, out.stdout + out.stderr
    assert "refused the extended options" in out.stdout
    args = boot.read("systemd-run.args").splitlines()
    assert "--unit=mgpt" in args and "--property=KillMode=control-group" in args
    assert not any("OOMPolicy" in a or "Restart=" in a for a in args)
    assert boot.read("systemd-run.calls").count("call") == 2 and not boot.read("shutdown.log")


def test_startup_does_nothing_on_a_vm_without_our_metadata(boot):
    boot.meta = {}
    boot.write_meta()
    out = boot.run()
    assert out.returncode == 0 and "nothing to do" in out.stdout
    assert not boot.read("systemd-run.args") and not boot.read("shutdown.log")


def test_startup_does_not_start_a_second_supervisor(boot):
    boot.put_code()
    boot.flag("unit-active")
    out = boot.run()
    assert out.returncode == 0 and "already running" in out.stdout and not boot.read("systemd-run.args")


@pytest.mark.parametrize(
    "scenario,reason",
    [
        ("no-code", "could not download gs://bucket/mgpt/code/abc123def456.tar.gz"),
        ("no-experiment-file", "experiment file configs/ladder.yaml is not in the code archive"),
        ("uv-fails", "uv sync failed"),
        ("no-gpu", "no working NVIDIA driver"),
        ("no-cuda", "PyTorch cannot use the GPU"),
    ],
)
def test_startup_failures_leave_a_note_and_power_off_instead_of_billing(boot, scenario, reason):
    if scenario == "no-experiment-file":
        boot.put_code({"cloud/supervisor.sh": "#!/bin/bash\n"})
    elif scenario != "no-code":
        boot.put_code()
    if scenario in ("no-gpu", "no-cuda"):
        boot.meta["mgpt-needs-gpu"] = "1"
        boot.write_meta()
    if scenario in ("uv-fails", "no-gpu", "no-cuda"):
        boot.flag(scenario)
    out = boot.run()
    assert out.returncode == 1, out.stdout + out.stderr
    fatal = next(ln for ln in out.stdout.splitlines() if "FATAL:" in ln)
    assert reason in fatal
    note = boot.note.read_text()
    assert reason in note and "turned itself off during startup" in note and "last lines of the startup log" in note
    assert "-h +1" in boot.read("shutdown.log"), "a VM that cannot start the experiment must power itself off"
    assert not boot.read("systemd-run.args"), "and must not start training"


def test_startup_with_a_working_gpu(boot):
    boot.put_code()
    boot.meta["mgpt-needs-gpu"] = "1"
    boot.write_meta()
    out = boot.run()
    assert out.returncode == 0, out.stdout + out.stderr
    assert "A100, 40960 MiB" in out.stdout and "--unit=mgpt" in boot.read("systemd-run.args")
