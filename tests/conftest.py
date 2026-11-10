"""Shared test fixtures."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

# One CPU thread everywhere -- in this process AND in every trainer subprocess
# the tests launch (they inherit the environment). Floating-point sums are
# grouped differently at different thread counts, which changes results in the
# last bit; the resume tests compare runs bit for bit, so the thread count has
# to be the same for all of them. Must be set before torch is imported.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
# Retries back off for seconds in production; in tests (including subprocesses) make them instant.
os.environ["MGPT_RETRY_DELAY_SCALE"] = "0.001"

import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
FAKE_GCLOUD = Path(__file__).resolve().parent / "fake_gcloud.py"


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)
    assert torch.get_num_threads() == 1
    yield


@pytest.fixture
def fake_gcloud(tmp_path, monkeypatch):
    """A stand-in for the `gcloud` CLI that stores gs:// objects in a local folder.

    Returns the folder acting as "the cloud". Failure injection is controlled
    through the FAKE_GCLOUD_FAIL_* environment variables (see fake_gcloud.py).
    """
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    cloud_root = tmp_path / "fakecloud"
    cloud_root.mkdir()
    shim = bin_dir / "gcloud"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_GCLOUD}" "$@"\n')
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GCLOUD_ROOT", str(cloud_root))
    return cloud_root
