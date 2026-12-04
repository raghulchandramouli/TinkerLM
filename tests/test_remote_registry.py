import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tinkerllm.remote import (
    get_job,
    jobs,  # noqa: F401
    list_jobs,
    register_job,
)

pytestmark = pytest.mark.remote

ROOT = Path(__file__).resolve().parents[1]


def test_builtin_job_registered():
    assert "train_gpt2" in list_jobs()
    assert get_job("train_gpt2").gpu == "T4"
    assert "smoke_verify" in list_jobs()
    assert get_job("smoke_verify").gpu is None


def test_register_and_duplicate():
    @register_job("tmp_job", gpu="A10G")
    def f():
        return 1

    assert f() == 1
    assert get_job("tmp_job").fn is f
    with pytest.raises(ValueError):
        register_job("tmp_job")(f)


def test_unknown_job():
    with pytest.raises(KeyError):
        get_job("nope")


def test_smoke_verify_runs_locally():
    result = get_job("smoke_verify").fn(steps=2, seed=0)
    assert result["ok"] is True
    assert result["steps"] == 2
    assert math.isfinite(result["final_loss"])


def test_train_gpt2_runs_locally():
    losses = get_job("train_gpt2").fn(steps=2, seed=0)
    assert len(losses) == 2
    assert all(math.isfinite(loss) for loss in losses)


@pytest.mark.modal
def test_modal_smoke_remote():
    if os.environ.get("TINKERLLM_RUN_MODAL") != "1":
        pytest.skip("Set TINKERLLM_RUN_MODAL=1 to run the live Modal smoke check")
    modal_bin = shutil.which("modal")
    if modal_bin is None:
        pytest.skip("modal CLI not installed (pip install -e '.[modal]')")

    proc = subprocess.run(
        [modal_bin, "run", str(ROOT / "src/tinkerllm/remote/modal_app.py"), "--name", "smoke_verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Modal smoke run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "'ok': True" in proc.stdout or '"ok": true' in proc.stdout.lower()
