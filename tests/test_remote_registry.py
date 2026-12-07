import importlib
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from tinkerllm.remote import (
    get_job,
    jobs,
    list_jobs,
    parse_job_args,
    register_job,
    validate_job_call,
)
from tinkerllm.training.loop import pick_device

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
    with pytest.raises(KeyError, match="available:"):
        get_job("nope")


def test_parse_job_args_flags_and_kwargs():
    name, kwargs = parse_job_args(
        ["--name", "train_gpt2", "--kwargs", '{"steps": 5, "lr": 0.001}', "--steps", "10", "--seed=7"]
    )
    assert name == "train_gpt2"
    assert kwargs == {"steps": 10, "lr": 0.001, "seed": 7}


def test_parse_job_args_rejects_malformed_inputs():
    with pytest.raises(TypeError, match="JSON object"):
        parse_job_args(["--name", "train_gpt2", "--kwargs", "[1, 2]"])
    with pytest.raises(ValueError, match="positional"):
        parse_job_args(["--name", "train_gpt2", "extra"])
    with pytest.raises(ValueError, match="missing value"):
        parse_job_args(["--name", "train_gpt2", "--steps"])


def test_validate_job_call():
    spec = validate_job_call("train_gpt2", {"steps": 4, "lr": 1e-3}, available={"train_gpt2": object()})
    assert spec.name == "train_gpt2"

    with pytest.raises(KeyError, match="available: \\['train_gpt2'\\]"):
        validate_job_call("missing", {}, available={"train_gpt2": object()})

    with pytest.raises(TypeError, match="invalid arguments"):
        validate_job_call("train_gpt2", {"stpes": 4})


def test_smoke_verify_runs_locally():
    result = get_job("smoke_verify").fn(steps=2, seed=0)
    assert result["ok"] is True
    assert result["steps"] == 2
    assert math.isfinite(result["final_loss"])
    assert result["device"] in {"cpu", "mps", "cuda"}


def test_train_gpt2_runs_locally_and_is_deterministic():
    first = get_job("train_gpt2").fn(steps=2, seed=7, device="cpu")
    second = get_job("train_gpt2").fn(steps=2, seed=7, device="cpu")
    assert len(first) == 2
    assert all(math.isfinite(loss) for loss in first)
    assert first == pytest.approx(second)


def test_train_gpt2_uses_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pick_device() == torch.device("cuda")

    captured: dict[str, object] = {}

    def fake_train_steps(model, batch, steps, lr, seed, device=None):
        resolved = pick_device() if device is None else torch.device(device)
        captured["device"] = resolved
        captured["steps"] = steps
        captured["lr"] = lr
        captured["seed"] = seed
        return [1.0] * steps

    monkeypatch.setattr(jobs, "train_steps", fake_train_steps)
    losses = jobs.train_gpt2(steps=3, lr=1e-3, seed=42)
    assert losses == [1.0, 1.0, 1.0]
    assert captured == {"device": torch.device("cuda"), "steps": 3, "lr": 1e-3, "seed": 42}


def test_modal_app_registration_and_entrypoint_dispatch(monkeypatch):
    recorded_functions: dict[str, dict[str, object]] = {}
    recorded_calls: list[tuple[str, dict[str, object]]] = []

    class FakeImage:
        @classmethod
        def debian_slim(cls, python_version: str):
            return cls()

        def pip_install(self, *pkgs: str):
            return self

        def add_local_dir(self, local_path, remote_path, copy: bool = False):
            return self

        def env(self, mapping: dict[str, str]):
            return self

    class FakeRemoteFn:
        def __init__(self, name: str, fn):
            self.name = name
            self.fn = fn

        def remote(self, **kwargs):
            recorded_calls.append((self.name, kwargs))
            return self.fn(**kwargs)

    class FakeApp:
        def __init__(self, name: str, image=None):
            self.name = name
            self.image = image

        def function(self, *, gpu=None, timeout=None, name=None, serialized=False):
            def deco(fn):
                recorded_functions[name] = {
                    "gpu": gpu,
                    "timeout": timeout,
                    "serialized": serialized,
                }
                return FakeRemoteFn(name, fn)

            return deco

        def local_entrypoint(self):
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.Image = FakeImage
    fake_modal.App = FakeApp

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    sys.modules.pop("tinkerllm.remote.modal_app", None)
    modal_app = importlib.import_module("tinkerllm.remote.modal_app")

    assert recorded_functions["train_gpt2"]["gpu"] == "T4"
    assert recorded_functions["train_gpt2"]["serialized"] is True
    assert recorded_functions["smoke_verify"]["gpu"] is None

    result = modal_app.main("--name", "smoke_verify", "--steps", "3", "--seed", "1")
    assert result["ok"] is True
    assert result["steps"] == 3
    assert recorded_calls == [("smoke_verify", {"steps": 3, "seed": 1})]

    with pytest.raises(KeyError, match="available:"):
        modal_app.main("--name", "does_not_exist")

    with pytest.raises(TypeError, match="invalid arguments"):
        modal_app.main("--name", "smoke_verify", "--bad-flag", "1")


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
