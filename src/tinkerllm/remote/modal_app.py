"""Run registered jobs on Modal. Requires: pip install -e ".[modal]" && modal setup

Usage:
    modal run src/tinkerllm/remote/modal_app.py --name train_gpt2
    modal run src/tinkerllm/remote/modal_app.py --name train_gpt2 --steps 10 --lr 1e-3 --seed 42
    modal run src/tinkerllm/remote/modal_app.py --name smoke_verify --kwargs '{"steps": 3}'
"""

from pathlib import Path

import modal

from tinkerllm.remote import jobs  # noqa: F401  (registers built-in jobs)
from tinkerllm.remote.registry import (
    get_job,
    list_jobs,
    parse_job_args,
    validate_job_call,
)

ROOT = Path(__file__).resolve().parents[3]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.2")
    .add_local_dir(ROOT / "src", "/root/src", copy=True)
    .env({"PYTHONPATH": "/root/src"})
)
app = modal.App("tinkerllm", image=image)

_remote = {}
for _name in list_jobs():
    _spec = get_job(_name)
    _remote[_name] = app.function(
        gpu=_spec.gpu, timeout=_spec.timeout, name=_name, serialized=True
    )(_spec.fn)


@app.local_entrypoint()
def main(*arglist: str):
    name, job_kwargs = parse_job_args(arglist)
    validate_job_call(name, job_kwargs, available=_remote)
    result = _remote[name].remote(**job_kwargs)
    print(result)
    return result
