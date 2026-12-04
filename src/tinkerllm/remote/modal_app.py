"""Run registered jobs on Modal. Requires: pip install -e ".[modal]" && modal setup

Usage:
    modal run src/tinkerllm/remote/modal_app.py --name train_gpt2
"""

from pathlib import Path

import modal

from tinkerllm.remote import jobs  # noqa: F401  (registers built-in jobs)
from tinkerllm.remote.registry import get_job, list_jobs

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
def main(name: str):
    print(_remote[name].remote())
