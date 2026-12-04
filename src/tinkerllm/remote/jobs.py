"""Built-in jobs. Add new ones with @register_job."""

import torch

from tinkerllm.architectures.gpt2 import build_gpt2
from tinkerllm.remote.registry import register_job
from tinkerllm.training.loop import train_steps


@register_job("train_gpt2", gpu="T4")
def train_gpt2(steps: int = 20, lr: float = 3e-4, seed: int = 0) -> list[float]:
    model = build_gpt2(vocab_size=256)
    batch = torch.randint(0, 256, (8, 64))
    return train_steps(model, batch, steps=steps, lr=lr, seed=seed)


@register_job("smoke_verify", gpu=None, timeout=120)
def smoke_verify(steps: int = 2, seed: int = 0) -> dict[str, float | int | bool]:
    model = build_gpt2(vocab_size=32, dim=32, heads=2, depth=1, max_seq_len=16)
    batch = torch.randint(0, 32, (2, 8))
    losses = train_steps(model, batch, steps=steps, lr=1e-3, seed=seed)
    return {"ok": len(losses) == steps, "steps": steps, "final_loss": losses[-1]}
