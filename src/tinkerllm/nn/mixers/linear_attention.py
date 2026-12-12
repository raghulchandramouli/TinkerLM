from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.mixers._recurrent import (
    accumulation_dtype,
    check_sequence,
    token_sequence,
)


class LinearAttentionState(NamedTuple):
    """Running key/value outer products and key sums per head."""

    memory: torch.Tensor
    normalizer: torch.Tensor


class LinearAttention(nn.Module):
    """Normalized causal linear attention with the positive ELU + 1 feature map."""

    def __init__(self, dim: int, heads: int = 4, eps: float = 1e-6):
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads:
            raise ValueError("dim must be positive and divisible by heads")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.eps = eps
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prefill(x)[0]

    def prefill(
        self, x: torch.Tensor, state: LinearAttentionState | None = None
    ) -> tuple[torch.Tensor, LinearAttentionState]:
        check_sequence(x, self.dim)
        batch, time, _ = x.shape
        qkv = self.qkv(x).reshape(batch, time, 3, self.heads, self.head_dim)
        q, k, v = qkv.to(accumulation_dtype(qkv)).unbind(dim=2)
        q, k = F.elu(q) + 1, F.elu(k) + 1

        memory = (k.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=1)
        normalizer = k.cumsum(dim=1)
        if state is not None:
            if state.memory.shape != memory[:, 0].shape:
                raise ValueError("linear attention memory has the wrong shape")
            if state.normalizer.shape != normalizer[:, 0].shape:
                raise ValueError("linear attention normalizer has the wrong shape")
            memory = memory + state.memory.unsqueeze(1)
            normalizer = normalizer + state.normalizer.unsqueeze(1)

        numerator = (q.unsqueeze(-2) @ memory).squeeze(-2)
        denominator = (q * normalizer).sum(dim=-1, keepdim=True)
        out = numerator / (denominator + self.eps)
        next_state = LinearAttentionState(
            memory[:, -1].clone(), normalizer[:, -1].clone()
        )
        return self.out_proj(
            out.reshape(batch, time, self.dim).to(qkv.dtype)
        ), next_state

    def step(
        self, x: torch.Tensor, state: LinearAttentionState | None = None
    ) -> tuple[torch.Tensor, LinearAttentionState]:
        out, state = self.prefill(token_sequence(x, self.dim), state)
        return out.squeeze(1), state
