import math

import torch
from torch import nn

from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


class DifferentialAttention(nn.Module):
    """Causal Differential Attention (Ye et al., 2024).

    Each head pairs two Q/K maps of width dim / (2 * heads) and shares
    a value stream of twice that width. Lambda is shared across the layer.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        kv_heads: int | None = None,
        layer_idx: int = 0,
        dropout: float = 0.0,
        rope: RotaryEmbedding | None = None,
    ):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if dim < 1 or heads < 1 or dim % (2 * heads):
            raise ValueError(
                "dim must be positive and divisible by twice the number of heads"
            )
        if kv_heads < 1 or heads % kv_heads:
            raise ValueError("heads must be divisible by a positive kv_heads")
        if layer_idx < 0:
            raise ValueError("layer_idx must be >= 0")

        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // (2 * heads)
        self.groups = heads // kv_heads
        self.rope = rope
        self.dropout = nn.Dropout(dropout)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim // self.groups, bias=False)
        self.v_proj = nn.Linear(dim, dim // self.groups, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.lambda_q1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.head_norm = RMSNorm(2 * self.head_dim, eps=1e-5)

    def attention_lambda(self) -> torch.Tensor:
        dtype = torch.promote_types(self.lambda_q1.dtype, torch.float32)
        first = (self.lambda_q1.to(dtype) * self.lambda_k1.to(dtype)).sum().exp()
        second = (self.lambda_q2.to(dtype) * self.lambda_k2.to(dtype)).sum().exp()
        return first - second + self.lambda_init

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, _ = x.shape
        q = (
            self.q_proj(x)
            .view(batch, time, 2 * self.heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch, time, 2 * self.kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch, time, self.kv_heads, 2 * self.head_dim)
            .transpose(1, 2)
        )
        if self.rope is not None:
            q, k = self.rope(q, k)

        q = q.unflatten(1, (self.heads, 2))
        k = k.unflatten(1, (self.kv_heads, 2))
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        scores = (q @ k.transpose(-1, -2)) * (self.head_dim**-0.5)
        mask = torch.ones(time, time, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = scores.softmax(
            dim=-1, dtype=torch.promote_types(scores.dtype, torch.float32)
        )
        first, second = probs.unbind(dim=2)
        weights = self.dropout(first - self.attention_lambda() * second)
        out = weights.to(v.dtype) @ v
        out = self.head_norm(out) * (1 - self.lambda_init)
        return self.out_proj(out.transpose(1, 2).reshape(batch, time, self.dim))
