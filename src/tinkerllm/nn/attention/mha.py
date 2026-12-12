import torch
import torch.nn.functional as F
from torch import nn

KVCache = tuple[torch.Tensor, torch.Tensor]


class MultiHeadAttention(nn.Module):
    """Causal multi-head attention with optional per-head key and value caches."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads:
            raise ValueError(
                f"dim must be divisible by heads (dim: {dim}, heads: {heads})"
            )
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prefill(x)[0]

    def prefill(
        self, x: torch.Tensor, state: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        """Append a sequence and return outputs and KV of shape [B, H, total_time, D/H]."""
        batch, time, dim = x.shape
        if not time:
            raise ValueError("prefill requires at least one token")
        qkv = self.qkv(x).view(batch, time, 3, self.heads, self.head_dim)
        q, k, v = qkv.transpose(1, 3).unbind(dim=2)
        if state is not None:
            keys, values = state
            if (
                keys.ndim != 4
                or keys.shape != values.shape
                or keys.shape
                != (
                    batch,
                    self.heads,
                    keys.size(2),
                    self.head_dim,
                )
            ):
                raise ValueError("key and value caches must match batch and head sizes")
            k = torch.cat((keys, k), dim=2)
            v = torch.cat((values, v), dim=2)

        scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        positions = torch.arange(k.size(2), device=x.device)
        causal = positions <= positions[-time:, None]
        scores = scores.masked_fill(~causal, float("-inf"))
        weights = F.dropout(
            F.softmax(scores, dim=-1), self.dropout, training=self.training
        )
        out = (weights @ v).transpose(1, 2).reshape(batch, time, dim)
        return self.out_proj(out), (k, v)

    def step(
        self, x: torch.Tensor, state: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        out, state = self.prefill(x.unsqueeze(1), state)
        return out.squeeze(1), state
