from typing import NamedTuple

import torch
from torch import nn

from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


class LoopKV(NamedTuple):
    """Projected keys and values, each (batch, heads, time, head_dim)."""

    key: torch.Tensor
    value: torch.Tensor

    def append(self, other: "LoopKV") -> "LoopKV":
        return LoopKV(
            torch.cat((self.key, other.key), dim=2),
            torch.cat((self.value, other.value), dim=2),
        )


class LoopKVProjection(nn.Module):
    """Write once at the source position. All readers reuse the rotated keys."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        if heads < 1 or dim < 1 or dim % heads:
            raise ValueError("dim must be positive and divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.proj = nn.Linear(dim, 2 * dim, bias=False)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor, offset: int = 0) -> LoopKV:
        kv = self.proj(x).unflatten(-1, (2, self.heads, self.head_dim))
        k, v = kv.transpose(1, 3).unbind(2)
        return LoopKV(self.rope.rotate(self.k_norm(k), offset), v)


class MoLA(nn.Module):
    """Mixture-of-Loops Attention with one softmax over sequence and depth.

    For position t, read memory at j < t (or the layer's own prefix in the
    first loop). Read each supplied depth source and the current writer
    once at t. The returned local KV can serve as a later depth source.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.kv = LoopKVProjection(dim, heads)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.kv.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _query(self, x: torch.Tensor, offset: int) -> torch.Tensor:
        q = self.q_proj(x).unflatten(-1, (self.kv.heads, self.kv.head_dim))
        q = self.kv.rope.rotate(self.q_norm(q.transpose(1, 2)), offset)
        return q * self.kv.head_dim**-0.5

    def _sequence_scores(
        self, q: torch.Tensor, source: LoopKV, offset: int, *, inclusive: bool
    ) -> torch.Tensor:
        if source.key.shape != source.value.shape or (
            source.key.ndim != 4
            or source.key.shape[:2] != q.shape[:2]
            or source.key.size(-1) != q.size(-1)
        ):
            raise ValueError("KV must match the query batch, heads and head width")
        scores = q @ source.key.transpose(-1, -2)
        positions = offset + torch.arange(q.size(2), device=q.device)
        keys = torch.arange(source.key.size(2), device=q.device)
        visible = keys < positions[:, None] + int(inclusive)
        return scores.masked_fill(~visible, -torch.inf)

    def forward(
        self,
        x: torch.Tensor,
        memory: LoopKV | None = None,
        *,
        depth: tuple[LoopKV, ...] = (),
        offset: int = 0,
    ) -> tuple[torch.Tensor, LoopKV]:
        q = self._query(x, offset)
        local = self.kv(x, offset)
        source = local if memory is None else memory
        scores = self._sequence_scores(
            q, source, 0 if memory is None else offset, inclusive=False
        )
        writers = (*depth, local)
        keys = torch.stack([w.key for w in writers], dim=-2)
        values = torch.stack([w.value for w in writers], dim=-2)
        depth_scores = (q.unsqueeze(-2) * keys).sum(-1)
        weights = torch.cat((scores, depth_scores), dim=-1).softmax(-1)
        seq, same = weights.split((scores.size(-1), len(writers)), dim=-1)
        out = seq @ source.value + (same.unsqueeze(-1) * values).sum(-2)
        return self.out_proj(out.transpose(1, 2).flatten(2)), local

    def cross_attention(
        self, x: torch.Tensor, memory: LoopKV, offset: int = 0
    ) -> torch.Tensor:
        """Read the encoder through j <= t, with no decoder self-attention."""
        if memory.key.size(2) < offset + x.size(1):
            raise ValueError("decoder memory must include each current position")
        q = self._query(x, offset)
        scores = self._sequence_scores(q, memory, offset, inclusive=True)
        out = scores.softmax(-1) @ memory.value
        return self.out_proj(out.transpose(1, 2).flatten(2))
