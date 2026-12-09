import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.position.alibi import ALiBi
from tinkerllm.nn.position.rope import RotaryEmbedding


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention (Ainslie et al., 2023).

    - `kv_heads == heads`: standard Multi-Head Attention (MHA)
    - `kv_heads == 1`: Multi-Query Attention (MQA)
    - `1 < kv_heads < heads`: Grouped-Query Attention (GQA)
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        kv_heads: int | None = None,
        dropout: float = 0.0,
        bias: bool = False,
        rope: RotaryEmbedding | None = None,
        alibi: ALiBi | None = None,
        window_size: int | None = None,
    ):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if heads < 1 or dim % heads != 0:
            raise ValueError(f"dim must be divisible by heads (dim: {dim}, heads: {heads})")
        if kv_heads < 1 or heads % kv_heads != 0:
            raise ValueError(
                f"heads must be divisible by kv_heads (heads: {heads}, kv_heads: {kv_heads})"
            )
        if alibi is not None and alibi.heads != heads:
            raise ValueError(f"alibi.heads ({alibi.heads}) must match heads ({heads})")
        if window_size is not None and window_size < 1:
            raise ValueError(f"window_size must be >= 1 (got {window_size})")

        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.groups = heads // kv_heads
        self.dropout = dropout
        self.rope = rope
        self.alibi = alibi
        self.window_size = window_size

        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, dim = x.shape
        q = self.q_proj(x).view(batch, time, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k)

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        if self.alibi is not None:
            scores = scores + self.alibi(time, device=x.device, dtype=scores.dtype)

        mask = torch.ones(time, time, device=x.device, dtype=torch.bool).tril()
        if self.window_size is not None:
            mask = mask.triu(diagonal=-(self.window_size - 1))
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = F.dropout(weights, self.dropout, training=self.training)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, time, dim)
        return self.out_proj(out)


class MultiQueryAttention(GroupedQueryAttention):
    """Causal Multi-Query Attention (Shazeer, 2019): GQA with `kv_heads=1`."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dropout: float = 0.0,
        bias: bool = False,
        rope: RotaryEmbedding | None = None,
        alibi: ALiBi | None = None,
        window_size: int | None = None,
    ):
        super().__init__(
            dim=dim,
            heads=heads,
            kv_heads=1,
            dropout=dropout,
            bias=bias,
            rope=rope,
            alibi=alibi,
            window_size=window_size,
        )


class SlidingWindowAttention(GroupedQueryAttention):
    """Causal Sliding-Window Attention (Mistral; Jiang et al., 2023)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        window_size: int,
        kv_heads: int | None = None,
        dropout: float = 0.0,
        bias: bool = False,
        rope: RotaryEmbedding | None = None,
        alibi: ALiBi | None = None,
    ):
        super().__init__(
            dim=dim,
            heads=heads,
            kv_heads=kv_heads,
            dropout=dropout,
            bias=bias,
            rope=rope,
            alibi=alibi,
            window_size=window_size,
        )
