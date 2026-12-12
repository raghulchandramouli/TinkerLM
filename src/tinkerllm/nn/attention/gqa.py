import math

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.alibi import ALiBi
from tinkerllm.nn.position.rope import RotaryEmbedding


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention (Ainslie et al., 2023).

    - `kv_heads == heads`: standard Multi-Head Attention (MHA)
    - `kv_heads == 1`: Multi-Query Attention (MQA)
    - `1 < kv_heads < heads`: Grouped-Query Attention (GQA)

    `qkv_bias` overrides `bias` for Q/K/V while the output follows `bias`.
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
        qk_norm: bool = False,
        attn_logit_softcap: float | None = None,
        *,
        qkv_bias: bool | None = None,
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
        if attn_logit_softcap is not None and not 0 < attn_logit_softcap < math.inf:
            raise ValueError("attn_logit_softcap must be finite and positive")

        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.groups = heads // kv_heads
        self.dropout = dropout
        self.rope = rope
        self.alibi = alibi
        self.window_size = window_size
        self.attn_logit_softcap = attn_logit_softcap

        qkv_bias = bias if qkv_bias is None else qkv_bias
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, dim = x.shape
        q = self.q_proj(x).view(batch, time, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.rope is not None:
            q, k = self.rope(q, k)

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        if self.alibi is not None:
            scores = scores + self.alibi(time, device=x.device, dtype=scores.dtype)
        if self.attn_logit_softcap is not None:
            scores = self.attn_logit_softcap * torch.tanh(scores / self.attn_logit_softcap)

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
        qk_norm: bool = False,
        attn_logit_softcap: float | None = None,
        *,
        qkv_bias: bool | None = None,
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
            qk_norm=qk_norm,
            attn_logit_softcap=attn_logit_softcap,
            qkv_bias=qkv_bias,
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
        qk_norm: bool = False,
        attn_logit_softcap: float | None = None,
        *,
        qkv_bias: bool | None = None,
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
            qk_norm=qk_norm,
            attn_logit_softcap=attn_logit_softcap,
            qkv_bias=qkv_bias,
        )
