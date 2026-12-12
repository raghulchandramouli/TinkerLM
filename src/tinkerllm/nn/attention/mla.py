from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


class MLACache(NamedTuple):
    """Compressed latents and optional rotated shared keys in [batch, time, width]."""

    latent: torch.Tensor
    rotary_key: torch.Tensor | None


class MultiHeadLatentAttention(nn.Module):
    """Multi-head Latent Attention with optional decoupled RoPE.

    Compresses KV into a low-rank latent and an optional shared rotary key
    per token. Set qk_rope_head_dim to zero for NoPE.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None = None,
        rope_base: float = 10_000.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if heads < 1:
            raise ValueError(f"heads must be >= 1 (got {heads})")
        if kv_lora_rank < 1:
            raise ValueError(f"kv_lora_rank must be >= 1 (got {kv_lora_rank})")
        if qk_nope_head_dim < 1 or v_head_dim < 1:
            raise ValueError("qk_nope_head_dim and v_head_dim must be >= 1")
        if qk_rope_head_dim < 0 or qk_rope_head_dim % 2:
            raise ValueError(
                f"qk_rope_head_dim must be a nonnegative even integer (got {qk_rope_head_dim})"
            )
        if q_lora_rank is not None and q_lora_rank < 1:
            raise ValueError(f"q_lora_rank must be >= 1 (got {q_lora_rank})")

        self.dim = dim
        self.heads = heads
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.dropout = dropout
        self.rope = (
            RotaryEmbedding(head_dim=qk_rope_head_dim, base=rope_base)
            if qk_rope_head_dim
            else None
        )

        if q_lora_rank is None:
            self.q_down = None
            self.q_norm = None
            self.q_up = nn.Linear(dim, heads * self.qk_head_dim, bias=False)
        else:
            self.q_down = nn.Linear(dim, q_lora_rank, bias=False)
            self.q_norm = RMSNorm(q_lora_rank)
            self.q_up = nn.Linear(q_lora_rank, heads * self.qk_head_dim, bias=False)

        self.kv_down = nn.Linear(dim, kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(kv_lora_rank)
        self.kv_up = nn.Linear(
            kv_lora_rank, heads * (qk_nope_head_dim + v_head_dim), bias=False
        )
        self.k_rope_proj = (
            nn.Linear(dim, qk_rope_head_dim, bias=False) if self.rope else None
        )
        self.out_proj = nn.Linear(heads * v_head_dim, dim, bias=False)

    @property
    def kv_cache_dim(self) -> int:
        """Cached elements per token, including the shared rotary key when enabled."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prefill(x)[0]

    def prefill(
        self, x: torch.Tensor, state: MLACache | None = None
    ) -> tuple[torch.Tensor, MLACache]:
        batch, time, _ = x.shape
        if not time:
            raise ValueError("prefill requires at least one token")
        if state is not None and state.latent.ndim != 3:
            raise ValueError("MLA latent cache must have shape [batch, time, rank]")
        offset = 0 if state is None else state.latent.size(1)

        q_in = self.q_norm(self.q_down(x)) if self.q_down is not None else x
        q = (
            self.q_up(q_in)
            .view(batch, time, self.heads, self.qk_head_dim)
            .transpose(1, 2)
        )

        c_kv = self.kv_norm(self.kv_down(x))
        if state is not None:
            if state.latent.shape != (batch, offset, self.kv_lora_rank):
                raise ValueError("MLA latent cache has the wrong shape")
            c_kv = torch.cat((state.latent, c_kv), dim=1)
        kv = (
            self.kv_up(c_kv)
            .view(
                batch,
                offset + time,
                self.heads,
                self.qk_nope_head_dim + self.v_head_dim,
            )
            .transpose(1, 2)
        )
        k, v = kv.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)

        rotary_key = None
        if self.rope is not None:
            q_nope, q_rope = q.split(
                (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
            )
            q = torch.cat((q_nope, self.rope.rotate(q_rope, offset)), dim=-1)
            rotary_key = self.rope.rotate(
                self.k_rope_proj(x).unsqueeze(1), offset
            ).squeeze(1)
            if state is not None:
                if state.rotary_key is None or state.rotary_key.shape != (
                    batch,
                    offset,
                    self.qk_rope_head_dim,
                ):
                    raise ValueError("MLA rotary cache has the wrong shape")
                rotary_key = torch.cat((state.rotary_key, rotary_key), dim=1)
            k = torch.cat(
                (k, rotary_key.unsqueeze(1).expand(-1, self.heads, -1, -1)), dim=-1
            )
        elif state is not None and state.rotary_key is not None:
            raise ValueError("NoPE MLA expects a cache without rotary keys")

        scores = (q @ k.transpose(-2, -1)) * (self.qk_head_dim**-0.5)
        key_positions = torch.arange(offset + time, device=x.device)
        query_positions = torch.arange(offset, offset + time, device=x.device)
        scores = scores.masked_fill(
            key_positions > query_positions[:, None], -torch.inf
        )
        weights = F.dropout(
            F.softmax(scores, dim=-1), self.dropout, training=self.training
        )
        out = (
            (weights @ v)
            .transpose(1, 2)
            .reshape(batch, time, self.heads * self.v_head_dim)
        )
        return self.out_proj(out), MLACache(c_kv, rotary_key)

    def step(
        self, x: torch.Tensor, state: MLACache | None = None
    ) -> tuple[torch.Tensor, MLACache]:
        if x.ndim != 2 or x.size(-1) != self.dim:
            raise ValueError(f"step expects [batch, {self.dim}]")
        out, next_state = self.prefill(x.unsqueeze(1), state)
        return out.squeeze(1), next_state
