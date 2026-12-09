import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


class MultiHeadLatentAttention(nn.Module):
    """Multi-head Latent Attention with decoupled RoPE (DeepSeek-V2 / V3).

    Compresses KV into a low-rank latent `c_kv` of dimension `kv_lora_rank` plus a
    single shared decoupled-RoPE key head of dimension `qk_rope_head_dim`, reducing
    inference KV cache size from `2 * heads * head_dim` to `kv_lora_rank + qk_rope_head_dim`.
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
        if qk_rope_head_dim < 2 or qk_rope_head_dim % 2 != 0:
            raise ValueError(
                f"qk_rope_head_dim must be a positive even integer (got {qk_rope_head_dim})"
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
        self.rope = RotaryEmbedding(head_dim=qk_rope_head_dim, base=rope_base)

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
        self.k_rope_proj = nn.Linear(dim, qk_rope_head_dim, bias=False)
        self.out_proj = nn.Linear(heads * v_head_dim, dim, bias=False)

    @property
    def kv_cache_dim(self) -> int:
        """Per-token cached KV representation width (`c_kv` + shared `k_rope`)."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, _ = x.shape

        q_in = self.q_norm(self.q_down(x)) if self.q_down is not None else x
        q = self.q_up(q_in).view(batch, time, self.heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_rope = q.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        q_rope = self.rope.rotate(q_rope)
        q = torch.cat((q_nope, q_rope), dim=-1)

        c_kv = self.kv_norm(self.kv_down(x))
        kv = (
            self.kv_up(c_kv)
            .view(batch, time, self.heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v = kv.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)

        k_rope = self.k_rope_proj(x).view(batch, time, 1, self.qk_rope_head_dim).transpose(1, 2)
        k_rope = self.rope.rotate(k_rope).expand(-1, self.heads, -1, -1)
        k = torch.cat((k_nope, k_rope), dim=-1)

        scores = (q @ k.transpose(-2, -1)) * (self.qk_head_dim**-0.5)
        causal = torch.ones(time, time, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = F.dropout(weights, self.dropout, training=self.training)

        out = (weights @ v).transpose(1, 2).contiguous().view(batch, time, self.heads * self.v_head_dim)
        return self.out_proj(out)
