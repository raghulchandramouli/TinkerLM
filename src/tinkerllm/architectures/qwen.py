from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.gqa import GroupedQueryAttention
from tinkerllm.nn.ffn.swiglu import SwiGLU
from tinkerllm.nn.moe.sparse import SparseMoE
from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import NTKScaling, RotaryEmbedding, YaRNScaling


@dataclass(frozen=True)
class QwenConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    kv_heads: int = 2
    depth: int = 2
    max_seq_len: int = 128
    variant: Literal["qwen2.5", "qwen3"] = "qwen3"
    ffn_hidden_dim: int | None = None
    num_experts: int | None = None
    top_k: int = 2
    expert_hidden_dim: int | None = None
    rope_base: float = 1_000_000.0
    rope_scaling: NTKScaling | YaRNScaling | None = None
    dropout: float = 0.0
    tie_weights: bool = True


class _Qwen25MoE(nn.Module):
    """Routed specialists plus one token-gated shared SwiGLU."""

    def __init__(
        self,
        dim: int,
        num_experts: int,
        top_k: int,
        hidden_dim: int,
        shared_hidden_dim: int,
    ):
        super().__init__()
        self.routed = SparseMoE(
            dim, num_experts=num_experts, top_k=top_k, hidden_dim=hidden_dim
        )
        self.shared_expert = SwiGLU(dim, hidden_dim=shared_hidden_dim)
        self.shared_gate = nn.Linear(dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.routed(x) + self.shared_gate(x).sigmoid() * self.shared_expert(x)


def build_qwen(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    depth: int = 2,
    max_seq_len: int = 128,
    variant: Literal["qwen2.5", "qwen3"] = "qwen3",
    ffn_hidden_dim: int | None = None,
    num_experts: int | None = None,
    top_k: int = 2,
    expert_hidden_dim: int | None = None,
    rope_base: float = 1_000_000.0,
    rope_scaling: NTKScaling | YaRNScaling | None = None,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a dense or fine-grained MoE Qwen-style causal LM."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if dim < 1 or heads < 1 or dim % heads:
        raise ValueError("dim must be positive and divisible by heads")
    if variant not in ("qwen2.5", "qwen3"):
        raise ValueError("variant must be qwen2.5 or qwen3")
    qwen3 = variant == "qwen3"
    if ffn_hidden_dim is None:
        ffn_hidden_dim = 4 * dim
    if ffn_hidden_dim < 1:
        raise ValueError("ffn_hidden_dim must be >= 1")
    if num_experts is not None:
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts] for MoE")
        if expert_hidden_dim is None:
            expert_hidden_dim = max(1, ffn_hidden_dim // top_k)

    blocks = []
    for _ in range(depth):
        if num_experts is None:
            ffn = SwiGLU(dim, hidden_dim=ffn_hidden_dim)
        elif qwen3:
            ffn = SparseMoE(
                dim, num_experts=num_experts, top_k=top_k, hidden_dim=expert_hidden_dim
            )
        else:
            ffn = _Qwen25MoE(dim, num_experts, top_k, expert_hidden_dim, ffn_hidden_dim)

        blocks.append(
            Block(
                mixer=GroupedQueryAttention(
                    dim=dim,
                    heads=heads,
                    kv_heads=kv_heads,
                    dropout=dropout,
                    qkv_bias=not qwen3,
                    qk_norm=qwen3,
                    rope=RotaryEmbedding(
                        dim // heads, base=rope_base, scaling=rope_scaling
                    ),
                ),
                ffn=ffn,
                norm=lambda: RMSNorm(dim),
            )
        )

    return LanguageModel(
        vocab_size=vocab_size,
        dim=dim,
        blocks=blocks,
        max_seq_len=max_seq_len,
        norm=RMSNorm(dim),
        tie_weights=tie_weights,
        use_position_embedding=False,
    )


@register(QwenConfig)
def _build_qwen_from_config(config: QwenConfig) -> LanguageModel:
    return build_qwen(
        vocab_size=config.vocab_size,
        dim=config.dim,
        heads=config.heads,
        kv_heads=config.kv_heads,
        depth=config.depth,
        max_seq_len=config.max_seq_len,
        variant=config.variant,
        ffn_hidden_dim=config.ffn_hidden_dim,
        num_experts=config.num_experts,
        top_k=config.top_k,
        expert_hidden_dim=config.expert_hidden_dim,
        rope_base=config.rope_base,
        rope_scaling=config.rope_scaling,
        dropout=config.dropout,
        tie_weights=config.tie_weights,
    )
