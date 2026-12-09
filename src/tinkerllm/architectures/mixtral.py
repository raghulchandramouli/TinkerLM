from dataclasses import dataclass

from torch import nn

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.experiments.compare import count_parameters
from tinkerllm.nn.attention.gqa import GroupedQueryAttention
from tinkerllm.nn.moe.sparse import SparseMoE
from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


@dataclass(frozen=True)
class MixtralConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    kv_heads: int = 2
    depth: int = 2
    max_seq_len: int = 128
    num_experts: int = 8
    top_k: int = 2
    window_size: int | None = None
    ffn_hidden_dim: int | None = None
    rope_base: float = 10_000.0
    dropout: float = 0.0
    tie_weights: bool = True


def build_mixtral(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    depth: int = 2,
    max_seq_len: int = 128,
    num_experts: int = 8,
    top_k: int = 2,
    window_size: int | None = None,
    ffn_hidden_dim: int | None = None,
    rope_base: float = 10_000.0,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a Mixtral-style Sparse MoE causal LM (GQA + RoPE + RMSNorm + SparseMoE)."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if heads < 1 or dim % heads != 0:
        raise ValueError(f"dim must be divisible by heads (dim: {dim}, heads: {heads})")

    head_dim = dim // heads
    blocks = [
        Block(
            mixer=GroupedQueryAttention(
                dim=dim,
                heads=heads,
                kv_heads=kv_heads,
                dropout=dropout,
                bias=False,
                rope=RotaryEmbedding(head_dim=head_dim, base=rope_base),
                window_size=window_size,
            ),
            ffn=SparseMoE(
                dim=dim,
                num_experts=num_experts,
                top_k=top_k,
                hidden_dim=ffn_hidden_dim,
            ),
            norm=lambda: RMSNorm(dim),
        )
        for _ in range(depth)
    ]
    return LanguageModel(
        vocab_size=vocab_size,
        dim=dim,
        blocks=blocks,
        max_seq_len=max_seq_len,
        norm=RMSNorm(dim),
        tie_weights=tie_weights,
        use_position_embedding=False,
    )


def count_active_parameters(model: nn.Module) -> int:
    """Count parameters active per token (subtracting inactive MoE experts)."""
    total = count_parameters(model)
    inactive = 0
    for module in model.modules():
        if isinstance(module, SparseMoE) and module.num_experts > module.top_k:
            per_expert = count_parameters(module.experts[0])
            inactive += per_expert * (module.num_experts - module.top_k)
    return total - inactive


@register(MixtralConfig)
def _build_mixtral_from_config(config: MixtralConfig) -> LanguageModel:
    return build_mixtral(
        vocab_size=config.vocab_size,
        dim=config.dim,
        heads=config.heads,
        kv_heads=config.kv_heads,
        depth=config.depth,
        max_seq_len=config.max_seq_len,
        num_experts=config.num_experts,
        top_k=config.top_k,
        window_size=config.window_size,
        ffn_hidden_dim=config.ffn_hidden_dim,
        rope_base=config.rope_base,
        dropout=config.dropout,
        tie_weights=config.tie_weights,
    )
