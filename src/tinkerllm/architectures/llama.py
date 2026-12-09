from dataclasses import dataclass

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.gqa import GroupedQueryAttention
from tinkerllm.nn.ffn.swiglu import SwiGLU
from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


@dataclass(frozen=True)
class LlamaConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    kv_heads: int = 2
    depth: int = 2
    max_seq_len: int = 128
    ffn_hidden_dim: int | None = None
    rope_base: float = 10_000.0
    dropout: float = 0.0
    tie_weights: bool = True


def build_llama(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    depth: int = 2,
    max_seq_len: int = 128,
    ffn_hidden_dim: int | None = None,
    rope_base: float = 10_000.0,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a LLaMA-style causal language model (GQA + RoPE + RMSNorm + SwiGLU)."""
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
            ),
            ffn=SwiGLU(dim=dim, hidden_dim=ffn_hidden_dim, bias=False),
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


@register(LlamaConfig)
def _build_llama_from_config(config: LlamaConfig) -> LanguageModel:
    return build_llama(
        vocab_size=config.vocab_size,
        dim=config.dim,
        heads=config.heads,
        kv_heads=config.kv_heads,
        depth=config.depth,
        max_seq_len=config.max_seq_len,
        ffn_hidden_dim=config.ffn_hidden_dim,
        rope_base=config.rope_base,
        dropout=config.dropout,
        tie_weights=config.tie_weights,
    )
