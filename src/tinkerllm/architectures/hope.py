from dataclasses import asdict, dataclass

from torch import nn

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.mha import MultiHeadAttention
from tinkerllm.nn.memory import ContinuumMemorySystem


@dataclass(frozen=True)
class HopeConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    depth: int = 2
    max_seq_len: int = 128
    periods: tuple[int, ...] = (1, 4)
    memory_hidden_mult: int = 2
    dropout: float = 0.0
    tie_weights: bool = True


def build_hope(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    max_seq_len: int = 128,
    periods: tuple[int, ...] = (1, 4),
    memory_hidden_mult: int = 2,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a HOPE-inspired causal Transformer with a CMS in each FFN slot."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if dim < 1 or heads < 1 or dim % heads != 0:
        raise ValueError("dim and heads must be positive, and heads must divide dim")
    return LanguageModel(
        vocab_size=vocab_size,
        dim=dim,
        blocks=[
            Block(
                mixer=MultiHeadAttention(dim, heads, dropout),
                ffn=ContinuumMemorySystem(dim, periods, memory_hidden_mult),
                norm=lambda: nn.LayerNorm(dim),
            )
            for _ in range(depth)
        ],
        max_seq_len=max_seq_len,
        norm=nn.LayerNorm(dim),
        tie_weights=tie_weights,
    )


@register(HopeConfig)
def _build_hope_from_config(config: HopeConfig) -> LanguageModel:
    return build_hope(**asdict(config))
