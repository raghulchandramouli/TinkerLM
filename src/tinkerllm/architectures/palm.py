from dataclasses import asdict, dataclass

from torch import nn

from tinkerllm.core.block import ParallelBlock
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.gqa import MultiQueryAttention
from tinkerllm.nn.ffn.swiglu import SwiGLU
from tinkerllm.nn.position.rope import RotaryEmbedding


@dataclass(frozen=True)
class PalmConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    depth: int = 2
    max_seq_len: int = 128
    ffn_hidden_dim: int | None = None
    rope_base: float = 10_000.0
    dropout: float = 0.0
    tie_weights: bool = True


def build_palm(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    max_seq_len: int = 128,
    ffn_hidden_dim: int | None = None,
    rope_base: float = 10_000.0,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a PaLM-style causal LM with parallel residual branches and MQA."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if dim < 1 or heads < 1 or dim % heads:
        raise ValueError("dim must be positive and divisible by heads")
    if ffn_hidden_dim is None:
        ffn_hidden_dim = 4 * dim
    blocks = [
        ParallelBlock(
            mixer=MultiQueryAttention(
                dim=dim,
                heads=heads,
                dropout=dropout,
                rope=RotaryEmbedding(dim // heads, base=rope_base),
            ),
            ffn=SwiGLU(dim, hidden_dim=ffn_hidden_dim),
            norm=lambda: nn.LayerNorm(dim, bias=False),
        )
        for _ in range(depth)
    ]
    return LanguageModel(
        vocab_size=vocab_size,
        dim=dim,
        blocks=blocks,
        max_seq_len=max_seq_len,
        norm=nn.LayerNorm(dim, bias=False),
        tie_weights=tie_weights,
        use_position_embedding=False,
    )


@register(PalmConfig)
def _build_palm_from_config(config: PalmConfig) -> LanguageModel:
    return build_palm(**asdict(config))
