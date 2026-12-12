from dataclasses import asdict, dataclass

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.differential import DifferentialAttention
from tinkerllm.nn.ffn.swiglu import SwiGLU
from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


@dataclass(frozen=True)
class DiffTransformerConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    kv_heads: int | None = None
    depth: int = 2
    max_seq_len: int = 128
    ffn_hidden_dim: int | None = None
    rope_base: float = 10_000.0
    dropout: float = 0.0
    tie_weights: bool = True


def build_diff_transformer(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    kv_heads: int | None = None,
    depth: int = 2,
    max_seq_len: int = 128,
    ffn_hidden_dim: int | None = None,
    rope_base: float = 10_000.0,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a Differential Transformer whose head count refers to Q/K pairs."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if dim < 1 or heads < 1 or dim % (2 * heads):
        raise ValueError(
            "dim must be positive and divisible by twice the number of heads"
        )

    blocks = [
        Block(
            mixer=DifferentialAttention(
                dim=dim,
                heads=heads,
                kv_heads=kv_heads,
                layer_idx=layer_idx,
                dropout=dropout,
                rope=RotaryEmbedding(dim // (2 * heads), base=rope_base),
            ),
            ffn=SwiGLU(dim, hidden_dim=ffn_hidden_dim),
            norm=lambda: RMSNorm(dim),
        )
        for layer_idx in range(depth)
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


@register(DiffTransformerConfig)
def _build_diff_transformer_from_config(config: DiffTransformerConfig) -> LanguageModel:
    return build_diff_transformer(**asdict(config))
