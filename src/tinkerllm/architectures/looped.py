from tinkerllm.core import Block, LanguageModel, Loop, Repeat
from tinkerllm.core.execution import HaltingRule
from tinkerllm.nn import GroupedQueryAttention, RMSNorm, RotaryEmbedding, SwiGLU


def build_looped_transformer(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    iterations: int = 3,
    max_seq_len: int = 128,
    ffn_hidden_dim: int | None = None,
    halt: HaltingRule | None = None,
    qk_norm: bool = False,
) -> LanguageModel:
    """Reuse a stack of depth independent Transformer layers across iterations."""
    if heads < 1 or dim < 1 or dim % heads:
        raise ValueError("dim must be positive and divisible by heads")

    def layer() -> Block:
        return Block(
            mixer=GroupedQueryAttention(
                dim, heads, rope=RotaryEmbedding(dim // heads), qk_norm=qk_norm
            ),
            ffn=SwiGLU(dim, ffn_hidden_dim),
            norm=lambda: RMSNorm(dim),
        )

    return LanguageModel(
        vocab_size,
        dim,
        [Loop(Repeat(layer, depth), iterations, halt)],
        max_seq_len,
        RMSNorm(dim),
        use_position_embedding=False,
    )
