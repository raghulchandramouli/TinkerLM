import math

from torch import nn

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.nn.attention.mha import MultiHeadAttention
from tinkerllm.nn.ffn.gelu import GELUFFN


def build_gpt2(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    max_seq_len: int = 128,
    dropout: float = 0.0,
) -> LanguageModel:
    if depth < 1:
        raise ValueError("depth must be >= 1")
    blocks = [
        Block(
            mixer=MultiHeadAttention(dim, heads, dropout),
            ffn=GELUFFN(dim),
            norm=lambda: nn.LayerNorm(dim),
        )
        for _ in range(depth)
    ]
    model = LanguageModel(
        vocab_size=vocab_size,
        dim=dim,
        blocks=blocks,
        max_seq_len=max_seq_len,
        norm=nn.LayerNorm(dim),
    )
    # GPT-2 scales the residual projections by 1/sqrt(2 * depth).
    residual_std = 0.02 / math.sqrt(2 * depth)
    for block in model.blocks:
        nn.init.normal_(block.mixer.out_proj.weight, std=residual_std)
        nn.init.normal_(block.ffn.down.weight, std=residual_std)
    return model