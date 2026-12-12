from collections.abc import Sequence

from torch import nn

from tinkerllm._validation import is_integer
from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.nn.attention.mha import MultiHeadAttention
from tinkerllm.nn.ffn.gelu import GELUFFN
from tinkerllm.nn.mod import MoDBlock


def build_mod_transformer(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 4,
    max_seq_len: int = 128,
    dropout: float = 0.0,
    capacity_factor: float = 0.5,
    mod_layers: Sequence[int] | None = None,
    routing_horizon: int | None = None,
) -> LanguageModel:
    """Build a causal Transformer with MoD at the specified zero-based layers.

    By default layers 1, 3, and so on use MoD. Pass an empty sequence for
    a dense baseline with the same attention, FFN, and position embeddings.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if dim < 1 or heads < 1 or dim % heads != 0:
        raise ValueError("dim and heads must be positive and dim divisible by heads")
    if max_seq_len < 1:
        raise ValueError("max_seq_len must be >= 1")
    if not 0 <= capacity_factor <= 1:
        raise ValueError("capacity_factor must be in [0, 1]")
    if routing_horizon is not None and (
        not is_integer(routing_horizon) or not 1 <= routing_horizon <= max_seq_len
    ):
        raise ValueError("routing_horizon must be an integer between 1 and max_seq_len")
    schedule = range(1, depth, 2) if mod_layers is None else tuple(mod_layers)
    if any(not is_integer(index) or not 0 <= index < depth for index in schedule):
        raise ValueError("mod_layers must contain zero-based layer indices below depth")

    routed_layers = set(schedule)
    blocks: list[nn.Module] = []
    for index in range(depth):
        block = Block(
            mixer=MultiHeadAttention(dim, heads, dropout),
            ffn=GELUFFN(dim),
            norm=lambda: nn.LayerNorm(dim),
        )
        blocks.append(
            MoDBlock(block, dim, capacity_factor, routing_horizon)
            if index in routed_layers
            else block
        )
    return LanguageModel(vocab_size, dim, blocks, max_seq_len, nn.LayerNorm(dim))
