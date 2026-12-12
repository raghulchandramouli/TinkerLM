from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.mha import MultiHeadAttention
from tinkerllm.nn.ffn.nested import NestedFFN


@dataclass(frozen=True)
class MatFormerConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    depth: int = 2
    max_seq_len: int = 128
    ffn_hidden_dim: int | None = None
    dropout: float = 0.0
    tie_weights: bool = True


class _MatFormerBlock(Block):
    def forward(self, x: torch.Tensor, granularity: float = 1.0) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x), granularity)


@register(MatFormerConfig)
class MatFormer(LanguageModel):
    """Decoder-only Transformer with elastic FFNs and shared attention."""

    def __init__(self, config: MatFormerConfig):
        if config.depth < 1:
            raise ValueError("depth must be >= 1")
        if config.dim < 1 or config.heads < 1 or config.dim % config.heads != 0:
            raise ValueError(
                "dim and heads must be positive, and heads must divide dim"
            )
        hidden_dim = (
            config.ffn_hidden_dim
            if config.ffn_hidden_dim is not None
            else 4 * config.dim
        )
        super().__init__(
            vocab_size=config.vocab_size,
            dim=config.dim,
            blocks=[
                _MatFormerBlock(
                    mixer=MultiHeadAttention(config.dim, config.heads, config.dropout),
                    ffn=NestedFFN(config.dim, hidden_dim),
                    norm=lambda: nn.LayerNorm(config.dim),
                )
                for _ in range(config.depth)
            ],
            max_seq_len=config.max_seq_len,
            norm=nn.LayerNorm(config.dim),
            tie_weights=config.tie_weights,
        )

    def forward(self, tokens: torch.Tensor, granularity: float = 1.0) -> torch.Tensor:
        _, time = tokens.shape
        if time > self.max_seq_len:
            raise ValueError(
                f"sequence length {time} exceeds max_seq_len {self.max_seq_len}"
            )
        positions = torch.arange(time, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x, granularity)
        return self.head(self.norm(x))

    def loss(self, tokens: torch.Tensor, granularity: float = 1.0) -> torch.Tensor:
        if tokens.size(1) < 2:
            raise ValueError("need at least 2 tokens to compute next-token loss")
        logits = self(tokens[:, :-1], granularity)
        targets = tokens[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    def extract(self, granularity: float) -> "MatFormer":
        """Copy a submodel and allocate its FFNs at the requested width."""
        prefixes = {
            id(block.ffn): block.ffn.extract(granularity) for block in self.blocks
        }
        return deepcopy(self, prefixes)


def build_matformer(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    max_seq_len: int = 128,
    ffn_hidden_dim: int | None = None,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> MatFormer:
    """Build a MatFormer whose default forward uses the full FFN width."""
    return MatFormer(
        MatFormerConfig(
            vocab_size=vocab_size,
            dim=dim,
            heads=heads,
            depth=depth,
            max_seq_len=max_seq_len,
            ffn_hidden_dim=ffn_hidden_dim,
            dropout=dropout,
            tie_weights=tie_weights,
        )
    )
