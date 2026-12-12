import torch
from torch import nn

from tinkerllm.nn.attention.relative import RelativePositionAttention

TransformerXLMemory = tuple[torch.Tensor, ...]


class _TransformerXLBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_hidden_dim: int, dropout: float):
        super().__init__()
        self.attention = RelativePositionAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim, dim),
        )
        self.attention_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None) -> torch.Tensor:
        x = self.attention_norm(x + self.dropout(self.attention(x, memory)))
        return self.ffn_norm(x + self.dropout(self.ffn(x)))


class TransformerXL(nn.Module):
    """Causal language model with relative positions and explicit segment memory."""

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        heads: int,
        depth: int,
        max_seq_len: int,
        mem_len: int,
        ffn_hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        if min(vocab_size, dim, depth, max_seq_len, ffn_hidden_dim) < 1:
            raise ValueError(
                "vocab_size, dim, depth, max_seq_len, and ffn_hidden_dim must be >= 1"
            )
        if mem_len < 0:
            raise ValueError("mem_len must be >= 0")

        self.max_seq_len = max_seq_len
        self.mem_len = mem_len
        self.embed_scale = dim**0.5
        self.token_embedding = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.token_embedding.weight, std=dim**-0.5)
        self.blocks = nn.ModuleList(
            _TransformerXLBlock(dim, heads, ffn_hidden_dim, dropout)
            for _ in range(depth)
        )
        for block in self.blocks[1:]:
            block.attention.u = self.blocks[0].attention.u
            block.attention.v = self.blocks[0].attention.v
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight

    def forward(
        self, tokens: torch.Tensor, memory: TransformerXLMemory | None = None
    ) -> tuple[torch.Tensor, TransformerXLMemory]:
        """Return (logits, memory) for one nonempty (batch, time) segment.

        Pass memory to the next contiguous segment with the same batch rows.
        Reset with None or an empty tuple. Each memory tensor holds the last
        mem_len layer inputs at most, in (batch, memory_time, dim) order.
        With mem_len=0, the returned memory is empty.
        """
        batch, time = tokens.shape
        if not 1 <= time <= self.max_seq_len:
            raise ValueError(
                f"segment length must be between 1 and {self.max_seq_len} (got {time})"
            )
        hidden = self.dropout(self.token_embedding(tokens) * self.embed_scale)

        if memory:
            if len(memory) != len(self.blocks) or memory[0].ndim != 3:
                raise ValueError(
                    "memory must contain one (batch, time, dim) tensor per block"
                )
            memory_time = memory[0].size(1)
            expected_shape = (batch, memory_time, hidden.size(-1))
            if memory_time > self.mem_len or any(
                cached.shape != expected_shape
                or cached.device != hidden.device
                or cached.dtype != hidden.dtype
                for cached in memory
            ):
                raise ValueError(
                    "memory tensors must match the batch, dim, device, dtype, and mem_len"
                )

        next_memory = []
        for index, block in enumerate(self.blocks):
            previous = memory[index] if memory else None
            if self.mem_len:
                keep_previous = self.mem_len - time
                if previous is not None and keep_previous > 0:
                    cached = torch.cat(
                        (previous.detach()[:, -keep_previous:], hidden.detach()), dim=1
                    )
                else:
                    # Copy the retained slice so a short cache does not pin a full segment.
                    cached = hidden.detach()[:, -self.mem_len :].clone()
                next_memory.append(cached)
            hidden = block(hidden, previous)
        return self.head(self.dropout(hidden)), tuple(next_memory)


def build_transformer_xl(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    max_seq_len: int = 128,
    mem_len: int = 128,
    ffn_hidden_dim: int | None = None,
    dropout: float = 0.0,
) -> TransformerXL:
    """Build a Transformer-XL reference LM with a tied embedding and dense output head."""
    return TransformerXL(
        vocab_size,
        dim,
        heads,
        depth,
        max_seq_len,
        mem_len,
        4 * dim if ffn_hidden_dim is None else ffn_hidden_dim,
        dropout,
    )
