import torch
from torch import nn

from tinkerllm.nn.attention.cross import MultiHeadCrossAttention
from tinkerllm.nn.position.sinusoidal import SinusoidalPositionEncoding


class TransformerEncoderBlock(nn.Module):
    """Bidirectional self-attention and a ReLU feed-forward layer with post-norm."""

    def __init__(self, dim: int, heads: int, ffn_hidden_dim: int, dropout: float):
        super().__init__()
        self.self_attention = MultiHeadCrossAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_hidden_dim), nn.ReLU(), nn.Linear(ffn_hidden_dim, dim)
        )
        self.attention_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        attention = self.self_attention(x, x, key_padding_mask=padding_mask)
        x = self.attention_norm(x + self.dropout(attention))
        return self.ffn_norm(x + self.dropout(self.ffn(x)))


class TransformerDecoderBlock(nn.Module):
    """Causal self-attention, encoder cross-attention, and a post-norm ReLU feed-forward layer."""

    def __init__(self, dim: int, heads: int, ffn_hidden_dim: int, dropout: float):
        super().__init__()
        self.self_attention = MultiHeadCrossAttention(dim, heads, dropout)
        self.cross_attention = MultiHeadCrossAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_hidden_dim), nn.ReLU(), nn.Linear(ffn_hidden_dim, dim)
        )
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden: torch.Tensor,
        *,
        src_padding_mask: torch.Tensor | None = None,
        tgt_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = self.self_attention(
            x, x, key_padding_mask=tgt_padding_mask, causal=True
        )
        x = self.self_norm(x + self.dropout(attention))
        attention = self.cross_attention(
            x, encoder_hidden, key_padding_mask=src_padding_mask
        )
        x = self.cross_norm(x + self.dropout(attention))
        return self.ffn_norm(x + self.dropout(self.ffn(x)))


class Transformer2017(nn.Module):
    """Post-norm encoder-decoder Transformer with a shared token vocabulary."""

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        heads: int,
        depth: int,
        max_seq_len: int,
        ffn_hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        if min(vocab_size, dim, depth, max_seq_len, ffn_hidden_dim) < 1:
            raise ValueError(
                "vocab_size, dim, depth, max_seq_len, and ffn_hidden_dim must be >= 1"
            )

        self.max_seq_len = max_seq_len
        self.embed_scale = dim**0.5
        self.token_embedding = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.token_embedding.weight, std=dim**-0.5)
        self.position = SinusoidalPositionEncoding(dim)
        self.encoder = nn.ModuleList(
            TransformerEncoderBlock(dim, heads, ffn_hidden_dim, dropout)
            for _ in range(depth)
        )
        self.decoder = nn.ModuleList(
            TransformerDecoderBlock(dim, heads, ffn_hidden_dim, dropout)
            for _ in range(depth)
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.size(1)
        if not 1 <= length <= self.max_seq_len:
            raise ValueError(
                f"sequence length must be between 1 and {self.max_seq_len} (got {length})"
            )
        hidden = self.token_embedding(tokens) * self.embed_scale
        positions = self.position(torch.arange(length, device=tokens.device))
        return self.dropout(hidden + positions.to(hidden.dtype))

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        *,
        src_padding_mask: torch.Tensor | None = None,
        tgt_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return (batch, target_time, vocab_size) logits for a supplied decoder prefix.

        Inputs have shape (batch, time). True masks a padding key. Source masks
        apply in the encoder and in cross-attention. Target masks apply in
        decoder self-attention. Omit padded target positions from training loss.
        """
        encoder_hidden = self._embed(src_tokens)
        for layer in self.encoder:
            encoder_hidden = layer(encoder_hidden, src_padding_mask)

        hidden = self._embed(tgt_tokens)
        for layer in self.decoder:
            hidden = layer(
                hidden,
                encoder_hidden,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=tgt_padding_mask,
            )
        return self.head(hidden)


def build_transformer_2017(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    max_seq_len: int = 128,
    ffn_hidden_dim: int | None = None,
    dropout: float = 0.0,
) -> Transformer2017:
    """Build the original Transformer with depth layers in each stack."""
    return Transformer2017(
        vocab_size,
        dim,
        heads,
        depth,
        max_seq_len,
        4 * dim if ffn_hidden_dim is None else ffn_hidden_dim,
        dropout,
    )
