from collections.abc import Callable

import torch
from torch import nn

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.nn.attention import MultiHeadAttention, MultiHeadLatentAttention
from tinkerllm.nn.attention.mha import KVCache
from tinkerllm.nn.attention.mla import MLACache
from tinkerllm.nn.ffn import SwiGLU
from tinkerllm.nn.mixers import (
    GatedDeltaNet,
    KimiDeltaAttention,
    LinearAttentionState,
    Mamba1,
    Mamba2,
    SSMState,
)
from tinkerllm.nn.norm import RMSNorm

RecurrentState = tuple[
    torch.Tensor | KVCache | MLACache | SSMState | LinearAttentionState, ...
]


class RecurrentLanguageModel(LanguageModel):
    """Pre-norm sequence models with one explicit state per mixer."""

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        depth: int,
        max_seq_len: int,
        mixer_for_layer: Callable[[int], nn.Module],
        ffn_hidden_dim: int | None = None,
        tie_weights: bool = True,
    ) -> None:
        if depth < 1:
            raise ValueError("depth must be >= 1")

        blocks = [
            Block(
                mixer=mixer_for_layer(layer),
                ffn=SwiGLU(dim, hidden_dim=ffn_hidden_dim, bias=False),
                norm=lambda: RMSNorm(dim),
            )
            for layer in range(depth)
        ]
        super().__init__(
            vocab_size=vocab_size,
            dim=dim,
            blocks=blocks,
            max_seq_len=max_seq_len,
            norm=RMSNorm(dim),
            tie_weights=tie_weights,
            use_position_embedding=False,
        )

    def prefill(
        self, tokens: torch.Tensor, state: RecurrentState | None = None
    ) -> tuple[torch.Tensor, RecurrentState]:
        """Consume [batch, time] tokens and return logits and an updated state."""
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.max_seq_len:
            raise ValueError("expected [batch, time] with 1 <= time <= max_seq_len")
        return self._stream(tokens, state)

    def step(
        self, tokens: torch.Tensor, state: RecurrentState | None = None
    ) -> tuple[torch.Tensor, RecurrentState]:
        """Consume [batch] tokens with each mixer's single-token recurrence."""
        if tokens.ndim != 1:
            raise ValueError("expected one token per batch row")
        return self._stream(tokens, state)

    def _stream(
        self, tokens: torch.Tensor, state: RecurrentState | None
    ) -> tuple[torch.Tensor, RecurrentState]:
        if state is not None and len(state) != len(self.blocks):
            raise ValueError("supply one state per block")
        x = self.token_embedding(tokens)
        states = []
        for index, block in enumerate(self.blocks):
            previous = None if state is None else state[index]
            mix = block.mixer.step if tokens.ndim == 1 else block.mixer.prefill
            mixed, updated = mix(block.norm1(x), previous)
            x = x + mixed
            x = x + block.ffn(block.norm2(x))
            states.append(updated)
        return self.head(self.norm(x)), tuple(states)


def build_mamba(
    vocab_size: int,
    dim: int = 128,
    depth: int = 2,
    max_seq_len: int = 128,
    *,
    state_size: int = 16,
    conv_kernel: int = 4,
    expand: int = 2,
    ffn_hidden_dim: int | None = None,
    tie_weights: bool = True,
) -> RecurrentLanguageModel:
    """Build a causal LM using Mamba-1 mixers and dense SwiGLU blocks."""
    return RecurrentLanguageModel(
        vocab_size,
        dim,
        depth,
        max_seq_len,
        lambda _: Mamba1(
            dim, state_size=state_size, conv_kernel=conv_kernel, expand=expand
        ),
        ffn_hidden_dim,
        tie_weights,
    )


def build_mamba2(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 2,
    max_seq_len: int = 128,
    *,
    state_size: int = 16,
    conv_kernel: int = 4,
    expand: int = 2,
    chunk_size: int = 32,
    ffn_hidden_dim: int | None = None,
    tie_weights: bool = True,
) -> RecurrentLanguageModel:
    """Build a causal LM using Mamba-2 SSD mixers and dense SwiGLU blocks."""
    return RecurrentLanguageModel(
        vocab_size,
        dim,
        depth,
        max_seq_len,
        lambda _: Mamba2(
            dim,
            heads=heads,
            state_size=state_size,
            conv_kernel=conv_kernel,
            expand=expand,
            chunk_size=chunk_size,
        ),
        ffn_hidden_dim,
        tie_weights,
    )


def build_hybrid_ssm(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 4,
    max_seq_len: int = 128,
    *,
    state_size: int = 16,
    conv_kernel: int = 4,
    expand: int = 2,
    ffn_hidden_dim: int | None = None,
    tie_weights: bool = True,
) -> RecurrentLanguageModel:
    """Alternate Mamba-1 mixers and causal multi-head attention."""
    if heads < 1 or dim % heads:
        raise ValueError("dim must be divisible by positive heads")

    def mixer_for_layer(layer: int) -> nn.Module:
        if layer % 2:
            return MultiHeadAttention(dim, heads)
        return Mamba1(
            dim, state_size=state_size, conv_kernel=conv_kernel, expand=expand
        )

    return RecurrentLanguageModel(
        vocab_size,
        dim,
        depth,
        max_seq_len,
        mixer_for_layer,
        ffn_hidden_dim,
        tie_weights,
    )


def build_hybrid_gated_deltanet(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 4,
    max_seq_len: int = 128,
    *,
    ffn_hidden_dim: int | None = None,
    tie_weights: bool = True,
) -> RecurrentLanguageModel:
    """Alternate Gated DeltaNet mixers and causal multi-head attention."""
    return RecurrentLanguageModel(
        vocab_size,
        dim,
        depth,
        max_seq_len,
        lambda layer: (
            MultiHeadAttention(dim, heads) if layer % 2 else GatedDeltaNet(dim, heads)
        ),
        ffn_hidden_dim,
        tie_weights,
    )


def build_kimi_linear(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 4,
    max_seq_len: int = 128,
    *,
    kda_mla_ratio: tuple[int, int] = (3, 1),
    nope: bool = True,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int = 16,
    chunk_size: int = 32,
    ffn_hidden_dim: int | None = None,
    tie_weights: bool = True,
) -> RecurrentLanguageModel:
    """Build a dense Kimi-Linear-inspired LM with a repeated KDA/MLA schedule."""
    kda_layers, mla_layers = kda_mla_ratio
    if min(kda_layers, mla_layers) < 0 or kda_layers + mla_layers < 1:
        raise ValueError(
            "kda_mla_ratio needs nonnegative layer counts and a nonempty period"
        )
    if dim < 1 or heads < 1 or dim % heads:
        raise ValueError("dim must be positive and divisible by heads")
    if not nope and qk_rope_head_dim < 2:
        raise ValueError("RoPE requires a positive rotary head dimension")

    head_dim = dim // heads
    kv_rank = max(1, dim // 4) if kv_lora_rank is None else kv_lora_rank

    def mixer_for_layer(layer: int) -> nn.Module:
        if layer % (kda_layers + mla_layers) < kda_layers:
            return KimiDeltaAttention(dim, heads, chunk_size=chunk_size)
        return MultiHeadLatentAttention(
            dim=dim,
            heads=heads,
            kv_lora_rank=kv_rank,
            qk_nope_head_dim=head_dim,
            qk_rope_head_dim=0 if nope else qk_rope_head_dim,
            v_head_dim=head_dim,
        )

    return RecurrentLanguageModel(
        vocab_size,
        dim,
        depth,
        max_seq_len,
        mixer_for_layer,
        ffn_hidden_dim,
        tie_weights,
    )
