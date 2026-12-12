"""Gemma 2/3-inspired reference composition.

Combines:
- Alternating local sliding-window and global GQA layers (`local_global_ratio`
  local layers per 1 global layer, e.g. `1` for 1:1 Gemma 2 or `5` for 5:1 Gemma 3)
- Per-head `QK-Norm` (`RMSNorm` on Q and K)
- Pre+post `RMSNorm` sandwich residual blocks
- `GeGLU` gated FFN
- Optional attention and final-logit `tanh` soft-capping + `sqrt(dim)` embedding scaling
"""

import math
from dataclasses import dataclass

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.gqa import GroupedQueryAttention
from tinkerllm.nn.ffn.gated import GeGLU
from tinkerllm.nn.norm.rmsnorm import RMSNorm
from tinkerllm.nn.position.rope import RotaryEmbedding


@dataclass(frozen=True)
class GemmaConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    kv_heads: int = 2
    depth: int = 4
    max_seq_len: int = 128
    window_size: int = 32
    local_global_ratio: int = 1
    qk_norm: bool = True
    post_norm: bool = True
    attn_logit_softcap: float | None = 50.0
    final_logit_softcap: float | None = 30.0
    ffn_hidden_dim: int | None = None
    local_rope_base: float = 10_000.0
    global_rope_base: float = 1_000_000.0
    dropout: float = 0.0
    tie_weights: bool = True


def build_gemma(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    depth: int = 4,
    max_seq_len: int = 128,
    window_size: int = 32,
    local_global_ratio: int = 1,
    qk_norm: bool = True,
    post_norm: bool = True,
    attn_logit_softcap: float | None = 50.0,
    final_logit_softcap: float | None = 30.0,
    ffn_hidden_dim: int | None = None,
    local_rope_base: float = 10_000.0,
    global_rope_base: float = 1_000_000.0,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a Gemma 2/3-style causal LM."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if heads < 1 or dim % heads != 0:
        raise ValueError(f"dim must be divisible by heads (dim: {dim}, heads: {heads})")
    if local_global_ratio < 0:
        raise ValueError(f"local_global_ratio must be >= 0 (got {local_global_ratio})")

    head_dim = dim // heads
    cycle = local_global_ratio + 1
    blocks = []
    for layer_idx in range(depth):
        is_global = (layer_idx + 1) % cycle == 0
        blocks.append(
            Block(
                mixer=GroupedQueryAttention(
                    dim=dim,
                    heads=heads,
                    kv_heads=kv_heads,
                    dropout=dropout,
                    bias=False,
                    rope=RotaryEmbedding(
                        head_dim=head_dim,
                        base=global_rope_base if is_global else local_rope_base,
                    ),
                    window_size=None if is_global else window_size,
                    qk_norm=qk_norm,
                    attn_logit_softcap=attn_logit_softcap,
                ),
                ffn=GeGLU(dim=dim, hidden_dim=ffn_hidden_dim, bias=False),
                norm=lambda: RMSNorm(dim),
                post_norm=post_norm,
            )
        )

    return LanguageModel(
        vocab_size=vocab_size,
        dim=dim,
        blocks=blocks,
        max_seq_len=max_seq_len,
        norm=RMSNorm(dim),
        tie_weights=tie_weights,
        use_position_embedding=False,
        embed_scale=math.sqrt(dim),
        final_logit_softcap=final_logit_softcap,
    )


@register(GemmaConfig)
def _build_gemma_from_config(config: GemmaConfig) -> LanguageModel:
    return build_gemma(
        vocab_size=config.vocab_size,
        dim=config.dim,
        heads=config.heads,
        kv_heads=config.kv_heads,
        depth=config.depth,
        max_seq_len=config.max_seq_len,
        window_size=config.window_size,
        local_global_ratio=config.local_global_ratio,
        qk_norm=config.qk_norm,
        post_norm=config.post_norm,
        attn_logit_softcap=config.attn_logit_softcap,
        final_logit_softcap=config.final_logit_softcap,
        ffn_hidden_dim=config.ffn_hidden_dim,
        local_rope_base=config.local_rope_base,
        global_rope_base=config.global_rope_base,
        dropout=config.dropout,
        tie_weights=config.tie_weights,
    )
