"""DeepSeek-V2/V3-inspired reference composition.

Reproduced components (small-scale pure PyTorch):
- Multi-head Latent Attention (MLA) with compressed KV latent + decoupled RoPE
- Dense leading layers (`first_k_dense_replace`) followed by shared-expert SparseMoE layers
- Pre-norm RMSNorm residual blocks and SwiGLU experts

Simplified relative to full DeepSeek-V3: omits multi-token prediction heads,
FP8 training kernels, and distributed expert parallelism.
"""

from dataclasses import dataclass

from tinkerllm.core.block import Block
from tinkerllm.core.model import LanguageModel
from tinkerllm.core.registry import register
from tinkerllm.nn.attention.mla import MultiHeadLatentAttention
from tinkerllm.nn.ffn.swiglu import SwiGLU
from tinkerllm.nn.moe.sparse import SparseMoE
from tinkerllm.nn.norm.rmsnorm import RMSNorm


@dataclass(frozen=True)
class DeepSeekConfig:
    vocab_size: int
    dim: int = 128
    heads: int = 4
    depth: int = 3
    max_seq_len: int = 128
    kv_lora_rank: int = 32
    q_lora_rank: int | None = 64
    qk_nope_head_dim: int = 16
    qk_rope_head_dim: int = 16
    v_head_dim: int = 32
    num_experts: int = 6
    top_k: int = 2
    num_shared_experts: int = 1
    first_k_dense_replace: int = 1
    expert_hidden_dim: int | None = 128
    dense_hidden_dim: int | None = None
    rope_base: float = 10_000.0
    dropout: float = 0.0
    tie_weights: bool = True


def build_deepseek(
    vocab_size: int,
    dim: int = 128,
    heads: int = 4,
    depth: int = 3,
    max_seq_len: int = 128,
    kv_lora_rank: int = 32,
    q_lora_rank: int | None = 64,
    qk_nope_head_dim: int = 16,
    qk_rope_head_dim: int = 16,
    v_head_dim: int = 32,
    num_experts: int = 6,
    top_k: int = 2,
    num_shared_experts: int = 1,
    first_k_dense_replace: int = 1,
    expert_hidden_dim: int | None = 128,
    dense_hidden_dim: int | None = None,
    rope_base: float = 10_000.0,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> LanguageModel:
    """Build a DeepSeek-inspired causal LM (MLA + shared-expert SparseMoE + RMSNorm)."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if first_k_dense_replace < 0 or first_k_dense_replace > depth:
        raise ValueError(f"first_k_dense_replace must be in [0, {depth}]")

    blocks = []
    for layer_idx in range(depth):
        ffn = (
            SwiGLU(dim=dim, hidden_dim=dense_hidden_dim, bias=False)
            if layer_idx < first_k_dense_replace
            else SparseMoE(
                dim=dim,
                num_experts=num_experts,
                top_k=top_k,
                hidden_dim=expert_hidden_dim,
                num_shared_experts=num_shared_experts,
            )
        )
        blocks.append(
            Block(
                mixer=MultiHeadLatentAttention(
                    dim=dim,
                    heads=heads,
                    kv_lora_rank=kv_lora_rank,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=q_lora_rank,
                    rope_base=rope_base,
                    dropout=dropout,
                ),
                ffn=ffn,
                norm=lambda: RMSNorm(dim),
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
    )


@register(DeepSeekConfig)
def _build_deepseek_from_config(config: DeepSeekConfig) -> LanguageModel:
    return build_deepseek(
        vocab_size=config.vocab_size,
        dim=config.dim,
        heads=config.heads,
        depth=config.depth,
        max_seq_len=config.max_seq_len,
        kv_lora_rank=config.kv_lora_rank,
        q_lora_rank=config.q_lora_rank,
        qk_nope_head_dim=config.qk_nope_head_dim,
        qk_rope_head_dim=config.qk_rope_head_dim,
        v_head_dim=config.v_head_dim,
        num_experts=config.num_experts,
        top_k=config.top_k,
        num_shared_experts=config.num_shared_experts,
        first_k_dense_replace=config.first_k_dense_replace,
        expert_hidden_dim=config.expert_hidden_dim,
        dense_hidden_dim=config.dense_hidden_dim,
        rope_base=config.rope_base,
        dropout=config.dropout,
        tie_weights=config.tie_weights,
    )
