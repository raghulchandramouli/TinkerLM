import pytest
import torch

from tinkerllm.core.block import Block
from tinkerllm.nn import (
    ALiBi,
    GroupedQueryAttention,
    MultiHeadAttention,
    MultiQueryAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
)

pytestmark = pytest.mark.core


def test_gqa_matches_mha_when_kv_heads_equals_heads():
    torch.manual_seed(0)
    mha = MultiHeadAttention(dim=32, heads=4)
    gqa = GroupedQueryAttention(dim=32, heads=4, kv_heads=4, bias=True)
    with torch.no_grad():
        q_w, k_w, v_w = mha.qkv.weight.chunk(3, dim=0)
        q_b, k_b, v_b = mha.qkv.bias.chunk(3, dim=0)
        gqa.q_proj.weight.copy_(q_w)
        gqa.k_proj.weight.copy_(k_w)
        gqa.v_proj.weight.copy_(v_w)
        gqa.q_proj.bias.copy_(q_b)
        gqa.k_proj.bias.copy_(k_b)
        gqa.v_proj.bias.copy_(v_b)
        gqa.out_proj.weight.copy_(mha.out_proj.weight)
        gqa.out_proj.bias.copy_(mha.out_proj.bias)

    x = torch.randn(2, 10, 32)
    torch.testing.assert_close(gqa(x), mha(x))


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_gqa_and_mqa_are_causal(kv_heads: int):
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=8)
    attn = (
        MultiQueryAttention(dim=32, heads=4, rope=rope)
        if kv_heads == 1
        else GroupedQueryAttention(dim=32, heads=4, kv_heads=kv_heads, rope=rope)
    )
    attn.eval()

    x = torch.randn(2, 8, 32)
    out = attn(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()

    future = x.clone()
    future[:, 5:] = torch.randn(2, 3, 32)
    torch.testing.assert_close(out[:, :5], attn(future)[:, :5])

    present = x.clone()
    present[:, 0] = present[:, 0] + 1.0
    assert not torch.allclose(out[:, 0], attn(present)[:, 0])


def test_gqa_with_alibi_is_causal_and_differentiable():
    torch.manual_seed(0)
    alibi = ALiBi(heads=4)
    attn = GroupedQueryAttention(dim=32, heads=4, kv_heads=2, alibi=alibi)
    x = torch.randn(2, 6, 32, requires_grad=True)
    out = attn(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    with torch.no_grad():
        future = x.detach().clone()
        future[:, 4:] = torch.randn(2, 2, 32)
        torch.testing.assert_close(attn(x.detach())[:, :4], attn(future)[:, :4])


def test_gqa_rejects_invalid_configurations():
    with pytest.raises(ValueError):
        GroupedQueryAttention(dim=30, heads=4, kv_heads=2)
    with pytest.raises(ValueError):
        GroupedQueryAttention(dim=32, heads=4, kv_heads=3)
    with pytest.raises(ValueError):
        GroupedQueryAttention(dim=32, heads=4, kv_heads=0)
    with pytest.raises(ValueError):
        GroupedQueryAttention(dim=32, heads=4, kv_heads=2, alibi=ALiBi(heads=2))


def test_rmsnorm_numerical_fidelity_and_grad():
    torch.manual_seed(0)
    norm = RMSNorm(dim=16, eps=1e-6)
    x = torch.randn(2, 5, 16, requires_grad=True)
    y = norm(x)
    assert y.shape == x.shape

    expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
    torch.testing.assert_close(y, expected)

    y.pow(2).sum().backward()
    assert x.grad is not None and norm.weight.grad is not None
    assert torch.isfinite(x.grad).all()

    with pytest.raises(ValueError):
        RMSNorm(dim=0)


def test_rope_preserves_norm_and_relative_dot_product():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=16)
    q = torch.randn(1, 2, 6, 16)
    k = torch.randn(1, 2, 6, 16)
    q_rot, k_rot = rope(q, k)

    # Rotation preserves Euclidean norm.
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5, rtol=1e-5)

    # Relative position invariance: dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m+s), RoPE(k, n+s)).
    q_single = torch.randn(1, 1, 1, 16)
    k_single = torch.randn(1, 1, 1, 16)
    dot_0_3 = (rope.rotate(q_single, offset=0) * rope.rotate(k_single, offset=3)).sum()
    dot_5_8 = (rope.rotate(q_single, offset=5) * rope.rotate(k_single, offset=8)).sum()
    torch.testing.assert_close(dot_0_3, dot_5_8, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=7)


@pytest.mark.parametrize("heads", [4, 6, 8])
def test_alibi_slopes_and_bias_structure(heads: int):
    alibi = ALiBi(heads=heads)
    bias = alibi(seq_len=5)
    assert bias.shape == (1, heads, 5, 5)
    assert (alibi.slopes > 0).all()
    # Zero bias on the diagonal (distance 0).
    diag = torch.diagonal(bias[0], dim1=-2, dim2=-1)
    torch.testing.assert_close(diag, torch.zeros_like(diag))
    # Strictly more negative for further past tokens.
    assert (bias[0, :, 4, 0] < bias[0, :, 4, 3]).all()


def test_swiglu_shape_and_grad():
    torch.manual_seed(0)
    ffn = SwiGLU(dim=32)
    assert ffn.hidden_dim % 64 == 0
    x = torch.randn(2, 6, 32, requires_grad=True)
    y = ffn(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    with pytest.raises(ValueError):
        SwiGLU(dim=0)


def test_llama_block_composes_cleanly_in_core_block():
    torch.manual_seed(0)
    dim = 32
    block = Block(
        mixer=GroupedQueryAttention(dim=dim, heads=4, kv_heads=2, rope=RotaryEmbedding(dim // 4)),
        ffn=SwiGLU(dim=dim),
        norm=lambda: RMSNorm(dim),
    )
    x = torch.randn(2, 8, dim, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
