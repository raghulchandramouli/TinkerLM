import math

import pytest
import torch

from tinkerllm import Block, build_from_config
from tinkerllm.architectures import DiffTransformerConfig
from tinkerllm.nn import DifferentialAttention, RMSNorm, RotaryEmbedding, SwiGLU
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core


def test_differential_attention_matches_grouped_head_reference():
    torch.manual_seed(4)
    attention = DifferentialAttention(dim=32, heads=4, kv_heads=2, layer_idx=3)
    x = torch.randn(2, 5, 32)
    d = attention.head_dim
    q, k, v = attention.q_proj(x), attention.k_proj(x), attention.v_proj(x)
    expected_lambda = (
        torch.dot(attention.lambda_q1, attention.lambda_k1).exp()
        - torch.dot(attention.lambda_q2, attention.lambda_k2).exp()
        + (0.8 - 0.6 * math.exp(-0.9))
    )
    torch.testing.assert_close(attention.attention_lambda(), expected_lambda)
    future = torch.ones(5, 5, dtype=torch.bool).triu(1)

    outputs = []
    for head in range(4):
        group = head // 2
        probabilities = []
        for pair in range(2):
            q_start, k_start = (head * 2 + pair) * d, (group * 2 + pair) * d
            logits = q[:, :, q_start : q_start + d] @ k[:, :, k_start : k_start + d].mT
            probabilities.append(
                (logits / math.sqrt(d)).masked_fill(future, -torch.inf).softmax(-1)
            )
        values = v[:, :, 2 * d * group : 2 * d * (group + 1)]
        out = (probabilities[0] - expected_lambda * probabilities[1]) @ values
        outputs.append(out * (out.square().mean(-1, keepdim=True) + 1e-5).rsqrt())

    expected = attention.out_proj(
        torch.cat(outputs, dim=-1) * (1 - attention.lambda_init)
    )
    torch.testing.assert_close(attention(x), expected)


def test_differential_block_is_causal_and_learns_lambda():
    torch.manual_seed(0)
    attention = DifferentialAttention(
        dim=32, heads=2, kv_heads=1, rope=RotaryEmbedding(8)
    )
    assert attention.lambda_init == pytest.approx(0.2)
    assert attention.attention_lambda().item() == pytest.approx(0.2, abs=0.1)

    block = Block(attention, SwiGLU(32), norm=lambda: RMSNorm(32))
    x = torch.randn(2, 8, 32, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    with torch.no_grad():
        torch.testing.assert_close(y[:, :5], block(x[:, :5]))
    (y * torch.randn_like(y)).sum().backward()
    assert torch.isfinite(x.grad).all()
    for parameter in (
        attention.lambda_q1,
        attention.lambda_k1,
        attention.lambda_q2,
        attention.lambda_k2,
        attention.head_norm.weight,
    ):
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_diff_transformer_overfits_and_round_trips(tmp_path):
    torch.manual_seed(0)
    cfg = DiffTransformerConfig(24, dim=32, heads=2, depth=2, max_seq_len=16)
    model = build_from_config(cfg)
    assert model.blocks[1].mixer.lambda_init > model.blocks[0].mixer.lambda_init

    tokens = torch.randint(24, (2, 12))
    losses = train_steps(model, tokens, steps=50, lr=3e-3, seed=0, device="cpu")
    assert losses[-1] < 0.3 * losses[0]

    path = tmp_path / "differential.pt"
    save_checkpoint(path, model)
    restored = build_from_config(cfg)
    load_checkpoint(path, restored)
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(tokens), restored.eval()(tokens))
