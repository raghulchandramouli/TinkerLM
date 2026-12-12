import math

import pytest
import torch

from tinkerllm import build_from_config
from tinkerllm.architectures import QwenConfig
from tinkerllm.nn import (
    GroupedQueryAttention,
    NTKScaling,
    RotaryEmbedding,
    SparseMoE,
    YaRNScaling,
)
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core


@pytest.mark.parametrize(
    ("bias", "qkv_bias", "expected_input_bias"),
    [
        (False, None, False),
        (True, None, True),
        (False, True, True),
        (True, False, False),
    ],
)
def test_gqa_qkv_bias_keeps_output_bias_independent(
    bias, qkv_bias, expected_input_bias
):
    attention = GroupedQueryAttention(
        dim=32, heads=4, kv_heads=2, bias=bias, qkv_bias=qkv_bias
    )
    bias_keys = {key for key in attention.state_dict() if key.endswith(".bias")}
    expected = (
        {"q_proj.bias", "k_proj.bias", "v_proj.bias"} if expected_input_bias else set()
    )
    if bias:
        expected.add("out_proj.bias")
    assert bias_keys == expected


def test_static_ntk_preserves_highest_frequency_and_scales_lowest():
    dim, base, factor = 8, 10_000, 4
    rope = RotaryEmbedding(dim, base, scaling=NTKScaling(factor))
    scaled_base = base * factor ** (dim / (dim - 2))
    expected = torch.tensor([scaled_base ** (-i / dim) for i in range(0, dim, 2)])
    unscaled = RotaryEmbedding(dim, base).inv_freq
    torch.testing.assert_close(rope.inv_freq, expected)
    torch.testing.assert_close(
        rope.inv_freq[[0, -1]], unscaled[[0, -1]] / torch.tensor([1, factor])
    )


@pytest.mark.parametrize("scaling", [None, NTKScaling(4), YaRNScaling(4, 32768)])
def test_double_rope_preserves_relative_scores_at_long_offsets(scaling):
    rope = RotaryEmbedding(128, scaling=scaling).double()
    x = torch.zeros(1, 1, 2, 128, dtype=torch.double)
    x[..., 1] = 1

    def score(offset):
        first, second = rope.rotate(x, offset)[0, 0]
        return first @ second

    torch.testing.assert_close(score(131072), score(0), atol=1e-10, rtol=0)


def test_yarn_blends_frequencies_and_scales_query_key_magnitude():
    rope = RotaryEmbedding(16, scaling=YaRNScaling(4, original_max_seq_len=2048))
    original = RotaryEmbedding(16).inv_freq
    expected = original * torch.tensor([1, 1, 1, 0.8125, 0.625, 0.4375, 0.25, 0.25])
    torch.testing.assert_close(rope.inv_freq, expected)
    x = torch.randn(2, 3, 15, 16)
    torch.testing.assert_close(
        rope.rotate(x)[:, :, 0], x[:, :, 0] * (1 + 0.1 * math.log(4))
    )
    torch.testing.assert_close(
        rope.rotate(x)[:, :, 8:], rope.rotate(x[:, :, 8:], offset=8)
    )


@pytest.mark.parametrize("scaling", [NTKScaling(1), YaRNScaling(1, 32)])
def test_unit_scaling_agrees_with_unscaled_rope(scaling):
    x = torch.randn(2, 3, 4, 8)
    torch.testing.assert_close(
        RotaryEmbedding(8, scaling=scaling).rotate(x),
        RotaryEmbedding(8).rotate(x),
        rtol=0,
        atol=0,
    )


def test_scaled_rope_rejects_invalid_settings():
    with pytest.raises(ValueError, match="head_dim"):
        RotaryEmbedding(2, scaling=NTKScaling(4))
    with pytest.raises(ValueError, match="factor"):
        NTKScaling(float("inf"))
    with pytest.raises(ValueError, match="original_max_seq_len"):
        YaRNScaling(2, 0)
    with pytest.raises(ValueError, match="thresholds"):
        YaRNScaling(2, 16, beta_fast=1, beta_slow=2)


@pytest.mark.parametrize("variant", ["qwen2.5", "qwen3"])
@pytest.mark.parametrize("moe", [False, True])
def test_qwen_variants_are_causal_overfit_and_round_trip(variant, moe, tmp_path):
    torch.manual_seed(0)
    scaling = NTKScaling(2) if variant == "qwen2.5" else YaRNScaling(2, 8)
    cfg = QwenConfig(
        vocab_size=24,
        dim=32,
        heads=4,
        kv_heads=2,
        depth=2,
        max_seq_len=24,
        variant=variant,
        num_experts=4 if moe else None,
        ffn_hidden_dim=64,
        rope_scaling=scaling,
    )
    model = build_from_config(cfg)
    attn = model.blocks[0].mixer
    assert (attn.q_norm is not None) == (variant == "qwen3")
    assert (attn.k_norm is not None) == (variant == "qwen3")
    assert (attn.q_proj.bias is not None) == (variant == "qwen2.5")
    assert attn.out_proj.bias is None

    tokens = torch.randint(24, (2, 14))
    model.eval()
    with torch.no_grad():
        logits = model(tokens)
        assert logits.shape == (2, 14, 24)
        torch.testing.assert_close(logits[:, :7], model(tokens[:, :7]))
    if moe:
        ffn = model.blocks[0].ffn
        routed = ffn.routed if variant == "qwen2.5" else ffn
        assert isinstance(routed, SparseMoE)
        assert routed.experts[0].hidden_dim < cfg.ffn_hidden_dim
        assert routed.last_expert_counts.sum() == 2 * 7 * cfg.top_k
        if variant == "qwen2.5":
            ffn(torch.randn(2, 7, cfg.dim)).square().sum().backward()
            assert torch.count_nonzero(ffn.shared_gate.weight.grad) > 0

    losses = train_steps(model, tokens, steps=50, lr=3e-3, seed=0, device="cpu")
    assert losses[-1] < 0.3 * losses[0]

    path = tmp_path / "qwen.pt"
    save_checkpoint(path, model)
    restored = build_from_config(cfg)
    load_checkpoint(path, restored)
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(tokens), restored.eval()(tokens))
