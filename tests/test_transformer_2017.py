import math
from pathlib import Path
from runpy import run_path

import pytest
import torch

from tinkerllm.architectures import build_transformer_2017
from tinkerllm.nn import MultiHeadCrossAttention, SinusoidalPositionEncoding

pytestmark = pytest.mark.core


def test_sinusoidal_encoding_uses_interleaved_frequencies_and_supports_odd_widths():
    encoding = SinusoidalPositionEncoding(dim=5)
    positions = torch.tensor([0, 1, 17], dtype=torch.float64)
    expected = torch.tensor(
        [
            [
                math.sin(pos),
                math.cos(pos),
                math.sin(pos / 10_000**0.4),
                math.cos(pos / 10_000**0.4),
                math.sin(pos / 10_000**0.8),
            ]
            for pos in positions.tolist()
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(encoding(positions), expected)


def test_cross_attention_uses_context_keys_and_handles_fully_masked_rows():
    torch.manual_seed(17)
    attention = MultiHeadCrossAttention(dim=8, heads=2)
    query = torch.randn(2, 3, 8, requires_grad=True)
    context = torch.randn(2, 5, 8, requires_grad=True)
    mask = torch.tensor([[False, True, False, True, False], [True] * 5])

    out = attention(query, context, key_padding_mask=mask)
    valid_context = context[:1, [0, 2, 4]]
    torch.testing.assert_close(out[:1], attention(query[:1], valid_context))
    torch.testing.assert_close(out[1], torch.zeros_like(out[1]))

    out.square().sum().backward()
    assert query.grad[0].abs().sum() > 0
    assert context.grad[0, 0].abs().sum() > 0
    torch.testing.assert_close(context.grad[mask], torch.zeros_like(context.grad[mask]))
    assert torch.isfinite(query.grad).all()


def test_transformer_decoder_is_causal_and_ignores_target_padding():
    torch.manual_seed(18)
    model = build_transformer_2017(24, dim=32, heads=4).eval()
    source = torch.randint(0, 24, (2, 6))
    target = torch.randint(0, 24, (2, 7))
    mask = torch.tensor([[True, False, True, False, False, False, False], [False] * 7])
    logits = model(source, target, tgt_padding_mask=mask)

    changed = target.clone()
    changed[mask] = (changed[mask] + 1) % 24
    changed[:, 5:] = (changed[:, 5:] + 1) % 24
    prefix_valid = ~mask[:, :5]
    after = model(source, changed, tgt_padding_mask=mask)
    torch.testing.assert_close(logits[:, :5][prefix_valid], after[:, :5][prefix_valid])

    changed = target.clone()
    changed[:, 1] = (changed[:, 1] + 1) % 24
    assert not torch.allclose(
        logits[:, 1], model(source, changed, tgt_padding_mask=mask)[:, 1]
    )
    assert logits.shape == (2, 7, 24)
    assert torch.isfinite(logits).all()


def test_source_padding_is_hidden_in_encoder_and_cross_attention():
    torch.manual_seed(19)
    model = build_transformer_2017(24, dim=32, heads=4).eval()
    source = torch.randint(0, 24, (2, 6))
    target = torch.randint(0, 24, (2, 4))
    mask = torch.tensor([[False, False, True, False, True, True], [True] * 6])
    expected = model(source, target, src_padding_mask=mask)

    changed = source.clone()
    changed[mask] = (changed[mask] + 1) % 24
    torch.testing.assert_close(expected, model(changed, target, src_padding_mask=mask))

    changed = source.clone()
    changed[0, 0] = (changed[0, 0] + 1) % 24
    assert not torch.allclose(
        expected[0], model(changed, target, src_padding_mask=mask)[0]
    )
    expected.square().mean().backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_transformer_2017_overfits_padded_copy_batch():
    example = (
        Path(__file__).resolve().parents[1] / "examples" / "train_transformer_2017.py"
    )
    initial, final, accuracy = run_path(str(example))["run_demo"]()
    assert final < initial * 0.05
    assert accuracy == 1.0
