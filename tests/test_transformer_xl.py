import math
from pathlib import Path
from runpy import run_path

import pytest
import torch

from tinkerllm.architectures import build_transformer_xl
from tinkerllm.nn import RelativePositionAttention

pytestmark = pytest.mark.core


def test_relative_attention_matches_four_term_reference():
    torch.manual_seed(29)
    dim, heads, head_dim = 6, 2, 3
    attention = RelativePositionAttention(dim, heads).double()
    with torch.no_grad():
        attention.u.normal_()
        attention.v.normal_()
    context = torch.randn(2, 7, dim, dtype=torch.float64)
    memory, segment = context[:, :4], context[:, 4:]
    actual = attention(segment, memory)

    queries = attention.q_proj(segment).reshape(2, 3, heads, head_dim)
    keys, values = attention.kv_proj(context).chunk(2, dim=-1)
    keys = keys.reshape(2, 7, heads, head_dim)
    values = values.reshape(2, 7, heads, head_dim)
    expected = torch.empty_like(queries)
    for batch in range(2):
        for i in range(3):
            for head in range(heads):
                q = queries[batch, i, head]
                u = attention.u[head, 0]
                v = attention.v[head, 0]
                scores = []
                for j in range(i + 5):
                    distance = 4 + i - j
                    encoding = []
                    for channel in range(0, dim, 2):
                        angle = distance / 10_000 ** (channel / dim)
                        encoding.extend((math.sin(angle), math.cos(angle)))
                    r = attention.r_proj(context.new_tensor(encoding)).reshape(
                        heads, head_dim
                    )[head]
                    k = keys[batch, j, head]
                    score = q.dot(k) + q.dot(r) + u.dot(k) + v.dot(r)
                    scores.append(score / math.sqrt(head_dim))
                weights = torch.stack(scores).softmax(dim=0)
                expected[batch, i, head] = weights @ values[batch, : i + 5, head]
    torch.testing.assert_close(
        actual, attention.out_proj(expected.flatten(2)), atol=1e-7, rtol=1e-7
    )


def test_transformer_xl_segment_boundaries_preserve_positions_and_causality():
    torch.manual_seed(30)
    model = build_transformer_xl(16, dim=24, heads=3, depth=3, mem_len=9).eval()
    tokens = torch.randint(0, 16, (2, 10))
    full, _ = model(tokens)
    first, memory = model(tokens[:, :2])
    middle, memory = model(tokens[:, 2:6], memory)
    last, _ = model(tokens[:, 6:], memory)
    torch.testing.assert_close(torch.cat((first, middle, last), dim=1), full)

    changed = tokens.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 16
    modified, _ = model(changed[:, 6:], memory)
    torch.testing.assert_close(last[:, :2], modified[:, :2])
    assert not torch.allclose(last[:, 2:], modified[:, 2:])

    reset, _ = model(tokens[:, 6:])
    assert not torch.allclose(last, reset)


def test_relative_positions_are_shift_invariant_after_prefix_eviction():
    torch.manual_seed(32)
    model = build_transformer_xl(16, dim=24, heads=3, depth=1, mem_len=3).eval()
    prefix = torch.randint(0, 16, (2, 5))
    suffix = torch.randint(0, 16, (2, 3))
    segment = torch.randint(0, 16, (2, 4))

    _, at_origin = model(suffix)
    _, shifted = model(torch.cat((prefix, suffix), dim=1))
    original, _ = model(segment, at_origin)
    after_shift, _ = model(segment, shifted)
    torch.testing.assert_close(original, after_shift)


def test_segment_memory_retains_only_recent_states_without_gradients():
    torch.manual_seed(31)
    model = build_transformer_xl(16, dim=24, heads=3, depth=2, mem_len=4)
    first = torch.randint(0, 16, (2, 3))
    second = torch.randint(0, 16, (2, 3))
    _, previous = model(first)
    previous = tuple(state.requires_grad_() for state in previous)
    logits, current = model(second, previous)
    logits.square().mean().backward()

    assert len(current) == len(previous) == 2
    for old, new in zip(previous, current):
        assert new.shape == (2, 4, 24)
        assert old.grad is None
        assert not new.requires_grad
        torch.testing.assert_close(new[:, :1], old[:, -1:])
    assert model.blocks[0].attention.u.grad.abs().sum() > 0
    assert model.blocks[0].attention.v.grad.abs().sum() > 0


def test_transformer_xl_memory_can_be_disabled():
    model = build_transformer_xl(16, dim=24, heads=3, mem_len=0)
    tokens = torch.randint(0, 16, (2, 3))
    logits, memory = model(tokens)
    assert memory == ()
    reset_logits, reset_memory = model(tokens, memory)
    assert reset_memory == ()
    torch.testing.assert_close(reset_logits, logits)


def test_transformer_xl_learns_next_token_from_previous_segment():
    example = (
        Path(__file__).resolve().parents[1] / "examples" / "train_transformer_xl.py"
    )
    carried_loss, reset_loss = run_path(str(example))["run_demo"]()
    assert carried_loss < 0.2
    assert reset_loss >= math.log(8) - 1e-5
    assert reset_loss - carried_loss > 1.0
