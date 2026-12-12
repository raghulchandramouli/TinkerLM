from pathlib import Path
from runpy import run_path

import pytest
import torch
from torch import nn

from tinkerllm import Loop, Repeat
from tinkerllm.architectures import build_looped_transformer
from tinkerllm.experiments import count_parameters
from tinkerllm.training import train_steps

pytestmark = pytest.mark.core


def test_repeat_is_independent_and_loop_accumulates_shared_gradients():
    layer = nn.Linear(3, 3, bias=False)
    loop = Loop(layer, iterations=3)
    repeated = Repeat(lambda: nn.Linear(3, 3, bias=False), depth=3)
    assert count_parameters(repeated) == 3 * count_parameters(loop) == 27
    for block in repeated:
        block.load_state_dict(layer.state_dict())
    x = torch.randn(5, 3)
    torch.testing.assert_close(repeated(x), loop(x))
    loop(x).sum().backward()
    repeated(x).sum().backward()
    torch.testing.assert_close(layer.weight.grad, sum(b.weight.grad for b in repeated))
    with pytest.raises(ValueError):
        Repeat(lambda: layer, depth=2)
    with pytest.raises(ValueError):
        Loop(layer, iterations=0)


def test_repeat_can_run_a_shorter_stack_without_reinitializing_layers():
    stack = Repeat(lambda: nn.Linear(3, 3), depth=3)
    short = stack[:2]
    assert short[0] is stack[0] and short[-1] is stack[1]
    x = torch.randn(2, 3)
    torch.testing.assert_close(short(x), stack[1](stack[0](x)))


def test_loop_carries_explicit_state_and_clears_it_between_calls():
    class Cell(nn.Module):
        def forward(self, x, state):
            return x + state, state + 1

    loop = Loop(Cell(), 3)
    x = torch.zeros(1, 2)
    out, state = loop(x, state=torch.ones_like(x))
    torch.testing.assert_close(out, x + 6)
    torch.testing.assert_close(state, x + 4)
    reset, _ = loop(x, state=torch.zeros_like(x))
    torch.testing.assert_close(reset, x + 3)


def test_halting_freezes_each_token_and_exits_when_all_are_done():
    calls = []

    class Increment(nn.Module):
        def forward(self, x):
            calls.append(1)
            return x + 1

    loop = Loop(Increment(), iterations=8, halt=lambda x, i: x[..., 0] >= 4)
    x = torch.tensor([[[1.0], [3.0]], [[2.0], [1.0]]])
    torch.testing.assert_close(loop(x), torch.full_like(x, 4))
    assert len(calls) == 3


def test_halting_preserves_frozen_tokens_with_an_inplace_block():
    loop = Loop(
        nn.LeakyReLU(negative_slope=0.5, inplace=True),
        iterations=4,
        halt=lambda x, i: x[..., 0] >= -1,
    )
    x = torch.tensor([[[-2.0], [-8.0]]])
    torch.testing.assert_close(loop(x), torch.full_like(x, -1))
    x = torch.tensor([[[-2.0], [-8.0]]], requires_grad=True)
    loop(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[[0.5], [0.125]]]))


def test_looped_transformer_is_causal_and_can_train():
    torch.manual_seed(3)
    model = build_looped_transformer(
        16, dim=16, heads=2, depth=2, iterations=3, halt=lambda x, i: x[..., 0] > 0
    )
    tokens = torch.randint(0, 16, (2, 9))
    torch.testing.assert_close(model(tokens)[:, :5], model(tokens[:, :5]))
    losses = train_steps(model, tokens, steps=20, lr=0.01, seed=0, device="cpu")
    assert losses[-1] < 0.6 * losses[0]


def test_user_graph_composes_in_python_and_preserves_the_prefix():
    path = Path(__file__).resolve().parents[1] / "examples" / "custom_graph.py"
    model = run_path(str(path))["build_custom_graph"](16).eval()
    tokens = torch.randint(0, 16, (2, 7))
    torch.testing.assert_close(model(tokens)[:, :4], model(tokens[:, :4]))
    model.loss(tokens).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
