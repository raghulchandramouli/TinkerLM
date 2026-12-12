import pytest
import torch
from torch import nn

from tinkerllm.architectures import build_mod_transformer
from tinkerllm.nn import MoDBlock
from tinkerllm.training import train_steps

pytestmark = pytest.mark.core


class CumulativeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.inputs.append(x.detach().clone())
        return x + x[..., 1:2].cumsum(dim=1)


def make_router(capacity_factor=0.5, routing_horizon=None):
    block = CumulativeBlock()
    routed = MoDBlock(block, 2, capacity_factor, routing_horizon)
    with torch.no_grad():
        routed.router.weight.copy_(torch.tensor([[1.0, 0.0]]))
    return routed, block


@pytest.mark.parametrize(
    "time, capacity_factor, k",
    [(1, 0.5, 0), (7, 0.5, 3), (8, 0.25, 2), (8, 0, 0), (8, 1, 8)],
)
def test_exact_capacity_for_each_sequence(time, capacity_factor, k):
    routed, block = make_router(capacity_factor)
    scores = torch.arange(time, dtype=torch.float32) - time // 2
    scores = torch.stack([scores, scores.flip(0), torch.zeros_like(scores)])
    x = torch.stack((scores, torch.ones_like(scores)), dim=-1)

    out = routed(x)

    assert (out[..., 1] != x[..., 1]).sum(dim=1).tolist() == [k, k, k]
    if k:
        assert len(block.inputs) == 1 and block.inputs[0].shape == (3, k, 2)
    else:
        assert not block.inputs and torch.equal(out, x)


def test_routing_changes_with_scores_at_capacity_one():
    routed, block = make_router()
    x = torch.tensor([[[1.0, 1.0], [2.0, 2.0]], [[-1.0, 1.0], [2.0, 2.0]]])
    out = routed(x)
    assert torch.equal(block.inputs[0], x[[0, 1], [0, 1]].unsqueeze(1))
    assert torch.equal(out[[0, 1], [1, 0]], x[[0, 1], [1, 0]])


def test_inplace_block_keeps_original_residual_and_router_gradient():
    routed = MoDBlock(nn.LeakyReLU(0.5, inplace=True), dim=1, capacity_factor=0.5)
    with torch.no_grad():
        routed.router.weight.zero_()
    out = routed(-torch.ones(1, 4, 1))
    torch.testing.assert_close(out.flatten(), torch.tensor([-1.0, -1.0, -0.75, -0.75]))
    out.sum().backward()
    torch.testing.assert_close(routed.router.weight.grad, torch.tensor([[-0.25]]))


def test_selected_tokens_run_in_order_and_bypass_is_exact():
    routed, block = make_router()
    x = torch.tensor(
        [
            [
                [1.0, 1.0],
                [-1.0, 2.0],
                [2.0, 3.0],
                [4.0, 4.0],
                [3.0, 5.0],
                [6.0, 6.0],
                [-2.0, 7.0],
                [-3.0, 8.0],
            ]
        ],
        requires_grad=True,
    )
    kept, skipped = [0, 2, 3, 4], [1, 5, 6, 7]
    out = routed(x)

    selected = x[:, kept]
    assert torch.equal(block.inputs[0], selected)
    assert torch.equal(out[:, skipped], x[:, skipped])
    delta = selected[..., 1:2].cumsum(dim=1)
    expected = selected + selected[..., :1].sigmoid() * delta
    torch.testing.assert_close(out[:, kept], expected)

    out.sum().backward()
    grad = routed.router.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert torch.equal(x.grad[:, skipped], torch.ones_like(x[:, skipped]))


def test_suffix_cannot_displace_causal_routes_or_change_prefix_outputs():
    inputs = torch.tensor(
        [
            [1.0, -1.0, 2.0, -3.0, -4.0, -5.0, -6.0, -7.0],
            [-1.0, -2.0, -3.0, 7.0, -4.0, 1.0, 2.0, 3.0],
        ]
    )
    x = torch.stack((inputs, torch.ones_like(inputs)), dim=-1)
    changed = x.clone()
    changed[:, 3:, 0] = torch.arange(100, 105)
    changed[:, 3:, 1] = 10
    assert (x[0, :, 0].topk(4).indices < 3).sum() == 3
    assert (changed[0, :, 0].topk(4).indices < 3).sum() == 0

    for horizon in (None, 8):
        routed, _ = make_router(routing_horizon=horizon)
        original = routed(x)
        torch.testing.assert_close(original[:, :3], routed(changed)[:, :3])
        assert (original[:, :3, 1] != x[:, :3, 1]).sum(dim=1).tolist() == [2, 0]

    routed, _ = make_router(routing_horizon=8)
    original = routed(x)
    for length in range(1, 8):
        torch.testing.assert_close(original[:, :length], routed(x[:, :length]))

    with pytest.raises(ValueError, match="routing_horizon"):
        routed(torch.zeros(2, 9, 2))


@pytest.mark.parametrize("capacity_factor", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_capacity_is_rejected(capacity_factor):
    with pytest.raises(ValueError, match="capacity_factor"):
        make_router(capacity_factor)


def test_builder_schedule_and_prefix_logits():
    torch.manual_seed(0)
    model = build_mod_transformer(16, dim=16, max_seq_len=8, routing_horizon=8).eval()
    assert [type(block) is MoDBlock for block in model.blocks] == [
        False,
        True,
        False,
        True,
    ]
    custom = build_mod_transformer(16, dim=16, depth=3, mod_layers=(0, 2))
    assert [type(block) is MoDBlock for block in custom.blocks] == [True, False, True]
    dense = build_mod_transformer(16, dim=16, mod_layers=())
    assert all(not isinstance(block, MoDBlock) for block in dense.blocks)
    with pytest.raises(ValueError, match="mod_layers"):
        build_mod_transformer(16, mod_layers=(4,))

    tokens = torch.randint(0, 16, (3, 8))
    with torch.no_grad():
        expected = model(tokens)
        assert expected.shape == (3, 8, 16)
        changed = tokens.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 16
        torch.testing.assert_close(expected[:, :4], model(changed)[:, :4])
        for length in range(1, 8):
            torch.testing.assert_close(expected[:, :length], model(tokens[:, :length]))


def test_mod_model_smoke_training():
    torch.manual_seed(0)
    tokens = torch.randint(0, 16, (4, 9))
    model = build_mod_transformer(16, dim=16, max_seq_len=8)
    before = model.blocks[1].router.weight.detach().clone()
    losses = train_steps(model, tokens, steps=20, lr=3e-3, seed=0, device="cpu")
    assert torch.isfinite(torch.tensor(losses)).all()
    assert losses[-1] < losses[0]
    assert not torch.equal(before, model.blocks[1].router.weight)


def test_layer_indices_are_checked_before_duplicate_removal():
    with pytest.raises(ValueError, match="mod_layers"):
        build_mod_transformer(16, depth=2, mod_layers=(1, True))
