import pytest
import torch
from torch import nn

from tinkerllm import ParallelBlock, build_from_config
from tinkerllm.architectures import PalmConfig
from tinkerllm.nn import MultiQueryAttention
from tinkerllm.training import train_steps

pytestmark = pytest.mark.core


class _FusedProjection(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.projection = nn.Linear(dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second = self.projection(x).chunk(2, dim=-1)
        return first + second


def test_parallel_block_shares_one_normalized_input_with_custom_modules():
    torch.manual_seed(0)
    dim = 12
    fused = _FusedProjection(dim)
    first = nn.Linear(dim, dim, bias=False)
    second = nn.Linear(dim, dim, bias=False)
    separate = ParallelBlock(lambda: nn.LayerNorm(dim), mixer=first, ffn=second)
    combined = ParallelBlock(lambda: nn.LayerNorm(dim), fused=fused)
    with torch.no_grad():
        fused.projection.weight.copy_(torch.cat((first.weight, second.weight)))

    normalized_inputs = []
    separate.norm.register_forward_hook(
        lambda _module, _args, output: normalized_inputs.append(output)
    )
    x = torch.randn(2, 5, dim, requires_grad=True)
    separate_y = separate(x)
    assert len(normalized_inputs) == 1
    norm_x = normalized_inputs[0]
    assert separate_y.shape == x.shape
    torch.testing.assert_close(separate_y, x + first(norm_x) + second(norm_x))
    torch.testing.assert_close(separate_y, combined(x))

    separate_y.square().mean().backward()
    combined(x).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(separate.norm.weight.grad) == dim
    assert torch.count_nonzero(combined.norm.weight.grad) == dim
    torch.testing.assert_close(
        fused.projection.weight.grad, torch.cat((first.weight.grad, second.weight.grad))
    )


def test_parallel_block_requires_one_complete_branch_configuration():
    with pytest.raises(ValueError, match="supply both"):
        ParallelBlock(nn.Identity, mixer=nn.Identity())
    with pytest.raises(ValueError, match="mutually exclusive"):
        ParallelBlock(
            nn.Identity, fused=nn.Identity(), mixer=nn.Identity(), ffn=nn.Identity()
        )


def test_palm_builder_is_causal_and_overfits():
    torch.manual_seed(0)
    cfg = PalmConfig(vocab_size=24, dim=32, heads=4, depth=2, max_seq_len=16)
    model = build_from_config(cfg)
    block = model.blocks[0]
    assert isinstance(block, ParallelBlock)
    assert isinstance(block.mixer, MultiQueryAttention) and block.mixer.kv_heads == 1
    assert block.norm.bias is None and model.norm.bias is None

    tokens = torch.randint(24, (2, 12))
    model.eval()
    with torch.no_grad():
        logits = model(tokens)
        assert logits.shape == (2, 12, 24)
        torch.testing.assert_close(logits[:, :7], model(tokens[:, :7]))
    losses = train_steps(model, tokens, steps=50, lr=3e-3, seed=0, device="cpu")
    assert losses[-1] < 0.3 * losses[0]
