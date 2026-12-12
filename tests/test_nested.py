import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tinkerllm import build_from_config
from tinkerllm.architectures import (
    HopeConfig,
    MatFormerConfig,
    build_hope,
    build_matformer,
)
from tinkerllm.nn import ContinuumMemorySystem, NestedFFN
from tinkerllm.training import (
    cms_train_step,
    joint_granularity_loss,
    load_checkpoint,
    save_checkpoint,
)

pytestmark = pytest.mark.core


@pytest.mark.parametrize(
    "ratio, width", [(0.01, 1), (0.25, 3), (0.5, 6), (0.75, 9), (1.0, 12)]
)
def test_nested_ffn_uses_exact_prefix_and_backpropagates_only_through_it(ratio, width):
    torch.manual_seed(0)
    ffn = NestedFFN(dim=8, hidden_dim=12).double()
    x = torch.randn(2, 5, 8, dtype=torch.double)
    expected_hidden = F.linear(x, ffn.up.weight[:width], ffn.up.bias[:width])
    expected = F.linear(
        F.gelu(expected_hidden, approximate="tanh"),
        ffn.down.weight[:, :width],
        ffn.down.bias,
    )

    output = ffn(x, ratio)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    output.square().sum().backward()
    for active, inactive in (
        (ffn.up.weight.grad[:width], ffn.up.weight.grad[width:]),
        (ffn.up.bias.grad[:width], ffn.up.bias.grad[width:]),
        (ffn.down.weight.grad[:, :width], ffn.down.weight.grad[:, width:]),
    ):
        assert active.count_nonzero() > 0
        assert inactive.count_nonzero() == 0


@pytest.mark.parametrize("ratio", [0.0, -0.25, 1.5, float("nan")])
def test_nested_ffn_rejects_invalid_ratios(ratio):
    ffn = NestedFFN(dim=4, hidden_dim=8)
    with pytest.raises(ValueError, match="granularity"):
        ffn(torch.ones(1, 2, 4), ratio)
    with pytest.raises(ValueError, match="granularity"):
        ffn.extract(ratio)


def test_joint_loss_trains_all_widths_and_extracts_an_independent_submodel(tmp_path):
    torch.manual_seed(0)
    model = build_matformer(vocab_size=23, dim=16, heads=2, depth=2, ffn_hidden_dim=28)
    tokens = torch.randint(0, 23, (2, 9))
    ratios = (0.25, 0.5, 0.75, 1.0)

    with pytest.raises(ValueError, match="granularities"):
        joint_granularity_loss(model, tokens, ())
    expected = torch.stack([model.loss(tokens, ratio) for ratio in ratios]).mean()
    torch.testing.assert_close(joint_granularity_loss(model, tokens, ratios), expected)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    with torch.no_grad():
        before = [model.loss(tokens, ratio) for ratio in ratios]
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = joint_granularity_loss(model, tokens, ratios)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        assert all(
            model.loss(tokens, ratio) < initial / 3
            for ratio, initial in zip(ratios, before)
        )

    model.eval().double()
    ratio, width = 0.6, 17
    model.blocks[0].ffn.up.weight.requires_grad_(False)
    with torch.no_grad():
        expected_logits = model(tokens, ratio)
    extracted = model.extract(ratio)

    assert not extracted.training
    assert extracted.token_embedding.weight is extracted.head.weight
    assert extracted.head.weight.dtype == torch.double
    assert not extracted.blocks[0].ffn.up.weight.requires_grad
    assert sum(p.numel() for p in extracted.parameters()) < sum(
        p.numel() for p in model.parameters()
    )
    for original, smaller in zip(model.blocks, extracted.blocks):
        torch.testing.assert_close(
            smaller.ffn.up.weight, original.ffn.up.weight[:width]
        )
        torch.testing.assert_close(smaller.ffn.up.bias, original.ffn.up.bias[:width])
        torch.testing.assert_close(
            smaller.ffn.down.weight, original.ffn.down.weight[:, :width]
        )
        torch.testing.assert_close(smaller.ffn.down.bias, original.ffn.down.bias)
        assert smaller.ffn.up.out_features == smaller.ffn.down.in_features == width
        for parameter in smaller.ffn.parameters():
            assert (
                parameter.untyped_storage().nbytes()
                == parameter.numel() * parameter.element_size()
            )
    for source, target in zip(model.parameters(), extracted.parameters()):
        assert (
            source.untyped_storage().data_ptr() != target.untyped_storage().data_ptr()
        )
    with torch.no_grad():
        torch.testing.assert_close(extracted(tokens), expected_logits)
        model.token_embedding.weight.zero_()
        model.blocks[1].ffn.down.weight.zero_()
        torch.testing.assert_close(extracted(tokens), expected_logits)

    path = tmp_path / "extracted.pt"
    save_checkpoint(path, extracted)
    restored = (
        build_matformer(vocab_size=23, dim=16, heads=2, depth=2, ffn_hidden_dim=width)
        .eval()
        .double()
    )
    load_checkpoint(path, restored)
    torch.testing.assert_close(restored(tokens), expected_logits)


@pytest.mark.parametrize("periods", [(), (1,), (1, 1), (0, 1), (True, 2), (1, 2.5)])
def test_cms_rejects_invalid_update_periods(periods):
    with pytest.raises(ValueError, match="periods"):
        ContinuumMemorySystem(dim=8, periods=periods)


def test_cms_gradients_and_causality():
    torch.manual_seed(0)
    cms = ContinuumMemorySystem(dim=8, periods=(1, 2, 4))
    x = torch.randn(2, 5, 8, requires_grad=True)
    output = cms(x)
    assert output.shape == x.shape
    output[:, :3].square().mean().backward()
    assert x.grad[:, :3].count_nonzero() > 0
    assert x.grad[:, 3:].count_nonzero() == 0
    for level in cms.levels:
        for parameter in level.parameters():
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.count_nonzero() > 0


def test_cms_schedule_keeps_inactive_weights_and_adamw_state_fixed():
    torch.manual_seed(0)
    periods = (1, 2, 3)
    model = build_hope(vocab_size=23, dim=16, heads=2, depth=2, periods=periods)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    tokens = torch.randint(0, 23, (2, 8))
    for step in range(1, 8):
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        loss = cms_train_step(model, optimizer, tokens, step)
        assert torch.isfinite(loss) and not loss.requires_grad
        assert not torch.equal(
            model.token_embedding.weight, before["token_embedding.weight"]
        )

        for i, block in enumerate(model.blocks):
            for j, (period, level) in enumerate(zip(periods, block.ffn.levels)):
                for name, parameter in level.named_parameters():
                    previous = before[f"blocks.{i}.ffn.levels.{j}.{name}"]
                    if step % period == 0:
                        assert not torch.equal(parameter, previous)
                    else:
                        assert torch.equal(parameter, previous)
                        assert parameter.grad is None
                    if step < period:
                        assert parameter not in optimizer.state
                    else:
                        assert (
                            optimizer.state[parameter]["step"].item() == step // period
                        )


@pytest.mark.parametrize(
    "config",
    [
        MatFormerConfig(vocab_size=23, dim=16, heads=2, depth=2),
        HopeConfig(vocab_size=23, dim=16, heads=2, depth=2, periods=(1, 3)),
    ],
)
def test_reference_model_shape_causality_and_checkpoint(config, tmp_path):
    torch.manual_seed(0)
    model = build_from_config(config).eval()
    tokens = torch.randint(0, config.vocab_size, (2, 9))
    future = tokens.clone()
    future[:, 6:] = (tokens[:, 6:] + 1) % config.vocab_size
    kwargs = {"granularity": 0.5} if isinstance(config, MatFormerConfig) else {}
    logits = model(tokens, **kwargs)
    assert logits.shape == (2, 9, config.vocab_size)
    torch.testing.assert_close(model(future, **kwargs)[:, :6], logits[:, :6])
    assert not torch.allclose(model(future, **kwargs)[:, 6:], logits[:, 6:])

    path = tmp_path / "nested.pt"
    save_checkpoint(path, model)
    restored = build_from_config(config).eval()
    load_checkpoint(path, restored)
    torch.testing.assert_close(restored(tokens, **kwargs), logits)


def test_hope_overfits_one_batch_with_cms_schedule():
    torch.manual_seed(0)
    model = build_hope(vocab_size=23, dim=24, heads=2, depth=2, periods=(1, 3))
    tokens = torch.randint(0, 23, (2, 9))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    losses = [cms_train_step(model, optimizer, tokens, step) for step in range(1, 41)]
    assert losses[-1] < losses[0] / 4


def test_experiment_helpers_import_before_any_architecture():
    subprocess.run(
        [sys.executable, "-c", "from tinkerllm.experiments import compare_models"],
        cwd=Path(__file__).resolve().parents[1] / "src",
        check=True,
    )
