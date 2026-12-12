import pytest
import torch
import torch.nn.functional as F

from tinkerllm.architectures import build_molt_kv, build_molt_r, build_u_molt
from tinkerllm.experiments import count_parameters
from tinkerllm.nn import MoLA
from tinkerllm.training import train_steps

pytestmark = pytest.mark.core


def test_mola_reuses_writers_and_combines_all_sources_in_one_distribution():
    layer = MoLA(dim=8, heads=2)
    with torch.no_grad():
        layer.q_proj.weight.zero_()
        layer.out_proj.weight.copy_(torch.eye(8))
    x = torch.randn(2, 5, 8)
    _, prior = layer(torch.randn_like(x))
    _, writer = layer(torch.randn_like(x))
    out, own = layer(x, memory=prior, depth=(writer,))
    assert out.shape == x.shape
    expected = []
    for t in range(x.size(1)):
        sources = [
            prior.value[:, :, :t],
            writer.value[:, :, t : t + 1],
            own.value[:, :, t : t + 1],
        ]
        expected.append(torch.cat(sources, dim=2).mean(2).flatten(1))
    torch.testing.assert_close(out, torch.stack(expected, dim=1))


def test_mola_excludes_same_position_and_future_memory():
    torch.manual_seed(2)
    layer = MoLA(8, heads=2)
    x, previous = torch.randn(2, 6, 8), torch.randn(2, 6, 8, requires_grad=True)
    _, bank = layer(previous)
    y, _ = layer(x, memory=bank)
    derivative = torch.autograd.grad(y[:, 3].sum(), previous)[0]
    assert derivative[:, :3].abs().sum() > 0
    assert derivative[:, 3:].count_nonzero() == 0
    changed = x.clone()
    changed[:, 4:] += 5
    torch.testing.assert_close(y[:, :4], layer(changed, memory=bank)[0][:, :4])
    torch.testing.assert_close(y[:, 0], layer(x)[0][:, 0])


@pytest.mark.parametrize("build", [build_molt_r, build_molt_kv, build_u_molt])
def test_molt_uses_one_stack_for_all_iterations_and_trains(build):
    torch.manual_seed(8)
    model = build(17, dim=16, heads=2, depth=2, iterations=3)
    single = build(17, dim=16, heads=2, depth=2, iterations=1)
    assert count_parameters(model) == count_parameters(single)
    single.load_state_dict(model.state_dict())
    tokens = torch.randint(0, 17, (2, 8))
    outputs = model.loop_logits(tokens)
    assert len(outputs) == 3
    torch.testing.assert_close(outputs[0], single(tokens))
    assert not torch.allclose(outputs[0][:, 1:], outputs[-1][:, 1:])
    torch.testing.assert_close(outputs[-1], model(tokens))
    torch.testing.assert_close(outputs[-1][:, :4], model(tokens[:, :4]))
    reference = torch.stack(
        [
            F.cross_entropy(logits[:, :-1].transpose(1, 2), tokens[:, 1:])
            for logits in outputs
        ]
    ).mean()
    torch.testing.assert_close(model.loss(tokens), reference)
    model.loss(tokens).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    losses = train_steps(model, tokens, steps=15, lr=0.01, seed=8, device="cpu")
    assert losses[-1] < losses[0] * 0.8


@pytest.mark.parametrize("build", [build_molt_kv, build_u_molt])
def test_single_traversal_matches_stabilized_loop_forcing(build):
    torch.manual_seed(15)
    model = build(17, dim=16, heads=2, depth=2, iterations=8).eval()
    tokens = torch.randint(0, 17, (2, 7))
    with torch.no_grad():
        loops = model.loop_logits(tokens)
        streamed = []
        cache = None
        visits = []
        handle = model.encoder[0].register_forward_hook(
            lambda layer, args, out: visits.append(args[0].shape[1])
        )
        for position, token in enumerate(tokens.unbind(1)):
            logits, cache = model.step(token, cache)
            assert all(kv.key.size(2) == position + 1 for kv in cache)
            torch.testing.assert_close(
                logits, loops[position + 1][:, position], atol=1e-5, rtol=1e-4
            )
            streamed.append(logits)
        handle.remove()
        assert visits == [1] * tokens.size(1)
        torch.testing.assert_close(
            torch.stack(streamed, 1), loops[-1], atol=1e-5, rtol=1e-4
        )
        assert not torch.allclose(loops[1], loops[-1])


def test_residual_feedback_changes_first_token_and_cannot_skip_loops():
    torch.manual_seed(0)
    model = build_molt_r(16, dim=16, iterations=2)
    first, second = model.loop_logits(torch.tensor([[2, 3, 4]]))
    assert not torch.allclose(first[:, 0], second[:, 0])
    with pytest.raises(ValueError):
        model.step(torch.tensor([2]))


def test_u_molt_can_skip_intermediate_readouts_and_earlier_positions():
    model = build_u_molt(16, dim=16, depth=2, decoder_depth=2, iterations=4).eval()
    tokens = torch.randint(16, (2, 7))
    visits = []
    model.decoder[0].register_forward_hook(
        lambda layer, args, out: visits.append(args[0].shape[1])
    )
    with torch.no_grad():
        all_loops = model.loop_logits(tokens)
        assert visits == [7] * 4
        visits.clear()
        torch.testing.assert_close(all_loops[-1], model(tokens))
        assert visits == [7]
        visits.clear()
        torch.testing.assert_close(all_loops[-1][:, -1:], model(tokens, last_only=True))
        assert visits == [1]


def test_local_attention_remains_causal_at_a_nonzero_offset():
    layer = MoLA(16, 2)
    x = torch.randn(2, 5, 16)
    torch.testing.assert_close(
        layer(x, offset=3)[0][:, :2], layer(x[:, :2], offset=3)[0]
    )


def test_each_layer_writes_local_keys_once_and_restarts_from_embeddings():
    torch.manual_seed(42)
    model = build_molt_kv(17, dim=16, depth=3, iterations=3)
    tokens = torch.randint(0, 17, (2, 5))
    inputs, writers = [], []
    model.encoder[0].register_forward_pre_hook(
        lambda layer, args: inputs.append(args[0])
    )
    for layer in model.encoder:
        layer.attention.kv.register_forward_hook(
            lambda module, args, out: writers.append(out)
        )
    model(tokens)
    assert len(writers) == 3 * 3
    assert len(inputs) == 3
    assert all(x is inputs[0] for x in inputs)
    torch.testing.assert_close(inputs[0], model.token_embedding(tokens))


def test_streaming_is_branchable_and_checks_cache_shape_and_context_limit():
    model = build_u_molt(17, dim=16, depth=2, iterations=4, max_seq_len=2)
    token = torch.tensor([1, 2])
    _, bank = model.step(token)
    logits, extended = model.step(token, bank)
    again, _ = model.step(token, bank)
    torch.testing.assert_close(again, logits)
    assert all(kv.key.size(2) == 1 for kv in bank)
    for bad in [bank[:-1], extended, (extended[0], *bank[1:])]:
        with pytest.raises(ValueError):
            model.step(token, bad)
    with pytest.raises(ValueError):
        model.step(token[:1], bank)
    with pytest.raises(ValueError):
        model(torch.zeros(2, 3, dtype=torch.long))


@pytest.mark.parametrize("build", [build_molt_r, build_molt_kv, build_u_molt])
def test_checkpoint_round_trip_preserves_intermediate_predictions(build, tmp_path):
    from tinkerllm.training import load_checkpoint, save_checkpoint

    model = build(17, dim=16, heads=2, iterations=3)
    tokens = torch.randint(0, 17, (2, 6))
    expected = model.loop_logits(tokens)
    path = tmp_path / "molt.pt"
    save_checkpoint(path, model)
    restored = build(17, dim=16, heads=2, iterations=3)
    load_checkpoint(path, restored)
    torch.testing.assert_close(restored.loop_logits(tokens), expected)
