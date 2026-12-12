import pytest
import torch
import torch.nn.functional as F

from tinkerllm.nn import (
    DeltaNet,
    GatedDeltaNet,
    KimiDeltaAttention,
    LinearAttention,
    Mamba1,
    Mamba2,
)
from tinkerllm.nn.mixers.kda import _kda_chunk
from tinkerllm.nn.mixers.mamba2 import _ssd_chunk

pytestmark = pytest.mark.core


def _state_tensors(state):
    if isinstance(state, torch.Tensor):
        return (state,)
    return tuple(state)


@pytest.mark.parametrize(
    "mixer_type, options, shapes",
    [
        (LinearAttention, {"heads": 3}, ((2, 3, 4, 4), (2, 3, 4))),
        (DeltaNet, {"heads": 3}, ((2, 3, 4, 4),)),
        (GatedDeltaNet, {"heads": 3}, ((2, 3, 4, 4),)),
        (KimiDeltaAttention, {"heads": 3, "chunk_size": 4}, ((2, 3, 4, 4),)),
        (Mamba1, {"state_size": 5, "conv_kernel": 3}, ((2, 24, 2), (2, 24, 5))),
        (
            Mamba2,
            {"heads": 3, "state_size": 5, "conv_kernel": 3, "chunk_size": 4},
            ((2, 34, 2), (2, 3, 5, 8)),
        ),
    ],
)
def test_stateful_mixer_prefill_step_split_reset_causality_and_grad(
    mixer_type, options, shapes
):
    torch.manual_seed(3)
    mixer = mixer_type(12, **options).double()
    x = torch.randn(2, 11, 12, dtype=torch.float64, requires_grad=True)
    zero_out, prefix_state = mixer.prefill(x[:, :3])
    original_state = [value.clone() for value in _state_tensors(prefix_state)]
    assert tuple(value.shape for value in original_state) == shapes
    assert all(torch.count_nonzero(value) for value in original_state)

    full_out, full_state = mixer.prefill(x)
    torch.testing.assert_close(zero_out, full_out[:, :3])
    torch.testing.assert_close(mixer(x), full_out)
    changed_future = torch.cat((x[:, :6], torch.randn_like(x[:, 6:]) * 10), dim=1)
    torch.testing.assert_close(mixer(changed_future)[:, :6], full_out[:, :6])

    expected, expected_state = mixer.prefill(x[:, 3:], prefix_state)
    torch.testing.assert_close(expected, full_out[:, 3:])
    for reference, actual in zip(
        _state_tensors(full_state), _state_tensors(expected_state)
    ):
        torch.testing.assert_close(actual, reference)

    warm_out, warm_state = mixer.prefill(x[:, 3:8], prefix_state)
    tail_out, tail_state = mixer.prefill(x[:, 8:], warm_state)
    torch.testing.assert_close(torch.cat((warm_out, tail_out), dim=1), expected)
    for reference, actual in zip(
        _state_tensors(expected_state), _state_tensors(tail_state)
    ):
        torch.testing.assert_close(actual, reference)

    outputs = []
    state = prefix_state
    for token in x[:, 3:].unbind(1):
        y, state = mixer.step(token, state)
        outputs.append(y)
    torch.testing.assert_close(torch.stack(outputs, dim=1), expected)
    for reference, actual in zip(_state_tensors(expected_state), _state_tensors(state)):
        torch.testing.assert_close(actual, reference)
    for reference, actual in zip(original_state, _state_tensors(prefix_state)):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)

    reset, _ = mixer.prefill(x[:, 3:])
    assert not torch.allclose(reset, expected)
    torch.testing.assert_close(reset, mixer(x[:, 3:]))
    full_out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in mixer.parameters()
    )


def test_linear_attention_matches_dense_causal_kernel():
    torch.manual_seed(0)
    layer = LinearAttention(6, heads=2).double()
    x = torch.randn(2, 7, 6, dtype=torch.float64)
    q, k, v = layer.qkv(x).reshape(2, 7, 3, 2, 3).permute(2, 0, 3, 1, 4)
    scores = ((F.elu(q) + 1) @ (F.elu(k) + 1).transpose(-2, -1)).tril()
    weighted_values = (scores @ v) / (scores.sum(-1, keepdim=True) + layer.eps)
    reference = layer.out_proj(weighted_values.transpose(1, 2).reshape_as(x))
    torch.testing.assert_close(layer(x), reference)


def _kda_recurrence(q, k, v, beta, log_decay, state):
    identity = torch.eye(k.size(-1), dtype=k.dtype, device=k.device)
    outputs = []
    for t in range(q.size(2)):
        key = k[:, :, t]
        rate = beta[:, :, t].unsqueeze(-1)
        erase = identity - rate * (key.unsqueeze(-1) * key.unsqueeze(-2))
        transition = erase * log_decay[:, :, t].exp().unsqueeze(-2)
        state = transition @ state + rate * (
            key.unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
        )
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], state))
    return torch.stack(outputs, dim=2), state


@pytest.mark.parametrize("chunk_size", [1, 4, 20])
def test_kda_dplr_matches_matrix_recurrence_and_gradients(chunk_size):
    torch.manual_seed(9)
    batch, heads, time, keys, values = 2, 2, 9, 3, 5
    dtype = torch.float64
    q = torch.randn(batch, heads, time, keys, dtype=dtype)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, heads, time, values, dtype=dtype)
    beta = torch.rand(batch, heads, time, 1, dtype=dtype)
    log_decay = -torch.rand_like(q) * 3
    initial = torch.randn(batch, heads, keys, values, dtype=dtype)
    inputs = tuple(
        tensor.requires_grad_() for tensor in (q, k, v, beta, log_decay, initial)
    )

    state = initial
    outputs = []
    for start in range(0, time, chunk_size):
        end = start + chunk_size
        out, state = _kda_chunk(
            q[:, :, start:end],
            k[:, :, start:end],
            v[:, :, start:end],
            beta[:, :, start:end],
            log_decay[:, :, start:end],
            state,
        )
        outputs.append(out)
    parallel = torch.cat(outputs, dim=2), state
    recurrent = _kda_recurrence(*inputs)
    for actual, expected in zip(parallel, recurrent):
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)

    upstream = tuple(torch.randn_like(tensor) for tensor in parallel)
    parallel_grads = torch.autograd.grad(parallel, inputs, grad_outputs=upstream)
    recurrent_grads = torch.autograd.grad(recurrent, inputs, grad_outputs=upstream)
    for actual, expected in zip(parallel_grads, recurrent_grads):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)


def test_kda_channelwise_gate_and_extreme_decay():
    torch.manual_seed(18)
    mixer = KimiDeltaAttention(12, heads=3, chunk_size=12)
    with torch.no_grad():
        mixer.decay_proj.weight.zero_()
        mixer.decay_proj.bias.copy_(torch.tensor([-1e12, -80.0, 0.1, 80.0]).repeat(3))

    x = torch.randn(2, 15, 12, requires_grad=True)
    memory = torch.randn(2, 3, 4, 4)
    out, state = mixer.prefill(x, memory)
    steps = []
    for token in x.unbind(dim=1):
        y, memory = mixer.step(token, memory)
        steps.append(y)
    torch.testing.assert_close(out, torch.stack(steps, dim=1))
    torch.testing.assert_close(state, memory)
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    (out.square().mean() + state.square().mean()).backward()
    gate_grad = mixer.decay_proj.bias.grad.reshape(3, 4)
    assert torch.isfinite(gate_grad).all()
    assert gate_grad[:, 2].abs().sum() > 0


def _ssd_recurrence(x, b, c, log_decay, state):
    outputs = []
    for t in range(x.size(2)):
        write = torch.einsum(
            "bhn,bhp->bhnp", b[:, :, t].expand_as(state[..., 0]), x[:, :, t]
        )
        state = log_decay[:, :, t, None, None].exp() * state + write
        result = torch.einsum(
            "bhn,bhnp->bhp", c[:, :, t].expand_as(state[..., 0]), state
        )
        outputs.append(result)
    return torch.stack(outputs, dim=2), state


@pytest.mark.parametrize("chunk_size", [1, 4, 20])
def test_ssd_chunkwise_matches_scalar_ssm_recurrence(chunk_size):
    torch.manual_seed(23)
    x = torch.randn(2, 3, 9, 4, dtype=torch.float64)
    b = torch.randn(2, 1, 9, 5, dtype=x.dtype)
    c = torch.randn_like(b)
    log_decay = -torch.rand(2, 3, 9, dtype=x.dtype)
    initial = torch.randn(2, 3, 5, 4, dtype=x.dtype)
    inputs = tuple(tensor.requires_grad_() for tensor in (x, b, c, log_decay, initial))

    state = initial
    outputs = []
    for start in range(0, x.size(2), chunk_size):
        end = start + chunk_size
        out, state = _ssd_chunk(
            x[:, :, start:end],
            b[:, :, start:end],
            c[:, :, start:end],
            log_decay[:, :, start:end],
            state,
        )
        outputs.append(out)
    chunkwise = torch.cat(outputs, dim=2), state
    recurrent = _ssd_recurrence(*inputs)
    for actual, expected in zip(chunkwise, recurrent):
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)
    upstream = tuple(torch.randn_like(tensor) for tensor in chunkwise)
    actual_grads = torch.autograd.grad(chunkwise, inputs, grad_outputs=upstream)
    expected_grads = torch.autograd.grad(recurrent, inputs, grad_outputs=upstream)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)


def test_ssd_stable_after_a_large_decay():
    x = torch.ones(1, 1, 6, 1, requires_grad=True)
    log_decay = torch.tensor(
        [[[-1e12, -0.5, -0.25, -1e12, -0.75, -0.25]]], requires_grad=True
    )
    initial = torch.full((1, 1, 1, 1), 9.0)
    actual = _ssd_chunk(x, x, x, log_decay, initial)
    expected = _ssd_recurrence(x, x, x, log_decay, initial)
    for result, reference in zip(actual, expected):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, reference)
    sum(result.sum() for result in actual).backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(log_decay.grad).all()


def test_mamba1_s6_matches_explicit_decayed_writes():
    torch.manual_seed(44)
    layer = Mamba1(6, state_size=2, expand=1, conv_kernel=1).double()
    x = torch.randn(1, 5, 6, dtype=torch.float64)
    projected, gate = layer.in_proj(x).chunk(2, dim=-1)
    u = F.silu(projected * layer.conv.weight[:, 0, 0] + layer.conv.bias)
    dt, b, c = layer.select(u).split((layer.dt_rank, 2, 2), dim=-1)
    dt = F.softplus(layer.dt_proj(dt) + layer.dt_bias)
    log_decay = -dt.unsqueeze(-1) * layer.a_log.exp()
    writes = torch.einsum("bti,btn->btin", dt * u, b)

    states = []
    for t in range(x.size(1)):
        state = sum(
            writes[:, source] * log_decay[:, source + 1 : t + 1].sum(dim=1).exp()
            for source in range(t + 1)
        )
        states.append(state)
    read = torch.einsum("btin,btn->bti", torch.stack(states, dim=1), c)
    expected = layer.out_proj((read + layer.skip * u) * F.silu(gate))
    out, state = layer.prefill(x)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(state.ssm, states[-1])
    assert state.conv.shape == (1, 6, 0)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
)
def test_kda_solves_every_head_across_batches(device):
    torch.manual_seed(4)
    layer = KimiDeltaAttention(dim=16, heads=4, chunk_size=5).to(device)
    x = torch.randn(3, 13, 16, device=device, requires_grad=True)
    y, cache = layer.prefill(x)
    expected = []
    state = None
    for token in x.unbind(1):
        result, state = layer.step(token, state)
        expected.append(result)
    torch.testing.assert_close(y, torch.stack(expected, 1), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(cache, state, atol=1e-5, rtol=1e-4)
    (grad,) = torch.autograd.grad(y.square().sum(), x)
    assert torch.isfinite(grad).all()
