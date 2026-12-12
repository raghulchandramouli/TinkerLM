from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.mixers._recurrent import (
    accumulation_dtype,
    causal_decay,
    check_sequence,
    token_sequence,
)
from tinkerllm.nn.mixers._ssm import SSMState, causal_conv, initial_ssm, time_step_bias
from tinkerllm.nn.norm.rmsnorm import RMSNorm


def _ssd_chunk(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_decay: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SSD diagonal block and its incoming/outgoing state factors.

    x has layout [batch, heads, time, head_dim]. B and C can share a
    single head. The running state is [batch, heads, state_size, head_dim].
    """
    decay = causal_decay(log_decay.unsqueeze(-1)).squeeze(-1)
    prefix_decay = log_decay.cumsum(dim=-1).exp().unsqueeze(-1)

    within_chunk = (c @ b.transpose(-2, -1) * decay) @ x
    from_state = (c @ state) * prefix_decay
    next_state = prefix_decay[:, :, -1:, :] * state + b.transpose(-2, -1) @ (
        decay[:, :, -1, :, None] * x
    )
    return within_chunk + from_state, next_state


class _SSDInputs(NamedTuple):
    x: torch.Tensor
    gate: torch.Tensor
    b: torch.Tensor
    c: torch.Tensor
    dt: torch.Tensor
    log_decay: torch.Tensor


class Mamba2(nn.Module):
    """Mamba-2 with scalar-A heads, shared B/C, and a chunkwise SSD prefill."""

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        state_size: int = 16,
        expand: int = 2,
        conv_kernel: int = 4,
        chunk_size: int = 32,
    ):
        super().__init__()
        if min(dim, heads, state_size, expand, conv_kernel, chunk_size) < 1:
            raise ValueError("Mamba-2 dimensions and chunk_size must be positive")
        inner_dim = dim * expand
        if inner_dim % heads:
            raise ValueError("dim * expand must be divisible by heads")

        self.dim = dim
        self.inner_dim = inner_dim
        self.heads = heads
        self.head_dim = inner_dim // heads
        self.state_size = state_size
        self.chunk_size = chunk_size
        self.conv_dim = inner_dim + 2 * state_size

        self.in_proj = nn.Linear(dim, inner_dim + self.conv_dim + heads, bias=False)
        self.conv = nn.Conv1d(
            self.conv_dim, self.conv_dim, conv_kernel, groups=self.conv_dim
        )
        self.dt_bias = time_step_bias(heads)
        self.a_log = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        self.skip = nn.Parameter(torch.ones(heads))
        self.norm = RMSNorm(inner_dim)
        self.out_proj = nn.Linear(inner_dim, dim, bias=False)

    def _inputs(
        self, x: torch.Tensor, history: torch.Tensor | None
    ) -> tuple[_SSDInputs, torch.Tensor]:
        gate, xbc, dt = self.in_proj(x).split(
            (self.inner_dim, self.conv_dim, self.heads), dim=-1
        )
        xbc, history = causal_conv(xbc, self.conv, history)
        dtype = accumulation_dtype(xbc)
        u, b, c = (
            F.silu(xbc)
            .to(dtype)
            .split((self.inner_dim, self.state_size, self.state_size), dim=-1)
        )
        u = u.reshape(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)
        dt = F.softplus(dt.to(dtype) + self.dt_bias.to(dtype)).transpose(1, 2)
        log_decay = -self.a_log.to(dtype).exp()[None, :, None] * dt
        return _SSDInputs(
            u, gate, b.unsqueeze(1), c.unsqueeze(1), dt, log_decay
        ), history

    def _memory(self, x: torch.Tensor, state: SSMState | None) -> torch.Tensor:
        return initial_ssm(
            x, state, (x.size(0), self.heads, self.state_size, self.head_dim)
        )

    def _output(self, y: torch.Tensor, inputs: _SSDInputs) -> torch.Tensor:
        y = y + self.skip.to(y.dtype)[None, :, None, None] * inputs.x
        y = y.transpose(1, 2).reshape_as(inputs.gate).to(inputs.gate.dtype)
        return self.out_proj(self.norm(y * F.silu(inputs.gate)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prefill(x)[0]

    def prefill(
        self, x: torch.Tensor, state: SSMState | None = None
    ) -> tuple[torch.Tensor, SSMState]:
        check_sequence(x, self.dim)
        inputs, history = self._inputs(x, None if state is None else state.conv)
        memory = self._memory(inputs.x, state)
        writes = inputs.x * inputs.dt.unsqueeze(-1)

        outputs = []
        chunks = zip(
            *(
                tensor.split(self.chunk_size, dim=2)
                for tensor in (
                    writes,
                    inputs.b,
                    inputs.c,
                    inputs.log_decay,
                )
            )
        )
        for chunk in chunks:
            y, memory = _ssd_chunk(*chunk, memory)
            outputs.append(y)
        return self._output(torch.cat(outputs, dim=2), inputs), SSMState(
            history, memory
        )

    def step(
        self, x: torch.Tensor, state: SSMState | None = None
    ) -> tuple[torch.Tensor, SSMState]:
        x = token_sequence(x, self.dim)
        inputs, history = self._inputs(x, None if state is None else state.conv)
        memory = self._memory(inputs.x, state)
        write = inputs.x * inputs.dt.unsqueeze(-1)
        memory = (
            inputs.log_decay.exp().unsqueeze(-1) * memory
            + inputs.b.transpose(-2, -1) @ write
        )
        y = inputs.c @ memory
        return self._output(y, inputs).squeeze(1), SSMState(history, memory)
