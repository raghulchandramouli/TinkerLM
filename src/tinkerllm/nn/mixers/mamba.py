import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.mixers._recurrent import (
    accumulation_dtype,
    check_sequence,
    token_sequence,
)
from tinkerllm.nn.mixers._ssm import SSMState, causal_conv, initial_ssm, time_step_bias


class Mamba1(nn.Module):
    """Mamba-1 reference block with depthwise causal convolution and S6 scan."""

    def __init__(
        self,
        dim: int,
        state_size: int = 16,
        expand: int = 2,
        conv_kernel: int = 4,
        dt_rank: int | None = None,
    ):
        super().__init__()
        if min(dim, state_size, expand, conv_kernel) < 1:
            raise ValueError(
                "dim, state_size, expand, and conv_kernel must be positive"
            )
        dt_rank = (dim + 15) // 16 if dt_rank is None else dt_rank
        if dt_rank < 1:
            raise ValueError("dt_rank must be positive")

        self.dim = dim
        self.inner_dim = dim * expand
        self.state_size = state_size
        self.dt_rank = dt_rank
        self.in_proj = nn.Linear(dim, 2 * self.inner_dim, bias=False)
        self.conv = nn.Conv1d(
            self.inner_dim, self.inner_dim, conv_kernel, groups=self.inner_dim
        )
        self.select = nn.Linear(self.inner_dim, dt_rank + 2 * state_size, bias=False)
        self.dt_proj = nn.Linear(dt_rank, self.inner_dim, bias=False)
        self.dt_bias = time_step_bias(self.inner_dim)
        self.a_log = nn.Parameter(
            torch.arange(1, state_size + 1, dtype=torch.float32)
            .log()
            .repeat(self.inner_dim, 1)
        )
        self.skip = nn.Parameter(torch.ones(self.inner_dim))
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prefill(x)[0]

    def prefill(
        self, x: torch.Tensor, state: SSMState | None = None
    ) -> tuple[torch.Tensor, SSMState]:
        check_sequence(x, self.dim)
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u, history = causal_conv(u, self.conv, None if state is None else state.conv)
        u = F.silu(u)
        dt, b, c = self.select(u).split(
            (self.dt_rank, self.state_size, self.state_size), dim=-1
        )
        dtype = accumulation_dtype(u)
        dt = F.softplus(self.dt_proj(dt).to(dtype) + self.dt_bias.to(dtype))
        b, c, u = b.to(dtype), c.to(dtype), u.to(dtype)
        a = -self.a_log.to(dtype).exp()
        memory = initial_ssm(u, state, (x.size(0), self.inner_dim, self.state_size))

        outputs = []
        # S6 uses the exact exponential transition and an input write scaled by dt.
        tokens = zip(*(tensor.unbind(dim=1) for tensor in (u, dt, b, c)))
        for u_t, dt_t, b_t, c_t in tokens:
            retention = (dt_t.unsqueeze(-1) * a).exp()
            write = (dt_t * u_t).unsqueeze(-1) * b_t.unsqueeze(-2)
            memory = retention * memory + write
            outputs.append((memory * c_t.unsqueeze(-2)).sum(dim=-1))

        y = torch.stack(outputs, dim=1) + self.skip.to(dtype) * u
        return self.out_proj(y.to(gate.dtype) * F.silu(gate)), SSMState(history, memory)

    def step(
        self, x: torch.Tensor, state: SSMState | None = None
    ) -> tuple[torch.Tensor, SSMState]:
        out, next_state = self.prefill(token_sequence(x, self.dim), state)
        return out.squeeze(1), next_state
