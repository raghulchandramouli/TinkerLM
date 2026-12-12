import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.mixers._recurrent import (
    accumulation_dtype,
    check_sequence,
    token_sequence,
)


def _delta_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_decay: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    state = log_decay.exp().unsqueeze(-1) * state
    predicted = (k.unsqueeze(-2) @ state).squeeze(-2)
    write = beta * (v - predicted)
    state = state + k.unsqueeze(-1) * write.unsqueeze(-2)
    return (q.unsqueeze(-2) @ state).squeeze(-2), state


class DeltaNet(nn.Module):
    """Causal delta-rule attention with a [batch, heads, key, value] memory."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads:
            raise ValueError("dim must be positive and divisible by heads")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.beta_proj = nn.Linear(dim, heads)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _log_decay(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return x.new_zeros((x.size(0), self.heads, x.size(1), 1), dtype=dtype)

    def _inputs(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, time, _ = x.shape
        qkv = self.qkv(x).reshape(batch, time, 3, self.heads, self.head_dim)
        dtype = accumulation_dtype(qkv)
        q, k, v = qkv.to(dtype).transpose(1, 3).unbind(dim=2)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = self.beta_proj(x).transpose(1, 2).unsqueeze(-1).to(dtype).sigmoid()
        return q, k, v, beta, self._log_decay(x, dtype)

    def _initial_state(
        self, q: torch.Tensor, state: torch.Tensor | None
    ) -> torch.Tensor:
        shape = (q.size(0), self.heads, self.head_dim, self.head_dim)
        if state is None:
            return q.new_zeros(shape)
        if state.shape != shape:
            raise ValueError(f"delta-rule state must have shape {shape}")
        return state

    def _output(self, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(out.transpose(1, 2).reshape_as(x).to(x.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prefill(x)[0]

    def prefill(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        check_sequence(x, self.dim)
        q, k, v, beta, log_decay = self._inputs(x)
        state = self._initial_state(q, state)
        outputs = []
        tokens = zip(*(tensor.unbind(dim=2) for tensor in (q, k, v, beta, log_decay)))
        for inputs in tokens:
            out, state = _delta_step(*inputs, state)
            outputs.append(out)
        return self._output(torch.stack(outputs, dim=2), x), state

    def step(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = token_sequence(x, self.dim)
        q, k, v, beta, log_decay = self._inputs(x)
        state = self._initial_state(q, state)
        out, state = _delta_step(
            q.squeeze(2),
            k.squeeze(2),
            v.squeeze(2),
            beta.squeeze(2),
            log_decay.squeeze(2),
            state,
        )
        return self._output(out.unsqueeze(2), x).squeeze(1), state


class GatedDeltaNet(DeltaNet):
    """Delta-rule attention with one input-dependent retention per head."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__(dim, heads)
        self.decay_proj = nn.Linear(dim, heads)

    def _log_decay(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        logits = self.decay_proj(x).transpose(1, 2).unsqueeze(-1)
        return F.logsigmoid(logits.to(dtype))
