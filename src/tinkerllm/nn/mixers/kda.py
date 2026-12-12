import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.mixers._recurrent import causal_decay, check_sequence
from tinkerllm.nn.mixers.delta_net import DeltaNet


def _kda_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_decay: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DPLR chunk in [batch, head, time, channels] layout.

    Factor the transition as diag(alpha) minus the rank-one product
    beta*k*(k*alpha)^T. Write w_t = beta_t*(v_t - k_t^T*diag(alpha_t)*S_{t-1}).
    Expanding S in terms of the writes gives a unit lower-triangular system
    for all w in the chunk (Kimi Linear, section 3.1).
    """
    prefix_decay = log_decay.cumsum(dim=-2).exp()
    decayed_keys = causal_decay(log_decay) * k.unsqueeze(-3)
    key_interactions = torch.einsum("bhtk,bhtsk->bhts", k, decayed_keys)
    prior_read = (k * prefix_decay) @ state
    system = (beta * key_interactions).tril(diagonal=-1)
    rhs = beta * (v - prior_read)
    # PyTorch 2.2's MPS solver counts only the first axis as its batch.
    writes = torch.linalg.solve_triangular(
        system.flatten(0, 1), rhs.flatten(0, 1), upper=False, unitriangular=True
    ).reshape_as(rhs)

    query_interactions = torch.einsum("bhtk,bhtsk->bhts", q, decayed_keys)
    out = (q * prefix_decay) @ state + query_interactions @ writes
    state = (
        prefix_decay[:, :, -1, :, None] * state
        + decayed_keys[:, :, -1].transpose(-2, -1) @ writes
    )
    return out, state


class KimiDeltaAttention(DeltaNet):
    """KDA with a separate input-dependent retention per key channel."""

    def __init__(self, dim: int, heads: int = 4, chunk_size: int = 32):
        super().__init__(dim, heads)
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.decay_proj = nn.Linear(dim, dim)

    def _log_decay(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        logits = self.decay_proj(x).reshape(
            x.size(0), x.size(1), self.heads, self.head_dim
        )
        return F.logsigmoid(logits.to(dtype)).transpose(1, 2)

    def prefill(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        check_sequence(x, self.dim)
        q, k, v, beta, log_decay = self._inputs(x)
        state = self._initial_state(q, state)
        outputs = []
        chunks = zip(
            *(
                tensor.split(self.chunk_size, dim=2)
                for tensor in (q, k, v, beta, log_decay)
            )
        )
        for inputs in chunks:
            out, state = _kda_chunk(*inputs, state)
            outputs.append(out)
        return self._output(torch.cat(outputs, dim=2), x), state
