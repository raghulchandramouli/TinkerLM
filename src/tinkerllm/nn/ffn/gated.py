from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn


class GatedFFN(nn.Module):
    """Shared gated feed-forward base: `down(act(gate(x)) * up(x))`."""

    def __init__(
        self,
        dim: int,
        act: Callable[[torch.Tensor], torch.Tensor],
        hidden_dim: int | None = None,
        multiple_of: int = 64,
        bias: bool = False,
    ):
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1 (got {dim})")
        if hidden_dim is None:
            raw = int(8 * dim / 3)
            hidden_dim = ((raw + multiple_of - 1) // multiple_of) * multiple_of
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1 (got {hidden_dim})")
        self.hidden_dim = hidden_dim
        self.act = act
        self.gate = nn.Linear(dim, hidden_dim, bias=bias)
        self.up = nn.Linear(dim, hidden_dim, bias=bias)
        self.down = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.act(self.gate(x)) * self.up(x))


class SwiGLU(GatedFFN):
    """SwiGLU gated feed-forward network (Shazeer, 2020; LLaMA)."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        multiple_of: int = 64,
        bias: bool = False,
    ):
        super().__init__(
            dim=dim,
            act=F.silu,
            hidden_dim=hidden_dim,
            multiple_of=multiple_of,
            bias=bias,
        )


class GeGLU(GatedFFN):
    """GeGLU gated feed-forward network (Shazeer, 2020; Gemma)."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        multiple_of: int = 64,
        bias: bool = False,
    ):
        super().__init__(
            dim=dim,
            act=lambda t: F.gelu(t, approximate="tanh"),
            hidden_dim=hidden_dim,
            multiple_of=multiple_of,
            bias=bias,
        )
