import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network (Shazeer, 2020; LLaMA)."""

    def __init__(
        self,
        dim: int,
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
        self.gate = nn.Linear(dim, hidden_dim, bias=bias)
        self.up = nn.Linear(dim, hidden_dim, bias=bias)
        self.down = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))
