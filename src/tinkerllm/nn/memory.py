from collections.abc import Sequence

import torch
from torch import nn

from tinkerllm._validation import is_integer
from tinkerllm.nn.ffn.gelu import GELUFFN


class ContinuumMemorySystem(nn.Module):
    """Parallel token-wise MLPs with separate optimizer update periods."""

    def __init__(self, dim: int, periods: Sequence[int] = (1, 4), hidden_mult: int = 2):
        super().__init__()
        if dim < 1 or hidden_mult < 1:
            raise ValueError("dim and hidden_mult must be positive")
        self.periods = tuple(periods)
        if (
            len(self.periods) < 2
            or any(not is_integer(period) or period < 1 for period in self.periods)
            or len(set(self.periods)) != len(self.periods)
        ):
            raise ValueError(
                "periods must contain at least two distinct positive integers"
            )
        self.levels = nn.ModuleList(GELUFFN(dim, hidden_mult) for _ in self.periods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([level(x) for level in self.levels]).mean(dim=0)
