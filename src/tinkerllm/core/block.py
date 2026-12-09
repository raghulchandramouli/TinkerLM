from collections.abc import Callable

import torch
from torch import nn


class Block(nn.Module):
    """Residual block supporting pre-norm and pre+post sandwich norm (Gemma 2/3)."""

    def __init__(
        self,
        mixer: nn.Module,
        ffn: nn.Module,
        norm: Callable[[], nn.Module],
        post_norm: bool = False,
    ):
        super().__init__()
        self.mixer = mixer
        self.ffn = ffn
        self.norm1 = norm()
        self.norm2 = norm()
        self.post_norm1 = norm() if post_norm else None
        self.post_norm2 = norm() if post_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.mixer(self.norm1(x))
        x = x + (self.post_norm1(mixed) if self.post_norm1 is not None else mixed)
        ffn_out = self.ffn(self.norm2(x))
        x = x + (self.post_norm2(ffn_out) if self.post_norm2 is not None else ffn_out)
        return x
