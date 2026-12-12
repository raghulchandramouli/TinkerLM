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


class ParallelBlock(nn.Module):
    """Residual block with a single normalized input shared by both branches.

    Supply separate mixer and FFN modules or a fused module that returns the
    combined branch output for the normalized input.
    """

    def __init__(
        self,
        norm: Callable[[], nn.Module],
        *,
        mixer: nn.Module | None = None,
        ffn: nn.Module | None = None,
        fused: nn.Module | None = None,
    ):
        super().__init__()
        if fused is None and (mixer is None or ffn is None):
            raise ValueError("supply both mixer and ffn, or a fused module")
        if fused is not None and (mixer is not None or ffn is not None):
            raise ValueError("fused and separate modules are mutually exclusive")
        self.norm = norm()
        self.mixer = mixer
        self.ffn = ffn
        self.fused = fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)
        if self.fused is not None:
            return x + self.fused(normalized)
        return x + self.mixer(normalized) + self.ffn(normalized)
