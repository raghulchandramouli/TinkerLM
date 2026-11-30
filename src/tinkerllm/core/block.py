from collections.abc import Callable

import torch
from torch import nn 


class Block(nn.Module):
    """

    Pre-norm residual block:
        LayerNorm -> Attention -> MLP
    """

    def __init__(self, mixer: nn.Module, ffn: nn.Module, norm: Callable[[], nn.Module]):
        super().__init__()
        self.mixer = mixer
        self.ffn   = ffn
        self.norm1 = norm()
        self.norm2 = norm()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
