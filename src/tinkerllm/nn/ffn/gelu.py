import torch
from torch import nn 
import torch.nn.functional as F 

class GELUFFN(nn.Module):
    """
    GPT-2 feed-forward: 
        Linear -> Tanh-approx GELU -> Linear,
        4x hidden size.
    """

    def __init__(self, dim: int, hidden_mult: int = 4):
        super().__init__()
        hidden  = hidden_mult * dim
        self.up = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x), approximate="tanh"))
