import torch 
from torch import nn 
import torch.nn.functional as F 

class MultiHeadAttention(nn.Module):
    """
    Causal multi-head attention. Position i attends only to positions <= i.
    """

    def __init__(self, dim:int, heads: int, dropout: float = 0.0):
        super().__init__()
        
        if dim % heads != 0:
            raise ValueError(
                f"dim must be divisible by heads (dim: {dim}, heads: {heads})"
            )

        self.heads = heads 
        self.head_dim = dim // heads 
        self.dropout = dropout 

        self.qkv      = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, 
                x: torch.Tensor,
            ) -> torch.Tensor:

        batch, time, dim = x.shape
        qkv = self.qkv(x).view(batch, time, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        causal = torch.ones(time, time, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = F.dropout(weights, self.dropout, training=self.training)

        out = weights @ v 
        out = out.transpose(1, 2).contiguous().view(batch, time, dim)
        return self.out_proj(out)