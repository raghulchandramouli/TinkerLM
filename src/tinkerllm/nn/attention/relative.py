import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.position.sinusoidal import SinusoidalPositionEncoding


class RelativePositionAttention(nn.Module):
    """Causal Transformer-XL attention with content bias u and position bias v."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads != 0:
            raise ValueError(
                "dim and heads must be positive, and dim must be divisible by heads"
            )
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.r_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.u = nn.Parameter(torch.zeros(heads, 1, self.head_dim))
        self.v = nn.Parameter(torch.zeros(heads, 1, self.head_dim))
        self.position = SinusoidalPositionEncoding(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attend over the current (batch, time, dim) segment and detached past states."""
        batch, time, dim = x.shape
        if time == 0:
            raise ValueError("the current segment must be nonempty")
        context = x if memory is None else torch.cat((memory.detach(), x), dim=1)
        context_len = context.size(1)

        q = (
            self.q_proj(x)
            .reshape(batch, time, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv = self.kv_proj(context).reshape(
            batch, context_len, 2, self.heads, self.head_dim
        )
        k, value = (projected.transpose(1, 2) for projected in kv.unbind(dim=2))
        key_positions = torch.arange(context_len, device=x.device)
        relative_features = self.dropout(self.position(key_positions).to(x.dtype))
        r = self.r_proj(relative_features).reshape(
            context_len, self.heads, self.head_dim
        )

        content = (q + self.u.to(q.dtype)) @ k.transpose(-1, -2)
        by_distance = (q + self.v.to(q.dtype)) @ r.permute(1, 2, 0)
        query_positions = key_positions[-time:]
        distance = query_positions[:, None] - key_positions
        relative = by_distance.gather(-1, distance.clamp_min(0).expand_as(by_distance))
        scores = (content + relative) * self.head_dim**-0.5
        weights = self.dropout(
            F.softmax(scores.masked_fill(distance < 0, -torch.inf), dim=-1)
        )
        return self.out_proj(
            (weights @ value).transpose(1, 2).reshape(batch, time, dim)
        )
