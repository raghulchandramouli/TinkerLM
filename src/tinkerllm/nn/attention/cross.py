import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadCrossAttention(nn.Module):
    """Attend from a query sequence to a context sequence using separate projections."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads != 0:
            raise ValueError(
                "dim and heads must be positive, and dim must be divisible by heads"
            )
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = nn.Dropout(dropout)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """Return (batch, query_time, dim) from batch-first query and context.

        True in a (batch, context_time) padding mask hides that key. Queries
        with no visible keys produce zero. Causal mode requires equal lengths.
        """
        batch, query_len, dim = query.shape
        context_len = context.size(1)
        if context_len == 0 or context.size(0) != batch:
            raise ValueError(
                "context must be nonempty and have the same batch size as query"
            )

        blocked = None
        if key_padding_mask is not None:
            if (
                key_padding_mask.shape != (batch, context_len)
                or key_padding_mask.dtype != torch.bool
            ):
                raise ValueError(
                    "key_padding_mask must be boolean with shape (batch, context_time)"
                )
            blocked = key_padding_mask[:, None, None, :]
        if causal:
            if query_len != context_len:
                raise ValueError(
                    "causal attention requires query and context of equal length"
                )
            future = torch.ones(
                query_len, context_len, device=query.device, dtype=torch.bool
            ).triu(diagonal=1)[None, None]
            blocked = future if blocked is None else blocked | future

        q = (
            self.q_proj(query)
            .reshape(batch, query_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(context)
            .reshape(batch, context_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(context)
            .reshape(batch, context_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        scores = (q @ k.transpose(-1, -2)) * self.head_dim**-0.5
        if blocked is not None:
            no_keys = blocked.all(dim=-1, keepdim=True)
            scores = scores.masked_fill(blocked, -torch.inf).masked_fill(no_keys, 0)
        weights = self.dropout(F.softmax(scores, dim=-1))
        out = self.out_proj(
            (weights @ v).transpose(1, 2).reshape(batch, query_len, dim)
        )
        if blocked is not None:
            out = out.masked_fill(no_keys.squeeze(1), 0)
        return out
