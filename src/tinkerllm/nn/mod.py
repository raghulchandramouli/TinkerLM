import math

import torch
from torch import nn

from tinkerllm._validation import is_integer


class MoDBlock(nn.Module):
    """Run a causal residual block on a learned subset of each sequence.

    The full routing horizon selects exactly ``floor(capacity_factor * horizon)``
    tokens per row. Set ``routing_horizon`` to keep routing stable across
    growing prefixes. By default each input length defines its own horizon.
    The wrapped block receives selected tokens in their original order.
    """

    def __init__(
        self,
        block: nn.Module,
        dim: int,
        capacity_factor: float = 0.5,
        routing_horizon: int | None = None,
    ):
        super().__init__()
        if not 0 <= capacity_factor <= 1:
            raise ValueError("capacity_factor must be in [0, 1]")
        if routing_horizon is not None and (
            not is_integer(routing_horizon) or routing_horizon < 1
        ):
            raise ValueError("routing_horizon must be a positive integer")
        self.block = block
        self.router = nn.Linear(dim, 1, bias=False)
        self.capacity_factor = capacity_factor
        self.routing_horizon = routing_horizon

    def _select(
        self, scores: torch.Tensor, positions: torch.Tensor, horizon: int, capacity: int
    ) -> torch.Tensor:
        earlier = positions[None, :] < positions[:, None]
        rank = ((scores[:, None, :] >= scores[:, :, None]) & earlier).sum(dim=-1)
        prefix_lengths = positions + 1
        prefix_k = (prefix_lengths * capacity // horizon).clamp_min(1)
        preferred = (scores > 0) & (rank < prefix_k)

        remaining = horizon - prefix_lengths
        minimum = capacity - remaining
        accepted = torch.maximum(preferred.cumsum(dim=1), minimum).clamp_max(capacity)
        return accepted.diff(dim=1, prepend=torch.zeros_like(accepted[:, :1])).bool()

    def _run_selected(
        self, x: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        expanded = indices.unsqueeze(-1).expand(-1, -1, x.size(-1))
        selected = x.gather(1, expanded)
        gate = scores.gather(1, indices).sigmoid().to(x.dtype).unsqueeze(-1)
        updated = selected + gate * (self.block(selected.clone()) - selected)
        return x.scatter(1, expanded, updated)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time = x.size(1)
        horizon = time if self.routing_horizon is None else self.routing_horizon
        if time > horizon:
            raise ValueError("input length exceeds routing_horizon")
        capacity = math.floor(horizon * self.capacity_factor)
        if capacity == 0 or time == 0:
            return x

        scores = self.router(x).squeeze(-1)
        positions = torch.arange(time, device=x.device)
        if capacity == horizon:
            return self._run_selected(x, scores, positions.expand_as(scores))

        chosen = self._select(scores.detach(), positions, horizon, capacity)
        by_position = positions.masked_fill(~chosen, time)
        if time == horizon:
            indices = by_position.topk(capacity, dim=1, largest=False).values
            return self._run_selected(x, scores, indices)

        counts = chosen.sum(dim=1)
        out = x
        for count in counts.unique().tolist():
            if count == 0:
                continue
            rows = (counts == count).nonzero(as_tuple=True)[0]
            indices = by_position[rows].topk(count, dim=1, largest=False).values
            updated = self._run_selected(x[rows], scores[rows], indices)
            out = out.index_copy(0, rows, updated)
        return out
