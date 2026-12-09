import math

import torch
from torch import nn


def _alibi_slopes(heads: int) -> list[float]:
    """Exact geometric slope schedule from Press et al. (2022)."""
    if heads < 1:
        raise ValueError(f"heads must be >= 1 (got {heads})")
    closest_pow2 = 2 ** math.floor(math.log2(heads))
    base = 2 ** (-(2 ** -(math.log2(closest_pow2) - 3)))
    slopes = [base ** (i + 1) for i in range(closest_pow2)]
    if closest_pow2 < heads:
        extra_base = 2 ** (-(2 ** -(math.log2(2 * closest_pow2) - 3)))
        extra = [extra_base ** (2 * i + 1) for i in range(heads - closest_pow2)]
        slopes.extend(extra)
    return slopes


class ALiBi(nn.Module):
    """Attention with Linear Biases (Press et al., 2022)."""

    def __init__(self, heads: int):
        super().__init__()
        self.heads = heads
        slopes = torch.tensor(_alibi_slopes(heads), dtype=torch.float32)
        self.register_buffer("slopes", slopes, persistent=False)

    def forward(
        self,
        seq_len: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return causal linear distance bias of shape (1, heads, seq_len, seq_len)."""
        target_device = self.slopes.device if device is None else device
        positions = torch.arange(seq_len, device=target_device, dtype=torch.float32)
        distance = positions.unsqueeze(0) - positions.unsqueeze(1)  # j - i (<= 0 for causal)
        distance = distance.clamp(max=0)
        bias = self.slopes.to(target_device).view(1, self.heads, 1, 1) * distance.view(
            1, 1, seq_len, seq_len
        )
        return bias.to(dtype) if dtype is not None else bias
