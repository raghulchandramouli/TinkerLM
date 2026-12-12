import torch
from torch import nn


class SinusoidalPositionEncoding(nn.Module):
    """Return fixed sine and cosine features for a vector of position indices."""

    def __init__(self, dim: int):
        super().__init__()
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Map shape (time,) to (time, dim) with interleaved sine and cosine."""
        dtype = torch.float64 if positions.dtype == torch.float64 else torch.float32
        channels = torch.arange(0, self.dim, 2, device=positions.device, dtype=dtype)
        angles = positions.to(dtype)[:, None] / (10_000 ** (channels / self.dim))
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1)
        return encoding.flatten(1)[:, : self.dim]
