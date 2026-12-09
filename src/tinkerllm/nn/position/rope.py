import torch
from torch import nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE; Su et al., 2021)."""

    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer (got {head_dim})")
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(
        self, seq_len: int, offset: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

    def rotate(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply RoPE to a tensor of shape (batch, heads, seq_len, head_dim)."""
        if x.size(-1) != self.head_dim:
            raise ValueError(f"expected head_dim {self.head_dim}, got {x.size(-1)}")
        cos, sin = self._cos_sin(x.size(-2), offset, x.device)
        x_float = x.float()
        rotated = (x_float * cos) + (_rotate_half(x_float) * sin)
        return rotated.to(x.dtype)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rotate(q, offset=offset), self.rotate(k, offset=offset)
