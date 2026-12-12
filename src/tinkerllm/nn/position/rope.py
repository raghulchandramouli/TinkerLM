import math
from dataclasses import dataclass

import torch
from torch import nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


@dataclass(frozen=True)
class NTKScaling:
    """Fixed NTK-aware RoPE scaling by a context extension factor."""

    factor: float

    def __post_init__(self) -> None:
        if not 1 <= self.factor < math.inf:
            raise ValueError("NTK factor must be finite and >= 1")


@dataclass(frozen=True)
class YaRNScaling:
    """Fixed YaRN scaling with rotation thresholds for frequency interpolation."""

    factor: float
    original_max_seq_len: int
    beta_fast: float = 32.0
    beta_slow: float = 1.0

    def __post_init__(self) -> None:
        if not 1 <= self.factor < math.inf:
            raise ValueError("YaRN factor must be finite and >= 1")
        if self.original_max_seq_len < 1:
            raise ValueError("original_max_seq_len must be >= 1")
        if not 0 < self.beta_slow < self.beta_fast < math.inf:
            raise ValueError(
                "YaRN requires finite thresholds with 0 < beta_slow < beta_fast"
            )


def _yarn_mix(head_dim: int, base: float, scaling: YaRNScaling) -> torch.Tensor:
    # Solve original_context * inverse_frequency = turns * 2π for the pair index.
    log_context = math.log(scaling.original_max_seq_len / math.tau)
    scale = head_dim / (2 * math.log(base))
    fast = math.floor(scale * (log_context - math.log(scaling.beta_fast)))
    slow = math.ceil(scale * (log_context - math.log(scaling.beta_slow)))
    pairs = torch.arange(head_dim // 2, dtype=torch.float32)
    if slow <= 0:
        return torch.ones_like(pairs)
    low, high = max(0, fast), min(head_dim - 1, slow)
    return ((pairs - low) / max(high - low, 0.001)).clamp(0, 1)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE; Su et al., 2021)."""

    attention_scale = 1.0

    def __init__(
        self,
        head_dim: int,
        base: float = 10_000.0,
        *,
        scaling: NTKScaling | YaRNScaling | None = None,
    ):
        super().__init__()
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(
                f"head_dim must be a positive even integer (got {head_dim})"
            )
        if scaling is not None and not isinstance(scaling, (NTKScaling, YaRNScaling)):
            raise TypeError("scaling must be NTKScaling or YaRNScaling")
        if scaling is not None and not 1 < base < math.inf:
            raise ValueError("scaled RoPE requires a finite base greater than 1")
        self.head_dim = head_dim
        self.base = base
        channels = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (channels / head_dim))
        if isinstance(scaling, NTKScaling) and scaling.factor > 1:
            if head_dim == 2:
                raise ValueError("NTK scaling requires head_dim > 2")
            inv_freq = inv_freq * scaling.factor ** (-channels / (head_dim - 2))
        elif isinstance(scaling, YaRNScaling) and scaling.factor > 1:
            interpolation = _yarn_mix(head_dim, base, scaling)
            inv_freq = torch.lerp(inv_freq, inv_freq / scaling.factor, interpolation)
            self.attention_scale = 1 + 0.1 * math.log(scaling.factor)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(
        self, seq_len: int, offset: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            offset, offset + seq_len, device=device, dtype=torch.float32
        )
        freqs = torch.outer(
            positions, self.inv_freq.to(device=device, dtype=torch.float32)
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scale
        sin = emb.sin() * self.attention_scale
        return cos[None, None, :, :], sin[None, None, :, :]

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
