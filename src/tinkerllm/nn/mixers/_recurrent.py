import torch


def accumulation_dtype(x: torch.Tensor) -> torch.dtype:
    if x.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return x.dtype


def check_sequence(x: torch.Tensor, dim: int) -> None:
    if x.ndim != 3 or x.size(-1) != dim or x.size(1) == 0:
        raise ValueError(f"prefill expects [batch, time, {dim}] with time >= 1")


def token_sequence(x: torch.Tensor, dim: int) -> torch.Tensor:
    if x.ndim != 2 or x.size(-1) != dim:
        raise ValueError(f"step expects [batch, {dim}]")
    return x.unsqueeze(1)


def causal_decay(log_decay: torch.Tensor) -> torch.Tensor:
    """Map [..., time, channels] to decay from source s to target t.

    Entry [..., t, s, :] multiplies the retentions at positions s+1 through t.
    Accumulate each segment directly so a strong prior decay cannot erase
    differences between neighboring prefix sums.
    """
    positions = torch.arange(log_decay.size(-2), device=log_decay.device)
    after_source = positions[:, None] > positions[None, :]
    segments = log_decay.unsqueeze(-2).masked_fill(~after_source[..., None], 0)
    segments = segments.cumsum(dim=-3)
    causal = positions[:, None] >= positions[None, :]
    return segments.masked_fill(~causal[..., None], -torch.inf).exp()
