import math
from typing import NamedTuple

import torch
from torch import nn


class SSMState(NamedTuple):
    """Projected convolution history and recurrent state-space memory."""

    conv: torch.Tensor
    ssm: torch.Tensor


def time_step_bias(channels: int) -> nn.Parameter:
    # Inverse softplus gives initial positive time steps in [0.001, 0.1].
    steps = torch.empty(channels).uniform_(math.log(1e-3), math.log(1e-1)).exp()
    return nn.Parameter(steps + (-torch.expm1(-steps)).log())


def causal_conv(
    x: torch.Tensor, conv: nn.Conv1d, history: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.transpose(1, 2)
    width = conv.kernel_size[0] - 1
    shape = (x.size(0), x.size(1), width)
    if history is None:
        history = x.new_zeros(shape)
    elif history.shape != shape:
        raise ValueError(f"convolution state must have shape {shape}")
    inputs = torch.cat((history, x), dim=-1)
    output = conv(inputs).transpose(1, 2)
    return output, inputs[:, :, inputs.size(-1) - width :].clone()


def initial_ssm(
    x: torch.Tensor, state: SSMState | None, shape: tuple[int, ...]
) -> torch.Tensor:
    if state is None:
        return x.new_zeros(shape)
    if state.ssm.shape != shape:
        raise ValueError(f"SSM state must have shape {shape}")
    return state.ssm
