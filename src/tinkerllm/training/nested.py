from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from tinkerllm._validation import is_integer
from tinkerllm.core.model import LanguageModel
from tinkerllm.nn.memory import ContinuumMemorySystem

if TYPE_CHECKING:
    from tinkerllm.architectures.matformer import MatFormer


def joint_granularity_loss(
    model: "MatFormer",
    tokens: torch.Tensor,
    granularities: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
) -> torch.Tensor:
    """Average next-token losses for several widths of the same model."""
    if len(granularities) == 0:
        raise ValueError("granularities must contain at least one ratio")
    return torch.stack([model.loss(tokens, ratio) for ratio in granularities]).mean()


def cms_train_step(
    model: LanguageModel,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    step: int,
) -> torch.Tensor:
    """Update each CMS level only on multiples of its period, counting from step 1."""
    if not is_integer(step) or step < 1:
        raise ValueError("step must be a positive integer")
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(tokens)
    loss.backward()
    for module in model.modules():
        if isinstance(module, ContinuumMemorySystem):
            for period, level in zip(module.periods, module.levels):
                if step % period != 0:
                    for parameter in level.parameters():
                        parameter.grad = None
    optimizer.step()
    return loss.detach()
