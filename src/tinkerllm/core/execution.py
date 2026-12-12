from collections.abc import Callable

import torch
from torch import nn

from tinkerllm._validation import is_integer

HaltingRule = Callable[[torch.Tensor, int], torch.Tensor | bool]
_STATELESS = object()


class Repeat(nn.Sequential):
    """Build a stack from independent calls to a layer factory."""

    def __init__(self, factory: Callable[[], nn.Module], depth: int):
        if not is_integer(depth) or depth < 1:
            raise ValueError("depth must be a positive integer")
        layers = [factory() for _ in range(depth)]
        seen = set()
        for layer in layers:
            objects = {layer, *layer.parameters()}
            if not seen.isdisjoint(objects):
                raise ValueError(
                    "Repeat needs fresh layers and parameters. Use Loop for sharing."
                )
            seen.update(objects)
        super().__init__(*layers)

    def __getitem__(self, index: int | slice) -> nn.Module:
        if isinstance(index, slice):
            return nn.Sequential(*list(self)[index])
        return super().__getitem__(index)


class Loop(nn.Module):
    """Run one shared module up to iterations times.

    Call loop(x) for a tensor block, or loop(x, state=initial) for a block
    returning (x, state). Pass state=None explicitly to seed a new recurrence.
    A halt rule receives the updated hidden values and a one-based iteration.
    A boolean stops the whole loop. For a stateless block a boolean mask
    shaped like x without its feature axis freezes individual positions.
    """

    def __init__(
        self, block: nn.Module, iterations: int, halt: HaltingRule | None = None
    ):
        super().__init__()
        if not is_integer(iterations) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        self.block = block
        self.iterations = iterations
        self.halt = halt

    def forward(self, x: torch.Tensor, state=_STATELESS):
        stateful = state is not _STATELESS
        frozen = None
        for iteration in range(1, self.iterations + 1):
            if stateful:
                x, state = self.block(x, state)
            else:
                updated = self.block(x.clone() if self.halt is not None else x)
                x = (
                    updated
                    if frozen is None
                    else torch.where(frozen[..., None], x, updated)
                )
            if self.halt is None:
                continue
            stop = self.halt(x, iteration)
            if isinstance(stop, bool):
                if stop:
                    break
            else:
                if (
                    stateful
                    or not isinstance(stop, torch.Tensor)
                    or stop.dtype != torch.bool
                    or stop.shape != x.shape[:-1]
                ):
                    raise ValueError(
                        "per-position halting requires a stateless block and a bool mask shaped like x[..., 0]"
                    )
                frozen = stop.clone() if frozen is None else frozen | stop
                if frozen.all():
                    break
        return (x, state) if stateful else x
