from collections.abc import Callable

import torch
from torch import nn

HaltingRule = Callable[[torch.Tensor, int], torch.Tensor | bool]
_STATELESS = object()


class Repeat(nn.Sequential):
    """Build a stack from independent calls to a layer factory."""

    def __init__(self, factory: Callable[[], nn.Module], depth: int):
        if depth < 1:
            raise ValueError("depth must be positive")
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
        if iterations < 1:
            raise ValueError("iterations must be positive")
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
                updated = self.block(x)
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
                if stateful or stop.dtype != torch.bool or stop.shape != x.shape[:-1]:
                    raise ValueError(
                        "per-position halting requires a stateless block and a bool mask shaped like x[..., 0]"
                    )
                frozen = stop if frozen is None else frozen | stop
                if frozen.all():
                    break
        return (x, state) if stateful else x
