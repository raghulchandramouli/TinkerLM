"""Controlled small-scale architecture comparison utilities."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from tinkerllm.training.loop import train_steps


@dataclass(frozen=True)
class ModelComparisonResult:
    name: str
    params: int
    budget_type: str
    steps: int
    tokens_per_step: int
    seed: int
    initial_loss: float
    final_loss: float
    min_loss: float


def count_parameters(model: nn.Module) -> int:
    """Count unique trainable parameters (respecting weight tying)."""
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += param.numel()
    return total


def compare_models(
    models: Mapping[str, nn.Module],
    batch: torch.Tensor,
    steps: int = 30,
    lr: float = 3e-3,
    seed: int = 0,
    budget_type: str = "token-matched",
    device: torch.device | str | None = None,
) -> list[ModelComparisonResult]:
    """Train each model on the same batch & seed and return structured comparison metrics."""
    tokens_per_step = batch.size(0) * (batch.size(1) - 1)
    results: list[ModelComparisonResult] = []
    for name, model in models.items():
        losses = train_steps(model, batch, steps=steps, lr=lr, seed=seed, device=device)
        results.append(
            ModelComparisonResult(
                name=name,
                params=count_parameters(model),
                budget_type=budget_type,
                steps=steps,
                tokens_per_step=tokens_per_step,
                seed=seed,
                initial_loss=losses[0],
                final_loss=losses[-1],
                min_loss=min(losses),
            )
        )
    return results


def format_comparison_table(results: list[ModelComparisonResult]) -> str:
    """Render a compact Markdown comparison table."""
    lines = [
        "| Model | Params | Budget | Steps | Seed | Initial Loss | Final Loss | Min Loss |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.params:,} | {r.budget_type} | {r.steps} | {r.seed} "
            f"| {r.initial_loss:.4f} | {r.final_loss:.4f} | {r.min_loss:.4f} |"
        )
    return "\n".join(lines)
