"""Repeatable, token-matched training on a fixed batch."""

import json
import math
import struct
import subprocess
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from inspect import Parameter, signature
from pathlib import Path
from statistics import mean, pstdev
from tempfile import NamedTemporaryFile

import torch
from torch import nn

from tinkerllm._validation import is_integer
from tinkerllm.experiments.compare import (
    ModelComparisonResult,
    compare_models,
    format_comparison_table,
)
from tinkerllm.training import pick_device, set_seed


@dataclass(frozen=True)
class ModelVariant:
    """A factory for a fresh model and the keyword arguments to pass to it."""

    build: Callable[..., nn.Module]
    hyperparameters: Mapping[str, object]


@dataclass(frozen=True)
class ExperimentResult:
    name: str
    seeds: tuple[int, ...]
    token_budget: int
    dataset: str
    batch_shape: tuple[int, int]
    batch_sha256: str
    git_revision: str | None
    git_dirty: bool | None
    torch_version: str
    device: str
    models: dict[str, dict[str, object]]
    optimizer: dict[str, object]
    runs: tuple[ModelComparisonResult, ...]

    def save(self, path: str | Path) -> None:
        """Write a JSON report, replacing any previous report atomically."""
        payload = json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as report:
                temporary_path = Path(report.name)
                report.write(payload)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def compare(self) -> str:
        """Render per-seed losses and their mean and population standard deviation."""
        losses: dict[str, list[float]] = {}
        for run in self.runs:
            losses.setdefault(run.name, []).append(run.final_loss)
        lines = [
            f"Target tokens per run: {self.token_budget:,}",
            "",
            format_comparison_table(list(self.runs)),
            "",
            "| Model | Mean Final Loss | Final Loss Std Dev |",
            "|---|---:|---:|",
        ]
        lines.extend(
            f"| {name} | {mean(values):.4f} | {pstdev(values):.4f} |"
            for name, values in losses.items()
        )
        return "\n".join(lines)


def _source_revision() -> tuple[str | None, bool | None]:
    root = Path(__file__).resolve().parents[3]
    git_dir = root / ".git"
    if not git_dir.exists():
        return None, None

    git = [
        "git",
        "--no-optional-locks",
        "--git-dir",
        str(git_dir),
        "--work-tree",
        str(root),
    ]

    def run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                [*git, *args], cwd=root, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    revision = run_git("rev-parse", "HEAD")
    status = run_git("status", "--short") if revision else None
    return revision, None if status is None else bool(status)


class Experiment:
    """Compare model variants using a fresh model and AdamW per seed.

    The fixed batch is repeated for every update. The token budget is expressed
    in next-token targets and must be a multiple of the targets per batch.
    """

    def __init__(
        self,
        name: str,
        models: Mapping[str, ModelVariant],
        token_budget: int,
        seeds: Sequence[int],
        lr: float = 3e-3,
        device: torch.device | str | None = None,
    ):
        seeds = tuple(seeds)
        if not name.strip() or not models:
            raise ValueError(
                "provide an experiment name and at least one model variant"
            )
        if not is_integer(token_budget) or token_budget < 1:
            raise ValueError("token_budget must be a positive integer")
        if not seeds or any(not is_integer(seed) for seed in seeds):
            raise ValueError("provide at least one integer seed")
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be unique")
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("lr must be finite and nonnegative")

        self.name = name
        self.models = dict(models)
        self.token_budget = token_budget
        self.seeds = seeds
        self.lr = lr
        self.device = pick_device() if device is None else torch.device(device)

    def run(self, batch: torch.Tensor, *, dataset: str) -> ExperimentResult:
        """Train each model on the same batch and return a report for this run."""
        if not dataset.strip():
            raise ValueError("provide a dataset name")
        if batch.ndim != 2 or not batch.size(0) or batch.size(1) < 2:
            raise ValueError("batch must have shape (rows >= 1, sequence length >= 2)")
        if batch.dtype != torch.long:
            raise ValueError("batch must contain torch.long token IDs")

        rows, length = batch.shape
        targets_per_step = rows * (length - 1)
        steps, remainder = divmod(self.token_budget, targets_per_step)
        if remainder:
            raise ValueError(
                f"token_budget must be a multiple of {targets_per_step} targets per batch"
            )

        batch = batch.cpu()
        batch_bytes = struct.pack(f"<{batch.numel()}q", *batch.flatten().tolist())
        revision, dirty = _source_revision()
        model_hyperparameters = {
            name: deepcopy(dict(variant.hyperparameters))
            for name, variant in self.models.items()
        }
        json.dumps(model_hyperparameters, allow_nan=False)
        optimizer_hyperparameters = {
            name: param.default
            for name, param in signature(torch.optim.AdamW).parameters.items()
            if param.default is not Parameter.empty
        }
        optimizer_hyperparameters["lr"] = self.lr

        runs: list[ModelComparisonResult] = []
        for seed in self.seeds:
            for name, variant in self.models.items():
                set_seed(seed)
                runs.extend(
                    compare_models(
                        {name: variant.build(**deepcopy(model_hyperparameters[name]))},
                        batch.clone(),
                        steps=steps,
                        lr=self.lr,
                        seed=seed,
                        device=self.device,
                    )
                )

        return ExperimentResult(
            name=self.name,
            seeds=self.seeds,
            token_budget=self.token_budget,
            dataset=dataset,
            batch_shape=(rows, length),
            batch_sha256=sha256(batch_bytes).hexdigest(),
            git_revision=revision,
            git_dirty=dirty,
            torch_version=str(torch.__version__),
            device=str(self.device),
            models={
                name: {
                    "factory": getattr(
                        variant.build, "__qualname__", type(variant.build).__qualname__
                    ),
                    "hyperparameters": model_hyperparameters[name],
                }
                for name, variant in self.models.items()
            },
            optimizer={"name": "AdamW", "hyperparameters": optimizer_hyperparameters},
            runs=tuple(runs),
        )
