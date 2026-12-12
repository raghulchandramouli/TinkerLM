import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

from tinkerllm.experiments import Experiment, ModelVariant

pytestmark = pytest.mark.core


class CountingModel(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.bias = nn.Parameter(torch.rand(()))
        self.scale = scale
        self.targets = 0

    def loss(self, tokens: torch.Tensor) -> torch.Tensor:
        targets = tokens[:, 1:]
        self.targets += targets.numel()
        return (self.bias - targets.float().mean()).square() * self.scale


def test_experiment_restarts_each_seed_and_counts_targets():
    instances = []

    def build(scale: float) -> CountingModel:
        model = CountingModel(scale)
        instances.append(model)
        return model

    variant = ModelVariant(build, {"scale": 1.0})
    experiment = Experiment(
        "repeatability", {"a": variant, "b": variant}, 12, [17, 37], device="cpu"
    )
    batch = torch.tensor([[1, 2, 3], [3, 4, 5]])

    torch.manual_seed(91)
    first = experiment.run(batch, dataset="fixed test tokens")
    torch.manual_seed(249)
    second = experiment.run(batch, dataset="fixed test tokens")

    assert len(instances) == len({id(model) for model in instances}) == 8
    assert all(model.targets == 12 for model in instances)
    assert first.runs == second.runs
    assert {(run.name, run.seed) for run in first.runs} == {
        ("a", 17),
        ("b", 17),
        ("a", 37),
        ("b", 37),
    }
    a, b = (
        next(run for run in first.runs if run.name == name and run.seed == 17)
        for name in "ab"
    )
    assert a.initial_loss == b.initial_loss
    assert a.final_loss == b.final_loss
    assert a.final_loss < a.initial_loss
    assert "Mean Final Loss" in first.compare()


def test_experiment_rejects_budget_that_counts_inputs_as_targets():
    experiment = Experiment(
        "budget",
        {"tiny": ModelVariant(CountingModel, {"scale": 1.0})},
        token_budget=6,
        seeds=[17],
        device="cpu",
    )
    with pytest.raises(ValueError, match="4 targets per batch"):
        experiment.run(
            torch.tensor([[1, 2, 3], [3, 4, 5]]), dataset="fixed test tokens"
        )


def test_experiment_saves_provenance_from_source_directory(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    expected_revision = None
    if (root / ".git").exists() and shutil.which("git"):
        expected_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    monkeypatch.chdir(tmp_path)

    experiment = Experiment(
        "provenance",
        {"tiny": ModelVariant(CountingModel, {"scale": 1.0})},
        token_budget=2,
        seeds=[3],
        lr=0.012,
        device="cpu",
    )
    batch = torch.tensor([[0, 1, 2]])
    report = experiment.run(batch, dataset="tiny test batch")
    report.save("runs/result.json")
    saved = json.loads(Path("runs/result.json").read_text())

    assert saved["git_revision"] == expected_revision
    assert saved["dataset"] == "tiny test batch"
    assert saved["seeds"] == [3]
    assert saved["token_budget"] == 2
    assert saved["batch_shape"] == [1, 3]
    assert len(saved["batch_sha256"]) == 64
    assert saved["optimizer"]["name"] == "AdamW"
    assert saved["optimizer"]["hyperparameters"]["lr"] == 0.012
    assert saved["models"]["tiny"]["hyperparameters"] == {"scale": 1.0}
    assert saved["runs"][0]["tokens_per_step"] == 2

    batch[0, -1] += 1
    changed = experiment.run(batch, dataset="tiny test batch")
    assert changed.batch_sha256 != saved["batch_sha256"]
    changed.save("runs/result.json")
    assert (
        json.loads(Path("runs/result.json").read_text())["batch_sha256"]
        == changed.batch_sha256
    )


def test_experiment_isolates_nested_settings_between_seeds_and_report():
    observed = []

    def build(widths):
        observed.append(tuple(widths))
        return CountingModel(scale=widths.pop())

    widths = [1.0, 2.0]
    experiment = Experiment(
        "snapshot",
        {"tiny": ModelVariant(build, {"widths": widths})},
        token_budget=2,
        seeds=[13, 37],
        device="cpu",
    )
    report = experiment.run(torch.tensor([[0, 1, 2]]), dataset="fixed tokens")
    assert observed == [(1.0, 2.0), (1.0, 2.0)]
    assert widths == [1.0, 2.0]
    widths.clear()
    assert report.models["tiny"]["hyperparameters"] == {"widths": [1.0, 2.0]}


@pytest.mark.parametrize(
    "budget, seeds", [(True, [0]), (2, [False]), (1.5, [1]), (2, [1.0])]
)
def test_budget_and_seeds_must_be_integers(budget, seeds):
    with pytest.raises(ValueError):
        Experiment(
            "invalid",
            {"tiny": ModelVariant(CountingModel, {"scale": 1.0})},
            token_budget=budget,
            seeds=seeds,
            device="cpu",
        )
