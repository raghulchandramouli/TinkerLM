"""Train paired models to retrieve a random value from key/value distractors."""

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.architectures import build_diff_transformer, build_llama
from tinkerllm.experiments import count_parameters

KEYS = 16
VALUES = 16
BATCH_SIZE = 32
STEPS = 240
TRAIN_PAIRS = 6
EVAL_PAIRS = (6, 16)
EVAL_SAMPLES = 512


def retrieval_batch(
    samples: int, pairs: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = torch.rand(samples, KEYS, generator=generator).argsort(dim=1)[:, :pairs]
    values = torch.randint(VALUES, (samples, pairs), generator=generator) + KEYS
    needle = torch.randint(pairs, (samples, 1), generator=generator)
    haystack = torch.stack((keys, values), dim=-1).flatten(1)
    return torch.cat((haystack, keys.gather(1, needle)), dim=1), values.gather(
        1, needle
    ).squeeze(1)


def train(model: nn.Module, seed: int) -> None:
    model.train()
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(STEPS):
        inputs, targets = retrieval_batch(BATCH_SIZE, TRAIN_PAIRS, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs)[:, -1], targets)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def accuracy(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    model.eval()
    hits = 0
    for batch, expected in zip(
        inputs.split(BATCH_SIZE), targets.split(BATCH_SIZE), strict=True
    ):
        hits += (model(batch)[:, -1].argmax(dim=-1) == expected).sum().item()
    return hits / len(targets)


def main() -> None:
    common = {
        "vocab_size": KEYS + VALUES,
        "dim": 64,
        "depth": 2,
        "ffn_hidden_dim": 128,
        "max_seq_len": 2 * max(EVAL_PAIRS) + 1,
    }
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        differential = build_diff_transformer(**common, heads=2, kv_heads=2)
        mha = build_llama(**common, heads=4, kv_heads=4)
        # Shared-backbone tensors begin with identical values.
        mha.load_state_dict(differential.state_dict(), strict=False)
        generator = torch.Generator().manual_seed(seed + 100)
        held_out = {
            pairs: retrieval_batch(EVAL_SAMPLES, pairs, generator)
            for pairs in EVAL_PAIRS
        }
        for name, model in [("mha", mha), ("differential", differential)]:
            train(model, seed + 10)
            scores = " ".join(
                f"{pairs}-pair={accuracy(model, *batch):.1%}"
                for pairs, batch in held_out.items()
            )
            print(f"seed={seed} {name} params={count_parameters(model):,} {scores}")
    training_tokens = STEPS * BATCH_SIZE * (2 * TRAIN_PAIRS + 1)
    print(
        f"Each run sees {training_tokens:,} input tokens; chance accuracy is {1 / VALUES:.2%}."
    )


if __name__ == "__main__":
    main()
