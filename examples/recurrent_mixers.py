"""Train recurrent and hybrid reference language models on a repeating sequence."""

import torch

from tinkerllm.architectures import (
    build_hybrid_gated_deltanet,
    build_hybrid_ssm,
    build_kimi_linear,
    build_mamba,
    build_mamba2,
)
from tinkerllm.training import train_steps


def main() -> None:
    vocab_size = 19
    tokens = torch.stack(
        [(torch.arange(25) + offset) % vocab_size for offset in range(2)]
    )
    for builder in (
        build_mamba,
        build_mamba2,
        build_hybrid_ssm,
        build_hybrid_gated_deltanet,
        build_kimi_linear,
    ):
        torch.manual_seed(0)
        model = builder(vocab_size, dim=16, max_seq_len=32, ffn_hidden_dim=32)
        losses = train_steps(model, tokens, steps=15, lr=5e-3, seed=0, device="cpu")
        print(f"{builder.__name__:<27} loss {losses[0]:.3f} -> {losses[-1]:.3f}")


if __name__ == "__main__":
    main()
