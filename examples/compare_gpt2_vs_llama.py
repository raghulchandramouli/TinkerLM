"""Controlled tiny-scale comparison: GPT-2 vs LLaMA-style (token-matched)."""

import torch

from tinkerllm.architectures import build_gpt2, build_llama
from tinkerllm.experiments import compare_models, format_comparison_table


def main() -> None:
    torch.manual_seed(0)
    vocab_size = 64
    batch = torch.randint(0, vocab_size, (8, 32))

    models = {
        "gpt2": build_gpt2(vocab_size=vocab_size, dim=64, heads=4, depth=2, max_seq_len=32),
        "llama": build_llama(
            vocab_size=vocab_size, dim=64, heads=4, kv_heads=2, depth=2, max_seq_len=32
        ),
    }
    results = compare_models(
        models,
        batch=batch,
        steps=40,
        lr=3e-3,
        seed=0,
        budget_type="token-matched (illustrative)",
    )
    print(format_comparison_table(results))


if __name__ == "__main__":
    main()
