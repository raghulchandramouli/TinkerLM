"""Compare PaLM-style and LLaMA-style blocks at equal parameter and token budgets."""

import torch

from tinkerllm.architectures import build_llama, build_palm
from tinkerllm.experiments import (
    compare_models,
    count_parameters,
    format_comparison_table,
)


def main() -> None:
    seed = 0
    torch.manual_seed(seed)
    batch = torch.randint(64, (8, 32))
    common = {"vocab_size": 64, "dim": 64, "heads": 4, "depth": 2, "max_seq_len": 32}

    torch.manual_seed(seed)
    llama = build_llama(**common, kv_heads=2, ffn_hidden_dim=128)
    torch.manual_seed(seed)
    # Per layer, one fewer KV head and one fewer norm save (2 * 16 + 1) * 64
    # parameters. Eleven additional SwiGLU channels put those parameters back.
    palm = build_palm(**common, ffn_hidden_dim=139)
    assert count_parameters(llama) == count_parameters(palm)

    results = compare_models(
        {"llama-sequential": llama, "palm-parallel": palm},
        batch=batch,
        steps=40,
        lr=3e-3,
        seed=seed,
        budget_type="parameter+token matched",
        device="cpu",
    )
    print(format_comparison_table(results))
    print(
        f"Each model sees {results[0].steps * results[0].tokens_per_step:,} target tokens."
    )


if __name__ == "__main__":
    main()
