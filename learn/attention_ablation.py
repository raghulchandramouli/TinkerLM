"""Compare MHA, GQA, and MQA under the same token budget across seeds."""

import argparse

import torch

from tinkerllm.architectures import build_llama
from tinkerllm.experiments import Experiment, ModelVariant


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 37, 101])
    parser.add_argument("--token-budget", type=int, default=768)
    parser.add_argument("--output", default="runs/attention-ablation.json")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")

    shape = (4, 17)
    common = {
        "vocab_size": 32,
        "dim": 32,
        "heads": 4,
        "depth": 1,
        "max_seq_len": shape[1] - 1,
        "ffn_hidden_dim": 64,
        "rope_base": 10_000.0,
        "dropout": 0.0,
        "tie_weights": True,
    }
    generator = torch.Generator().manual_seed(123)
    batch = torch.randint(common["vocab_size"], shape, generator=generator)
    try:
        study = Experiment(
            name="attention-kv-heads",
            models={
                name: ModelVariant(build_llama, {**common, "kv_heads": heads})
                for name, heads in {"MHA": 4, "GQA": 2, "MQA": 1}.items()
            },
            token_budget=args.token_budget,
            seeds=args.seeds,
            lr=3e-3,
            device=None if args.device == "auto" else args.device,
        )
        result = study.run(
            batch, dataset="synthetic uniform tokens (generator seed 123)"
        )
    except ValueError as exc:
        parser.error(str(exc))

    result.save(args.output)
    print(result.compare())
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
