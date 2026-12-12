"""Compare MoD and dense Transformers at equal training matmul FLOPs."""

import torch

from tinkerllm import LanguageModel
from tinkerllm.architectures import build_mod_transformer
from tinkerllm.experiments import count_parameters
from tinkerllm.nn import MoDBlock
from tinkerllm.training import train_steps


def forward_matmul_flops(model: LanguageModel, batch_size: int, time: int) -> int:
    """Count forward matmul FLOPs for a complete sequence in this architecture."""
    dim, vocab = model.head.in_features, model.head.out_features
    flops = 2 * time * dim * vocab
    for block in model.blocks:
        active = time
        if isinstance(block, MoDBlock):
            horizon = time if block.routing_horizon is None else block.routing_horizon
            if time != horizon:
                raise ValueError("count matmul FLOPs at the full routing horizon")
            active = int(time * block.capacity_factor)
            if active:
                flops += 2 * time * dim
            block = block.block
        hidden = block.ffn.up.out_features
        projections = 8 * active * dim**2
        attention = 4 * active**2 * dim
        ffn = 4 * active * dim * hidden
        flops += projections + attention + ffn
    return batch_size * flops


def main() -> None:
    seed = 0
    vocab_size, time = 120, 32
    torch.manual_seed(seed)
    batch = torch.randint(0, vocab_size, (8, time + 1))
    models = {}
    for name, schedule in [("Dense", ()), ("MoD", None)]:
        torch.manual_seed(seed)
        models[name] = build_mod_transformer(
            vocab_size, dim=32, depth=4, max_seq_len=time, mod_layers=schedule
        )

    step_flops = {
        name: 3 * forward_matmul_flops(model, batch.size(0), time)
        for name, model in models.items()
    }
    budget = 30 * step_flops["Dense"]
    print(
        "| Model | Params | Steps | Matmul FLOPs per step | Total matmul FLOPs | Initial loss | Final loss |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, model in models.items():
        steps, remainder = divmod(budget, step_flops[name])
        if remainder:
            raise ValueError(f"budget must cover a whole number of {name} steps")
        losses = train_steps(
            model, batch, steps=steps, lr=3e-3, seed=seed, device="cpu"
        )
        print(
            f"| {name} | {count_parameters(model):,} | {steps} | {step_flops[name]:,} | "
            f"{steps * step_flops[name]:,} | {losses[0]:.4f} | {losses[-1]:.4f} |"
        )


if __name__ == "__main__":
    main()
