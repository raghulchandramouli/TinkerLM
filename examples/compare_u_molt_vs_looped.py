"""Train on the same targets and compare the final readout of both models."""

import torch
import torch.nn.functional as F

from tinkerllm.architectures import build_looped_transformer, build_u_molt
from tinkerllm.experiments import count_parameters
from tinkerllm.training import train_steps


@torch.no_grad()
def final_loss(model, tokens: torch.Tensor) -> float:
    logits = model.eval()(tokens[:, :-1])
    return F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:]).item()


def main() -> None:
    seed = 0
    torch.manual_seed(seed)
    tokens = torch.randint(64, (8, 32))
    common = {
        "vocab_size": 64,
        "dim": 32,
        "heads": 1,
        "iterations": 2,
        "max_seq_len": 32,
    }
    torch.manual_seed(seed)
    looped = build_looped_transformer(
        **common, depth=2, qk_norm=True, ffn_hidden_dim=75
    )
    torch.manual_seed(seed)
    u_molt = build_u_molt(**common, depth=1, decoder_depth=1, ffn_hidden_dim=64)
    assert count_parameters(looped) == count_parameters(u_molt)
    for name, model in (("Looped", looped), ("U-MoLT", u_molt)):
        before = final_loss(model, tokens)
        losses = train_steps(model, tokens, steps=40, lr=0.003, seed=seed, device="cpu")
        targets = len(losses) * tokens.size(0) * (tokens.size(1) - 1)
        print(
            f"{name}  {count_parameters(model):,} parameters  {targets:,} targets  "
            f"final-loop loss {before:.4f} -> {final_loss(model, tokens):.4f}"
        )


if __name__ == "__main__":
    main()
