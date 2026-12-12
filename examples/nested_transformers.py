"""Train MatFormer and a HOPE-inspired Transformer on a fixed batch."""

import torch

from tinkerllm.architectures import build_hope, build_matformer
from tinkerllm.training import cms_train_step, joint_granularity_loss


def main() -> None:
    torch.manual_seed(0)
    tokens = torch.randint(0, 32, (2, 12))

    matformer = build_matformer(vocab_size=32, dim=24, heads=2)
    mat_optimizer = torch.optim.AdamW(matformer.parameters(), lr=0.01)
    for step in range(1, 41):
        mat_optimizer.zero_grad(set_to_none=True)
        loss = joint_granularity_loss(matformer, tokens)
        loss.backward()
        mat_optimizer.step()
        if step in (1, 40):
            print(f"MatFormer step {step} joint loss {loss.item():.3f}")

    matformer.eval()
    half_width = matformer.extract(0.5)
    with torch.no_grad():
        torch.testing.assert_close(
            half_width(tokens), matformer(tokens, granularity=0.5)
        )
    full_params = sum(parameter.numel() for parameter in matformer.parameters())
    half_params = sum(parameter.numel() for parameter in half_width.parameters())
    print(
        f"MatFormer full model {full_params:,} parameters, half-width model {half_params:,}"
    )

    periods = (1, 4)
    hope = build_hope(vocab_size=32, dim=24, heads=2, periods=periods)
    hope_optimizer = torch.optim.AdamW(hope.parameters(), lr=0.01)
    for step in range(1, 41):
        loss = cms_train_step(hope, hope_optimizer, tokens, step)
        if step in (1, 40):
            print(f"HOPE-inspired model step {step} loss {loss.item():.3f}")
    print(f"CMS update periods in optimizer steps {periods}")


if __name__ == "__main__":
    main()
