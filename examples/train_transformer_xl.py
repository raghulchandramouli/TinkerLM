"""Train a Transformer-XL to predict a token from a previous segment."""

import torch
import torch.nn.functional as F

from tinkerllm.architectures import build_transformer_xl


def _segments(
    payload: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.randint(1, 9, (payload.numel(), 4), generator=generator)
    first[:, 0] = payload
    second = torch.zeros_like(first)
    second[:, -1] = 9
    return first, second


def run_demo() -> tuple[float, float]:
    """Return held-out next-token losses with and without memory."""
    torch.manual_seed(37)
    train_rng = torch.Generator().manual_seed(38)
    eval_rng = torch.Generator().manual_seed(39)
    model = build_transformer_xl(
        vocab_size=10, dim=32, heads=4, max_seq_len=4, mem_len=4
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    for _ in range(120):
        payload = torch.randint(1, 9, (32,), generator=train_rng)
        first, second = _segments(payload, train_rng)
        _, memory = model(first)
        logits, _ = model(second, memory)
        # The payload reappears immediately after the cue at the end of the second segment.
        loss = F.cross_entropy(logits[:, -1], payload)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    payload = torch.arange(1, 9).repeat(8)
    first, second = _segments(payload, eval_rng)
    model.eval()
    with torch.no_grad():
        _, memory = model(first)
        carried, _ = model(second, memory)
        reset, _ = model(second)
        return (
            F.cross_entropy(carried[:, -1], payload).item(),
            F.cross_entropy(reset[:, -1], payload).item(),
        )


if __name__ == "__main__":
    carried_loss, reset_loss = run_demo()
    print(f"Held-out boundary loss with memory   {carried_loss:.4f}")
    print(f"Held-out boundary loss after reset  {reset_loss:.4f}")
