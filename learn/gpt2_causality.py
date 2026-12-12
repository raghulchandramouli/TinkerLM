"""Check which GPT-2 logits can change when you edit later tokens."""

import torch

from tinkerllm.architectures import build_gpt2
from tinkerllm.training import set_seed


def main() -> None:
    set_seed(0)
    model = build_gpt2(vocab_size=16, dim=32, heads=4, depth=1, max_seq_len=8).eval()

    prefix_length = 3
    original = torch.tensor([[1, 2, 3, 4, 5, 6]])
    edited = torch.tensor([[1, 2, 3, 7, 8, 9]])
    with torch.no_grad():
        before, after = model(original), model(edited)

    prefix_delta = (before[:, :prefix_length] - after[:, :prefix_length]).abs().max()
    suffix_delta = (before[:, prefix_length:] - after[:, prefix_length:]).abs().max()
    torch.testing.assert_close(before[:, :prefix_length], after[:, :prefix_length])
    assert suffix_delta > 0, "Changing the input should affect the edited suffix"
    print(f"Largest logit change in the shared prefix: {prefix_delta.item():.6f}")
    print(f"Largest logit change in the edited suffix: {suffix_delta.item():.6f}")


if __name__ == "__main__":
    main()
