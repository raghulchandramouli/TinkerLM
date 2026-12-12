"""Train a character-level GPT-2-style model on a tiny built-in corpus."""

import argparse

import torch

from tinkerllm.architectures import build_gpt2
from tinkerllm.training import pick_device, set_seed, train_steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    device = pick_device() if args.device == "auto" else torch.device(args.device)

    corpus = "the cat sat on the mat.\n" * 2
    alphabet = sorted(set(corpus))
    char_to_id = {char: i for i, char in enumerate(alphabet)}
    tokens = torch.tensor([char_to_id[char] for char in corpus])
    context = 24
    batch = tokens.unfold(0, context + 1, 3).contiguous()

    set_seed(args.seed)
    model = build_gpt2(
        vocab_size=len(alphabet), dim=32, heads=4, depth=2, max_seq_len=context
    )
    losses = train_steps(
        model, batch, steps=args.steps, lr=3e-3, seed=args.seed, device=device
    )
    print(
        f"Device {device} | seed {args.seed} | training targets {args.steps * batch.size(0) * context:,}"
    )
    print(f"Training loss {losses[0]:.4f} to {losses[-1]:.4f}")

    prompt = "the cat "
    generated = [char_to_id[char] for char in prompt]
    model.eval()
    with torch.no_grad():
        for _ in range(15):
            prefix = torch.tensor([generated[-context:]], device=device)
            next_id = model(prefix)[0, -1].argmax().item()
            generated.append(next_id)
    print(f"Generated text {''.join(alphabet[i] for i in generated)!r}")


if __name__ == "__main__":
    main()
