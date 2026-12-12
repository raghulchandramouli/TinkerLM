"""Overfit a tiny encoder-decoder Transformer on a padded copy batch."""

import torch
import torch.nn.functional as F

from tinkerllm.architectures import build_transformer_2017


def run_demo() -> tuple[float, float, float]:
    """Return initial loss, final loss, and greedy copy accuracy."""
    torch.manual_seed(13)
    model = build_transformer_2017(vocab_size=16, dim=32, heads=4, max_seq_len=5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    source = torch.randint(2, 16, (8, 5))
    lengths = torch.tensor([5, 4, 3, 5, 2, 4, 5, 3])
    padding = torch.arange(source.size(1)) >= lengths[:, None]
    source = source.masked_fill(padding, 0)
    start = torch.ones_like(source[:, :1])
    decoder_input = torch.cat((start, source[:, :-1]), dim=1)

    def loss() -> torch.Tensor:
        logits = model(
            source,
            decoder_input,
            src_padding_mask=padding,
            tgt_padding_mask=decoder_input.eq(0),
        )
        return F.cross_entropy(logits[~padding], source[~padding])

    initial = loss().item()
    for _ in range(90):
        optimizer.zero_grad(set_to_none=True)
        loss().backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        prefix = start
        for _ in range(source.size(1)):
            logits = model(source, prefix, src_padding_mask=padding)
            prefix = torch.cat(
                (prefix, logits[:, -1].argmax(dim=-1, keepdim=True)), dim=1
            )
        correct = prefix[:, 1:][~padding].eq(source[~padding])
        return initial, loss().item(), correct.float().mean().item()


if __name__ == "__main__":
    initial_loss, final_loss, accuracy = run_demo()
    print(f"Copy loss before training  {initial_loss:.4f}")
    print(f"Copy loss after training   {final_loss:.4f}")
    print(f"Greedy copy accuracy       {accuracy:.0%}")
