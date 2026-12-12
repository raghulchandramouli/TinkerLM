# Add a causal mixer to a language model

Build a model that mixes each token with the mean of its prefix. Use the
existing [Block](../src/tinkerllm/core/block.py) for residual connections
and [LanguageModel](../src/tinkerllm/core/model.py) for token embeddings,
logits, and next-token loss.

## Build the model

Copy this example into a Python file or an interactive Python session after
installing TinkerLLM. The mixer takes a tensor of shape
`(batch, time, dim)` and returns the same shape. At each time index, the
cumulative sum uses only the prefix up to that index.

```python
import torch
from torch import nn

from tinkerllm import Block, LanguageModel
from tinkerllm.nn.ffn.gelu import GELUFFN


class PrefixMean(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        count = torch.arange(1, x.size(1) + 1, device=x.device, dtype=x.dtype)
        return x.cumsum(dim=1) / count.reshape(1, -1, 1)


def build_prefix_mean(vocab_size: int, dim: int, max_seq_len: int) -> LanguageModel:
    block = Block(
        mixer=PrefixMean(),
        ffn=GELUFFN(dim),
        norm=lambda: nn.LayerNorm(dim),
    )
    return LanguageModel(
        vocab_size=vocab_size,
        dim=dim,
        blocks=[block],
        max_seq_len=max_seq_len,
        norm=nn.LayerNorm(dim),
    )


model = build_prefix_mean(vocab_size=16, dim=32, max_seq_len=8).eval()
tokens = torch.tensor([[1, 2, 3, 4, 5]])
changed = torch.tensor([[1, 2, 3, 7, 8]])

with torch.no_grad():
    logits = model(tokens)
    assert logits.shape == (1, 5, 16)
    torch.testing.assert_close(logits[:, :3], model(changed)[:, :3])
    print(f"Logits shape {tuple(logits.shape)}. Causality check passed.")
```

Run the example. Expect the logits shape `(1, 5, 16)` and a passing causality
check. Edit the mixer to average all positions, then run the example again to
see the causality check catch future-token leakage.
[GPT-2 causality lab](gpt2_causality.py)

## Add an optional config

If callers want to select the model by configuration, append a dataclass and
register a builder. Existing callers can still use the builder directly.
[Registry source](../src/tinkerllm/core/registry.py)

```python
from dataclasses import dataclass

from tinkerllm import build_from_config, register


@dataclass(frozen=True)
class PrefixMeanConfig:
    vocab_size: int = 16
    dim: int = 32
    max_seq_len: int = 8


@register(PrefixMeanConfig)
def from_config(config: PrefixMeanConfig) -> LanguageModel:
    return build_prefix_mean(config.vocab_size, config.dim, config.max_seq_len)


assert build_from_config(PrefixMeanConfig())(tokens).shape == (1, 5, 16)
```

Run both snippets in the same Python process. The last assertion checks that
the registry builds the architecture. To compare this mixer with another,
pass both builders to the [attention ablation workflow](attention_ablation.md).
