# Reuse a layer across depth

[Repeat and Loop](../src/tinkerllm/core/execution.py) accept different inputs.
`Repeat(factory, depth=3)` calls the factory three times to build independent
layers. `Loop(layer, iterations=3)` calls one layer three times. Its gradients
include contributions from all three calls.

```python
import torch
from torch import nn

from tinkerllm import Loop, Repeat

x = torch.randn(2, 6, 8)
independent = Repeat(lambda: nn.Linear(8, 8), depth=3)
shared = Loop(nn.Linear(8, 8), iterations=3)
assert independent(x).shape == shared(x).shape == (2, 6, 8)
```

## Stop when a token is ready

The [looped Transformer](../src/tinkerllm/architectures/looped.py) shares
a whole stack of layers. After each iteration a halting rule receives the
updated tensor and the iteration number, starting at one.

```python
from tinkerllm.architectures import build_looped_transformer

model = build_looped_transformer(
    vocab_size=32, depth=2, iterations=4,
    halt=lambda hidden, iteration: hidden[..., 0] > 0,
)
```

This toy rule freezes individual tokens based on one feature. A boolean
tensor of shape `(batch, time)` keeps the first accepted value at each
position. The layer still runs on the full batch until every position has
halted. A Python boolean stops the whole loop. A decision based on future
tokens can break causal prediction, so use prefix information only.

## Build your own graph

Run `python examples/custom_graph.py`. The [example](../examples/custom_graph.py)
creates a shortcut and a feedback path, then learns a token-specific gate
between them. All the wiring lives in the example.

1. `Feedback.forward(x, memory)` returns the next hidden values and memory.
2. `Fork` calls `self.refine(x, state=torch.zeros_like(x))` to start a new
   sequence. Supply `state=None` if your cell creates its own initial state.
3. The loop passes both results to its next iteration. The caller receives
   both final values. To stop early with state, return a single Python
   boolean so the hidden values and memory stop together.
4. Pass the finished module in the `blocks` list of `LanguageModel` and
   use the standard next-token trainer.

## Mix keys across loops

[MoLA](../src/tinkerllm/nn/attention/mola.py) scores two sets of sources
with a single softmax. The sequence sources come from earlier tokens.
The depth sources come from the current position. Each layer projects
local keys and values once and returns them with the attention output.
Each key already carries its writer's position. Readers reuse that rotation.

The [MoLT builders](../src/tinkerllm/architectures/molt.py) use these sources
in three ways. All three reuse the encoder weights at every iteration.

| Builder | Start of the next loop | What the encoder can read at token t |
| --- | --- | --- |
| `build_molt_r` | Previous hidden values | Current layer's prefix, local keys through this layer at t and the previous loop's local keys at t |
| `build_molt_kv` | Token embeddings | Memory from the preceding loop at positions before t and current-loop local keys through this layer at t |
| `build_u_molt` | Token embeddings | Same as MoLT-KV. A separate decoder reads encoder outputs through t and never writes feedback. |

On the first loop the layer supplies its own prefix. Each later KV loop
projects its memory from the preceding loop's normalized encoder output.
Training uses the mean next-token loss over all loops. Use `loop_logits`
to inspect each prediction. Calling the model directly only reads the last
loop. For U-MoLT, `last_only=True` further limits decoder queries to the
last token while retaining all encoder keys.

```python
import torch
from tinkerllm.architectures import build_u_molt

tokens = torch.tensor([[1, 4, 2, 3]])
model = build_u_molt(16, dim=16, depth=2, iterations=5).eval()
with torch.no_grad():
    cache = None
    outputs = []
    for token in tokens.unbind(1):
        logits, cache = model.step(token, cache)
        outputs.append(logits)
    torch.testing.assert_close(torch.stack(outputs, dim=1), model(tokens))
```

Why five iterations for four tokens? Starting from an empty cache,
`step` computes each token once using the completed prefix. For KV feedback
a token at zero-based position t stabilizes by loop t + 2. Token zero has
no earlier keys. Each further loop can extend the stable prefix by one
position. A short fixed unroll can therefore produce different predictions.
Residual feedback still needs the current position from the prior loop
and does not support `step`. See [Mixture-of-Loops Transformer, §§3.2–3.5 and Appendix B](https://arxiv.org/pdf/2611.34923).

## Compare under a parameter budget

Run `OMP_NUM_THREADS=1 python examples/compare_u_molt_vs_looped.py`.
The [comparison](../examples/compare_u_molt_vs_looped.py) uses two loops,
32 channels, one attention head and two layers per model. U-MoLT uses
one encoder and one decoder layer. Its extra memory projections and norms
cost 2,112 parameters. Adding 11 hidden channels to each of the standard
model's two SwiGLUs gives both models 24,928 trainable parameters.

With seed 0 each model saw 9,920 targets over 40 updates on one CPU batch.
Final-loop loss fell from 4.1788 to 1.4309 for the looped Transformer and
from 4.1586 to 1.4970 for U-MoLT. The standard model trains on its final
prediction. U-MoLT supervises both loops. These numbers check that both
models learn the batch. They do not measure generalization or match compute.
