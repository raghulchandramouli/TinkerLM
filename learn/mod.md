# Mixture of Depths

A Mixture-of-Depths block routes selected tokens through self-attention and the FFN. The other tokens retain their input exactly. The original paper uses global top-k during training and predicts routing decisions during autoregressive sampling. Global top-k can change an earlier decision in response to a later token's score. [Raposo et al., *Mixture-of-Depths*, sections 3.3 and 3.5](https://arxiv.org/html/2404.02258v1)

## Routing with a fixed horizon

[MoDBlock](../src/tinkerllm/nn/mod.py) uses the same causal policy in training and evaluation. A linear router scores each token. For a horizon `H` and capacity factor `f`, the block executes exactly `k = floor(f * H)` tokens per sequence at the full horizon.

At position `t` (starting at 1), a token is preferred when its score is positive and ranks among the best `max(1, floor(t * k / H))` scores seen so far. Earlier tokens win ties. The block accepts preferred tokens while it has capacity. It also accepts a token whenever skipping it would leave too few positions to reach `k`. Both decisions use the scores through `t` and the declared horizon. When `k` is zero, the block returns its input. When `k` equals `H`, every token runs through the gated update.

The block gathers selected positions in their original order and runs causal attention and the FFN on that compact sequence. [build_mod_transformer](../src/tinkerllm/architectures/mod.py) adds learned absolute position embeddings before the gather, so the tokens carry their original position information. A selected token receives `input + sigmoid(score) * (block_output - input)`. The gate gives the language-model loss a gradient path to the router's weights.

By default each forward pass uses its input length as `H`. To compare prefixes of different lengths or grow a prefix during generation, build the model with a fixed `routing_horizon`. In evaluation mode, the model then makes the same routing decisions for a prefix at any input length through that horizon. The exact quota applies when the horizon is reached. If every shorter prefix had to meet its own full-length quota, the difference between adjacent quotas would dictate each decision independently of router scores.

```python
from tinkerllm.architectures import build_mod_transformer

model = build_mod_transformer(vocab_size=120, max_seq_len=32, routing_horizon=32)
model.eval()
```

The default schedule uses MoD in layers 1, 3, and so on, counting from zero. Set `mod_layers=(0, 2)` to route in the first and third layers or `mod_layers=()` for a dense model. For `model.loss(tokens)`, the input length is `tokens.size(1) - 1` because the final token is a target.

## Matmul FLOP comparison

Run the example from the repository root after installing TinkerLLM.

```bash
OMP_NUM_THREADS=1 python examples/compare_mod_vs_dense.py
```

The [example](../examples/compare_mod_vs_dense.py) trains both models on the same synthetic batch. Each model uses 2,819,358,720 training matmul FLOPs across 30 dense steps or 40 MoD steps. The count includes attention projections and both attention products, the FFN, the router, and the vocabulary projection. Each multiply-add counts as two FLOPs. Backpropagation contributes two additional matmuls per forward matmul.

The budget covers matmuls. Operations such as prefix ranking, indexing, normalization, and the optimizer contribute additional work. The reference router computes prefix ranks with a quadratic comparison over sequence positions. The reported loss checks that both models train on this batch. A wall-clock speed comparison would also need to account for routing and packing overhead.
