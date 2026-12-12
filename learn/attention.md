# Differential Transformer, PaLM, and Qwen

## Differential Transformer

Each [differential head](../src/tinkerllm/nn/attention/differential.py)
represents two query/key streams of width `d` and one
value stream of width `2d`. It applies the causal mask to both score matrices,
then computes `(softmax(Q1 K1ᵀ / √d) − λ softmax(Q2 K2ᵀ / √d)) V`.
The shared scalar `λ` is the difference of two exponentiated dot products
plus a depth-dependent initialization constant. RMSNorm acts independently
on the output of each head. A fixed `1 − λ_init` multiplier follows it.
[Ye et al., Differential Transformer](https://arxiv.org/html/2410.05258)

Pass `heads=4` to [build_diff_transformer](../src/tinkerllm/architectures/diff_transformer.py) for four differential heads.
It has eight query streams. A standard eight-head model has the same total
query projection width at the same model dimension.

```sh
python examples/compare_diff_transformer_vs_mha.py
```

Given a list of randomly sampled key-value pairs and a final query key, each
model predicts the query key's value. Both models use the same initial
backbone tensors, 240 training batches of 32 sequences with six pairs, and
512 held-out sequences per test length for each seed. Each run processes
99,840 input tokens and has a 6.25% uniform-guess baseline. The differential
model has 192 more parameters for its attention normalization and λ vectors.

| Seed | MHA, 6 pairs | Differential, 6 pairs | MHA, 16 pairs | Differential, 16 pairs |
|---:|---:|---:|---:|---:|
| 0 | 24.0% | 27.5% | 16.0% | 16.8% |
| 1 | 21.3% | 24.4% | 12.3% | 15.8% |
| 2 | 24.6% | 28.5% | 14.5% | 18.6% |

This synthetic retrieval task measures prediction accuracy. The results
describe these small models and training settings.

## PaLM

[ParallelBlock](../src/tinkerllm/core/block.py) evaluates the mixer and FFN on the same layer-normalized
input, then adds both outputs to the residual. [build_palm](../src/tinkerllm/architectures/palm.py) combines this
block with multi-query attention, SwiGLU, RoPE, and bias-free LayerNorm.
Pass a custom `fused` module that returns the sum of the two branches to
experiment with fused input projections.
[Chowdhery et al., PaLM](https://www.jmlr.org/papers/volume24/22-1144/22-1144.pdf)

```sh
python examples/compare_palm_vs_llama.py
```

The example compares two models of 78,144 parameters, each trained on 9,920
target tokens across 40 optimizer steps on the same fixed batch. PaLM uses
MQA and one norm per block. Its SwiGLU has 11 extra hidden channels per
block to match the LLaMA-style model's parameter count. With seed 0, loss
fell from 4.1807 to 0.2288 for PaLM and from 4.1746 to 0.2200 for LLaMA.
The comparison reflects the combined changes in attention, normalization,
FFN width, and residual topology.

## Qwen

The [Qwen builder](../src/tinkerllm/architectures/qwen.py) with
`variant="qwen2.5"` enables bias in the query, key and
value projections. With `variant="qwen3"`, the model instead applies
RMSNorm to each query and key head before RoPE. Set `num_experts` to
substitute narrow, top-k-routed SwiGLU experts for the dense FFN. The
Qwen2.5-style variant adds one sigmoid-gated shared expert. The Qwen3-style
variant uses routed experts alone. The standard trainer optimizes
next-token loss. Routing counts and a local load-balancing term are
available on the `SparseMoE` module.
[Qwen2.5 technical report](https://arxiv.org/html/2412.15115#S2),
[Qwen3 technical report](https://arxiv.org/html/2505.09388#S2)

```python
from tinkerllm.architectures import build_qwen
from tinkerllm.nn import YaRNScaling

model = build_qwen(
    vocab_size=256,
    max_seq_len=512,
    rope_scaling=YaRNScaling(factor=4, original_max_seq_len=128),
    num_experts=8,
    top_k=2,
    expert_hidden_dim=32,
)
```

[YaRN](../src/tinkerllm/nn/position/rope.py) preserves high frequencies, interpolates low frequencies by the
extension factor, and blends the frequencies in between. It applies
`1 + 0.1 ln(factor)` to rotated queries and keys. `NTKScaling(factor=4)`
provides fixed NTK-aware interpolation by changing the RoPE base. Both
methods keep their frequency tables fixed across forward calls, so a token's
rotation is independent of total input length. Set `max_seq_len` to the model
length you want to allow. Increasing it changes the accepted input length.
Retrieval quality at that length depends on training and evaluation.
[Peng et al., YaRN](https://arxiv.org/html/2309.00071#S3)
