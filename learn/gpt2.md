# GPT-2 and causal next-token prediction

GPT-2 learns to predict the next token from the tokens it has seen. At position
$t$, it models $p(x_{t+1}\mid x_1,\ldots,x_t)$. A single forward pass
produces a prediction at every position because causal attention limits what
each position can see. [GPT-2 paper, Radford et al. (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

## Follow the tensors

1. The language model adds a learned absolute position embedding to each
   token embedding. The result has shape `(batch, time, dim)`.
   [LanguageModel.forward](../src/tinkerllm/core/model.py)
2. Each attention head makes a query, key, and value at every position. For a
   query at position $i$, its score against the key at position $j$ is
   $q_i\cdot k_j/\sqrt{d_{\mathrm{head}}}$. The lower-triangular mask
   replaces scores for $j > i$ with negative infinity. Softmax gives those
   positions zero weight. Each head returns a weighted sum of the values.
   [MultiHeadAttention.forward](../src/tinkerllm/nn/attention/mha.py)
3. The block normalizes the input to attention and to the GELU feed-forward
   layer. Each layer adds its result to its input. The builder initializes
   the two residual output projections with standard deviation
   $0.02/\sqrt{2\,\mathrm{depth}}$.
   [Block.forward](../src/tinkerllm/core/block.py),
   [build_gpt2](../src/tinkerllm/architectures/gpt2.py)
4. Final layer normalization feeds a vocabulary projection that shares
   weights with the token embedding. For a batch containing `[a, b, c]`,
   the model sees `[a, b]` and cross-entropy scores its predictions against
   `[b, c]`. [LanguageModel.loss](../src/tinkerllm/core/model.py)

## Change the future

Install the project as described in the [contribution guide](../CONTRIBUTING.md).
Run the lab from the repository root.

```sh
python learn/gpt2_causality.py
```

The two inputs share their first three tokens. The script changes the
remaining tokens and checks that the logits in the shared prefix stay equal
within float tolerance. The suffix logits change.
[GPT-2 causality lab](gpt2_causality.py)

## Train on a short sentence

```sh
python examples/train_tiny_gpt2.py --device cpu
```

Use `--device mps` on a machine with an available MPS backend, or
`--device auto` to use the trainer's device selection. The demo learns a
character vocabulary from a repeated sentence. It prints the first and last
training losses and greedily continues the prompt `the cat `. The same text
supplies every update, so this is a memorization exercise.
[Tiny GPT-2 training demo](../examples/train_tiny_gpt2.py)

Try training with `--steps 1` and compare the continuation with the default
80-step run. Then see how changing the number of key-value heads affects
parameter count in the [attention ablation](attention_ablation.md).
