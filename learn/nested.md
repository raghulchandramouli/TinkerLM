# MatFormer and multi-timescale memory

MatFormer varies the number of active feed-forward neurons at inference. The Continuum Memory System (CMS) varies how often sets of parameters update during training.

## MatFormer

Each block in [build_matformer](../src/tinkerllm/architectures/matformer.py) has a single feed-forward network (FFN) with a maximum hidden width. For a ratio in `(0, 1]`, [NestedFFN](../src/tinkerllm/nn/ffn/nested.py) rounds the product of the ratio and maximum width to the nearest integer, with a minimum of one neuron. The forward pass reads that many leading rows of the up projection and leading columns of the down projection. The down-projection bias applies at every width. The ratio applies to every block and defaults to `1.0`.

[joint_granularity_loss](../src/tinkerllm/training/nested.py) averages next-token losses across ratios `0.25`, `0.5`, `0.75`, and `1.0` by default. A gradient from a narrow forward pass reaches the shared prefix. `model.extract(ratio)` copies the active weights into FFNs of the selected width and copies the rest of the model. Run the extracted model with its default ratio to use the selected width. For a checkpoint of an extracted model, pass that width as `ffn_hidden_dim` when rebuilding the model.

The reference implements the shared FFN prefixes in Section 3.1 and uses a uniform ratio across layers. It averages losses within each step. The paper samples one width per step in Section 3.2 and studies combinations of different layer widths in Section 3.3. [Devvrit et al., MatFormer](https://proceedings.neurips.cc/paper_files/paper/2024/file/fe066022bab2a6c6a3c57032a1623c70-Paper-Conference.pdf)

## CMS and the HOPE-inspired model

Each block in [build_hope](../src/tinkerllm/architectures/hope.py) uses causal self-attention followed by a residual [CMS](../src/tinkerllm/nn/memory.py). Independent memory MLPs transform the same token representation, and the CMS averages their outputs. Every level contributes at each position. Attention supplies the sequence context.

`cms_train_step(model, optimizer, tokens, step)` takes a one-based optimizer step. With periods `(1, 4)`, the fast level updates after every batch and the slow level updates on steps 4, 8, and so on. Each due level uses the current batch gradient. Gradients from earlier batches are discarded. For each inactive level, the step sets gradients to `None` so AdamW skips those parameters, including weight decay and changes to optimizer state. Keep the step count and optimizer state when resuming the schedule. The model checkpoint stores weights.

Section 7.1 of the Nested Learning paper describes independent CMS branches with different update frequencies. This reference applies that idea to minibatch optimizer steps and uses causal self-attention in the place of the paper's self-referential Titans module. [Behrouz et al., Nested Learning](https://arxiv.org/html/2512.24695v1#S7.SS1)

Run the [demo](../examples/nested_transformers.py) with `python examples/nested_transformers.py` to train both models on one synthetic batch and compare the parameter counts of the full and extracted MatFormer.
