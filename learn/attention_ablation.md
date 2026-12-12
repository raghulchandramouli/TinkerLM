# Compare attention head sharing across seeds

Four query heads can use four distinct key-value heads in multi-head attention
(MHA), two shared key-value heads in grouped-query attention (GQA), or a single
shared head in multi-query attention (MQA). Sharing reduces the number of
parameters in the key and value projections.
[MQA paper, Shazeer (2019)](https://arxiv.org/abs/1911.02150),
[GQA paper, Ainslie et al. (2023)](https://aclanthology.org/2023.emnlp-main.298/)

Try the [interactive notebook](attention_ablation.ipynb) in a Jupyter kernel
with TinkerLLM installed. Predict the parameter savings before running the
counting cell, then verify that all three models preserve the shared prefix.

## Run the ablation

```sh
python learn/attention_ablation.py --device cpu
```

The lab varies only `kv_heads` in the same LLaMA-style builder. The four query
heads keep their own projections. The attention module expands the key
and value tensors with `repeat_interleave` so each query head reads its group's
keys and values. [LLaMA builder](../src/tinkerllm/architectures/llama.py),
[GroupedQueryAttention](../src/tinkerllm/nn/attention/gqa.py)

Find the trainable parameter count and ending training loss for each model and
seed in the first table. The second table gives the mean and population
standard deviation of the ending losses. Each model sees 768 next-token targets
per seed. A batch of four rows with 17 tokens supplies 64 targets, so a run takes
12 optimizer updates. The lab matches target count. The parameter counts differ,
and repeated training on a synthetic batch measures memorization.
[Attention ablation lab](attention_ablation.py)

## Repeat a run

```sh
python learn/attention_ablation.py --device cpu --token-budget 768 --seeds 13 37 101 \
    --output runs/attention-repeat.json
```

Compare `runs/attention-repeat.json` against `runs/attention-ablation.json`. The
batch fingerprint, hyperparameters, and per-seed losses should agree on the same
CPU and software environment. Use a budget divisible by 64 when you change it.
The last reported loss is the loss used for the last optimizer update.

## Use your own models

Give `Experiment` a name, a mapping of variant names to `ModelVariant` objects,
a target budget, and seeds. Each variant takes a factory and its JSON-serializable
keyword arguments. The factory must create a fresh model with a `loss(batch)`
method. Pass a two-dimensional `torch.long` batch and its dataset name to
`run()`. The experiment sets the PyTorch seed before each factory call and
trains each model with a fresh AdamW optimizer.

`ExperimentResult.save()` records the dataset name, exact batch fingerprint,
seeds, model and optimizer hyperparameters, device, and PyTorch version. A
source checkout supplies its Git revision and a flag for local changes. These
fields are `null` when Git provenance is unavailable.
[Experiment source](../src/tinkerllm/experiments/experiment.py)
