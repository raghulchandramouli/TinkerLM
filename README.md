# TinkerLLM

TinkerLLM is a pure PyTorch workbench for small language-model experiments.
Start with a reference model, replace a layer, and test how the change affects
causality, training loss or the cost of a forward pass. The local examples
generate their own training data.

## Train a tiny GPT-2

Use Python 3.10 or newer. From the repository root, install the package and
development tools in a virtual environment.

```bash
python -m pip install -e ".[dev]"
python examples/train_tiny_gpt2.py --device cpu
python learn/gpt2_causality.py
```

With uv, run `uv sync --locked --extra dev` and activate `.venv` before
running the Python commands. For the GPU on Apple Silicon, pass
`--device mps` to the training example.

The [GPT-2 walkthrough](learn/gpt2.md) follows the tensors from the
embedding to the next-token loss. The [causal mixer tutorial](learn/add_architecture.md)
builds a new model entirely in user code. For a nonsequential example,
[combine a shortcut and a feedback loop](learn/loops.md).

## Compare architectures

```bash
python learn/attention_ablation.py --device cpu --seeds 13 37 101
```

The lab compares MHA, GQA and MQA at the same target count. It writes
`runs/attention-ablation.json` with per-seed losses, hyperparameters, a
batch fingerprint and Git revision when available. See the
[experiment guide](learn/attention_ablation.md) for how to repeat the run.

Browse [TinkerLLM Learn](learn/README.md) for runnable examples, assumptions
and links to the implementation. The [reference builders](src/tinkerllm/architectures)
cover the original Transformer, Transformer-XL, GPT-2, LLaMA, Mistral,
Mixtral, DeepSeek, Gemma, Qwen, PaLM, Differential Transformer, recurrent
mixers, Mamba, Kimi Linear, MatFormer, HOPE-inspired memory, MoD and MoLT.
These are small research models with randomly initialized weights.

## Develop and verify

[Core](src/tinkerllm/core) contains the block, language model, registry and
loop primitives. [Layers](src/tinkerllm/nn) implement the PyTorch operations.
[Training](src/tinkerllm/training) and [experiments](src/tinkerllm/experiments)
provide optimization, checkpoint and comparison helpers. Read the
[contribution guide](CONTRIBUTING.md) before adding a reference model.

Use `save_checkpoint(path, model)` and `load_checkpoint(path, model)` from
`tinkerllm.training` to transfer weights. Rebuild the same architecture and
configuration before loading. The helpers save the model state dictionary.
Whole Python objects serialized with older releases can depend on attributes
that have since changed.

```bash
python -m tinkerllm.verify                  # lint and all local tests
python -m tinkerllm.verify --scope core     # layers, models, training and experiments
python -m tinkerllm.verify --scope remote   # registry, dispatch and local job checks
```

## Optional Modal jobs

Local verification runs without Modal credentials. To use a remote GPU,
install the optional extra and authenticate. Live jobs can incur charges.

```bash
python -m pip install -e ".[dev,modal]"
modal setup
python -m tinkerllm.verify --scope modal    # live smoke job
python -m tinkerllm.verify --modal          # all local checks and live smoke job
```

Run a [registered job](src/tinkerllm/remote/jobs.py) with CLI flags or
a JSON object.

```bash
modal run src/tinkerllm/remote/modal_app.py --name smoke_verify
modal run src/tinkerllm/remote/modal_app.py --name train_gpt2 --steps 20 --lr 3e-4 --seed 0
modal run src/tinkerllm/remote/modal_app.py --name train_gpt2 --kwargs '{"steps": 50, "lr": 1e-3}'
```
