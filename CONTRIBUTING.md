# Contribute to TinkerLLM

## Set up the project

From the repository root, install the package and development dependencies in
your Python environment.

```sh
python -m pip install -e ".[dev]"
python -m tinkerllm.verify --scope core
```

## Add an architecture

Start with the [causal mixer tutorial](learn/add_architecture.md) to build a
custom model and check its causality. For a reference architecture contribution,
follow these steps.

1. Implement reusable PyTorch layers in [`src/tinkerllm/nn/`](src/tinkerllm/nn).
   Assemble them in a builder under
   [`src/tinkerllm/architectures/`](src/tinkerllm/architectures). Use a dataclass
   and `register` when the architecture needs configuration-based construction.
2. Add tests for output shape, causality, and any distinct behavior, such as
   weight sharing or recurrent state. Mark core checks with `pytest.mark.core`.
3. Add a note and runnable example under [`learn/`](learn). Link to the
   implementation and explain which parts of the reference the builder covers.
   State whether a comparison matches tokens, parameters, or compute.
   [GPT-2 note](learn/gpt2.md), [attention ablation](learn/attention_ablation.md)
4. Run `python -m tinkerllm.verify --scope core` and the new example. Include
   both commands and their results in the pull request.
