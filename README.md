# TinkerLLM

> **Build, swap, and test language-model ideas in minutes.**

TinkerLLM is a lightweight, pure-PyTorch **LLM architecture research workbench** designed to shrink the gap between reading an architecture paper and running a faithful small-scale experiment.

## Repository Structure

```text
tinkerllm/
├── pyproject.toml
├── README.md
├── src/tinkerllm/
│   ├── core/            # Composition, configs, registry, execution primitives
│   ├── nn/
│   │   ├── attention/   # MHA, MQA, GQA, MLA, sliding-window, linear, differential
│   │   ├── mixers/      # Recurrent, SSM, DeltaNet, hybrid sequence mixers
│   │   ├── ffn/         # Standard & gated feedforward networks (GELU, SwiGLU, GeGLU)
│   │   ├── moe/         # Mixture-of-Experts layers, routers, shared experts
│   │   ├── norm/        # LayerNorm, RMSNorm, ReZero
│   │   └── position/    # Absolute/relative embeddings, RoPE, ALiBi
│   ├── architectures/   # Paper-specific reference compositions
│   ├── training/        # Portable tiny-model trainer
│   ├── evaluation/      # Metrics, correctness checks, diagnostics
│   ├── experiments/     # Controlled budget-matched ablations
│   ├── remote/          # Job registry & Modal GPU runner
│   └── verify.py        # Scoped verification CLI
├── examples/            # Runnable scripts & demos
├── learn/               # Annotated concept notes & labs
└── tests/               # Shape, causality, state, and reference tests
```

## Development Setup

```bash
pip install -e ".[dev]"
```

## Scoped Verification

Run lint and tests by scope:

```bash
python -m tinkerllm.verify                  # ruff + core + remote (local)
python -m tinkerllm.verify --scope core     # Milestone A core checks only
python -m tinkerllm.verify --scope remote   # remote registry, CLI dispatch, and local job smoke checks
python -m tinkerllm.verify --scope modal    # live Modal smoke job (requires modal setup)
python -m tinkerllm.verify --modal          # all local checks + live Modal smoke job
```

## Remote GPU Execution (Modal)

Install the optional Modal extra and authenticate once:

```bash
pip install -e ".[modal]"
modal setup
```

Run any registered job on Modal (with optional keyword arguments via CLI flags or `--kwargs` JSON):

```bash
modal run src/tinkerllm/remote/modal_app.py --name smoke_verify
modal run src/tinkerllm/remote/modal_app.py --name train_gpt2 --steps 20 --lr 3e-4 --seed 0
modal run src/tinkerllm/remote/modal_app.py --name train_gpt2 --kwargs '{"steps": 50, "lr": 1e-3}'
```
