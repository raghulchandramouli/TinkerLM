# TinkerLLM Learn

[Set up the project](../CONTRIBUTING.md) and run the examples from the
repository root. Each one uses a small built-in or synthetic dataset.
Start by changing one input and predicting what should stay the same.

| Question | Walkthrough | Run with Python |
| --- | --- | --- |
| Can a future token change an earlier prediction? | [GPT-2 and causal masking](gpt2.md) | [Change the suffix](gpt2_causality.py) or [train a character model](../examples/train_tiny_gpt2.py) |
| What changes when heads share keys and values? | [Compare models across seeds](attention_ablation.md) | [Attention ablation](attention_ablation.py) |
| Can I add a mixer in my own file? | [Build a causal prefix mean](add_architecture.md) | [Compose a feedback graph](../examples/custom_graph.py) |
| How does a decoder use a source, or remember a previous segment? | [Encoder-decoder and Transformer-XL](sequence.md) | [Copy sequences](../examples/train_transformer_2017.py) or [reset memory](../examples/train_transformer_xl.py) |
| How do attention maps, residual branches and rotary scaling differ? | [Differential Transformer, PaLM and Qwen](attention.md) | [Retrieve key-value pairs](../examples/compare_diff_transformer_vs_mha.py) or [match parameter counts](../examples/compare_palm_vs_llama.py) |
| Which state survives between tokens? | [Linear attention, DeltaNet, Kimi and Mamba](recurrent.md) | [Train recurrent and hybrid models](../examples/recurrent_mixers.py) |
| Can a model use fewer neurons or update a memory less often? | [MatFormer and CMS](nested.md) | [Extract a smaller model](../examples/nested_transformers.py) |
| Can I skip tokens without looking ahead? | [Causal depth routing](mod.md) | [Match matrix multiplication costs](../examples/compare_mod_vs_dense.py) |
| What can be reused across passes? | [Loop, halting and MoLT](loops.md) | [Compare U-MoLT with a looped Transformer](../examples/compare_u_molt_vs_looped.py) |

For the earlier decoder families, try [GPT-2 versus LLaMA](../examples/compare_gpt2_vs_llama.py)
and [Mistral versus LLaMA](../examples/compare_mistral_vs_llama.py).
The [architecture package](../src/tinkerllm/architectures) lists all builders.
