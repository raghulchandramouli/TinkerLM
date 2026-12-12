# Recurrent sequence mixers

A recurrent mixer carries a fixed-size summary of earlier tokens. Each new token reads and updates that summary. The update and the state layout distinguish linear attention, DeltaNet, KDA, and state space models.

Follow the [mixer implementations](../src/tinkerllm/nn/mixers), the [language model builders](../src/tinkerllm/architectures/recurrent.py), and the [training example](../examples/recurrent_mixers.py).

## State and decoding

For a mixer of width `dim`, `forward(x)` accepts `[batch, time, dim]` and returns a tensor of the same shape. This is the interface `Block` uses for training. `prefill(x, state=None)` returns the sequence output and an updated state. `step(x, state=None)` takes one token per batch in `[batch, dim]` and returns an output of that shape and the updated state.

Pass the returned state to continue the same sequence. Pass `None` to start with zero recurrent memory and convolution history. Prefill and step leave the incoming state available for other continuations. Use `torch.no_grad()` for decoding when you do not need gradients.

```python
import torch
from tinkerllm.nn import KimiDeltaAttention

mixer = KimiDeltaAttention(dim=32, heads=4, chunk_size=4).eval()
x = torch.randn(2, 9, 32)

with torch.no_grad():
    prefix, state = mixer.prefill(x[:, :-1])
    last, state = mixer.step(x[:, -1], state)
    torch.testing.assert_close(
        torch.cat((prefix, last.unsqueeze(1)), dim=1), mixer(x)
    )

assert state.shape == (2, 4, 8, 8)
```

## Linear attention, DeltaNet, and KDA

**Linear attention** maps the query and key features through `ELU(x) + 1`. It adds `k vᵀ` to a matrix memory `S` and `k` to a normalizer `Z`. The output is `qᵀ S / (qᵀ Z + eps)`. Prefill forms the running sums with `torch.cumsum`. [Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html)

**DeltaNet** computes the difference between the incoming value and the value already associated with its key. It writes the difference back with a learned rate `beta`. Gated DeltaNet first decays the memory with a scalar `alpha` per head. KDA uses a separate `alpha` for each key channel, so each row of the memory can decay at a different rate. Both query and key vectors are L2 normalized. [DeltaNet](https://arxiv.org/abs/2406.06484), [Gated Delta Networks](https://arxiv.org/abs/2412.06464), [Kimi Linear](https://arxiv.org/html/2510.26692v1#S3)

```text
S_decay = diag(alpha) S_previous
write   = beta (v - S_decayᵀ k)
S       = S_decay + k writeᵀ
output  = Sᵀ q
```

KDA prefill substitutes the earlier writes into the residual for each token. Each write depends only on earlier writes, forming a unit lower-triangular system per chunk. A solve finds all the writes in the chunk, and matrix products compute the outputs and outgoing state. The diagonal term of the transition is `diag(alpha)`, and the rank-one correction is `-beta k (k ⊙ alpha)ᵀ`. The reference computes the relative decay products from sums of intervening log retentions. [KDA chunkwise algorithm](https://arxiv.org/html/2510.26692v1#S3.SS1)

The DeltaNet, Gated DeltaNet, and KDA mixers focus on the recurrent update. They use direct projections for the gates and value features.

## Mamba-1 and Mamba-2

**Mamba-1** applies a causal depthwise convolution before projecting the time step `dt` and the state write and read vectors `B` and `C`. The diagonal transition is `exp(dt A)` with negative `A`. The reference scan adds `dt B u` to the decayed state and reads it with `C`. A skip term and SiLU gate precede the output projection. The state holds the last `conv_kernel - 1` projected inputs and the current state space memory. [Mamba paper](https://arxiv.org/abs/2312.00752), [Selective scan reference](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py)

**Mamba-2** shares a scalar transition across the state coordinates within a head. State space duality (SSD) rewrites the contribution within one chunk as a matrix multiplication. For positions `s <= t`, the matrix entry is `C[t]ᵀ B[s]` times the product of the retentions at positions `s+1` through `t`. The matrix multiplies the input scaled by `dt`. A second matrix product reads the incoming state, and the last row of decay factors summarizes the chunk's writes for the next chunk. The reference uses a single group for `B` and `C` and passes state between chunks in sequence. [Structured state space duality, section 6](https://arxiv.org/html/2405.21060#S6)

## Reference language models

| Builder | Mixer schedule |
| --- | --- |
| `build_mamba` | Mamba-1 throughout |
| `build_mamba2` | Mamba-2 throughout |
| `build_hybrid_ssm` | Alternating Mamba-1 and full causal attention |
| `build_hybrid_gated_deltanet` | Alternating Gated DeltaNet and full causal attention |
| `build_kimi_linear` | Three KDA blocks followed by one MLA block, repeated |

The builders use the same residual blocks, RMSNorm, and dense SwiGLU as other TinkerLLM reference models. The Kimi Linear builder defaults to NoPE. It accepts `kda_mla_ratio` to change the schedule and `nope=False` to enable MLA RoPE. Each builder returns a `RecurrentLanguageModel`. For streaming, pass the tuple of layer states to the next call. Each prefill call accepts up to `max_seq_len` new tokens. The attention layers retain the entire prefix, so reset the state between independent sequences.

```python
import torch
from tinkerllm.architectures import build_hybrid_ssm

model = build_hybrid_ssm(vocab_size=32, dim=16, depth=2).eval()
tokens = torch.tensor([[2, 5, 9, 3]])
with torch.no_grad():
    logits, state = model.prefill(tokens[:, :3])
    last, state = model.step(tokens[:, 3], state)
    torch.testing.assert_close(last, model(tokens)[:, -1])
```

MLA caches the compressed latent per token, plus one shared rotary key when RoPE is active. KDA caches one fixed-size matrix per head. At the default 3:1 schedule and a depth divisible by four, the hybrid stores a quarter as many KV elements as an all-MLA model of the same depth and latent width. Total state includes the KDA matrices, so the crossover depends on context length and head dimensions. [Kimi Linear, section 4](https://arxiv.org/html/2510.26692v1#S4)

Run the CPU example to train the reference models on a small repeating token sequence. The loss changes demonstrate that gradients pass through the mixers.

```bash
python examples/recurrent_mixers.py
```

The tests compare KDA's triangular solve and Mamba-2's SSD products against independent recurrent equations.

```bash
python -m pytest tests/test_recurrent_mixers.py tests/test_recurrent_architectures.py
```
