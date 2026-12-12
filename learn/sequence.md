# Train two reference Transformers

## Copy a source sequence with the 2017 Transformer

The [copy task](../examples/train_transformer_2017.py) uses the same
[attention module](../src/tinkerllm/nn/attention/cross.py) for self-attention and
cross-attention. Follow the masks through the
[encoder and decoder](../src/tinkerllm/architectures/transformer_2017.py).

```bash
OMP_NUM_THREADS=1 python examples/train_transformer_2017.py
```

The script trains on one batch of padded source sequences. It supplies a beginning-of-sequence token followed by the target prefix during training. It then decodes greedily and compares the generated tokens with the unpadded source. Expect the training loss to fall and every nonpadding token in the batch to match.

The encoder sees the source in both directions. The decoder attends to its own prefix and uses queries from that prefix to retrieve keys and values from the encoder. Both stacks add fixed sine and cosine encodings to the input embeddings. Each sublayer applies LayerNorm after adding its residual. The model shares one vocabulary and one weight matrix across both embeddings and the output head. [Attention Is All You Need, §3](https://arxiv.org/html/1706.03762#S3)

```python
import torch

from tinkerllm.architectures import build_transformer_2017

model = build_transformer_2017(vocab_size=16)
source = torch.tensor([[3, 7, 0]])
decoder_input = torch.tensor([[1, 3]])
logits = model(source, decoder_input, src_padding_mask=source.eq(0))
```

Pass source and target tensors in `(batch, time)` order. The returned logits have shape `(batch, target_time, vocab_size)`. Both sequences can have different lengths up to `max_seq_len`.

Supply boolean masks in `(batch, time)` order with `True` at padded positions. `src_padding_mask` hides source keys in encoder self-attention and decoder cross-attention. `tgt_padding_mask` hides target keys in decoder self-attention along with its causal mask. Attention returns zero for rows with no visible keys. Padded target queries still produce logits, so exclude padded labels when you compute the loss.

## Carry context across Transformer-XL segments

In the [boundary prediction task](../examples/train_transformer_xl.py),
[Transformer-XL](../src/tinkerllm/architectures/transformer_xl.py) passes a
different memory to each [relative attention layer](../src/tinkerllm/nn/attention/relative.py).

```bash
OMP_NUM_THREADS=1 python examples/train_transformer_xl.py
```

The model reads a randomly selected payload token mixed with distractor tokens in the first segment. Every second segment contains the same tokens and ends at a cue. The next token repeats the payload from the first segment. The script supervises that boundary prediction and compares held-out loss for the same trained model with memory carried or reset. Expect loss with memory to be lower. With identical second segments and eight equally frequent labels, a predictor that sees the second segment alone has a minimum mean cross-entropy of `ln(8)`.

Transformer-XL attends to both current tokens and cached hidden states. The attention score at query position `i` and key position `j` sums a content term `(q_i + u) · k_j` and a position term `(q_i + v) · r_(i-j)`. Here `r` is a projected sinusoidal encoding of the relative distance. The learned biases `u` and `v` are shared across layers. Cached hidden states are detached so loss in one segment can use the previous segment as context without backpropagating into it. [Transformer-XL, §3.2–3.3](https://arxiv.org/html/1901.02860#S3)

```python
import torch

from tinkerllm.architectures import build_transformer_xl

model = build_transformer_xl(vocab_size=16, max_seq_len=4, mem_len=4)
_, memory = model(torch.tensor([[5, 3, 2, 8]]))
logits, memory = model(torch.tensor([[0, 0, 0, 9]]), memory)
```

Pass a nonempty contiguous segment in `(batch, time)` order. The model returns logits in `(batch, time, vocab_size)` order and a tuple with one cache per layer. Each cache holds up to `mem_len` recent inputs to that layer in `(batch, memory_time, dim)` order. `max_seq_len` limits the current segment only.

Pass the returned tuple to the next segment and keep batch rows aligned with their streams. Each segment treats every supplied token as valid. Omit memory or pass `()` to start a fresh stream. Set `mem_len=0` when you want every call to start from an empty cache.
