from collections.abc import Iterator
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.core.model import _init_module
from tinkerllm.nn import LoopKV, LoopKVProjection, MoLA, RMSNorm, SwiGLU


class _EncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int | None, kv_feedback: bool):
        super().__init__()
        self.attention = MoLA(dim, heads)
        self.memory = LoopKVProjection(dim, heads) if kv_feedback else None
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden)

    def forward(
        self,
        x: torch.Tensor,
        memory: LoopKV | None,
        depth: tuple[LoopKV, ...],
        offset: int,
    ) -> tuple[torch.Tensor, LoopKV]:
        update, local = self.attention(
            self.norm1(x), memory, depth=depth, offset=offset
        )
        x = x + update
        return x + self.ffn(self.norm2(x)), local


class _DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int | None):
        super().__init__()
        self.attention = MoLA(dim, heads)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden)

    def forward(self, x: torch.Tensor, memory: LoopKV, offset: int) -> torch.Tensor:
        x = x + self.attention.cross_attention(self.norm1(x), memory, offset)
        return x + self.ffn(self.norm2(x))


class MoLT(nn.Module):
    """Shared encoder with residual feedback or strict-prefix KV feedback.

    With KV feedback, an optional cross-attention decoder reads each
    supervised encoder output without feeding predictions into later loops.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        heads: int = 4,
        depth: int = 2,
        iterations: int = 2,
        max_seq_len: int = 128,
        ffn_hidden_dim: int | None = None,
        *,
        feedback: Literal["residual", "kv"] = "kv",
        decoder_depth: int = 0,
    ):
        super().__init__()
        if min(vocab_size, depth, iterations, max_seq_len) < 1:
            raise ValueError(
                "vocab_size, depth, iterations and max_seq_len must be positive"
            )
        if feedback not in ("residual", "kv"):
            raise ValueError("feedback must be 'residual' or 'kv'")
        if decoder_depth < 0 or (feedback == "residual" and decoder_depth):
            raise ValueError(
                "decoder layers require KV feedback and a nonnegative depth"
            )
        self.kv_feedback = feedback == "kv"
        self.max_seq_len = max_seq_len
        self.iterations = iterations
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.encoder = nn.ModuleList(
            _EncoderLayer(dim, heads, ffn_hidden_dim, self.kv_feedback)
            for _ in range(depth)
        )
        self.encoder_norm = RMSNorm(dim)
        self.decoder = nn.ModuleList(
            _DecoderLayer(dim, heads, ffn_hidden_dim) for _ in range(decoder_depth)
        )
        self.decoder_norm = RMSNorm(dim) if decoder_depth else None
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight
        self.apply(_init_module)

    def _encode(
        self,
        x: torch.Tensor,
        memory: tuple[LoopKV, ...] = (),
        previous_depth: tuple[LoopKV, ...] = (),
        offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[LoopKV, ...]]:
        current = []
        for i, layer in enumerate(self.encoder):
            bank = memory[i] if memory else None
            x, writer = layer(x, bank, (*previous_depth, *current), offset)
            current.append(writer)
        return x, tuple(current)

    def _loops(
        self, tokens: torch.Tensor, *, final_only: bool = False
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.max_seq_len:
            raise ValueError(
                "tokens must have shape (batch, time) with 1 <= time <= max_seq_len"
            )
        base = self.token_embedding(tokens)
        x = base
        memory = previous_depth = ()
        for i in range(self.iterations):
            x, local = self._encode(x, memory, previous_depth)
            normalized = self.encoder_norm(x)
            if i + 1 == self.iterations:
                yield x, normalized
                return
            if not final_only:
                yield x, normalized
            if self.kv_feedback:
                x = base
                memory = tuple(layer.memory(normalized) for layer in self.encoder)
            else:
                previous_depth = local

    def _readout(
        self,
        x: torch.Tensor,
        normalized: torch.Tensor,
        *,
        last_only: bool = False,
        prefix: tuple[LoopKV, ...] = (),
    ) -> tuple[torch.Tensor, tuple[LoopKV, ...]]:
        if not self.decoder:
            return self.head(normalized[:, -1:] if last_only else normalized), ()
        start = prefix[0].key.size(2) if prefix else 0
        offset = start + x.size(1) - 1 if last_only else start
        if last_only:
            x = x[:, -1:]
        banks = []
        for i, layer in enumerate(self.decoder):
            bank = layer.attention.kv(normalized, start)
            if prefix:
                bank = prefix[i].append(bank)
            x = layer(x, bank, offset)
            banks.append(bank)
        return self.head(self.decoder_norm(x)), tuple(banks)

    def forward(self, tokens: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        """Run all encoder loops, then read the final loop once."""
        x, normalized = next(self._loops(tokens, final_only=True))
        return self._readout(x, normalized, last_only=last_only)[0]

    def loop_logits(self, tokens: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return the per-loop predictions used in training."""
        return tuple(self._readout(x, z)[0] for x, z in self._loops(tokens))

    def loss(self, tokens: torch.Tensor) -> torch.Tensor:
        """Supervise next-token prediction equally at every loop."""
        if tokens.size(1) < 2:
            raise ValueError("need at least 2 tokens to compute next-token loss")
        logits = self.loop_logits(tokens[:, :-1])
        losses = [F.cross_entropy(out.transpose(1, 2), tokens[:, 1:]) for out in logits]
        return torch.stack(losses).mean()

    def step(
        self, token: torch.Tensor, cache: tuple[LoopKV, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[LoopKV, ...]]:
        """Consume one token per row with one traversal and return (logits, cache).

        Starting empty reproduces the stabilized KV recurrence, which can
        differ from the configured finite number of loops in forward().
        """
        if not self.kv_feedback:
            raise ValueError("residual feedback needs all loop traversals")
        if token.ndim != 1:
            raise ValueError("token must have shape (batch,)")
        n = len(self.encoder)
        if cache is None:
            cache = ()
        if cache and len(cache) != n + len(self.decoder):
            raise ValueError("expected one cache entry per encoder and decoder layer")
        offset = cache[0].key.size(2) if cache else 0
        if offset >= self.max_seq_len or any(kv.key.size(2) != offset for kv in cache):
            raise ValueError("all caches must have the same length below max_seq_len")
        x, _ = self._encode(
            self.token_embedding(token[:, None]), cache[:n], offset=offset
        )
        z = self.encoder_norm(x)
        banks = []
        for i, layer in enumerate(self.encoder):
            new = layer.memory(z, offset)
            banks.append(cache[i].append(new) if cache else new)
        logits, readout = self._readout(x, z, prefix=cache[n:])
        return logits[:, 0], (*banks, *readout)


def build_molt_r(vocab_size: int, **kwargs) -> MoLT:
    """Carry the residual stream and local depth KV between shared loops."""
    return MoLT(vocab_size, feedback="residual", **kwargs)


def build_molt_kv(vocab_size: int, **kwargs) -> MoLT:
    """Restart from embeddings and read earlier tokens from the last loop."""
    return MoLT(vocab_size, feedback="kv", decoder_depth=0, **kwargs)


def build_u_molt(vocab_size: int, *, decoder_depth: int = 1, **kwargs) -> MoLT:
    """Add a separate cross-only readout to the KV-feedback encoder."""
    if decoder_depth < 1:
        raise ValueError("U-MoLT requires at least one decoder layer")
    return MoLT(vocab_size, feedback="kv", decoder_depth=decoder_depth, **kwargs)
