import math

import pytest
import torch

from tinkerllm.architectures import (
    RecurrentLanguageModel,
    build_hybrid_gated_deltanet,
    build_hybrid_ssm,
    build_kimi_linear,
    build_mamba,
    build_mamba2,
)
from tinkerllm.nn import (
    GatedDeltaNet,
    KimiDeltaAttention,
    LinearAttention,
    Mamba1,
    Mamba2,
    MultiHeadAttention,
    MultiHeadLatentAttention,
)
from tinkerllm.training import train_steps

pytestmark = pytest.mark.core


@pytest.mark.parametrize(
    "builder, mixers, options",
    [
        (build_mamba, (Mamba1, Mamba1), {"state_size": 4}),
        (build_mamba2, (Mamba2, Mamba2), {"state_size": 4, "chunk_size": 4}),
        (build_hybrid_ssm, (Mamba1, MultiHeadAttention), {"state_size": 4}),
        (build_hybrid_gated_deltanet, (GatedDeltaNet, MultiHeadAttention), {}),
        (
            build_kimi_linear,
            (KimiDeltaAttention,) * 3 + (MultiHeadLatentAttention,),
            {},
        ),
    ],
)
def test_recurrent_architecture_smoke_training(builder, mixers, options):
    torch.manual_seed(20)
    model = builder(
        17, dim=12, depth=len(mixers), max_seq_len=12, ffn_hidden_dim=20, **options
    )
    assert tuple(type(block.mixer) for block in model.blocks) == mixers
    tokens = torch.randint(0, 17, (2, 11))
    alternate = tokens.clone()
    alternate[:, 7:] = (alternate[:, 7:] + 1) % 17
    with torch.no_grad():
        logits = model(tokens)
        assert logits.shape == (2, 11, 17)
        torch.testing.assert_close(model(alternate)[:, :7], logits[:, :7])

        prefix, state = model.prefill(tokens[:, :4])
        middle, state = model.prefill(tokens[:, 4:8], state)
        parts = [prefix, middle]
        for token in tokens[:, 8:].unbind(1):
            y, state = model.step(token, state)
            parts.append(y.unsqueeze(1))
        torch.testing.assert_close(torch.cat(parts, dim=1), logits)
        start, _ = model.step(tokens[:, 0])
        torch.testing.assert_close(start, logits[:, 0])
        with pytest.raises(ValueError):
            model.step(tokens[:, 0], state[:-1])

    losses = train_steps(model, tokens, steps=12, lr=5e-3, seed=20, device="cpu")
    assert all(math.isfinite(loss) for loss in losses)
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("rotary_dim", [0, 4])
def test_mla_prefill_and_step_keep_only_compressed_kv(rotary_dim):
    torch.manual_seed(7)
    mla = MultiHeadLatentAttention(
        dim=12,
        heads=3,
        kv_lora_rank=5,
        qk_nope_head_dim=4,
        qk_rope_head_dim=rotary_dim,
        v_head_dim=4,
        q_lora_rank=7,
    ).eval()
    x = torch.randn(2, 11, 12)
    with torch.no_grad():
        full, full_cache = mla.prefill(x)
        prefix, cache = mla.prefill(x[:, :4])
        middle, cache = mla.prefill(x[:, 4:8], cache)
        outputs = [prefix, middle]
        for token in x[:, 8:].unbind(1):
            y, cache = mla.step(token, cache)
            outputs.append(y.unsqueeze(1))

    torch.testing.assert_close(torch.cat(outputs, dim=1), full)
    torch.testing.assert_close(cache.latent, full_cache.latent)
    assert cache.latent.shape == (2, 11, 5)
    assert mla.kv_cache_dim == 5 + rotary_dim
    if rotary_dim:
        torch.testing.assert_close(cache.rotary_key, full_cache.rotary_key)
        assert cache.rotary_key.shape == (2, 11, rotary_dim)
    else:
        assert cache.rotary_key is None


def test_kimi_streaming_and_cache_footprint_vs_full_mla():
    torch.manual_seed(8)
    kwargs = {
        "vocab_size": 23,
        "dim": 24,
        "heads": 3,
        "depth": 8,
        "max_seq_len": 64,
        "kv_lora_rank": 8,
    }
    kimi = build_kimi_linear(**kwargs).eval()
    full_mla = build_kimi_linear(**kwargs, kda_mla_ratio=(0, 1)).eval()
    assert kimi.position_embedding is None
    assert (
        tuple(type(block.mixer) for block in kimi.blocks)
        == ((KimiDeltaAttention,) * 3 + (MultiHeadLatentAttention,)) * 2
    )

    tokens = torch.randint(0, 23, (1, 64))
    with torch.no_grad():
        prefix, prefix_states = kimi.prefill(tokens[:, :36])
        suffix, kimi_states = kimi.prefill(tokens[:, 36:], prefix_states)
        _, full_states = full_mla.prefill(tokens)
        torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), kimi(tokens))

    kimi_kv_elements = sum(kimi_states[layer].latent.numel() for layer in (3, 7))
    full_kv_elements = sum(cache.latent.numel() for cache in full_states)
    assert kimi_kv_elements * 4 == full_kv_elements
    kda_layers = (0, 1, 2, 4, 5, 6)
    kda_elements = sum(kimi_states[layer].numel() for layer in kda_layers)
    assert all(
        prefix_states[layer].shape == kimi_states[layer].shape for layer in kda_layers
    )
    assert kimi_kv_elements + kda_elements < full_kv_elements


def test_kimi_custom_ratio_and_rope():
    model = build_kimi_linear(
        17,
        dim=12,
        heads=3,
        depth=6,
        kda_mla_ratio=(1, 2),
        nope=False,
        qk_rope_head_dim=4,
    )
    assert (
        tuple(type(block.mixer) for block in model.blocks)
        == (
            KimiDeltaAttention,
            MultiHeadLatentAttention,
            MultiHeadLatentAttention,
        )
        * 2
    )
    assert model.position_embedding is None
    assert model.blocks[1].mixer.kv_cache_dim == 7


@pytest.mark.parametrize(
    "attention",
    [MultiHeadAttention(12, 3), MultiHeadLatentAttention(12, 3, 5, 4, 4, 4)],
)
def test_attention_empty_segment_preserves_existing_cache(attention):
    empty = torch.empty(2, 0, 12)
    assert attention(empty).shape == empty.shape
    _, cache = attention.prefill(torch.randn(2, 3, 12))
    y, after = attention.prefill(empty, cache)
    assert y.shape == empty.shape
    torch.testing.assert_close(after, cache)


def test_direct_recurrent_construction_uses_the_same_pre_norm_stream():
    model = RecurrentLanguageModel(
        vocab_size=17,
        dim=12,
        depth=2,
        max_seq_len=8,
        mixer_for_layer=lambda i: LinearAttention(12) if i == 0 else Mamba1(12),
    )
    tokens = torch.randint(0, 17, (2, 6))
    logits, state = model.prefill(tokens[:, :-1])
    last, _ = model.step(tokens[:, -1], state)
    torch.testing.assert_close(torch.cat((logits, last[:, None]), 1), model(tokens))
