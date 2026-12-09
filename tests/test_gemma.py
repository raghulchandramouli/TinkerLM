import math

import pytest
import torch

from tinkerllm import Block, LanguageModel, build_from_config, list_registered_configs
from tinkerllm.architectures import GemmaConfig, build_gemma
from tinkerllm.nn import GeGLU, GroupedQueryAttention, RMSNorm, RotaryEmbedding
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core

VOCAB = 32


def test_geglu_shape_and_grad():
    torch.manual_seed(0)
    ffn = GeGLU(dim=32)
    assert ffn.hidden_dim % 64 == 0
    x = torch.randn(2, 6, 32, requires_grad=True)
    y = ffn(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    with pytest.raises(ValueError):
        GeGLU(dim=0)


def test_qk_norm_and_attn_softcap_causality():
    torch.manual_seed(0)
    attn = GroupedQueryAttention(
        dim=32,
        heads=4,
        kv_heads=2,
        rope=RotaryEmbedding(head_dim=8),
        qk_norm=True,
        attn_logit_softcap=10.0,
    )
    assert attn.q_norm is not None and attn.k_norm is not None

    x = torch.randn(2, 8, 32, requires_grad=True)
    out = attn(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert attn.q_norm.weight.grad is not None
    assert attn.k_norm.weight.grad is not None

    attn.eval()
    with torch.no_grad():
        base = attn(x.detach())
        future = x.detach().clone()
        future[:, 5:] = torch.randn(2, 3, 32)
        torch.testing.assert_close(base[:, :5], attn(future)[:, :5])

    with pytest.raises(ValueError, match="attn_logit_softcap"):
        GroupedQueryAttention(dim=32, heads=4, attn_logit_softcap=0.0)


def test_sandwich_block_has_pre_and_post_norms():
    torch.manual_seed(0)
    block = Block(
        mixer=GroupedQueryAttention(dim=32, heads=4, kv_heads=2),
        ffn=GeGLU(dim=32),
        norm=lambda: RMSNorm(32),
        post_norm=True,
    )
    assert block.post_norm1 is not None and block.post_norm2 is not None
    x = torch.randn(2, 6, 32, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert block.post_norm1.weight.grad is not None
    assert block.post_norm2.weight.grad is not None


def test_gemma_alternating_schedule_softcap_overfit_and_checkpoint(tmp_path):
    assert "GemmaConfig" in list_registered_configs()
    cfg = GemmaConfig(
        vocab_size=VOCAB,
        dim=32,
        heads=4,
        kv_heads=2,
        depth=4,
        max_seq_len=32,
        window_size=8,
        local_global_ratio=1,
        final_logit_softcap=15.0,
    )
    model = build_from_config(cfg)
    assert isinstance(model, LanguageModel)
    assert model.position_embedding is None
    assert model.embed_scale == pytest.approx(math.sqrt(32))

    # 1:1 schedule -> layers 0, 2 are local sliding-window; layers 1, 3 are global.
    assert model.blocks[0].mixer.window_size == 8
    assert model.blocks[1].mixer.window_size is None
    assert model.blocks[2].mixer.window_size == 8
    assert model.blocks[3].mixer.window_size is None

    # Final logits must stay strictly bounded within (-final_logit_softcap, +final_logit_softcap).
    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB, (2, 14))
    model.eval()
    logits = model(tokens)
    assert (logits.abs() < 15.0).all()

    # Causality check.
    future = tokens.clone()
    future[:, 9:] = torch.randint(0, VOCAB, (2, 5))
    torch.testing.assert_close(logits[:, :9], model(future)[:, :9])

    # Overfit-one-batch smoke check.
    losses = train_steps(model, tokens, steps=45, lr=3e-3, seed=0, device="cpu")
    assert min(losses[1:]) < losses[0]

    # Checkpoint round-trip.
    model.eval()
    before = model(tokens)
    ckpt = tmp_path / "gemma.pt"
    save_checkpoint(ckpt, model)
    restored = build_gemma(
        vocab_size=VOCAB,
        dim=32,
        heads=4,
        kv_heads=2,
        depth=4,
        max_seq_len=32,
        window_size=8,
        local_global_ratio=1,
        final_logit_softcap=15.0,
    )
    load_checkpoint(ckpt, restored)
    restored.eval()
    torch.testing.assert_close(before, restored(tokens))
