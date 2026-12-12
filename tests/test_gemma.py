import io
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
    torch.save(ffn, io.BytesIO())

    with pytest.raises(ValueError):
        GeGLU(dim=0)


@pytest.mark.parametrize("cap", [0.0, -1.0, float("inf"), float("nan")])
def test_rejects_invalid_softcaps(cap):
    with pytest.raises(ValueError, match="attn_logit_softcap"):
        GroupedQueryAttention(dim=8, heads=1, attn_logit_softcap=cap)
    with pytest.raises(ValueError, match="final_logit_softcap"):
        build_gemma(VOCAB, dim=16, depth=1, final_logit_softcap=cap)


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


def test_qk_norm_scales_each_head_independently():
    torch.manual_seed(4)
    attn = GroupedQueryAttention(dim=8, heads=2, kv_heads=1, qk_norm=True)
    x = torch.randn(2, 5, 8) * 10
    q = attn.q_proj(x).view(2, 5, 2, 4).transpose(1, 2)
    k = attn.k_proj(x).unsqueeze(1)
    v = attn.v_proj(x).unsqueeze(1)
    for norm, projected in [(attn.q_norm, q), (attn.k_norm, k)]:
        rms = norm(projected).square().mean(-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms))

    def unit_rms(t):
        return t / (t.square().mean(-1, keepdim=True) + 1e-6).sqrt()

    expected = torch.nn.functional.scaled_dot_product_attention(
        unit_rms(q), unit_rms(k), v, is_causal=True
    )
    torch.testing.assert_close(
        attn(x), attn.out_proj(expected.transpose(1, 2).reshape_as(x))
    )


def test_attention_softcap_bounds_large_positive_and_negative_scores():
    cap = 1.5
    attn = GroupedQueryAttention(dim=2, heads=1, attn_logit_softcap=cap)
    with torch.no_grad():
        attn.q_proj.weight.copy_(torch.tensor([[0.0, 100.0], [0.0, 0.0]]))
        attn.k_proj.weight.copy_(torch.tensor([[-100.0, 100.0], [0.0, 0.0]]))
        attn.v_proj.weight.copy_(torch.eye(2))
        attn.out_proj.weight.copy_(torch.eye(2))
    probabilities = attn(torch.eye(2).unsqueeze(0))[0, 1]
    torch.testing.assert_close(probabilities, torch.tensor([-cap, cap]).softmax(0))


def test_gemma_five_local_layers_then_global_and_saturated_logits():
    model = build_gemma(
        vocab_size=VOCAB,
        dim=16,
        depth=6,
        local_global_ratio=5,
        window_size=3,
        final_logit_softcap=0.01,
    )
    assert [block.mixer.window_size for block in model.blocks] == [3] * 5 + [None]
    tokens = torch.arange(8).unsqueeze(0)
    capped = model(tokens)
    model.final_logit_softcap = None
    raw = model(tokens)
    assert raw.abs().max() > 0.01
    assert capped.abs().max() <= 0.01
    torch.testing.assert_close(capped, 0.01 * torch.tanh(raw / 0.01))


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

    assert [block.mixer.window_size for block in model.blocks] == [8, None, 8, None]

    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB, (2, 14))
    model.eval()
    logits = model(tokens)
    assert (logits.abs() < 15.0).all()

    future = tokens.clone()
    future[:, 9:] = torch.randint(0, VOCAB, (2, 5))
    torch.testing.assert_close(logits[:, :9], model(future)[:, :9])

    losses = train_steps(model, tokens, steps=45, lr=3e-3, seed=0, device="cpu")
    assert min(losses[1:]) < losses[0]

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
