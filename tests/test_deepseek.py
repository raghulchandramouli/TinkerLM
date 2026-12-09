import pytest
import torch

from tinkerllm import LanguageModel, build_from_config, list_registered_configs
from tinkerllm.architectures import DeepSeekConfig, count_active_parameters
from tinkerllm.experiments import count_parameters
from tinkerllm.nn import MultiHeadLatentAttention, SparseMoE, SwiGLU
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core

VOCAB = 32


@pytest.mark.parametrize("q_lora_rank", [None, 32])
def test_mla_causality_compression_and_grad(q_lora_rank: int | None):
    torch.manual_seed(0)
    mla = MultiHeadLatentAttention(
        dim=64,
        heads=4,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        q_lora_rank=q_lora_rank,
    )
    # Compressed KV cache width (16 + 8 = 24) is smaller than full MHA KV (2 * 64 = 128).
    assert mla.kv_cache_dim == 24
    assert mla.kv_cache_dim < 2 * mla.dim

    x = torch.randn(2, 10, 64, requires_grad=True)
    out = mla(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    mla.eval()
    with torch.no_grad():
        base = mla(x.detach())
        future = x.detach().clone()
        future[:, 6:] = torch.randn(2, 4, 64)
        torch.testing.assert_close(base[:, :6], mla(future)[:, :6])


def test_mla_rejects_invalid_dims():
    with pytest.raises(ValueError):
        MultiHeadLatentAttention(
            dim=64,
            heads=4,
            kv_lora_rank=0,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=16,
        )
    with pytest.raises(ValueError):
        MultiHeadLatentAttention(
            dim=64,
            heads=4,
            kv_lora_rank=16,
            qk_nope_head_dim=8,
            qk_rope_head_dim=7,
            v_head_dim=16,
        )


def test_shared_expert_moe_always_runs_shared_experts():
    torch.manual_seed(0)
    moe = SparseMoE(dim=32, num_experts=4, top_k=1, hidden_dim=64, num_shared_experts=1)
    with torch.no_grad():
        moe.router.gate.weight.zero_()
        moe.router.gate.weight[0].fill_(10.0)

    x = torch.ones(2, 4, 32, requires_grad=True)
    out = moe(x)
    out.sum().backward()

    # Shared expert and routed expert 0 receive gradients; unselected expert 3 does not.
    assert moe.shared_experts[0].down.weight.grad is not None
    assert moe.experts[0].down.weight.grad is not None
    assert moe.experts[3].down.weight.grad is None

    # Perturbing the shared expert must change output.
    with torch.no_grad():
        before = moe(x.detach())
        moe.shared_experts[0].down.weight.add_(1.0)
        after = moe(x.detach())
        assert not torch.allclose(before, after)


def test_deepseek_composition_overfit_checkpoint_and_active_params(tmp_path):
    assert "DeepSeekConfig" in list_registered_configs()
    cfg = DeepSeekConfig(
        vocab_size=VOCAB,
        dim=64,
        heads=4,
        depth=3,
        max_seq_len=32,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=4,
        top_k=2,
        num_shared_experts=1,
        first_k_dense_replace=1,
        expert_hidden_dim=64,
    )
    model = build_from_config(cfg)
    assert isinstance(model, LanguageModel)
    assert model.position_embedding is None
    assert isinstance(model.blocks[0].ffn, SwiGLU)
    assert isinstance(model.blocks[1].ffn, SparseMoE)
    assert isinstance(model.blocks[2].ffn, SparseMoE)
    assert model.blocks[1].mixer.kv_down.weight.data_ptr() != model.blocks[2].mixer.kv_down.weight.data_ptr()

    total = count_parameters(model)
    active = count_active_parameters(model)
    assert active < total

    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB, (2, 12))
    model.eval()
    original = model(tokens)
    future = tokens.clone()
    future[:, 7:] = torch.randint(0, VOCAB, (2, 5))
    torch.testing.assert_close(original[:, :7], model(future)[:, :7])

    losses = train_steps(model, tokens, steps=40, lr=3e-3, seed=0, device="cpu")
    assert min(losses[1:]) < losses[0]

    model.eval()
    before = model(tokens)
    ckpt = tmp_path / "deepseek.pt"
    save_checkpoint(ckpt, model)
    restored = build_from_config(cfg)
    load_checkpoint(ckpt, restored)
    restored.eval()
    torch.testing.assert_close(before, restored(tokens))
