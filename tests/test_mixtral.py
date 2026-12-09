import pytest
import torch

from tinkerllm import LanguageModel, build_from_config, list_registered_configs
from tinkerllm.architectures import (
    MixtralConfig,
    build_mixtral,
    count_active_parameters,
)
from tinkerllm.experiments import count_parameters
from tinkerllm.nn import SparseMoE, TopKRouter
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core

VOCAB = 32


def test_topk_router_weights_counts_and_aux_loss():
    torch.manual_seed(0)
    router = TopKRouter(dim=32, num_experts=4, top_k=2)
    x = torch.randn(12, 32, requires_grad=True)
    weights, indices, aux_loss, counts = router(x)

    assert weights.shape == (12, 2)
    assert indices.shape == (12, 2)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(12))
    assert int(counts.sum().item()) == 12 * 2
    assert aux_loss.ndim == 0 and aux_loss.item() > 0

    aux_loss.backward()
    assert x.grad is not None and router.gate.weight.grad is not None

    with pytest.raises(ValueError):
        TopKRouter(dim=32, num_experts=0, top_k=1)
    with pytest.raises(ValueError):
        TopKRouter(dim=32, num_experts=4, top_k=5)


def test_sparse_moe_dispatches_only_selected_experts_and_backprops():
    torch.manual_seed(0)
    moe = SparseMoE(dim=32, num_experts=4, top_k=1, hidden_dim=64)

    # Force router to pick expert 0 for every token.
    with torch.no_grad():
        moe.router.gate.weight.zero_()
        moe.router.gate.weight[0].fill_(10.0)

    x = torch.ones(2, 5, 32, requires_grad=True)
    out = moe(x)
    assert out.shape == x.shape
    assert moe.last_expert_counts is not None
    assert moe.last_expert_counts.tolist() == [10, 0, 0, 0]
    assert moe.last_aux_loss is not None and torch.isfinite(moe.last_aux_loss)

    # Perturbing an unselected expert (expert 3) must not change output.
    with torch.no_grad():
        moe.experts[3].down.weight.add_(5.0)
        torch.testing.assert_close(out.detach(), moe(x.detach()))

    (out.sum() + moe.last_aux_loss).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert moe.experts[0].down.weight.grad is not None
    assert moe.experts[3].down.weight.grad is None


def test_mixtral_causality_overfit_checkpoint_and_active_params(tmp_path):
    assert "MixtralConfig" in list_registered_configs()
    cfg = MixtralConfig(
        vocab_size=VOCAB,
        dim=32,
        heads=4,
        kv_heads=2,
        depth=2,
        max_seq_len=16,
        num_experts=4,
        top_k=2,
        ffn_hidden_dim=64,
    )
    model = build_from_config(cfg)
    assert isinstance(model, LanguageModel)
    assert model.position_embedding is None

    total = count_parameters(model)
    active = count_active_parameters(model)
    assert active < total

    # Causality check.
    model.eval()
    tokens = torch.randint(0, VOCAB, (2, 12))
    original = model(tokens)
    future = tokens.clone()
    future[:, 8:] = torch.randint(0, VOCAB, (2, 4))
    torch.testing.assert_close(original[:, :8], model(future)[:, :8])

    # Overfit-one-batch smoke check.
    losses = train_steps(model, tokens, steps=40, lr=3e-3, seed=0, device="cpu")
    assert min(losses[1:]) < losses[0]

    # Checkpoint round-trip.
    model.eval()
    before = model(tokens)
    ckpt = tmp_path / "mixtral.pt"
    save_checkpoint(ckpt, model)
    restored = build_mixtral(
        vocab_size=VOCAB,
        dim=32,
        heads=4,
        kv_heads=2,
        depth=2,
        max_seq_len=16,
        num_experts=4,
        top_k=2,
        ffn_hidden_dim=64,
    )
    load_checkpoint(ckpt, restored)
    restored.eval()
    torch.testing.assert_close(before, restored(tokens))
