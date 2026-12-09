import pytest
import torch

from tinkerllm import LanguageModel, build_from_config, list_registered_configs
from tinkerllm.architectures import MistralConfig, build_llama, build_mistral
from tinkerllm.experiments import compare_models, count_parameters
from tinkerllm.nn import GroupedQueryAttention, RotaryEmbedding, SlidingWindowAttention
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core

VOCAB = 32


def test_sliding_window_blocks_future_and_outside_window():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=8)
    attn = SlidingWindowAttention(dim=32, heads=4, kv_heads=2, window_size=3, rope=rope)
    attn.eval()

    x = torch.randn(2, 10, 32)
    out = attn(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()

    # Future positions must not affect earlier positions.
    future = x.clone()
    future[:, 6:] = torch.randn(2, 4, 32)
    torch.testing.assert_close(out[:, :6], attn(future)[:, :6])

    # For position 7 with window_size=3, receptive field is {5, 6, 7}; positions 0..4 are outside.
    far_past = x.clone()
    far_past[:, :5] = torch.randn(2, 5, 32)
    torch.testing.assert_close(out[:, 7:], attn(far_past)[:, 7:])

    # Position 5 is inside the window for position 7, so perturbing it must change output[:, 7].
    in_window = x.clone()
    in_window[:, 5] = in_window[:, 5] + 2.0
    assert not torch.allclose(out[:, 7], attn(in_window)[:, 7])


def test_sliding_window_matches_full_attention_when_window_covers_seq():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=8)
    full = GroupedQueryAttention(dim=32, heads=4, kv_heads=2, rope=rope)
    swa = SlidingWindowAttention(dim=32, heads=4, kv_heads=2, window_size=12, rope=rope)
    swa.load_state_dict(full.state_dict())

    x = torch.randn(2, 10, 32)
    torch.testing.assert_close(swa(x), full(x))


def test_sliding_window_rejects_invalid_window_size():
    with pytest.raises(ValueError, match="window_size"):
        SlidingWindowAttention(dim=32, heads=4, window_size=0)
    with pytest.raises(ValueError, match="window_size"):
        GroupedQueryAttention(dim=32, heads=4, window_size=-2)


def test_mistral_composition_overfit_and_checkpoint(tmp_path):
    assert "MistralConfig" in list_registered_configs()
    cfg = MistralConfig(
        vocab_size=VOCAB,
        dim=64,
        heads=4,
        kv_heads=2,
        depth=2,
        max_seq_len=32,
        window_size=8,
    )
    model = build_from_config(cfg)
    assert isinstance(model, LanguageModel)
    assert model.position_embedding is None

    torch.manual_seed(0)
    batch = torch.randint(0, VOCAB, (4, 16))
    losses = train_steps(model, batch, steps=45, lr=3e-3, seed=0, device="cpu")
    assert min(losses[1:]) < losses[0]

    model.eval()
    before = model(batch)
    ckpt = tmp_path / "mistral.pt"
    save_checkpoint(ckpt, model)

    restored = build_from_config(cfg)
    load_checkpoint(ckpt, restored)
    restored.eval()
    torch.testing.assert_close(before, restored(batch))


def test_mistral_vs_llama_ablation_is_parameter_matched():
    torch.manual_seed(0)
    batch = torch.randint(0, VOCAB, (4, 16))
    llama = build_llama(vocab_size=VOCAB, dim=32, heads=4, kv_heads=2, depth=2, max_seq_len=16)
    mistral = build_mistral(
        vocab_size=VOCAB,
        dim=32,
        heads=4,
        kv_heads=2,
        depth=2,
        max_seq_len=16,
        window_size=6,
    )
    assert count_parameters(llama) == count_parameters(mistral)

    results = compare_models(
        {"llama": llama, "mistral": mistral},
        batch=batch,
        steps=15,
        lr=3e-3,
        seed=0,
        budget_type="parameter+token-matched",
        device="cpu",
    )
    assert len(results) == 2
    assert all(r.min_loss < r.initial_loss for r in results)
