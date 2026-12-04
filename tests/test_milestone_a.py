import pytest
import torch

from tinkerllm.architectures.gpt2 import build_gpt2
from tinkerllm.nn.attention.mha import MultiHeadAttention
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core

VOCAB = 32


def _model() -> torch.nn.Module:
    return build_gpt2(vocab_size=VOCAB, dim=64, heads=4, depth=2, max_seq_len=32)


def test_attention_does_not_see_the_future():
    torch.manual_seed(0)
    attention = MultiHeadAttention(dim=32, heads=4)
    attention.eval()
    hidden = torch.randn(2, 8, 32)
    original = attention(hidden)
    assert torch.isfinite(original).all()

    future = hidden.clone()
    future[:, 5:] = torch.randn(2, 3, 32)
    torch.testing.assert_close(original[:, :5], attention(future)[:, :5])

    present = hidden.clone()
    present[:, 0] = present[:, 0] + 1
    assert not torch.allclose(original[:, 0], attention(present)[:, 0])


def test_model_logits_are_causal():
    torch.manual_seed(0)
    model = _model()
    model.eval()
    tokens = torch.randint(0, VOCAB, (2, 16))
    original = model(tokens)
    assert original.shape == (2, 16, VOCAB)
    assert torch.isfinite(original).all()

    future = tokens.clone()
    future[:, 10:] = torch.randint(0, VOCAB, (2, 6))
    torch.testing.assert_close(original[:, :10], model(future)[:, :10])

    present = tokens.clone()
    present[:, 0] = (present[:, 0] + 1) % VOCAB
    assert not torch.allclose(original[:, 0], model(present)[:, 0])


def test_overfit_one_batch():
    model = _model()
    batch = torch.randint(0, VOCAB, (4, 16))
    losses = train_steps(model, batch, steps=60, lr=3e-3, seed=0, device="cpu")
    assert min(losses[1:]) < losses[0]


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = _model()
    model.eval()
    tokens = torch.randint(0, VOCAB, (2, 16))
    before = model(tokens)

    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model)

    restored = _model()
    load_checkpoint(path, restored)
    restored.eval()
    torch.testing.assert_close(before, restored(tokens))


def test_blocks_do_not_share_parameters():
    model = _model()
    first, second = model.blocks
    assert first.mixer.qkv.weight.data_ptr() != second.mixer.qkv.weight.data_ptr()
    assert first.norm1.weight.data_ptr() != first.norm2.weight.data_ptr()


def test_head_is_tied_to_token_embedding():
    model = _model()
    assert model.head.weight.data_ptr() == model.token_embedding.weight.data_ptr()


def test_rejects_impossible_shapes():
    with pytest.raises(ValueError):
        MultiHeadAttention(dim=30, heads=4)

    model = _model()
    too_long = torch.randint(0, VOCAB, (1, model.max_seq_len + 1))
    with pytest.raises(ValueError):
        model(too_long)
    with pytest.raises(ValueError):
        model.loss(torch.randint(0, VOCAB, (1, 1)))
    with pytest.raises(ValueError):
        build_gpt2(vocab_size=VOCAB, depth=0)
