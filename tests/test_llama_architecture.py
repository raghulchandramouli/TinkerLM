from dataclasses import dataclass

import pytest
import torch
from torch import nn

from tinkerllm import (
    Block,
    LanguageModel,
    build_from_config,
    list_registered_configs,
    register,
)
from tinkerllm.architectures import LlamaConfig, build_gpt2, build_llama
from tinkerllm.experiments import (
    compare_models,
    count_parameters,
    format_comparison_table,
)
from tinkerllm.nn import RMSNorm, SwiGLU
from tinkerllm.training import load_checkpoint, save_checkpoint, train_steps

pytestmark = pytest.mark.core

VOCAB = 32


def _llama() -> LanguageModel:
    return build_llama(vocab_size=VOCAB, dim=64, heads=4, kv_heads=2, depth=2, max_seq_len=32)


def test_llama_has_no_absolute_position_embedding_and_is_causal():
    torch.manual_seed(0)
    model = _llama()
    model.eval()
    assert model.position_embedding is None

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


def test_llama_blocks_do_not_share_weights_and_overfit_one_batch():
    model = _llama()
    first, second = model.blocks
    assert first.mixer.q_proj.weight.data_ptr() != second.mixer.q_proj.weight.data_ptr()
    assert first.ffn.gate.weight.data_ptr() != second.ffn.gate.weight.data_ptr()

    batch = torch.randint(0, VOCAB, (4, 16))
    losses = train_steps(model, batch, steps=50, lr=3e-3, seed=0, device="cpu")
    assert min(losses[1:]) < losses[0]


def test_llama_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = _llama()
    model.eval()
    tokens = torch.randint(0, VOCAB, (2, 16))
    before = model(tokens)

    path = tmp_path / "llama.pt"
    save_checkpoint(path, model)

    restored = _llama()
    load_checkpoint(path, restored)
    restored.eval()
    torch.testing.assert_close(before, restored(tokens))


def test_dataclass_registry_and_direct_module_injection():
    assert "LlamaConfig" in list_registered_configs()
    cfg = LlamaConfig(vocab_size=VOCAB, dim=32, heads=4, kv_heads=2, depth=1, max_seq_len=16)
    model = build_from_config(cfg)
    assert isinstance(model, LanguageModel)

    @dataclass
    class CustomMixerConfig:
        dim: int = 32

    @register(CustomMixerConfig)
    class CustomMixer(nn.Module):
        def __init__(self, config: CustomMixerConfig):
            super().__init__()
            self.proj = nn.Linear(config.dim, config.dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    # Resolved from dataclass config.
    built_mixer = build_from_config(CustomMixerConfig(dim=32))
    assert isinstance(built_mixer, CustomMixer)

    # Direct nn.Module injection works without touching core.
    direct_mixer = CustomMixer(CustomMixerConfig(dim=32))
    assert build_from_config(direct_mixer) is direct_mixer
    custom_lm = LanguageModel(
        vocab_size=VOCAB,
        dim=32,
        blocks=[Block(mixer=direct_mixer, ffn=SwiGLU(32), norm=lambda: RMSNorm(32))],
        max_seq_len=16,
        norm=RMSNorm(32),
        use_position_embedding=False,
    )
    out = custom_lm(torch.randint(0, VOCAB, (2, 8)))
    assert out.shape == (2, 8, VOCAB)

    with pytest.raises(ValueError):
        register(CustomMixerConfig)(CustomMixer)
    with pytest.raises(TypeError):
        register(dict)

    @dataclass
    class UnregisteredConfig:
        dim: int = 8

    with pytest.raises(KeyError, match="unregistered config"):
        build_from_config(UnregisteredConfig())


def test_compare_models_gpt2_vs_llama():
    torch.manual_seed(0)
    batch = torch.randint(0, VOCAB, (4, 16))
    gpt2 = build_gpt2(vocab_size=VOCAB, dim=32, heads=4, depth=2, max_seq_len=16)
    llama = build_llama(vocab_size=VOCAB, dim=32, heads=4, kv_heads=2, depth=2, max_seq_len=16)

    assert count_parameters(gpt2) > 0
    assert count_parameters(llama) > 0

    results = compare_models(
        {"gpt2": gpt2, "llama": llama},
        batch=batch,
        steps=15,
        lr=3e-3,
        seed=0,
        budget_type="token-matched",
        device="cpu",
    )
    assert len(results) == 2
    for r in results:
        assert r.min_loss < r.initial_loss
        assert r.budget_type == "token-matched"

    table = format_comparison_table(results)
    assert "gpt2" in table and "llama" in table
