"""Mix a shared recurrent path and a direct skip path with a per-token gate."""

import torch
from torch import nn

from tinkerllm import LanguageModel, Loop
from tinkerllm.nn import MultiHeadAttention, RMSNorm, SwiGLU
from tinkerllm.training import train_steps


class Feedback(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attend = MultiHeadAttention(dim, heads=2)
        self.update = SwiGLU(dim)
        self.norm = RMSNorm(dim)

    def forward(self, x, memory):
        context = self.attend(self.norm(x + memory))
        memory = 0.5 * (memory + context)
        return x + self.update(self.norm(memory)), memory


class Fork(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.refine = Loop(Feedback(dim), iterations=3)
        self.gate = nn.Linear(dim, 1)

    def forward(self, x):
        refined, memory = self.refine(x, state=torch.zeros_like(x))
        return torch.lerp(x, refined + memory, self.gate(x).sigmoid())


def build_custom_graph(vocab_size: int, dim: int = 32) -> LanguageModel:
    return LanguageModel(
        vocab_size, dim, [Fork(dim)], max_seq_len=32, norm=RMSNorm(dim)
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    tokens = torch.randint(0, 16, (2, 12))
    losses = train_steps(
        build_custom_graph(16), tokens, steps=20, lr=0.005, seed=0, device="cpu"
    )
    print(f"Feedback graph loss {losses[0]:.3f} -> {losses[-1]:.3f}")
