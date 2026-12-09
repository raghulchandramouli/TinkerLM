import torch
import torch.nn.functional as F
from torch import nn


def _init_module(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)


class LanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        blocks: list[nn.Module],
        max_seq_len: int,
        norm: nn.Module,
        tie_weights: bool = True,
        use_position_embedding: bool = True,
        embed_scale: float = 1.0,
        final_logit_softcap: float | None = None,
    ):
        super().__init__()
        if final_logit_softcap is not None and final_logit_softcap <= 0:
            raise ValueError(
                f"final_logit_softcap must be > 0 (got {final_logit_softcap})"
            )
        self.max_seq_len = max_seq_len
        self.embed_scale = embed_scale
        self.final_logit_softcap = final_logit_softcap
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.position_embedding = (
            nn.Embedding(max_seq_len, dim) if use_position_embedding else None
        )
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm
        self.head = nn.Linear(dim, vocab_size, bias=False)
        if tie_weights:
            self.head.weight = self.token_embedding.weight
        self.apply(_init_module)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, time = tokens.shape
        if time > self.max_seq_len:
            raise ValueError(f"sequence length {time} exceeds max_seq_len {self.max_seq_len}")
        x = self.token_embedding(tokens)
        if self.embed_scale != 1.0:
            x = x * self.embed_scale
        if self.position_embedding is not None:
            positions = torch.arange(time, device=tokens.device)
            x = x + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        if self.final_logit_softcap is not None:
            logits = self.final_logit_softcap * torch.tanh(logits / self.final_logit_softcap)
        return logits

    def loss(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.size(1) < 2:
            raise ValueError("need at least 2 tokens to compute next-token loss")
        logits = self(tokens[:, :-1])
        targets = tokens[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))