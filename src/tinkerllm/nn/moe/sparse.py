from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from tinkerllm.nn.ffn.swiglu import SwiGLU


class TopKRouter(nn.Module):
    """Top-k token router with Switch/Mixtral auxiliary load-balancing loss."""

    def __init__(self, dim: int, num_experts: int, top_k: int = 2):
        super().__init__()
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1 (got {num_experts})")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k must be in [1, {num_experts}] (got {top_k})")
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(dim, num_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route flattened tokens `(N, dim)` to top-k experts.

        Returns `(weights, indices, aux_loss, expert_counts)`:
        - `weights`: `(N, top_k)` renormalized routing weights summing to 1 per token
        - `indices`: `(N, top_k)` selected expert indices
        - `aux_loss`: scalar load-balancing loss (`num_experts * sum(f_i * P_i)`)
        - `expert_counts`: `(num_experts,)` token assignments per expert
        """
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_probs, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = (topk_probs / topk_probs.sum(dim=-1, keepdim=True)).to(x.dtype)

        one_hot = F.one_hot(indices, num_classes=self.num_experts).float()  # (N, top_k, E)
        expert_counts = one_hot.sum(dim=(0, 1)).to(torch.long)
        tokens_fraction = one_hot.sum(dim=1).mean(dim=0) / self.top_k
        mean_prob = probs.mean(dim=0)
        aux_loss = self.num_experts * (tokens_fraction * mean_prob).sum()
        return weights, indices, aux_loss, expert_counts


class SparseMoE(nn.Module):
    """Sparse Mixture-of-Experts FFN layer with optional always-active shared experts."""

    def __init__(
        self,
        dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        expert_factory: Callable[[], nn.Module] | None = None,
        hidden_dim: int | None = None,
        num_shared_experts: int = 0,
        shared_hidden_dim: int | None = None,
    ):
        super().__init__()
        if num_shared_experts < 0:
            raise ValueError(f"num_shared_experts must be >= 0 (got {num_shared_experts})")
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_shared_experts = num_shared_experts
        self.router = TopKRouter(dim=dim, num_experts=num_experts, top_k=top_k)
        factory = (
            (lambda: SwiGLU(dim=dim, hidden_dim=hidden_dim, bias=False))
            if expert_factory is None
            else expert_factory
        )
        shared_factory = (
            (
                lambda: SwiGLU(
                    dim=dim,
                    hidden_dim=hidden_dim if shared_hidden_dim is None else shared_hidden_dim,
                    bias=False,
                )
            )
            if expert_factory is None
            else expert_factory
        )
        self.experts = nn.ModuleList([factory() for _ in range(num_experts)])
        self.shared_experts = nn.ModuleList(
            [shared_factory() for _ in range(num_shared_experts)]
        )
        self.last_aux_loss: torch.Tensor | None = None
        self.last_expert_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, dim = x.shape
        flat_x = x.reshape(-1, dim)
        weights, indices, aux_loss, expert_counts = self.router(flat_x)
        self.last_aux_loss = aux_loss
        self.last_expert_counts = expert_counts

        out = torch.zeros_like(flat_x)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(indices == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat_x[token_idx])
            gate_w = weights[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, expert_out * gate_w)

        routed = out.view(batch, time, dim)
        if self.shared_experts:
            shared = sum(expert(x) for expert in self.shared_experts)
            return routed + shared
        return routed
