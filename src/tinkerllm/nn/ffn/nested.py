import torch
import torch.nn.functional as F
from torch import nn


class NestedFFN(nn.Module):
    """GELU feed-forward network with an elastic intermediate width."""

    def __init__(self, dim: int, hidden_dim: int, bias: bool = True):
        super().__init__()
        if dim < 1 or hidden_dim < 1:
            raise ValueError("dim and hidden_dim must be positive")
        self.up = nn.Linear(dim, hidden_dim, bias=bias)
        self.down = nn.Linear(hidden_dim, dim, bias=bias)

    def width(self, granularity: float) -> int:
        """Round the width ratio to the nearest neuron, with a minimum of one."""
        if not 0 < granularity <= 1:
            raise ValueError("granularity must be in (0, 1]")
        return max(1, round(self.up.out_features * granularity))

    def forward(self, x: torch.Tensor, granularity: float = 1.0) -> torch.Tensor:
        width = self.width(granularity)
        up_bias = self.up.bias[:width] if self.up.bias is not None else None
        hidden = F.linear(x, self.up.weight[:width], up_bias)
        return F.linear(
            F.gelu(hidden, approximate="tanh"),
            self.down.weight[:, :width],
            self.down.bias,
        )

    def extract(self, granularity: float) -> "NestedFFN":
        """Copy the active prefix into projections with a smaller allocated width."""
        width = self.width(granularity)
        with torch.device("meta"):
            extracted = NestedFFN(
                self.up.in_features, width, bias=self.up.bias is not None
            )

        parameters = self.state_dict()
        parameters["up.weight"] = parameters["up.weight"][:width]
        parameters["down.weight"] = parameters["down.weight"][:, :width]
        if self.up.bias is not None:
            parameters["up.bias"] = parameters["up.bias"][:width]
        extracted.load_state_dict(
            {name: value.clone() for name, value in parameters.items()}, assign=True
        )
        for source, target in zip(self.parameters(), extracted.parameters()):
            target.requires_grad_(source.requires_grad)
        return extracted.train(self.training)
