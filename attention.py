"""Self-attention over a complete history ending at the prediction time."""

import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    """Mix time steps within each example. Input and output are [batch, time, width]."""

    def __init__(self, width: int, heads: int = 1):
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads:
            raise ValueError("The positive model width must be divisible by the head count")
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, inputs: torch.Tensor, *, trace: dict | None = None) -> torch.Tensor:
        batch, steps, width = inputs.shape

        def split_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.reshape(batch, steps, self.heads, self.head_width).transpose(1, 2)

        q = split_heads(self.query(inputs))
        k = split_heads(self.key(inputs))
        v = split_heads(self.value(inputs))

        # Each query can use every key in this historical window, including itself.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)
        weights = torch.softmax(scores, dim=-1)
        contexts = weights @ v
        joined = contexts.transpose(1, 2).reshape(batch, steps, width)
        result = self.output(joined)

        if trace is not None:
            trace.update(query=q, key=k, value=v, scores=scores, weights=weights,
                         contexts=contexts, joined=joined, output=result)
        return result
