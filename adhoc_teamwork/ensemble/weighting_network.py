"""Maps a partner-trajectory embedding to a weight over each policy in the
ensemble (Section 4: "This representation will be passed to a weighting
network that outputs one weight for each policy in the ensemble").

Usage:
    net = WeightingNetwork(embed_dim=32, num_policies=10)
    weights = net(embedding)  # (B, 10), each row sums to 1
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WeightingNetwork(nn.Module):
    """A small network from the partner embedding to a softmax over sub-policies."""

    def __init__(self, embed_dim: int, num_policies: int, hidden_size: int = 32):
        super().__init__()
        self.num_policies = num_policies
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, num_policies),
        )

    def logits(self, embedding: torch.Tensor) -> torch.Tensor:
        """Unnormalized log-weights, shape (B, num_policies)."""
        return self.net(embedding)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """Returns softmax weights, shape (B, num_policies), summing to 1."""
        return torch.softmax(self.logits(embedding), dim=-1)


class ConstantWeighting(nn.Module):
    """One learned weight vector, the same in every state and with every partner.

    A drop-in replacement for :class:`WeightingNetwork` that ignores the embedding.
    Training it with the same estimator isolates what conditioning on the partner
    and state contributes. Starts at uniform weights.
    """

    def __init__(self, num_policies: int):
        super().__init__()
        self.num_policies = num_policies
        self.free_logits = nn.Parameter(torch.zeros(num_policies))

    def logits(self, embedding: torch.Tensor) -> torch.Tensor:
        """The same logits for every row of ``embedding``, shape (B, num_policies)."""
        return self.free_logits.unsqueeze(0).expand(embedding.shape[0], -1)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """Returns softmax weights, shape (B, num_policies), summing to 1."""
        return torch.softmax(self.logits(embedding), dim=-1)
