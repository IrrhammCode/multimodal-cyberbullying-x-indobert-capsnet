"""Capsule Network building blocks with dynamic routing by agreement."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    DEFAULT_DROPOUT,
    DIGIT_CAPSULE_DIM,
    NUM_DIGIT_CAPSULES,
    NUM_PRIMARY_CAPSULES,
    PRIMARY_CAPSULE_DIM,
    ROUTING_ITERATIONS,
)


def squash(tensor: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Apply the non-linear squashing activation (Sabour et al., NeurIPS 2017).

    Compresses vector magnitudes to [0, 1) while preserving orientation.
    """
    squared_norm = (tensor**2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1.0 + squared_norm)
    return scale * tensor / (torch.sqrt(squared_norm) + eps)


class CapsNetBlock(nn.Module):
    """Capsule Network block with iterative dynamic routing by agreement."""

    def __init__(
        self,
        in_features: int = 512,
        num_primary_caps: int = NUM_PRIMARY_CAPSULES,
        primary_dim: int = PRIMARY_CAPSULE_DIM,
        num_digit_caps: int = NUM_DIGIT_CAPSULES,
        digit_dim: int = DIGIT_CAPSULE_DIM,
        num_routing: int = ROUTING_ITERATIONS,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        self.num_primary_caps = num_primary_caps
        self.primary_dim = primary_dim
        self.num_digit_caps = num_digit_caps
        self.digit_dim = digit_dim
        self.num_routing = num_routing
        self.output_dim = num_digit_caps * digit_dim

        self.primary_fc = nn.Linear(in_features, num_primary_caps * primary_dim)
        self.primary_norm = nn.LayerNorm(primary_dim)
        self.primary_drop = nn.Dropout(dropout)
        self.W = nn.Parameter(
            torch.randn(1, num_primary_caps, num_digit_caps, digit_dim, primary_dim) * 0.01
        )

    def forward(
        self,
        x: torch.Tensor,
        return_capsules: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        u = self.primary_fc(x).view(batch_size, self.num_primary_caps, self.primary_dim)
        u = self.primary_drop(squash(self.primary_norm(u), dim=-1))

        # u_hat shape: (batch, num_primary_caps, num_digit_caps, digit_dim)
        u_hat = torch.matmul(self.W, u.unsqueeze(2).unsqueeze(4)).squeeze(4)
        u_hat_detached = u_hat.detach()

        logits_b = torch.zeros(
            batch_size,
            self.num_primary_caps,
            self.num_digit_caps,
            device=x.device,
            dtype=x.dtype,
        )
        v = torch.zeros(
            batch_size,
            self.num_digit_caps,
            self.digit_dim,
            device=x.device,
            dtype=x.dtype,
        )

        for step in range(self.num_routing):
            coupling = F.softmax(logits_b, dim=2).unsqueeze(3)
            routed_input = u_hat if step == self.num_routing - 1 else u_hat_detached
            s = (coupling * routed_input).sum(dim=1)
            v = squash(s, dim=-1)
            if step < self.num_routing - 1:
                logits_b = logits_b + (u_hat_detached * v.unsqueeze(1)).sum(dim=3)

        v_flat = v.reshape(batch_size, -1)
        if return_capsules:
            norms = torch.norm(v, dim=-1)
            return v_flat, v, norms
        return v_flat


class CapsNetMarginLoss(nn.Module):
    """Margin loss for capsule length supervision (Sabour et al., NeurIPS 2017)."""

    def __init__(
        self,
        m_plus: float = 0.9,
        m_minus: float = 0.1,
        lambda_val: float = 0.5,
    ) -> None:
        super().__init__()
        self.m_plus = m_plus
        self.m_minus = m_minus
        self.lambda_val = lambda_val

    def forward(self, v_norms: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        num_classes = v_norms.size(-1)
        targets = F.one_hot(labels.long(), num_classes=num_classes).float()
        present_loss = F.relu(self.m_plus - v_norms) ** 2
        absent_loss = F.relu(v_norms - self.m_minus) ** 2
        loss = targets * present_loss + self.lambda_val * (1.0 - targets) * absent_loss
        return loss.sum(dim=-1).mean()
