"""One-step, training-only next-hidden-state prediction.

The observed next token is an input to the predictor. This is an auxiliary
representation objective, not a way to generate future tokens at inference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class NextLatPredictor(nn.Module):
    """Predict a residual update to the current hidden state."""

    def __init__(self, hidden_size: int, mlp_hidden_size: int = 512) -> None:
        super().__init__()
        if hidden_size <= 0 or mlp_hidden_size <= 0:
            raise ValueError("NextLat dimensions must be positive")
        self.norm = nn.LayerNorm(2 * hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_size, mlp_hidden_size),
            nn.GELU(),
            nn.Linear(mlp_hidden_size, hidden_size),
        )
        # Begin at the persistence baseline: predict h[t+1] = h[t].
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, current_hidden: torch.Tensor, next_embedding: torch.Tensor) -> torch.Tensor:
        features = torch.cat((current_hidden, next_embedding.to(current_hidden.dtype)), dim=-1)
        return current_hidden + self.mlp(self.norm(features))


def nextlat_loss(
    predictor: NextLatPredictor,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    input_embeddings: nn.Module,
    special_token_ids: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return predictor loss, persistence loss, and valid transition count.

    No transition touching BOS/EOS/PAD is trained. The future hidden state and
    next-token embedding are stop-gradient targets/inputs; gradients flow from
    the predictor through the current hidden state into the language model.
    """
    if hidden_states.ndim != 3 or input_ids.shape != hidden_states.shape[:2]:
        raise ValueError("Expected hidden_states [B,T,H] aligned with input_ids [B,T]")
    if input_ids.size(1) < 2:
        zero = hidden_states.sum() * 0.0
        return zero, zero.detach(), hidden_states.new_zeros(())

    valid = torch.ones_like(input_ids[:, :-1], dtype=torch.bool)
    for token_id in set(special_token_ids):
        valid &= (input_ids[:, :-1] != token_id) & (input_ids[:, 1:] != token_id)
    count = valid.sum()

    current = hidden_states[:, :-1]
    target = hidden_states[:, 1:].detach()
    with torch.no_grad():
        next_embedding = input_embeddings(input_ids[:, 1:])
    predicted = predictor(current, next_embedding)
    per_transition = F.smooth_l1_loss(predicted.float(), target.float(), reduction="none").mean(dim=-1)
    persistence = F.smooth_l1_loss(current.detach().float(), target.float(), reduction="none").mean(dim=-1)
    weights = valid.float()
    loss = (per_transition * weights).sum() / count.clamp_min(1)
    persistence_loss = (persistence * weights).sum() / count.clamp_min(1)
    return loss, persistence_loss.detach(), count.detach()
