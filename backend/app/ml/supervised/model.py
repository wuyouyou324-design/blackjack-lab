"""PyTorch supervised neural network architectures with strict action masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from app.ml.state_encoder import FEATURE_DIM
from app.ml.types import NUM_ACTIONS

SupervisedTaskMode = Literal["dual", "ev_regression", "classification"]
ILLEGAL_ACTION_LOGIT: float = -1e9


@dataclass(frozen=True, slots=True)
class SupervisedModelConfig:
    """Architecture configuration for `BlackjackSupervisedNet`."""

    input_dim: int = FEATURE_DIM
    hidden_dims: tuple[int, ...] = (128, 128)
    num_actions: int = NUM_ACTIONS
    dropout: float = 0.05
    task_mode: SupervisedTaskMode = "dual"

    def __post_init__(self) -> None:
        if self.input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {self.input_dim}.")
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must contain positive integers, got {self.hidden_dims}.")
        if self.num_actions < 2:
            raise ValueError(f"num_actions must be >= 2, got {self.num_actions}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")

    def to_dict(self) -> dict[str, object]:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "num_actions": self.num_actions,
            "dropout": self.dropout,
            "task_mode": self.task_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SupervisedModelConfig:
        raw_hidden = data.get("hidden_dims", [128, 128])
        hidden_dims = tuple(int(h) for h in raw_hidden)  # type: ignore[union-attr]
        return cls(
            input_dim=int(data["input_dim"]),  # type: ignore[arg-type]
            hidden_dims=hidden_dims,
            num_actions=int(data.get("num_actions", NUM_ACTIONS)),  # type: ignore[arg-type]
            dropout=float(data.get("dropout", 0.05)),  # type: ignore[arg-type]
            task_mode=str(data.get("task_mode", "dual")),  # type: ignore[arg-type]
        )


def mask_action_scores(scores: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Replace scores for illegal actions with `-1e9` so argmax/softmax ignores them."""
    mask_bool = action_mask.to(dtype=torch.bool, device=scores.device)
    return scores.masked_fill(~mask_bool, ILLEGAL_ACTION_LOGIT)


class BlackjackSupervisedNet(nn.Module):
    """MLP predicting action EV values and/or optimal action logits under legal-action masking."""

    def __init__(self, config: SupervisedModelConfig | None = None) -> None:
        super().__init__()
        self.config: SupervisedModelConfig = config if config is not None else SupervisedModelConfig()

        layers: list[nn.Module] = []
        in_features = self.config.input_dim
        for width in self.config.hidden_dims:
            layers.append(nn.Linear(in_features, width))
            layers.append(nn.LayerNorm(width))
            layers.append(nn.ReLU())
            if self.config.dropout > 0.0:
                layers.append(nn.Dropout(self.config.dropout))
            in_features = width
        self.trunk = nn.Sequential(*layers)

        self.ev_head = nn.Linear(in_features, self.config.num_actions)
        self.policy_head = nn.Linear(in_features, self.config.num_actions)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(predicted_evs, policy_logits)` each shaped `(batch, num_actions)`."""
        h = self.trunk(x)
        return self.ev_head(h), self.policy_head(h)

    def select_action_indices(
        self,
        features: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(best_indices, masked_scores, predicted_evs)` respecting `action_mask`."""
        pred_evs, policy_logits = self.forward(features)
        if self.config.task_mode == "ev_regression":
            masked_scores = mask_action_scores(pred_evs, action_mask)
        else:
            masked_scores = mask_action_scores(policy_logits, action_mask)
        best_indices = torch.argmax(masked_scores, dim=-1)
        return best_indices, masked_scores, pred_evs
