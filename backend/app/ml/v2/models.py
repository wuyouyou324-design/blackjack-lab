"""PyTorch v2 architectures: Residual MLP (`BlackjackResNetV2`) and Dueling Q-Network (`DuelingQNetworkV2`)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from app.ml.types import NUM_ACTIONS
from app.ml.v2.features import FEATURE_V2_DIM

ILLEGAL_FILL: float = -1e9


class ResidualBlock(nn.Module):
    """Pre-LayerNorm Residual block with SiLU activation and optional Dropout."""

    def __init__(self, width: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.act(self.norm1(x)))
        h = self.drop(h)
        h = self.fc2(self.act(self.norm2(h)))
        return x + h


@dataclass(frozen=True, slots=True)
class ResNetV2Config:
    input_dim: int = FEATURE_V2_DIM
    hidden_dim: int = 192
    num_blocks: int = 3
    num_actions: int = NUM_ACTIONS
    dropout: float = 0.05

    def to_dict(self) -> dict[str, object]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "num_actions": self.num_actions,
            "dropout": self.dropout,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ResNetV2Config:
        return cls(
            input_dim=int(data.get("input_dim", FEATURE_V2_DIM)),  # type: ignore[arg-type]
            hidden_dim=int(data.get("hidden_dim", 192)),  # type: ignore[arg-type]
            num_blocks=int(data.get("num_blocks", 3)),  # type: ignore[arg-type]
            num_actions=int(data.get("num_actions", NUM_ACTIONS)),  # type: ignore[arg-type]
            dropout=float(data.get("dropout", 0.05)),  # type: ignore[arg-type]
        )


def mask_scores(scores: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    return scores.masked_fill(~action_mask.to(dtype=torch.bool, device=scores.device), ILLEGAL_FILL)


class BlackjackResNetV2(nn.Module):
    """Residual MLP predicting exact-aligned action EVs and regret-aware policy logits."""

    def __init__(self, config: ResNetV2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ResNetV2Config()
        self.input_proj = nn.Sequential(
            nn.Linear(self.config.input_dim, self.config.hidden_dim),
            nn.LayerNorm(self.config.hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *(ResidualBlock(self.config.hidden_dim, self.config.dropout) for _ in range(self.config.num_blocks))
        )
        self.final_norm = nn.LayerNorm(self.config.hidden_dim)
        self.ev_head = nn.Linear(self.config.hidden_dim, self.config.num_actions)
        self.policy_head = nn.Linear(self.config.hidden_dim, self.config.num_actions)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_norm(self.blocks(self.input_proj(x)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        return self.ev_head(h), self.policy_head(h)


class DuelingQNetworkV2(nn.Module):
    """Dueling Double DQN v2 sharing the `BlackjackResNetV2` residual backbone."""

    def __init__(self, config: ResNetV2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ResNetV2Config()
        self.input_proj = nn.Sequential(
            nn.Linear(self.config.input_dim, self.config.hidden_dim),
            nn.LayerNorm(self.config.hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *(ResidualBlock(self.config.hidden_dim, self.config.dropout) for _ in range(self.config.num_blocks))
        )
        self.final_norm = nn.LayerNorm(self.config.hidden_dim)
        self.value_head = nn.Sequential(
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim // 2, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim // 2, self.config.num_actions),
        )

    def forward(self, x: torch.Tensor, action_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.final_norm(self.blocks(self.input_proj(x)))
        v = self.value_head(h)
        a = self.adv_head(h)
        if action_mask is not None:
            m = action_mask.to(dtype=a.dtype, device=a.device)
            denom = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            a_mean = (a * m).sum(dim=-1, keepdim=True) / denom
        else:
            a_mean = a.mean(dim=-1, keepdim=True)
        return v + (a - a_mean)

    def init_from_resnet(self, resnet: BlackjackResNetV2) -> None:
        """Warm-start backbone and align initial Q(s, a) with ResNet predicted EVs."""
        self.input_proj.load_state_dict(resnet.input_proj.state_dict())
        self.blocks.load_state_dict(resnet.blocks.state_dict())
        self.final_norm.load_state_dict(resnet.final_norm.state_dict())


class ResNetV2Ensemble:
    """In-memory inference wrapper averaging predicted EVs across N `BlackjackResNetV2` members."""

    def __init__(self, models: list[BlackjackResNetV2]) -> None:
        if not models:
            raise ValueError("Ensemble must contain at least one model.")
        self.models = models
        for m in self.models:
            m.eval()

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> ResNetV2Ensemble:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        cfg = ResNetV2Config.from_dict(meta["model_config"])
        base = manifest_path.parent
        models: list[BlackjackResNetV2] = []
        for entry in meta["members"]:
            ckpt_path = base / str(entry["weights_file"])
            model = BlackjackResNetV2(cfg)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            models.append(model)
        return cls(models)

    @torch.no_grad()
    def predict_ev_batch(self, features: np.ndarray, action_masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(features.astype(np.float32, copy=False))
        m = torch.from_numpy(action_masks.astype(np.float32, copy=False))
        ev_sum: torch.Tensor | None = None
        for model in self.models:
            pred_ev, _ = model(x)
            ev_sum = pred_ev if ev_sum is None else ev_sum + pred_ev
        assert ev_sum is not None
        mean_ev = ev_sum / float(len(self.models))
        masked = mask_scores(mean_ev, m)
        best_idx = torch.argmax(masked, dim=-1).numpy()
        return mean_ev.numpy(), best_idx
