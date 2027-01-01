"""Inference adapter wrapping a trained `BlackjackSupervisedNet` checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Literal

import torch

from app.engine.enums import PlayerAction
from app.ml.state_encoder import StateEncoder
from app.ml.supervised.model import BlackjackSupervisedNet
from app.ml.supervised.trainer import MODEL_FAMILY_SUPERVISED, load_supervised_checkpoint
from app.ml.types import ACTION_ORDER, EnvObservation, INDEX_TO_ACTION


@dataclass(frozen=True, slots=True)
class SupervisedDecision:
    """Decision record emitted by `SupervisedNeuralAI` (strictly model prediction, not math EV)."""

    model_name: str
    model_family: Literal["supervised_nn"]
    model_version: str
    chosen_action: PlayerAction
    legal_actions: tuple[PlayerAction, ...]
    predicted_evs: dict[str, float]
    latency_ms: float
    is_approximate: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "chosen_action": self.chosen_action.value,
            "legal_actions": [a.value for a in self.legal_actions],
            "predicted_evs": {k: round(v, 6) for k, v in self.predicted_evs.items()},
            "latency_ms": round(self.latency_ms, 4),
            "is_approximate": self.is_approximate,
        }


class SupervisedNeuralAI:
    """Action-masked inference agent backed by a supervised neural network."""

    model_family: Literal["supervised_nn"] = MODEL_FAMILY_SUPERVISED

    def __init__(
        self,
        model: BlackjackSupervisedNet,
        *,
        metadata: dict[str, object] | None = None,
        encoder: StateEncoder | None = None,
        name: str = "Supervised Neural AI",
    ) -> None:
        self.model = model
        self.model.eval()
        self.metadata: dict[str, object] = dict(metadata) if metadata is not None else {}
        self.encoder: StateEncoder = encoder if encoder is not None else StateEncoder()
        self.name: str = name
        self.model_version: str = str(self.metadata.get("model_version", "sup_mlp_v1.0"))

    @classmethod
    def from_checkpoint(
        cls,
        weights_path: str | Path,
        metadata_path: str | Path | None = None,
        *,
        name: str = "Supervised Neural AI",
    ) -> SupervisedNeuralAI:
        model, meta = load_supervised_checkpoint(weights_path, metadata_path)
        return cls(model, metadata=meta, name=name)

    @torch.no_grad()
    def decide(self, obs: EnvObservation) -> SupervisedDecision:
        """Predict optimal legal action strictly from public `EnvObservation`."""
        if not obs.legal_actions:
            raise ValueError("No legal actions available for SupervisedNeuralAI decision.")

        t0 = time.perf_counter()
        feats = self.encoder.encode_features(obs)
        x = torch.tensor([feats], dtype=torch.float32)
        mask = torch.tensor([obs.action_mask], dtype=torch.bool)
        best_idx_t, _, pred_evs_t = self.model.select_action_indices(x, mask)
        best_idx = int(best_idx_t.item())
        chosen = INDEX_TO_ACTION[best_idx]
        if chosen not in obs.legal_actions:
            raise RuntimeError(
                f"Action masking invariant violated: chose '{chosen.value}' outside {obs.legal_actions}."
            )
        ev_vals = pred_evs_t[0].tolist()
        predicted_evs = {
            ACTION_ORDER[i].value: float(ev_vals[i])
            for i in range(len(ACTION_ORDER))
            if obs.action_mask[i]
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SupervisedDecision(
            model_name=self.name,
            model_family=self.model_family,
            model_version=self.model_version,
            chosen_action=chosen,
            legal_actions=obs.legal_actions,
            predicted_evs=predicted_evs,
            latency_ms=latency_ms,
        )
