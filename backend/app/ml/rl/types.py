"""Shared types for Phase 4 Reinforcement Learning modules (Tabular Q vs DQN)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.engine.enums import PlayerAction

RLModelFamily = Literal["tabular_rl", "deep_rl"]
MODEL_FAMILY_TABULAR_RL: Literal["tabular_rl"] = "tabular_rl"
MODEL_FAMILY_DQN: Literal["deep_rl"] = "deep_rl"


@dataclass(frozen=True, slots=True)
class RLDecision:
    """Decision record emitted by either Tabular Q-Learning or DQN (distinct `model_family`)."""

    model_name: str
    model_family: RLModelFamily
    model_version: str
    chosen_action: PlayerAction
    legal_actions: tuple[PlayerAction, ...]
    q_values: dict[str, float]
    epsilon_used: float
    was_exploratory: bool
    latency_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "chosen_action": self.chosen_action.value,
            "legal_actions": [a.value for a in self.legal_actions],
            "q_values": {k: round(v, 6) for k, v in self.q_values.items()},
            "epsilon_used": round(self.epsilon_used, 6),
            "was_exploratory": self.was_exploratory,
            "latency_ms": round(self.latency_ms, 4),
        }


@dataclass(frozen=True, slots=True)
class RLEvalSummary:
    """Deterministic greedy evaluation summary executed on a held-out evaluation seed."""

    num_episodes: int
    eval_seed: int
    avg_reward_units: float
    std_dev_units: float
    std_error_units: float
    ci_95_low_units: float
    ci_95_high_units: float
    win_rate: float
    loss_rate: float
    push_rate: float
    bust_rate: float
    total_hands: int
    avg_inference_latency_ms: float
    illegal_action_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "num_episodes": self.num_episodes,
            "eval_seed": self.eval_seed,
            "avg_reward_units": round(self.avg_reward_units, 6),
            "std_dev_units": round(self.std_dev_units, 6),
            "std_error_units": round(self.std_error_units, 6),
            "ci_95_low_units": round(self.ci_95_low_units, 6),
            "ci_95_high_units": round(self.ci_95_high_units, 6),
            "win_rate": round(self.win_rate, 6),
            "loss_rate": round(self.loss_rate, 6),
            "push_rate": round(self.push_rate, 6),
            "bust_rate": round(self.bust_rate, 6),
            "total_hands": self.total_hands,
            "avg_inference_latency_ms": round(self.avg_inference_latency_ms, 4),
            "illegal_action_count": self.illegal_action_count,
        }
