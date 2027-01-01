"""Reinforcement Learning package cleanly separating Tabular Q-Learning and DQN (Phase 4)."""

from app.ml.rl.agents import load_dqn_ai, load_tabular_q_ai
from app.ml.rl.dqn import DQN_CHECKPOINT_VERSION, DQNAgent, DQNConfig, QNetwork
from app.ml.rl.replay_buffer import ReplayBatch, ReplayBuffer
from app.ml.rl.tabular_q import (
    TABULAR_Q_CHECKPOINT_VERSION,
    TabularQConfig,
    TabularQLearningAgent,
)
from app.ml.rl.trainer import (
    DQNTrainResult,
    TabularQTrainResult,
    evaluate_rl_agent,
    train_dqn,
    train_tabular_q,
)
from app.ml.rl.types import (
    MODEL_FAMILY_DQN,
    MODEL_FAMILY_TABULAR_RL,
    RLDecision,
    RLEvalSummary,
    RLModelFamily,
)

__all__ = [
    "DQNAgent",
    "DQNConfig",
    "DQNTrainResult",
    "DQN_CHECKPOINT_VERSION",
    "MODEL_FAMILY_DQN",
    "MODEL_FAMILY_TABULAR_RL",
    "QNetwork",
    "RLDecision",
    "RLEvalSummary",
    "RLModelFamily",
    "ReplayBatch",
    "ReplayBuffer",
    "TABULAR_Q_CHECKPOINT_VERSION",
    "TabularQConfig",
    "TabularQLearningAgent",
    "TabularQTrainResult",
    "evaluate_rl_agent",
    "load_dqn_ai",
    "load_tabular_q_ai",
    "train_dqn",
    "train_tabular_q",
]
