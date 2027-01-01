"""Read-only inference loaders for trained Tabular Q-Learning and DQN agents."""

from __future__ import annotations

from pathlib import Path

from app.ml.rl.dqn import DQNAgent
from app.ml.rl.tabular_q import TabularQLearningAgent


def load_tabular_q_ai(
    checkpoint_path: str | Path,
    *,
    name: str = "Tabular Q-Learning AI",
) -> TabularQLearningAgent:
    """Load a saved Tabular Q-Learning baseline agent for inference/evaluation."""
    agent, _ = TabularQLearningAgent.load(checkpoint_path, name=name)
    return agent


def load_dqn_ai(
    checkpoint_dir: str | Path,
    *,
    checkpoint_name: str = "dqn",
    name: str = "DQN AI",
) -> DQNAgent:
    """Load a saved Deep Q-Network (DQN) agent for inference/evaluation."""
    agent, _ = DQNAgent.load(checkpoint_dir, checkpoint_name=checkpoint_name, name=name)
    return agent
