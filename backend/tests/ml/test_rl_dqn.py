"""Tests for Deep Q-Network (`app.ml.rl.dqn`) and `ReplayBuffer`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from app.ml.env import BlackjackEnv
from app.ml.rl import (
    DQNConfig,
    DQNAgent,
    MODEL_FAMILY_DQN,
    ReplayBuffer,
    load_dqn_ai,
    train_dqn,
)
from app.ml.state_encoder import FEATURE_DIM
from app.ml.types import EnvConfig


def test_replay_buffer_ring_wraparound_and_masks() -> None:
    buf = ReplayBuffer(capacity=4, state_dim=FEATURE_DIM, num_actions=4, seed=7)
    for i in range(6):
        s = np.full((FEATURE_DIM,), float(i), dtype=np.float32)
        ns = np.full((FEATURE_DIM,), float(i + 1), dtype=np.float32)
        mask = (True, True, (i % 2 == 0), False)
        buf.push(state=s, action=i % 2, reward=float(i), next_state=ns, next_action_mask=mask, done=(i == 5))

    assert len(buf) == 4
    batch = buf.sample(4)
    assert batch.states.shape == (4, FEATURE_DIM)
    assert batch.next_action_masks.shape == (4, 4)
    assert batch.next_action_masks.dtype == np.bool_
    assert np.all(batch.rewards >= 2.0)


def test_dqn_dual_action_masking_and_target_sync() -> None:
    cfg = DQNConfig(
        input_dim=FEATURE_DIM,
        hidden_dims=(32, 32),
        batch_size=8,
        min_replay_size=8,
        replay_capacity=64,
        target_update_freq=2,
        seed=123,
    )
    agent = DQNAgent(cfg)
    assert agent.model_family == MODEL_FAMILY_DQN

    # Poison illegal actions (indices 2 & 3) in both online and target nets
    with torch.no_grad():
        agent.online_net.net[-1].bias.copy_(torch.tensor([0.0, 1.0, 500.0, 999.0]))
        agent.target_net.net[-1].bias.copy_(torch.tensor([0.0, 0.5, 500.0, 999.0]))

    env = BlackjackEnv(EnvConfig(num_decks=6), seed=19)
    obs, _ = env.reset(options={"skip_immediate_terminal": True})
    while obs.action_mask[2] or obs.action_mask[3]:
        obs, _, term, trunc, _ = env.step(obs.legal_actions[0])
        if term or trunc:
            obs, _ = env.reset(options={"skip_immediate_terminal": True})

    chosen, exploratory, _, _ = agent.select_action(obs, explore=False)
    assert not exploratory
    assert chosen in obs.legal_actions

    # Push transitions where next state masks out indices 2 & 3; target loss must stay small/finite
    for _ in range(12):
        agent.store_transition(
            state=tuple([0.1] * FEATURE_DIM),
            action=1,
            reward=0.0,
            next_state=tuple([0.2] * FEATURE_DIM),
            next_action_mask=(True, True, False, False),
            done=False,
        )
    loss1 = agent.train_step()
    assert loss1 is not None and np.isfinite(loss1) and loss1 < 50.0

    # Sync count starts at 1 (init). After 2nd grad step, target sync fires!
    initial_syncs = agent.target_sync_count
    loss2 = agent.train_step()
    assert loss2 is not None and np.isfinite(loss2)
    assert agent.target_sync_count == initial_syncs + 1
    env.close()


@pytest.mark.parametrize("use_double_dqn", [False, True])
def test_dqn_train_and_checkpoint_roundtrip(tmp_path: Path, use_double_dqn: bool) -> None:
    env_cfg = EnvConfig(num_decks=6)
    dqn_cfg = DQNConfig(
        hidden_dims=(32, 32),
        batch_size=16,
        min_replay_size=32,
        replay_capacity=500,
        target_update_freq=20,
        eps_decay_steps=100,
        use_double_dqn=use_double_dqn,
        seed=505,
    )
    res = train_dqn(
        env_config=env_cfg,
        dqn_config=dqn_cfg,
        episodes=80,
        seed=505,
        log_interval=40,
        eval_episodes=60,
    )
    assert res.grad_steps > 0
    assert res.target_sync_count >= 2
    assert res.eval_summary is not None
    assert res.eval_summary.illegal_action_count == 0

    ckpt_dir = tmp_path / f"dqn_{use_double_dqn}"
    paths = res.agent.save(ckpt_dir, checkpoint_name="dqn", env_config=env_cfg)
    assert Path(paths["online_weights"]).exists()
    assert Path(paths["target_weights"]).exists()
    assert Path(paths["metadata"]).exists()

    loaded, meta = DQNAgent.load(ckpt_dir, checkpoint_name="dqn")
    assert meta["model_family"] == MODEL_FAMILY_DQN
    helper = load_dqn_ai(ckpt_dir, checkpoint_name="dqn")

    env = BlackjackEnv(env_cfg, seed=7)
    obs, _ = env.reset(options={"skip_immediate_terminal": True})
    d_orig = res.agent.decide(obs)
    d_loaded = loaded.decide(obs)
    d_helper = helper.decide(obs)
    assert d_orig.chosen_action == d_loaded.chosen_action == d_helper.chosen_action
    assert d_orig.q_values == pytest.approx(d_loaded.q_values, abs=1e-6)
    env.close()
