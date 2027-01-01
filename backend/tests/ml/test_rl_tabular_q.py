"""Tests for Tabular Q-Learning (`app.ml.rl.tabular_q`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.engine.enums import PlayerAction
from app.ml.env import BlackjackEnv
from app.ml.rl import (
    MODEL_FAMILY_TABULAR_RL,
    TabularQConfig,
    TabularQLearningAgent,
    load_tabular_q_ai,
    train_tabular_q,
)
from app.ml.types import EnvConfig


def test_tabular_q_td_update_respects_action_mask() -> None:
    cfg = TabularQConfig(alpha=0.5, gamma=0.9, use_visit_decay_alpha=False, min_alpha=0.05)
    agent = TabularQLearningAgent(cfg)
    # Next state has huge illegal Q on DOUBLE/SPLIT, modest legal Q on STAND
    agent.q_table["s_next"] = [0.1, 0.4, 100.0, 200.0]
    td_err = agent.update(
        state_key="s_cur",
        action=PlayerAction.HIT,
        reward=0.2,
        next_state_key="s_next",
        next_action_mask=(True, True, False, False),
        done=False,
    )
    # target = 0.2 + 0.9 * 0.4 = 0.56
    assert td_err == pytest.approx(0.56, abs=1e-9)
    assert agent.q_table["s_cur"][0] == pytest.approx(0.28, abs=1e-9)

    # Terminal update ignores next state entirely
    td_term = agent.update(
        state_key="s_cur",
        action=PlayerAction.STAND,
        reward=-1.0,
        next_state_key="s_next",
        next_action_mask=(True, True, True, True),
        done=True,
    )
    assert td_term == pytest.approx(-1.0, abs=1e-9)
    assert agent.q_table["s_cur"][1] == pytest.approx(-0.5, abs=1e-9)


def test_tabular_q_train_save_load_roundtrip(tmp_path: Path) -> None:
    env_cfg = EnvConfig(num_decks=6)
    q_cfg = TabularQConfig(eps_decay_episodes=150)
    result = train_tabular_q(
        env_config=env_cfg,
        q_config=q_cfg,
        episodes=200,
        seed=2026,
        log_interval=100,
        eval_episodes=100,
    )
    assert result.agent.model_family == MODEL_FAMILY_TABULAR_RL
    assert result.num_states_visited > 20
    assert result.eval_summary is not None
    assert result.eval_summary.illegal_action_count == 0

    ckpt = tmp_path / "tab_q.json"
    result.agent.save(ckpt, env_config=env_cfg)
    loaded_agent, meta = TabularQLearningAgent.load(ckpt)
    assert meta["model_family"] == MODEL_FAMILY_TABULAR_RL
    assert len(meta["tabular_limitations"]) >= 3
    assert set(loaded_agent.q_table.keys()) == set(result.agent.q_table.keys())
    for k, vals in result.agent.q_table.items():
        assert loaded_agent.q_table[k] == pytest.approx(vals, abs=1e-7)

    helper_agent = load_tabular_q_ai(ckpt)
    env = BlackjackEnv(env_cfg, seed=5)
    obs, _ = env.reset(options={"skip_immediate_terminal": True})
    d1 = result.agent.decide(obs)
    d2 = helper_agent.decide(obs)
    assert d1.chosen_action == d2.chosen_action
    assert d1.chosen_action in obs.legal_actions
    env.close()
