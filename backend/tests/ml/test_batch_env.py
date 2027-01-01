"""Tests for BatchBlackjackEnv lockstep execution, statistics, truncation, and CLI."""

from __future__ import annotations

import json
import math
import subprocess
import sys

from app.engine.enums import PlayerAction
from app.ml.batch_env import BatchBlackjackEnv
from app.ml.env import BlackjackEnv
from app.ml.types import EnvConfig
from app.research.ai_agents import create_ai_agent


def test_batch_env_single_slot_matches_single_blackjack_env() -> None:
    cfg = EnvConfig(num_decks=6, penetration=0.75)
    seed = 2026
    agent = create_ai_agent("basic_strategy")

    # Single BlackjackEnv run
    single_env = BlackjackEnv(cfg, seed=seed)
    single_rewards: list[float] = []
    try:
        for _ in range(40):
            obs, info = single_env.reset()
            ep_r = 0.0
            if info["terminated"]:
                ep_r = float(info["reward_breakdown"]["reward_units"])  # type: ignore[index]
            else:
                while True:
                    action = agent.decide(obs.to_ai_observation()).chosen_action
                    obs, r, term, trunc, _i = single_env.step(action)
                    ep_r += r
                    if term or trunc:
                        break
            single_rewards.append(ep_r)
    finally:
        single_env.close()

    # BatchBlackjackEnv(num_envs=1) run with same seed
    batch = BatchBlackjackEnv(num_envs=1, config=cfg, seed=seed)
    try:
        stats, summaries = batch.run_episodes(
            40,
            lambda obs: agent.decide(obs.to_ai_observation()).chosen_action,
            policy_name="basic_strategy",
        )
        assert stats.episodes_completed == 40
        assert stats.env_seeds == (seed,)
        batch_rewards = [s.reward_units for s in summaries]
        for sr, br in zip(single_rewards, batch_rewards):
            assert math.isclose(sr, br, abs_tol=1e-9)
    finally:
        batch.close()


def test_batch_env_independent_child_seeds_and_max_steps_truncation() -> None:
    cfg = EnvConfig(num_decks=2, max_steps_per_episode=1)
    batch = BatchBlackjackEnv(num_envs=4, config=cfg, seed=777)
    try:
        assert len(set(batch.env_seeds)) == 4
        stats, summaries = batch.run_episodes(
            24,
            lambda obs: PlayerAction.HIT if PlayerAction.HIT in obs.legal_actions else PlayerAction.STAND,
            policy_name="always_hit",
            max_steps_per_episode=1,
        )
        assert stats.episodes_completed == 24
        assert stats.terminated_episodes + stats.truncated_episodes == 24
        assert stats.truncated_episodes > 0
        assert all(s.steps <= 1 for s in summaries)
    finally:
        batch.close()


def test_batch_env_lockstep_reset_and_step() -> None:
    cfg = EnvConfig(num_decks=6, skip_immediate_terminal=True)
    batch = BatchBlackjackEnv(num_envs=3, config=cfg, seed=88)
    try:
        obs_list, info_list = batch.reset()
        assert len(obs_list) == 3
        assert len(info_list) == 3
        masks = batch.action_masks()
        assert all(mask[1] is True for mask in masks)  # STAND always legal in PLAYER_TURN

        next_obs, rewards, terms, truncs, infos = batch.step(
            [PlayerAction.STAND, PlayerAction.STAND, PlayerAction.STAND]
        )
        assert len(next_obs) == len(rewards) == len(terms) == len(truncs) == len(infos) == 3
        assert all(terms)
    finally:
        batch.close()


def test_batch_env_cli_outputs_valid_json() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.ml.batch_env",
            "--episodes",
            "100",
            "--num-envs",
            "2",
            "--seed",
            "2026",
            "--policy",
            "basic_strategy",
            "--json",
        ],
        cwd="backend",
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["episodes_completed"] == 100
    assert payload["master_seed"] == 2026
    assert payload["num_envs"] == 2
    assert "avg_reward_units" in payload
    assert "win_rate" in payload
    assert "elapsed_seconds" in payload
