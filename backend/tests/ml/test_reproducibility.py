"""Tests for deterministic reproducibility and validation CLI end-to-end execution."""

from __future__ import annotations

import json
import subprocess
import sys

from app.ml.batch_env import BatchBlackjackEnv
from app.ml.env import BlackjackEnv
from app.ml.state_encoder import StateEncoder
from app.ml.types import EnvConfig
from app.ml.validation import run_validation_suite
from app.research.ai_agents import create_ai_agent


def test_single_env_full_trajectory_reproducible_with_same_seed() -> None:
    cfg = EnvConfig(num_decks=6, penetration=0.75)
    encoder = StateEncoder()

    def collect(seed: int) -> list[tuple[str, float, bool]]:
        env = BlackjackEnv(cfg, seed=seed, encoder=encoder)
        agent = create_ai_agent("basic_strategy")
        trace: list[tuple[str, float, bool]] = []
        try:
            for _ in range(30):
                obs, info = env.reset()
                trace.append((encoder.state_fingerprint(obs), 0.0, bool(info["terminated"])))
                while not (info["terminated"] or info["truncated"]):
                    act = agent.decide(obs.to_ai_observation()).chosen_action
                    obs, r, term, trunc, info = env.step(act)
                    trace.append((encoder.state_fingerprint(obs), r, term))
                    if term or trunc:
                        break
        finally:
            env.close()
        return trace

    t1 = collect(2026)
    t2 = collect(2026)
    t3 = collect(2027)
    assert t1 == t2
    assert t1 != t3


def test_batch_env_multi_slot_reproducible_with_same_seed() -> None:
    cfg = EnvConfig(num_decks=2, penetration=0.6)

    def run(seed: int) -> dict[str, object]:
        batch = BatchBlackjackEnv(num_envs=4, config=cfg, seed=seed)
        agent = create_ai_agent("basic_strategy")
        try:
            stats, _ = batch.run_episodes(
                80,
                lambda obs: agent.decide(obs.to_ai_observation()).chosen_action,
            )
            data = stats.to_dict()
            data.pop("elapsed_seconds", None)
            data.pop("episodes_per_second", None)
            return data
        finally:
            batch.close()

    assert run(555) == run(555)
    assert run(555) != run(556)


def test_validation_suite_and_cli_all_pass() -> None:
    report = run_validation_suite(seed=2026)
    assert report["all_passed"] is True
    assert report["passed_count"] == report["total_checks"] == 5

    proc = subprocess.run(
        [sys.executable, "-m", "app.ml.validation", "--seed", "2026", "--json"],
        cwd="backend",
        capture_output=True,
        text=True,
        check=True,
    )
    cli_report = json.loads(proc.stdout)
    assert cli_report["all_passed"] is True
    assert cli_report["passed_count"] == 5
