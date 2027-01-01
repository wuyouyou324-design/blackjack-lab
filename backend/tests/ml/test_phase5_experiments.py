"""Tests for Phase 5 unified evaluation arena, registry, periodic checkpoints, and experiments."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.ml.dataset import generate_oracle_dataset
from app.ml.evaluation import (
    evaluate_models,
    make_basic_strategy_competitor,
    make_dqn_competitor,
    make_ev_maximizer_competitor,
    make_oracle_competitor,
    make_random_competitor,
    make_supervised_competitor,
    make_tabular_q_competitor,
)
from app.ml.experiments import _check_resource_limits, aggregate_multiseed_metrics
from app.ml.registry import ModelRegistry
from app.ml.rl.dqn import DQNConfig
from app.ml.rl.tabular_q import TabularQConfig
from app.ml.rl.trainer import train_dqn, train_tabular_q
from app.ml.supervised.trainer import (
    SupervisedTrainConfig,
    save_supervised_checkpoint,
    train_supervised_model,
)
from app.ml.types import EnvConfig


def test_periodic_checkpoints_and_max_grad_steps(tmp_path: Path) -> None:
    env_cfg = EnvConfig(num_decks=6)

    tq_res = train_tabular_q(
        env_config=env_cfg,
        q_config=TabularQConfig(eps_decay_episodes=60),
        episodes=100,
        seed=2026,
        log_interval=50,
        eval_episodes=40,
        eval_interval=50,
        checkpoint_dir=tmp_path / "tq_ckpts",
        checkpoint_interval=40,
    )
    assert len(tq_res.periodic_checkpoints) == 2  # ep 40, ep 80
    for p in tq_res.periodic_checkpoints:
        assert Path(p).exists()
    assert any("eval_avg_reward_units" in h for h in tq_res.history)

    dqn_res = train_dqn(
        env_config=env_cfg,
        dqn_config=DQNConfig(
            hidden_dims=(32, 32),
            batch_size=16,
            min_replay_size=24,
            replay_capacity=200,
            target_update_freq=10,
            eps_decay_steps=80,
            seed=2026,
        ),
        episodes=120,
        seed=2026,
        log_interval=40,
        eval_episodes=40,
        eval_interval=40,
        max_grad_steps=35,
        checkpoint_dir=tmp_path / "dqn_ckpts",
        checkpoint_interval=25,
        num_threads=2,
    )
    assert dqn_res.grad_steps == 35
    assert dqn_res.eval_summary is not None
    assert dqn_res.eval_summary.illegal_action_count == 0


def test_unified_evaluation_all_families_and_multiseed_aggregation(tmp_path: Path) -> None:
    env_cfg = EnvConfig(num_decks=6)
    ds = generate_oracle_dataset(
        num_samples=60,
        env_config=EnvConfig(num_decks=6, skip_immediate_terminal=True),
        seed=2026,
        num_simulations=500,
    )

    sup_res = train_supervised_model(
        ds.arrays,
        config=SupervisedTrainConfig(epochs=5, batch_size=32, hidden_dims=(32, 32), seed=2026),
    )
    sup_paths = save_supervised_checkpoint(sup_res, tmp_path / "sup", dataset_metadata=ds.metadata)
    assert Path(sup_paths["history"]).exists()

    tq_res = train_tabular_q(
        env_config=env_cfg,
        q_config=TabularQConfig(eps_decay_episodes=40),
        episodes=60,
        seed=2026,
        log_interval=30,
        eval_episodes=0,
    )
    tq_path = tq_res.agent.save(tmp_path / "tq" / "tabular_q.json", env_config=env_cfg)

    dqn_res = train_dqn(
        env_config=env_cfg,
        dqn_config=DQNConfig(
            hidden_dims=(32, 32),
            batch_size=16,
            min_replay_size=20,
            replay_capacity=200,
            target_update_freq=10,
            eps_decay_steps=60,
            seed=2026,
        ),
        episodes=40,
        seed=2026,
        log_interval=20,
        eval_episodes=0,
        num_threads=2,
    )
    dqn_res.agent.save(tmp_path / "dqn", checkpoint_name="dqn", env_config=env_cfg)

    competitors = [
        make_random_competitor(seed=9001),
        make_basic_strategy_competitor(),
        make_ev_maximizer_competitor(),
        make_oracle_competitor(num_simulations=500, seed=9001, max_episodes=15),
        make_supervised_competitor(sup_paths["weights"], sup_paths["metadata"]),
        make_tabular_q_competitor(tq_path),
        make_dqn_competitor(str(tmp_path / "dqn")),
    ]

    rep_a = evaluate_models(
        competitors,
        env_config=env_cfg,
        eval_episodes=40,
        eval_seed=9001,
        dataset_arrays=ds.arrays,
        dataset_split="test",
        dataset_leakage_verified=True,
    )
    rep_b = evaluate_models(
        competitors[:2],
        env_config=env_cfg,
        eval_episodes=40,
        eval_seed=9002,
    )

    families = {r.model_family for r in rep_a.results}
    assert families == {
        "random_baseline",
        "rule_based",
        "math_dp_approx",
        "math_oracle",
        "supervised_nn",
        "tabular_rl",
        "deep_rl",
    }
    assert rep_a.paired_shoes is True
    assert rep_a.dataset_leakage_verified is True
    assert all(r.illegal_action_count == 0 for r in rep_a.results)

    sup_row = next(r for r in rep_a.results if r.model_family == "supervised_nn")
    assert sup_row.oracle_agreement_rate is not None
    assert sup_row.ev_mae is not None
    assert sup_row.mean_ev_regret is not None
    assert sup_row.training_time_sec is not None

    oracle_row = next(r for r in rep_a.results if r.model_family == "math_oracle")
    assert oracle_row.eval_episodes == 15  # capped override respected

    md = rep_a.format_markdown_table()
    assert "Blackjack 1.1 Oracle" in md
    assert "supervised_nn" in md

    agg = aggregate_multiseed_metrics([rep_a, rep_b])
    assert agg["Random AI"]["num_seeds"] == 2
    assert agg["Random AI"]["avg_reward_units"]["n"] == 2.0  # type: ignore[index]


def test_registry_and_resource_limits(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")
    e1 = reg.register(
        model_family="supervised_nn",
        model_version="sup_mlp_v1.0",
        seed=2026,
        env_config={"num_decks": 6},
        artifact_paths={"weights": "a.pt"},
        metrics={"test": {"oracle_agreement_rate": 0.8}},
        training_time_sec=1.2,
    )
    e2 = reg.register(
        model_family="supervised_nn",
        model_version="sup_mlp_v1.0",
        seed=2026,
        env_config={"num_decks": 6},
        artifact_paths={"weights": "b.pt"},
        metrics={"test": {"oracle_agreement_rate": 0.85}},
        training_time_sec=1.5,
    )
    assert e1.run_id != e2.run_id
    assert len(reg.list_entries(model_family="supervised_nn")) == 2
    assert len(reg.list_entries(model_family="deep_rl")) == 0
    assert reg.get_entry(e1.run_id) is not None

    with pytest.raises(ValueError, match="2-CPU/4GB"):
        _check_resource_limits(num_samples=50000)
    with pytest.raises(ValueError, match="2-CPU/4GB"):
        _check_resource_limits(episodes=500000)
    with pytest.raises(ValueError, match="2-CPU/4GB"):
        _check_resource_limits(replay_capacity=200000)
    _check_resource_limits(num_samples=50000, allow_large=True)
