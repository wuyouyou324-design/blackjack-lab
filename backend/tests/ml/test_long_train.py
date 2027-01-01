"""Tests for low-resource, streaming, atomic, interruptible & resumable training (`long_train`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.ml.dataset import generate_oracle_dataset, save_dataset_bundle
from app.ml.long_train import (
    inspect_resources_and_checkpoint,
    run_dqn_resumable,
    run_supervised_resumable,
    run_tabular_q_resumable,
)
from app.ml.rl.dqn import DQNConfig, DQNAgent
from app.ml.rl.replay_buffer import ReplayBuffer
from app.ml.rl.tabular_q import TabularQConfig, TabularQLearningAgent
from app.ml.state_encoder import FEATURE_DIM
from app.ml.streaming import StreamingJSONLSplit
from app.ml.supervised.agent import SupervisedNeuralAI
from app.ml.types import EnvConfig


def test_streaming_jsonl_split_isolates_splits(tmp_path: Path) -> None:
    bundle = generate_oracle_dataset(
        num_samples=60,
        env_config=EnvConfig(num_decks=6, skip_immediate_terminal=True),
        seed=2026,
        num_simulations=500,
    )
    ds_dir = tmp_path / "ds"
    paths = save_dataset_bundle(bundle, ds_dir)

    train_stream = StreamingJSONLSplit(paths["jsonl"], split="train")
    val_stream = StreamingJSONLSplit(paths["jsonl"], split="val")
    test_stream = StreamingJSONLSplit(paths["jsonl"], split="test")

    expected_train = bundle.arrays.subset("train")
    loaded_train = train_stream.load_all()
    assert len(loaded_train) == len(expected_train)
    assert np.allclose(loaded_train.features, expected_train.features)
    assert np.array_equal(loaded_train.best_action_indices, expected_train.best_action_indices)
    assert all(str(s) == "train" for s in loaded_train.split_names.tolist())
    assert all(str(s) == "val" for s in val_stream.load_all().split_names.tolist())
    assert all(str(s) == "test" for s in test_stream.load_all().split_names.tolist())


def test_replay_buffer_save_and_load_exact(tmp_path: Path) -> None:
    buf = ReplayBuffer(capacity=16, state_dim=FEATURE_DIM, num_actions=4, seed=42)
    for i in range(10):
        buf.push(
            state=np.full((FEATURE_DIM,), float(i), dtype=np.float32),
            action=i % 4,
            reward=float(i) * 0.5,
            next_state=np.full((FEATURE_DIM,), float(i + 1), dtype=np.float32),
            next_action_mask=(True, True, i % 2 == 0, False),
            done=(i == 9),
        )
    npz_path = tmp_path / "replay.npz"
    buf.save_npz(str(npz_path))
    assert npz_path.exists()

    restored = ReplayBuffer(capacity=16, state_dim=FEATURE_DIM, num_actions=4, seed=999)
    restored.load_npz(str(npz_path))
    assert len(restored) == 10
    assert restored._cursor == buf._cursor
    assert np.array_equal(restored.sample(5).rewards, buf.sample(5).rewards)


def test_supervised_resumable_latest_best_and_time_limit(tmp_path: Path) -> None:
    bundle = generate_oracle_dataset(
        num_samples=70,
        env_config=EnvConfig(num_decks=6, skip_immediate_terminal=True),
        seed=2026,
        num_simulations=500,
    )
    ds_dir = tmp_path / "ds"
    save_dataset_bundle(bundle, ds_dir)
    out_dir = tmp_path / "sup_long"

    # Part 1: train epochs 1..3
    r1 = run_supervised_resumable(
        dataset_path=ds_dir,
        output_dir=out_dir,
        epochs=3,
        batch_size=16,
        hidden_dims=(32, 32),
        checkpoint_interval=1,
        val_interval=1,
        seed=2026,
        echo=False,
    )
    assert r1["status"] == "completed"
    assert r1["epoch"] == 3
    assert r1["test_split_accessed"] is False
    assert (out_dir / "latest" / "resume_state.pt").exists()
    assert (out_dir / "best" / "model.pt").exists()
    assert (out_dir / "train_log.jsonl").exists()

    # Pure weights remain weights_only=True compatible for inference
    ai = SupervisedNeuralAI.from_checkpoint(out_dir / "best" / "model.pt")
    assert ai.model_family == "supervised_nn"

    # Part 2: resume from latest to epoch 6
    r2 = run_supervised_resumable(
        dataset_path=ds_dir,
        output_dir=out_dir,
        epochs=6,
        batch_size=16,
        hidden_dims=(32, 32),
        checkpoint_interval=2,
        val_interval=1,
        seed=2026,
        resume_from=out_dir / "latest",
        echo=False,
    )
    assert r2["epoch"] == 6
    assert r2["grad_step"] > r1["grad_step"]
    meta = json.loads((out_dir / "latest" / "model.meta.json").read_text(encoding="utf-8"))
    assert len(meta["history"]) == 6
    assert meta["test_split_accessed_during_training"] is False

    # Part 3: verify max_runtime_sec cleanly stops and saves checkpoint
    r_tl = run_supervised_resumable(
        dataset_path=ds_dir,
        output_dir=out_dir,
        epochs=20,
        max_runtime_sec=0.0,
        resume_from=out_dir / "latest",
        echo=False,
    )
    assert r_tl["status"] == "stopped_time_limit"
    assert r_tl["epoch"] == 6

    ins = inspect_resources_and_checkpoint(out_dir / "latest")
    assert ins["checkpoint"]["has_resume_state"] is True  # type: ignore[index]


def test_tabular_q_resumable_and_best_checkpoint(tmp_path: Path) -> None:
    out_dir = tmp_path / "tq_long"
    env_cfg = EnvConfig(num_decks=6)

    r1 = run_tabular_q_resumable(
        env_config=env_cfg,
        q_config=TabularQConfig(eps_decay_episodes=100),
        output_dir=out_dir,
        episodes=50,
        checkpoint_interval=25,
        eval_interval=25,
        val_episodes=40,
        seed=2026,
        echo=False,
    )
    assert r1["episodes_trained"] == 50
    assert r1["test_seed_accessed"] is False
    assert (out_dir / "latest.json").exists()
    assert (out_dir / "best.json").exists()

    # Loadable by existing Phase 4 loader
    loaded_best, _ = TabularQLearningAgent.load(out_dir / "best.json")
    assert loaded_best.model_family == "tabular_rl"

    r2 = run_tabular_q_resumable(
        env_config=env_cfg,
        output_dir=out_dir,
        episodes=100,
        checkpoint_interval=25,
        eval_interval=25,
        val_episodes=40,
        resume_from=out_dir / "latest.json",
        echo=False,
    )
    assert r2["episodes_trained"] == 100
    assert r2["total_updates"] > r1["total_updates"]
    ins = inspect_resources_and_checkpoint(out_dir / "latest.json")
    assert ins["checkpoint"]["episodes_trained"] == 100  # type: ignore[index]


def test_dqn_resumable_with_and_without_replay(tmp_path: Path) -> None:
    bundle = generate_oracle_dataset(
        num_samples=50,
        env_config=EnvConfig(num_decks=6, skip_immediate_terminal=True),
        seed=2026,
        num_simulations=500,
    )
    ds_dir = tmp_path / "ds"
    save_dataset_bundle(bundle, ds_dir)
    env_cfg = EnvConfig(num_decks=6)

    # A) WITH replay buffer saved
    dir_with = tmp_path / "dqn_with_replay"
    dqn_cfg = DQNConfig(
        hidden_dims=(32, 32),
        batch_size=16,
        min_replay_size=20,
        replay_capacity=200,
        target_update_freq=10,
        eps_decay_steps=100,
        seed=2026,
    )
    r1 = run_dqn_resumable(
        env_config=env_cfg,
        dqn_config=dqn_cfg,
        output_dir=dir_with,
        episodes=40,
        checkpoint_interval=20,
        eval_interval=20,
        val_episodes=30,
        val_dataset_path=ds_dir,
        save_replay=True,
        num_threads=2,
        seed=2026,
        echo=False,
    )
    assert r1["replay_saved"] is True
    assert (dir_with / "latest" / "replay_buffer.npz").exists()
    assert (dir_with / "best" / "dqn.online.pt").exists()
    loaded_best, _ = DQNAgent.load(dir_with / "best", checkpoint_name="dqn")
    assert loaded_best.model_family == "deep_rl"

    r2 = run_dqn_resumable(
        env_config=env_cfg,
        output_dir=dir_with,
        episodes=80,
        checkpoint_interval=20,
        eval_interval=20,
        val_episodes=30,
        val_dataset_path=ds_dir,
        save_replay=True,
        resume_from=dir_with / "latest",
        num_threads=2,
        echo=False,
    )
    assert r2["episodes_trained"] == 80
    assert r2["grad_steps"] > r1["grad_steps"]
    assert r2["test_seed_accessed"] is False

    # Check train_log.jsonl recorded val_oracle_agreement_rate
    log_lines = (dir_with / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert any("val_oracle_agreement_rate" in line for line in log_lines)

    # B) WITHOUT replay buffer saved -> explicit limitation recorded
    dir_no = tmp_path / "dqn_no_replay"
    r_no = run_dqn_resumable(
        env_config=env_cfg,
        dqn_config=dqn_cfg,
        output_dir=dir_no,
        episodes=25,
        checkpoint_interval=25,
        eval_interval=25,
        val_episodes=20,
        save_replay=False,
        num_threads=2,
        seed=2026,
        echo=False,
    )
    assert r_no["replay_saved"] is False
    assert not (dir_no / "latest" / "replay_buffer.npz").exists()
    ins = inspect_resources_and_checkpoint(dir_no / "latest")
    assert ins["checkpoint"]["replay_saved"] is False  # type: ignore[index]
    assert len(ins["checkpoint"]["resume_limitations"]) >= 1  # type: ignore[index]
