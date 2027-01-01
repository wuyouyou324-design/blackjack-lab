"""Tests for Supervised Neural Network (`app.ml.supervised`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from app.ml.dataset import generate_oracle_dataset
from app.ml.env import BlackjackEnv
from app.ml.state_encoder import FEATURE_DIM
from app.ml.supervised import (
    BlackjackSupervisedNet,
    MODEL_FAMILY_SUPERVISED,
    SupervisedModelConfig,
    SupervisedNeuralAI,
    SupervisedTrainConfig,
    load_supervised_checkpoint,
    mask_action_scores,
    save_supervised_checkpoint,
    train_supervised_model,
)
from app.ml.types import EnvConfig


def test_supervised_action_masking_blocks_illegal_actions() -> None:
    scores = torch.tensor([[1.0, 2.0, 999.0, 1000.0]])
    mask = torch.tensor([[True, True, False, False]])
    masked = mask_action_scores(scores, mask)
    assert int(torch.argmax(masked, dim=-1).item()) == 1

    model = BlackjackSupervisedNet(SupervisedModelConfig(input_dim=FEATURE_DIM, hidden_dims=(32,)))
    # Force huge weights on illegal action outputs
    with torch.no_grad():
        model.ev_head.bias.copy_(torch.tensor([0.0, 0.0, 50.0, 100.0]))
        model.policy_head.bias.copy_(torch.tensor([0.0, 0.5, 50.0, 100.0]))
    x = torch.zeros((1, FEATURE_DIM))
    best_idx, _, _ = model.select_action_indices(x, mask)
    assert int(best_idx.item()) == 1


@pytest.mark.parametrize("task_mode", ["dual", "ev_regression", "classification"])
def test_supervised_train_and_checkpoint_roundtrip(tmp_path: Path, task_mode: str) -> None:
    ds = generate_oracle_dataset(
        num_samples=90,
        env_config=EnvConfig(num_decks=6, skip_immediate_terminal=True),
        seed=303,
        num_simulations=500,
    )
    train_cfg = SupervisedTrainConfig(
        epochs=6,
        batch_size=32,
        hidden_dims=(32, 32),
        task_mode=task_mode,  # type: ignore[arg-type]
        seed=303,
    )
    res1 = train_supervised_model(ds.arrays, config=train_cfg)
    res2 = train_supervised_model(ds.arrays, config=train_cfg)

    assert res1.split_metrics["train"].illegal_action_count == 0
    assert np.isfinite(res1.split_metrics["train"].total_loss)
    # Reproducibility check
    assert res1.split_metrics["train"].total_loss == pytest.approx(
        res2.split_metrics["train"].total_loss, abs=1e-6
    )

    ckpt_dir = tmp_path / f"sup_{task_mode}"
    paths = save_supervised_checkpoint(res1, ckpt_dir, dataset_metadata=ds.metadata)
    loaded_model, meta = load_supervised_checkpoint(paths["weights"], paths["metadata"])
    assert meta["model_family"] == MODEL_FAMILY_SUPERVISED

    ai_orig = SupervisedNeuralAI(res1.model, metadata=meta)
    ai_loaded = SupervisedNeuralAI(loaded_model, metadata=meta)

    env = BlackjackEnv(EnvConfig(num_decks=6), seed=42)
    obs, _ = env.reset(options={"skip_immediate_terminal": True})
    d_orig = ai_orig.decide(obs)
    d_loaded = ai_loaded.decide(obs)
    assert d_orig.chosen_action == d_loaded.chosen_action
    assert d_orig.chosen_action in obs.legal_actions
    assert d_orig.predicted_evs == pytest.approx(d_loaded.predicted_evs, abs=1e-6)
    env.close()
