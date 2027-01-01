"""Tests for Blackjack 1.1 dataset generator and leakage-free Group Split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.ml.dataset import (
    generate_oracle_dataset,
    load_dataset_arrays,
    save_dataset_bundle,
    verify_zero_leakage,
)
from app.ml.state_encoder import FEATURE_DIM
from app.ml.types import EnvConfig


def test_generate_dataset_zero_leakage_and_roundtrip(tmp_path: Path) -> None:
    cfg = EnvConfig(num_decks=6, skip_immediate_terminal=True)
    bundle = generate_oracle_dataset(
        num_samples=80,
        env_config=cfg,
        seed=2026,
        oracle_mode="auto",
        num_simulations=500,
        policy="mixed",
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.10,
        unseen_ratio=0.10,
    )
    arr = bundle.arrays
    assert len(bundle.samples) == 80
    assert arr.features.shape == (80, FEATURE_DIM)
    assert arr.action_masks.shape == (80, 4)
    assert arr.action_evs.shape == (80, 4)
    assert np.all(np.isfinite(arr.features))
    assert np.all(np.isfinite(arr.action_evs))

    # Every best action index must be legal
    for i in range(len(arr)):
        assert bool(arr.action_masks[i, arr.best_action_indices[i]]) is True

    # Zero leakage verified
    leak_meta = bundle.metadata["leakage_verification"]
    assert leak_meta["verified_zero_leakage"] is True

    # Save & reload round-trip
    out_dir = tmp_path / "ds"
    paths = save_dataset_bundle(bundle, out_dir)
    assert Path(paths["npz"]).exists()
    assert Path(paths["jsonl"]).exists()
    assert Path(paths["metadata"]).exists()

    loaded_arr, loaded_meta = load_dataset_arrays(out_dir)
    assert len(loaded_arr) == 80
    assert np.array_equal(loaded_arr.features, arr.features)
    assert np.array_equal(loaded_arr.action_masks, arr.action_masks)
    assert np.array_equal(loaded_arr.best_action_indices, arr.best_action_indices)
    assert loaded_meta["oracle_family"] == "math_oracle"
    assert "label_precision" in loaded_meta


def test_dataset_reproducibility_with_same_seed() -> None:
    cfg = EnvConfig(num_decks=6, skip_immediate_terminal=True)
    b1 = generate_oracle_dataset(num_samples=25, env_config=cfg, seed=77, num_simulations=500)
    b2 = generate_oracle_dataset(num_samples=25, env_config=cfg, seed=77, num_simulations=500)

    assert np.array_equal(b1.arrays.features, b2.arrays.features)
    assert np.array_equal(b1.arrays.action_evs, b2.arrays.action_evs)
    assert np.array_equal(b1.arrays.best_action_indices, b2.arrays.best_action_indices)
    assert list(b1.arrays.split_names) == list(b2.arrays.split_names)


def test_verify_zero_leakage_detects_overlap() -> None:
    groups = np.array(["g1", "g1", "g2"], dtype=object)
    fps = np.array(["f1", "f2", "f3"], dtype=object)
    splits = np.array(["train", "test", "val"], dtype=object)
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_zero_leakage(groups, fps, splits)

    groups_ok = np.array(["g1", "g2", "g3"], dtype=object)
    fps_dup = np.array(["f_same", "f_same", "f3"], dtype=object)
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_zero_leakage(groups_ok, fps_dup, splits)
