"""Tests for deterministic SeedManager isolation and reproducibility."""

from __future__ import annotations

import random

from app.ml.seeds import SeedManager, derive_seed, normalize_seed
from app.ml.types import EnvConfig


def test_seed_derivation_is_deterministic_and_namespace_isolated() -> None:
    sm1 = SeedManager(2026)
    sm2 = SeedManager(2026)
    assert sm1.derive("env", 0) == sm2.derive("env", 0)
    assert sm1.derive("train", 0) != sm1.derive("eval", 0)
    assert sm1.derive("dataset", 0) != sm1.derive("env", 0)
    assert sm1.derive("batch", 0) != sm1.derive("batch", 1)
    assert derive_seed(2026, "batch", 3) == sm1.derive("batch", 3)


def test_spawn_child_seeds_are_unique_and_do_not_touch_global_random() -> None:
    random.seed(99999)
    expected_global = random.random()

    random.seed(99999)
    sm = SeedManager(42)
    children = sm.spawn_child_seeds(16, namespace="batch")
    assert len(set(children)) == 16
    rng_a = sm.spawn_rng("env", 0)
    rng_b = sm.spawn_rng("env", 1)
    assert [rng_a.random() for _ in range(5)] != [rng_b.random() for _ in range(5)]

    after_global = random.random()
    assert after_global == expected_global


def test_build_record_captures_seed_and_config() -> None:
    cfg = EnvConfig(num_decks=2, stand_on_soft_17=False)
    sm = SeedManager(123)
    rec = sm.build_record(namespace="eval", index=2, env_config=cfg, extra={"tag": "smoke"})
    assert rec["seed"]["master_seed"] == 123  # type: ignore[index]
    assert rec["seed"]["namespace"] == "eval"  # type: ignore[index]
    assert rec["env_config"]["num_decks"] == 2  # type: ignore[index]
    assert rec["env_config"]["stand_on_soft_17"] is False  # type: ignore[index]
    assert rec["extra"]["tag"] == "smoke"  # type: ignore[index]


def test_normalize_seed_validation() -> None:
    assert normalize_seed(0) == 0
    assert normalize_seed(None) > 0
