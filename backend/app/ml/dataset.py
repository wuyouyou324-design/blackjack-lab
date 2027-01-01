"""Offline Blackjack 1.1 dataset generator with leakage-free Group Split.

Collects strictly public decision observations from `BlackjackEnv` and labels each
legal action using the mathematical Blackjack 1.1 EV Oracle (`Blackjack11Oracle`).
Never accesses dealer hole cards, undealt deck order, or internal RNG state.

Guarantees:
- Deterministic SHA-256 Group Split so canonical decision states (`group_key`)
  never overlap across `train`, `val`, `test`, or `unseen`.
- Also verifies zero `state_fingerprint` overlap across splits.
- Preserves per-action calculation precision metadata: `method` (`exact`/`monte_carlo`),
  `std_error_per_unit`, and `simulation_count`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Literal

import numpy as np

from app.engine.enums import PlayerAction
from app.ml.env import BlackjackEnv
from app.ml.oracle_agent import Blackjack11Oracle
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import (
    FEATURE_DIM,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    StateEncoder,
)
from app.ml.types import (
    ACTION_ORDER,
    ACTION_TO_INDEX,
    ENV_SCHEMA_VERSION,
    NUM_ACTIONS,
    OBSERVATION_SCHEMA_VERSION,
    EnvConfig,
    EnvObservation,
)
from app.research.ai_agents import BasicStrategyAI
from app.research.decision_model import CalculationMode

DATASET_SCHEMA_VERSION: str = "dataset_v1.1"
SplitName = Literal["train", "val", "test", "unseen"]
CollectionPolicy = Literal["mixed", "basic_strategy", "random"]

_METHOD_TO_CODE: dict[str, int] = {
    "illegal": 0,
    "exact": 1,
    "monte_carlo": 2,
}
_CODE_TO_METHOD: dict[int, str] = {v: k for k, v in _METHOD_TO_CODE.items()}


def canonical_group_key(obs: EnvObservation) -> str:
    """Return suit- and history-order-invariant canonical key for leakage-free Group Split.

    States sharing the same `(player_total, is_soft, is_pair, pair_rank_label, dealer_upcard,
    action_mask, is_split_hand, num_decks, s17, das, peek, payout)` are ALWAYS assigned to
    the exact same split so the model cannot memorize an identical spot across train/test.
    """
    up_label = (
        obs.dealer_upcard.rank.value
        if (obs.dealer_upcard and obs.dealer_upcard.rank)
        else "none"
    )
    pair_label = obs.pair_rank_label if (obs.is_pair and obs.pair_rank_label) else "none"
    # Bucket 10/J/Q/K dealer upcards and pairs by Blackjack value when split_by_value is True
    if up_label in ("10", "J", "Q", "K"):
        up_label = "10"
    if obs.split_by_value and pair_label in ("10", "J", "Q", "K"):
        pair_label = "10"
    mask_str = "".join("1" if m else "0" for m in obs.action_mask)
    return (
        f"t={obs.hand_total}|s={int(obs.hand_is_soft)}|p={int(obs.is_pair)}:{pair_label}|"
        f"u={up_label}|m={mask_str}|sp={int(obs.hand_is_split_hand)}|"
        f"d={obs.num_decks}|s17={int(obs.stand_on_soft_17)}|das={int(obs.allow_double_after_split)}|"
        f"pk={int(obs.dealer_peek_for_blackjack)}|pay={obs.blackjack_payout_ratio:.3f}"
    )


def assign_group_split(
    group_key: str,
    *,
    split_seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    unseen_ratio: float = 0.0,
) -> SplitName:
    """Assign a canonical `group_key` deterministically to a dataset split via SHA-256."""
    total_ratio = train_ratio + val_ratio + test_ratio + unseen_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}.")
    digest = hashlib.sha256(f"{split_seed}|split|{group_key}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big", signed=False) / float(1 << 64)
    if bucket < train_ratio:
        return "train"
    if bucket < train_ratio + val_ratio:
        return "val"
    if bucket < train_ratio + val_ratio + test_ratio:
        return "test"
    return "unseen"


@dataclass(frozen=True, slots=True)
class DatasetSample:
    """One labeled decision state produced by Blackjack 1.1 Oracle."""

    sample_id: int
    group_key: str
    state_fingerprint: str
    split: SplitName
    features: tuple[float, ...]
    action_mask: tuple[bool, bool, bool, bool]
    legal_actions: tuple[str, ...]
    action_evs: tuple[float, float, float, float]
    action_methods: tuple[str, str, str, str]
    action_std_errors: tuple[float, float, float, float]
    action_sim_counts: tuple[int, int, int, int]
    best_action_index: int
    best_action: str
    calculation_method: str
    player_total: int
    is_soft: bool
    is_pair: bool
    is_split_hand: bool
    dealer_upcard: str
    true_count: float
    num_decks: int
    # Optional v1.1 exact replay fields (public info only; never hole card or undealt order)
    hand_ranks: tuple[str, ...] = ()
    pair_rank_label: str = "none"
    hand_card_count: int = 0
    visible_remaining_counts: tuple[int, ...] = ()
    stand_on_soft_17: bool = True
    allow_double_after_split: bool = True
    dealer_peek_for_blackjack: bool = True
    split_by_value: bool = True
    blackjack_payout_ratio: float = 1.5
    deck_remaining: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "group_key": self.group_key,
            "state_fingerprint": self.state_fingerprint,
            "split": self.split,
            "features": [round(float(v), 8) for v in self.features],
            "action_mask": list(self.action_mask),
            "legal_actions": list(self.legal_actions),
            "action_evs": [round(float(v), 6) for v in self.action_evs],
            "action_methods": list(self.action_methods),
            "action_std_errors": [round(float(v), 6) for v in self.action_std_errors],
            "action_sim_counts": list(self.action_sim_counts),
            "best_action_index": self.best_action_index,
            "best_action": self.best_action,
            "calculation_method": self.calculation_method,
            "player_total": self.player_total,
            "is_soft": self.is_soft,
            "is_pair": self.is_pair,
            "is_split_hand": self.is_split_hand,
            "dealer_upcard": self.dealer_upcard,
            "true_count": round(float(self.true_count), 4),
            "num_decks": self.num_decks,
            "hand_ranks": list(self.hand_ranks),
            "pair_rank_label": self.pair_rank_label,
            "hand_card_count": self.hand_card_count,
            "visible_remaining_counts": list(self.visible_remaining_counts),
            "stand_on_soft_17": self.stand_on_soft_17,
            "allow_double_after_split": self.allow_double_after_split,
            "dealer_peek_for_blackjack": self.dealer_peek_for_blackjack,
            "split_by_value": self.split_by_value,
            "blackjack_payout_ratio": round(float(self.blackjack_payout_ratio), 4),
            "deck_remaining": self.deck_remaining,
        }


@dataclass(frozen=True, slots=True)
class DatasetArrays:
    """NumPy array view for fast supervised neural network training and evaluation."""

    features: np.ndarray  # (N, FEATURE_DIM) float32
    action_masks: np.ndarray  # (N, 4) bool
    action_evs: np.ndarray  # (N, 4) float32
    action_std_errors: np.ndarray  # (N, 4) float32
    action_method_codes: np.ndarray  # (N, 4) uint8 (0=illegal, 1=exact, 2=monte_carlo)
    action_sim_counts: np.ndarray  # (N, 4) int32
    best_action_indices: np.ndarray  # (N,) int64
    split_names: np.ndarray  # (N,) object/str
    group_keys: np.ndarray  # (N,) object/str
    state_fingerprints: np.ndarray  # (N,) object/str

    def subset(self, split: SplitName) -> DatasetArrays:
        mask = self.split_names == split
        return DatasetArrays(
            features=self.features[mask],
            action_masks=self.action_masks[mask],
            action_evs=self.action_evs[mask],
            action_std_errors=self.action_std_errors[mask],
            action_method_codes=self.action_method_codes[mask],
            action_sim_counts=self.action_sim_counts[mask],
            best_action_indices=self.best_action_indices[mask],
            split_names=self.split_names[mask],
            group_keys=self.group_keys[mask],
            state_fingerprints=self.state_fingerprints[mask],
        )

    def __len__(self) -> int:
        return int(self.features.shape[0])


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """Generated or loaded dataset bundle with metadata and leakage verification proof."""

    samples: tuple[DatasetSample, ...]
    arrays: DatasetArrays
    metadata: dict[str, object]


def verify_zero_leakage(
    group_keys: np.ndarray,
    state_fingerprints: np.ndarray,
    split_names: np.ndarray,
) -> dict[str, object]:
    """Assert zero `group_key` and zero `state_fingerprint` overlap across splits."""
    splits_present = sorted(set(str(s) for s in split_names.tolist()))
    groups_by_split: dict[str, set[str]] = {s: set() for s in splits_present}
    fps_by_split: dict[str, set[str]] = {s: set() for s in splits_present}

    for g, fp, s in zip(group_keys.tolist(), state_fingerprints.tolist(), split_names.tolist()):
        s_str = str(s)
        groups_by_split[s_str].add(str(g))
        fps_by_split[s_str].add(str(fp))

    group_overlaps: dict[str, int] = {}
    fp_overlaps: dict[str, int] = {}
    for i in range(len(splits_present)):
        for j in range(i + 1, len(splits_present)):
            s1, s2 = splits_present[i], splits_present[j]
            pair_key = f"{s1}_vs_{s2}"
            g_ov = len(groups_by_split[s1] & groups_by_split[s2])
            f_ov = len(fps_by_split[s1] & fps_by_split[s2])
            group_overlaps[pair_key] = g_ov
            fp_overlaps[pair_key] = f_ov
            if g_ov > 0 or f_ov > 0:
                raise ValueError(
                    f"Data leakage detected between {s1} and {s2}: "
                    f"group_overlap={g_ov}, fingerprint_overlap={f_ov}."
                )

    return {
        "verified_zero_leakage": True,
        "splits_present": splits_present,
        "unique_groups_per_split": {s: len(groups_by_split[s]) for s in splits_present},
        "unique_fingerprints_per_split": {s: len(fps_by_split[s]) for s in splits_present},
        "group_overlaps": group_overlaps,
        "fingerprint_overlaps": fp_overlaps,
    }


def samples_to_arrays(samples: list[DatasetSample] | tuple[DatasetSample, ...]) -> DatasetArrays:
    """Convert structured `DatasetSample` records into contiguous NumPy arrays."""
    n = len(samples)
    features = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    action_masks = np.zeros((n, NUM_ACTIONS), dtype=bool)
    action_evs = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
    action_std_errors = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
    action_method_codes = np.zeros((n, NUM_ACTIONS), dtype=np.uint8)
    action_sim_counts = np.zeros((n, NUM_ACTIONS), dtype=np.int32)
    best_action_indices = np.zeros((n,), dtype=np.int64)
    split_names = np.empty((n,), dtype=object)
    group_keys = np.empty((n,), dtype=object)
    state_fingerprints = np.empty((n,), dtype=object)

    for i, sample in enumerate(samples):
        features[i] = sample.features
        action_masks[i] = sample.action_mask
        action_evs[i] = sample.action_evs
        action_std_errors[i] = sample.action_std_errors
        action_method_codes[i] = [_METHOD_TO_CODE.get(m, 0) for m in sample.action_methods]
        action_sim_counts[i] = sample.action_sim_counts
        best_action_indices[i] = sample.best_action_index
        split_names[i] = sample.split
        group_keys[i] = sample.group_key
        state_fingerprints[i] = sample.state_fingerprint

    return DatasetArrays(
        features=features,
        action_masks=action_masks,
        action_evs=action_evs,
        action_std_errors=action_std_errors,
        action_method_codes=action_method_codes,
        action_sim_counts=action_sim_counts,
        best_action_indices=best_action_indices,
        split_names=split_names,
        group_keys=group_keys,
        state_fingerprints=state_fingerprints,
    )


def _choose_behavior_action(
    obs: EnvObservation,
    *,
    policy: CollectionPolicy,
    basic_ai: BasicStrategyAI,
    rng: random.Random,
    random_prob: float = 0.25,
) -> PlayerAction:
    legal = obs.legal_actions
    if not legal:
        raise ValueError("Cannot select behavior action without legal actions.")
    if policy == "random":
        return rng.choice(legal)
    if policy == "basic_strategy":
        return basic_ai.decide(obs.to_ai_observation("collector")).chosen_action
    # Mixed: encourage visiting splits, doubles, and multi-card low/high totals
    if rng.random() < random_prob:
        return rng.choice(legal)
    return basic_ai.decide(obs.to_ai_observation("collector")).chosen_action


def generate_oracle_dataset(
    *,
    num_samples: int = 500,
    env_config: EnvConfig | None = None,
    seed: int = DEFAULT_MASTER_SEED,
    split_seed: int | None = None,
    oracle_mode: CalculationMode = "auto",
    num_simulations: int = 1000,
    policy: CollectionPolicy = "mixed",
    random_action_prob: float = 0.30,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    unseen_ratio: float = 0.0,
    deduplicate_fingerprints: bool = False,
    max_oracle_cache_size: int = 20000,
    progress_interval: int = 0,
) -> DatasetBundle:
    """Generate a reproducible dataset labeled by Blackjack 1.1 EV Oracle."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if not (0.0 <= random_action_prob <= 1.0):
        raise ValueError(f"random_action_prob must be in [0, 1], got {random_action_prob}.")

    cfg = env_config if env_config is not None else EnvConfig(
        num_decks=6,
        skip_immediate_terminal=True,
    )
    resolved_split_seed = seed if split_seed is None else split_seed
    seed_mgr = SeedManager(seed)
    env_seed = seed_mgr.derive("dataset", 0)
    oracle_seed = seed_mgr.derive("dataset", 1) & 0x7FFF_FFFF
    behavior_rng = seed_mgr.spawn_rng("agent", 0)

    encoder = StateEncoder()
    env = BlackjackEnv(cfg, seed=env_seed, encoder=encoder)
    oracle = Blackjack11Oracle(
        calculation_mode=oracle_mode,
        num_simulations=num_simulations,
        seed=oracle_seed,
        use_cache=True,
        max_cache_size=max_oracle_cache_size,
    )
    basic_ai = BasicStrategyAI("collector_basic")

    t0 = time.perf_counter()
    samples: list[DatasetSample] = []
    seen_fps: set[str] = set()
    method_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()
    action_counter: Counter[str] = Counter()
    episodes_played = 0
    max_episodes = max(200, num_samples * 10)

    try:
        while len(samples) < num_samples and episodes_played < max_episodes:
            obs, reset_info = env.reset(options={"skip_immediate_terminal": True})
            episodes_played += 1
            if reset_info.get("terminated") or reset_info.get("truncated"):
                continue

            done = False
            while not done and len(samples) < num_samples:
                if not obs.legal_actions:
                    break
                # Single-action forced spots (e.g., 21) are still valid labeled examples
                fp = encoder.state_fingerprint(obs)
                if deduplicate_fingerprints and fp in seen_fps:
                    act = _choose_behavior_action(
                        obs,
                        policy=policy,
                        basic_ai=basic_ai,
                        rng=behavior_rng,
                        random_prob=random_action_prob,
                    )
                    obs, _, terminated, truncated, _ = env.step(act)
                    done = terminated or truncated
                    continue

                # Derive deterministic per-sample seed so Oracle MC calls are reproducible
                sample_oracle_seed = seed_mgr.derive("dataset", 100 + len(samples)) & 0x7FFF_FFFF
                oracle_dec = oracle.decide_from_env_obs(obs, seed_override=sample_oracle_seed)
                features = encoder.encode_features(obs)
                encoder.validate_features(features)

                group_key = canonical_group_key(obs)
                split = assign_group_split(
                    group_key,
                    split_seed=resolved_split_seed,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    unseen_ratio=unseen_ratio,
                )
                best_idx = ACTION_TO_INDEX[oracle_dec.chosen_action]
                up_label = (
                    obs.dealer_upcard.rank.value
                    if (obs.dealer_upcard and obs.dealer_upcard.rank)
                    else "none"
                )
                sample = DatasetSample(
                    sample_id=len(samples),
                    group_key=group_key,
                    state_fingerprint=fp,
                    split=split,
                    features=features,
                    action_mask=obs.action_mask,
                    legal_actions=tuple(a.value for a in obs.legal_actions),
                    action_evs=oracle_dec.ev_vector(),
                    action_methods=oracle_dec.method_vector(),
                    action_std_errors=oracle_dec.std_error_vector(),
                    action_sim_counts=oracle_dec.sim_count_vector(),
                    best_action_index=best_idx,
                    best_action=oracle_dec.chosen_action.value,
                    calculation_method=oracle_dec.calculation_method,
                    player_total=obs.hand_total,
                    is_soft=obs.hand_is_soft,
                    is_pair=obs.is_pair,
                    is_split_hand=obs.hand_is_split_hand,
                    dealer_upcard=up_label,
                    true_count=obs.true_count,
                    num_decks=obs.num_decks,
                    hand_ranks=tuple(cv.rank.value for cv in obs.hand_cards if cv.rank is not None and not cv.hidden),
                    pair_rank_label=obs.pair_rank_label if (obs.is_pair and obs.pair_rank_label) else "none",
                    hand_card_count=obs.hand_card_count,
                    visible_remaining_counts=tuple(int(c) for c in obs.visible_remaining_counts),
                    stand_on_soft_17=obs.stand_on_soft_17,
                    allow_double_after_split=obs.allow_double_after_split,
                    dealer_peek_for_blackjack=obs.dealer_peek_for_blackjack,
                    split_by_value=obs.split_by_value,
                    blackjack_payout_ratio=obs.blackjack_payout_ratio,
                    deck_remaining=obs.deck_remaining,
                )
                samples.append(sample)
                seen_fps.add(fp)
                method_counter[oracle_dec.calculation_method] += 1
                split_counter[split] += 1
                action_counter[oracle_dec.chosen_action.value] += 1
                if progress_interval > 0 and len(samples) % progress_interval == 0:
                    elapsed_now = time.perf_counter() - t0
                    rate = len(samples) / max(1e-6, elapsed_now)
                    print(
                        f"  [dataset] {len(samples)}/{num_samples} samples "
                        f"({elapsed_now:.1f}s, {rate:.1f} samples/s)",
                        flush=True,
                    )

                act = _choose_behavior_action(
                    obs,
                    policy=policy,
                    basic_ai=basic_ai,
                    rng=behavior_rng,
                    random_prob=random_action_prob,
                )
                obs, _, terminated, truncated, _ = env.step(act)
                done = terminated or truncated
    finally:
        env.close()

    elapsed_sec = time.perf_counter() - t0
    arrays = samples_to_arrays(samples)
    leakage_report = verify_zero_leakage(
        arrays.group_keys,
        arrays.state_fingerprints,
        arrays.split_names,
    )

    action_exact_count = int(np.sum(arrays.action_method_codes == _METHOD_TO_CODE["exact"]))
    action_mc_count = int(np.sum(arrays.action_method_codes == _METHOD_TO_CODE["monte_carlo"]))
    mc_se_vals = arrays.action_std_errors[arrays.action_method_codes == _METHOD_TO_CODE["monte_carlo"]]

    metadata: dict[str, object] = {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "env_schema_version": ENV_SCHEMA_VERSION,
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_dim": FEATURE_DIM,
        "feature_names": list(FEATURE_NAMES),
        "action_order": [a.value for a in ACTION_ORDER],
        "oracle_model": oracle.model_name,
        "oracle_family": oracle.model_family,
        "oracle_mode": oracle_mode,
        "oracle_num_simulations": num_simulations,
        "seed": seed,
        "split_seed": resolved_split_seed,
        "collection_policy": policy,
        "random_action_prob": random_action_prob,
        "deduplicate_fingerprints": deduplicate_fingerprints,
        "split_ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
            "unseen": unseen_ratio,
        },
        "env_config": cfg.to_dict(),
        "num_samples": len(samples),
        "episodes_played": episodes_played,
        "generation_time_sec": round(elapsed_sec, 4),
        "split_counts": dict(split_counter),
        "calculation_method_counts": dict(method_counter),
        "best_action_counts": dict(action_counter),
        "label_precision": {
            "exact_action_labels": action_exact_count,
            "monte_carlo_action_labels": action_mc_count,
            "mean_mc_std_error_per_unit": (
                round(float(np.mean(mc_se_vals)), 6) if mc_se_vals.size > 0 else 0.0
            ),
            "max_mc_std_error_per_unit": (
                round(float(np.max(mc_se_vals)), 6) if mc_se_vals.size > 0 else 0.0
            ),
        },
        "leakage_verification": leakage_report,
    }
    return DatasetBundle(samples=tuple(samples), arrays=arrays, metadata=metadata)


def estimate_dataset_generation_cost(
    *,
    num_samples: int,
    num_simulations: int = 2000,
    measured_samples_per_sec_at_500_sims: float = 10.74,
    hybrid_fraction: float = 0.25,
    base_exact_time_share: float = 0.45,
) -> dict[str, float | int]:
    """Estimate offline dataset generation wall time and disk/RAM footprint on 2 CPU / 4 GB RAM."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if num_simulations < 500:
        raise ValueError(f"num_simulations must be >= 500, got {num_simulations}.")
    sec_per_sample_500 = 1.0 / max(1e-6, measured_samples_per_sec_at_500_sims)
    exact_sec = sec_per_sample_500 * base_exact_time_share
    mc_sec_500 = sec_per_sample_500 * (1.0 - base_exact_time_share)
    mc_scale = num_simulations / 500.0
    # hybrid_fraction scales MC work; base measurement already reflects ~0.25 hybrid fraction
    frac_scale = max(0.05, hybrid_fraction) / 0.25
    est_sec_per_sample = exact_sec + mc_sec_500 * mc_scale * frac_scale
    total_sec = est_sec_per_sample * num_samples
    # Approximate MC std error scales as 1/sqrt(N) anchored at measured 0.053732 @ 500 sims
    est_mean_mc_se = 0.053732 * math.sqrt(500.0 / float(num_simulations))
    # Empirical storage: ~1.03 KB/sample JSONL, ~0.10 KB/sample NPZ
    est_jsonl_mb = (num_samples * 1250.0) / (1024.0 * 1024.0)
    est_npz_mb = (num_samples * 110.0) / (1024.0 * 1024.0)
    est_ram_arrays_mb = (num_samples * (41 * 4 + 4 * 4 + 4 * 4 + 4 * 4 + 4 + 8)) / (1024.0 * 1024.0)
    return {
        "num_samples": num_samples,
        "num_simulations": num_simulations,
        "estimated_sec_per_sample": round(est_sec_per_sample, 4),
        "estimated_total_sec": round(total_sec, 1),
        "estimated_total_min": round(total_sec / 60.0, 2),
        "estimated_mean_mc_se_units": round(est_mean_mc_se, 5),
        "estimated_jsonl_mb": round(est_jsonl_mb, 2),
        "estimated_npz_mb": round(est_npz_mb, 2),
        "estimated_ram_arrays_mb": round(est_ram_arrays_mb, 2),
    }


def save_dataset_bundle(bundle: DatasetBundle, output_dir: str | Path) -> dict[str, str]:
    """Save dataset as `dataset.npz`, `samples.jsonl`, and `metadata.json`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / "dataset.npz"
    jsonl_path = out / "samples.jsonl"
    meta_path = out / "metadata.json"

    arr = bundle.arrays
    np.savez_compressed(
        npz_path,
        features=arr.features,
        action_masks=arr.action_masks,
        action_evs=arr.action_evs,
        action_std_errors=arr.action_std_errors,
        action_method_codes=arr.action_method_codes,
        action_sim_counts=arr.action_sim_counts,
        best_action_indices=arr.best_action_indices,
        split_names=np.array([str(s) for s in arr.split_names.tolist()], dtype="U16"),
        group_keys=np.array([str(g) for g in arr.group_keys.tolist()], dtype=object),
        state_fingerprints=np.array(
            [str(fp) for fp in arr.state_fingerprints.tolist()], dtype="U64"
        ),
    )

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for sample in bundle.samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")

    meta_path.write_text(
        json.dumps(bundle.metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "npz": str(npz_path),
        "jsonl": str(jsonl_path),
        "metadata": str(meta_path),
    }


def load_dataset_arrays(dataset_dir: str | Path) -> tuple[DatasetArrays, dict[str, object]]:
    """Load saved `dataset.npz` and `metadata.json` and re-verify zero leakage."""
    root = Path(dataset_dir)
    npz_path = root / "dataset.npz"
    meta_path = root / "metadata.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset archive not found: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found: {meta_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=True) as data:
        arrays = DatasetArrays(
            features=data["features"].astype(np.float32),
            action_masks=data["action_masks"].astype(bool),
            action_evs=data["action_evs"].astype(np.float32),
            action_std_errors=data["action_std_errors"].astype(np.float32),
            action_method_codes=data["action_method_codes"].astype(np.uint8),
            action_sim_counts=data["action_sim_counts"].astype(np.int32),
            best_action_indices=data["best_action_indices"].astype(np.int64),
            split_names=np.array([str(x) for x in data["split_names"].tolist()], dtype=object),
            group_keys=np.array([str(x) for x in data["group_keys"].tolist()], dtype=object),
            state_fingerprints=np.array(
                [str(x) for x in data["state_fingerprints"].tolist()], dtype=object
            ),
        )

    verify_zero_leakage(arrays.group_keys, arrays.state_fingerprints, arrays.split_names)
    return arrays, metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Blackjack 1.1 EV Oracle labeled dataset with leakage-free Group Split."
    )
    parser.add_argument("--samples", type=int, default=600, help="Number of labeled decision states.")
    parser.add_argument("--num-decks", type=int, default=6, choices=[1, 2, 6, 8])
    parser.add_argument("--penetration", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--oracle-mode", type=str, default="auto", choices=["auto", "monte_carlo"])
    parser.add_argument("--num-simulations", type=int, default=1000)
    parser.add_argument(
        "--policy", type=str, default="mixed", choices=["mixed", "basic_strategy", "random"]
    )
    parser.add_argument("--random-action-prob", type=float, default=0.30)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--unseen-ratio", type=float, default=0.0)
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--h17", action="store_true", help="Use H17 instead of default S17.")
    parser.add_argument("--no-das", action="store_true", help="Disable Double After Split.")
    parser.add_argument("--no-peek", action="store_true", help="Disable Dealer Peek.")
    parser.add_argument("--output-dir", type=str, default="ml_artifacts/datasets/default")
    parser.add_argument("--json", action="store_true", help="Print metadata JSON to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    env_cfg = EnvConfig(
        num_decks=args.num_decks,
        penetration=args.penetration,
        stand_on_soft_17=not args.h17,
        allow_double_after_split=not args.no_das,
        dealer_peek_for_blackjack=not args.no_peek,
        skip_immediate_terminal=True,
    )
    bundle = generate_oracle_dataset(
        num_samples=args.samples,
        env_config=env_cfg,
        seed=args.seed,
        split_seed=args.split_seed,
        oracle_mode=args.oracle_mode,
        num_simulations=args.num_simulations,
        policy=args.policy,
        random_action_prob=args.random_action_prob,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        unseen_ratio=args.unseen_ratio,
        deduplicate_fingerprints=args.deduplicate,
    )
    paths = save_dataset_bundle(bundle, args.output_dir)
    if args.json:
        print(json.dumps({"paths": paths, "metadata": bundle.metadata}, indent=2))
    else:
        meta = bundle.metadata
        print(f"Generated {meta['num_samples']} samples in {meta['generation_time_sec']}s")
        print(f"Splits: {meta['split_counts']}")
        print(f"Methods: {meta['calculation_method_counts']}")
        print(f"Leakage check: {meta['leakage_verification']['verified_zero_leakage']}")
        print(f"Saved to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
