"""Stratified, leakage-free high-precision Dataset v1.1 generator for Blackjack Lab.

Increases representation of high-regret / rare strategic spots WITHOUT duplicating
identical observations:
- `pair` (target 16% vs 10.2% natural)
- `split_subhand` (target 14% vs 3.8% natural)
- `soft` (target 16% vs 9.4% natural)
- `hard_4_11` (target 20%, emphasizing Double Down vs Hit spots)
- `hard_12_16` (target 18%)
- `hard_17_21` (target 16%)

Strictly:
- Uses `BlackjackEnv`, `Blackjack11Oracle`, and public `EnvObservation` only.
- Deduplicates `state_fingerprint` so identical states never inflate dataset size.
- Assigns `train` / `val` / `test` deterministically by `canonical_group_key`.
- Excludes ALL canonical `group_key`s from any specified held-out `unseen` dataset directory.
- Streams JSONL incrementally to disk and saves `dataset.npz` + `metadata.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from app.ml.dataset import (
    DATASET_SCHEMA_VERSION,
    DatasetBundle,
    DatasetSample,
    _choose_behavior_action,
    assign_group_split,
    canonical_group_key,
    load_dataset_arrays,
    samples_to_arrays,
    verify_zero_leakage,
)
from app.ml.env import BlackjackEnv
from app.ml.error_analysis import categorize_player_hand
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
    OBSERVATION_SCHEMA_VERSION,
    EnvConfig,
)
from app.research.ai_agents import BasicStrategyAI

DEFAULT_STRATA_RATIOS: dict[str, float] = {
    "pair": 0.16,
    "split_subhand": 0.14,
    "soft": 0.16,
    "hard_4_11": 0.20,
    "hard_12_16": 0.18,
    "hard_17_21": 0.16,
}


def compute_strata_quotas(
    num_samples: int,
    strata_ratios: dict[str, float] | None = None,
) -> dict[str, int]:
    ratios = strata_ratios if strata_ratios is not None else DEFAULT_STRATA_RATIOS
    total_r = sum(ratios.values())
    if abs(total_r - 1.0) > 1e-6:
        raise ValueError(f"strata_ratios must sum to 1.0, got {total_r:.6f}.")
    quotas = {k: int(num_samples * r) for k, r in ratios.items()}
    remainder = num_samples - sum(quotas.values())
    # Distribute rounding remainder deterministically across largest fractional parts
    order = sorted(
        ratios.keys(),
        key=lambda k: (num_samples * ratios[k] - quotas[k], ratios[k]),
        reverse=True,
    )
    for k in order[:remainder]:
        quotas[k] += 1
    return quotas


def generate_stratified_oracle_dataset(
    *,
    num_samples: int = 4000,
    num_simulations: int = 2000,
    env_config: EnvConfig | None = None,
    seed: int = 3030,
    split_seed: int = 3030,
    strata_ratios: dict[str, float] | None = None,
    exclude_group_dataset_dirs: tuple[str | Path, ...] = (),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_action_prob: float = 0.30,
    dealer_low_keep_prob: float = 1.0,
    dealer_other_keep_prob: float = 0.85,
    output_dir: str | Path | None = None,
    progress_interval: int = 250,
    max_wall_time_sec: float | None = None,
) -> DatasetBundle:
    """Generate a stratified, deduplicated, leakage-free Dataset v1.1 labeled by Blackjack 1.1."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if not (500 <= num_simulations <= 50000):
        raise ValueError(f"num_simulations must be in [500, 50000], got {num_simulations}.")

    quotas = compute_strata_quotas(num_samples, strata_ratios)
    excluded_groups: set[str] = set()
    for ref_dir in exclude_group_dataset_dirs:
        ref_arr, _ = load_dataset_arrays(ref_dir)
        for g in ref_arr.group_keys.tolist():
            excluded_groups.add(str(g))

    cfg = env_config if env_config is not None else EnvConfig(num_decks=6, skip_immediate_terminal=True)
    seed_mgr = SeedManager(seed)
    env = BlackjackEnv(cfg, seed=seed_mgr.derive("strat_ds", 0))
    encoder = StateEncoder()
    oracle = Blackjack11Oracle(
        calculation_mode="auto",
        num_simulations=num_simulations,
        seed=seed_mgr.derive("strat_ds", 1) & 0x7FFF_FFFF,
        use_cache=True,
        max_cache_size=30000,
    )
    basic_ai = BasicStrategyAI("strat_collector")
    behavior_rng = seed_mgr.spawn_rng("strat_ds", 2)
    accept_rng = seed_mgr.spawn_rng("strat_ds", 3)

    out_path = Path(output_dir) if output_dir is not None else None
    jsonl_fh = None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        jsonl_fh = (out_path / "samples.jsonl").open("w", encoding="utf-8")

    t0 = time.perf_counter()
    samples: list[DatasetSample] = []
    seen_fps: set[str] = set()
    stratum_counts: Counter[str] = Counter()
    dealer_bucket_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    double_legal_count = 0
    skipped_excluded = 0
    skipped_duplicate = 0
    skipped_quota = 0
    episodes = 0
    max_episodes = max(5000, num_samples * 45)
    stopped_by_time = False

    def _dealer_bucket(up: str) -> str:
        if up in ("2", "3", "4", "5", "6"):
            return "dealer_2_6"
        if up in ("7", "8", "9"):
            return "dealer_7_9"
        if up == "A":
            return "dealer_A"
        return "dealer_10"

    try:
        while len(samples) < num_samples and episodes < max_episodes:
            if max_wall_time_sec is not None and (time.perf_counter() - t0) >= max_wall_time_sec:
                stopped_by_time = True
                break
            obs, info = env.reset(options={"skip_immediate_terminal": True})
            episodes += 1
            if info.get("terminated") or info.get("truncated"):
                continue

            done = False
            while not done and len(samples) < num_samples:
                if not obs.legal_actions:
                    break
                if max_wall_time_sec is not None and (time.perf_counter() - t0) >= max_wall_time_sec:
                    stopped_by_time = True
                    break

                cat = categorize_player_hand(
                    obs.hand_total,
                    is_soft=obs.hand_is_soft,
                    is_pair=obs.is_pair,
                    is_split_hand=obs.hand_is_split_hand,
                )
                g_key = canonical_group_key(obs)
                up_label = (
                    obs.dealer_upcard.rank.value
                    if (obs.dealer_upcard and obs.dealer_upcard.rank)
                    else "none"
                )
                d_bucket = _dealer_bucket(up_label)

                # Always encourage splitting pairs during collection so split_subhand quota fills quickly
                if obs.is_pair and accept_rng.random() < 0.70 and any(a.value == "split" for a in obs.legal_actions):
                    from app.engine.enums import PlayerAction

                    next_act = PlayerAction.SPLIT
                else:
                    next_act = _choose_behavior_action(
                        obs,
                        policy="mixed",
                        basic_ai=basic_ai,
                        rng=behavior_rng,
                        random_prob=random_action_prob,
                    )

                accept = False
                if g_key in excluded_groups:
                    skipped_excluded += 1
                elif stratum_counts[cat] >= quotas[cat]:
                    skipped_quota += 1
                else:
                    # Slight tilt toward dealer 2-6 without discarding 7-9/10/A
                    keep_p = dealer_low_keep_prob if d_bucket == "dealer_2_6" else dealer_other_keep_prob
                    if accept_rng.random() <= keep_p:
                        fp = encoder.state_fingerprint(obs)
                        if fp in seen_fps:
                            skipped_duplicate += 1
                        else:
                            accept = True

                if accept:
                    s_seed = seed_mgr.derive("strat_ds", 100 + len(samples)) & 0x7FFF_FFFF
                    dec = oracle.decide_from_env_obs(obs, seed_override=s_seed)
                    feats = encoder.encode_features(obs)
                    encoder.validate_features(feats)
                    split = assign_group_split(
                        g_key,
                        split_seed=split_seed,
                        train_ratio=train_ratio,
                        val_ratio=val_ratio,
                        test_ratio=test_ratio,
                        unseen_ratio=0.0,
                    )
                    sample = DatasetSample(
                        sample_id=len(samples),
                        group_key=g_key,
                        state_fingerprint=fp,
                        split=split,
                        features=feats,
                        action_mask=obs.action_mask,
                        legal_actions=tuple(a.value for a in obs.legal_actions),
                        action_evs=dec.ev_vector(),
                        action_methods=dec.method_vector(),
                        action_std_errors=dec.std_error_vector(),
                        action_sim_counts=dec.sim_count_vector(),
                        best_action_index=ACTION_TO_INDEX[dec.chosen_action],
                        best_action=dec.chosen_action.value,
                        calculation_method=dec.calculation_method,
                        player_total=obs.hand_total,
                        is_soft=obs.hand_is_soft,
                        is_pair=obs.is_pair,
                        is_split_hand=obs.hand_is_split_hand,
                        dealer_upcard=up_label,
                        true_count=obs.true_count,
                        num_decks=obs.num_decks,
                        hand_ranks=tuple(
                            cv.rank.value for cv in obs.hand_cards if cv.rank is not None and not cv.hidden
                        ),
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
                    stratum_counts[cat] += 1
                    dealer_bucket_counts[d_bucket] += 1
                    split_counts[split] += 1
                    method_counts[dec.calculation_method] += 1
                    action_counts[dec.chosen_action.value] += 1
                    if obs.action_mask[2]:
                        double_legal_count += 1
                    if jsonl_fh is not None:
                        jsonl_fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
                        if len(samples) % 100 == 0:
                            jsonl_fh.flush()
                    if progress_interval > 0 and len(samples) % progress_interval == 0:
                        el = time.perf_counter() - t0
                        rate = len(samples) / max(1e-6, el)
                        eta = (num_samples - len(samples)) / max(1e-6, rate)
                        print(
                            f"  [stratified] {len(samples)}/{num_samples} ({el:.1f}s, "
                            f"{rate:.2f} samp/s, ETA {eta:.0f}s) strata={dict(stratum_counts)}",
                            flush=True,
                        )

                obs, _, term, trunc, _ = env.step(next_act)
                done = term or trunc
    finally:
        env.close()
        if jsonl_fh is not None:
            jsonl_fh.close()

    elapsed = time.perf_counter() - t0
    arrays = samples_to_arrays(samples)
    leak = verify_zero_leakage(arrays.group_keys, arrays.state_fingerprints, arrays.split_names)
    overlap_excluded = len(set(str(g) for g in arrays.group_keys.tolist()) & excluded_groups)

    mc_mask = arrays.action_method_codes == 2
    exact_mask = arrays.action_method_codes == 1
    mc_ses = arrays.action_std_errors[mc_mask]
    n_tot = max(1, len(samples))

    metadata: dict[str, object] = {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "env_schema_version": ENV_SCHEMA_VERSION,
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_dim": FEATURE_DIM,
        "feature_names": list(FEATURE_NAMES),
        "action_order": [a.value for a in ACTION_ORDER],
        "sampling_strategy": "stratified_deduplicated_group_split",
        "target_strata_ratios": dict(strata_ratios or DEFAULT_STRATA_RATIOS),
        "target_strata_quotas": quotas,
        "actual_strata_counts": dict(stratum_counts),
        "actual_strata_ratios": {k: round(v / n_tot, 4) for k, v in sorted(stratum_counts.items())},
        "dealer_bucket_counts": dict(dealer_bucket_counts),
        "dealer_bucket_ratios": {k: round(v / n_tot, 4) for k, v in sorted(dealer_bucket_counts.items())},
        "double_down_legal_rate": round(double_legal_count / n_tot, 4),
        "oracle_model": oracle.model_name,
        "oracle_family": oracle.model_family,
        "oracle_mode": "auto",
        "oracle_num_simulations": num_simulations,
        "seed": seed,
        "split_seed": split_seed,
        "excluded_reference_dirs": [str(d) for d in exclude_group_dataset_dirs],
        "excluded_group_overlap": overlap_excluded,
        "skipped_excluded": skipped_excluded,
        "skipped_duplicate_fingerprints": skipped_duplicate,
        "skipped_quota_full": skipped_quota,
        "stopped_by_wall_time": stopped_by_time,
        "env_config": cfg.to_dict(),
        "num_samples": len(samples),
        "episodes_played": episodes,
        "generation_time_sec": round(elapsed, 4),
        "split_counts": dict(split_counts),
        "calculation_method_counts": dict(method_counts),
        "best_action_counts": dict(action_counts),
        "label_precision": {
            "exact_action_labels": int(np.sum(exact_mask)),
            "monte_carlo_action_labels": int(np.sum(mc_mask)),
            "mean_mc_std_error_per_unit": round(float(np.mean(mc_ses)), 6) if mc_ses.size > 0 else 0.0,
            "max_mc_std_error_per_unit": round(float(np.max(mc_ses)), 6) if mc_ses.size > 0 else 0.0,
        },
        "leakage_verification": {
            **leak,
            "excluded_reference_group_overlap": overlap_excluded,
        },
    }

    bundle = DatasetBundle(samples=tuple(samples), arrays=arrays, metadata=metadata)
    if out_path is not None:
        np.savez_compressed(
            out_path / "dataset.npz",
            features=arrays.features,
            action_masks=arrays.action_masks,
            action_evs=arrays.action_evs,
            action_std_errors=arrays.action_std_errors,
            action_method_codes=arrays.action_method_codes,
            action_sim_counts=arrays.action_sim_counts,
            best_action_indices=arrays.best_action_indices,
            split_names=np.array([str(s) for s in arrays.split_names.tolist()], dtype="U16"),
            group_keys=np.array([str(g) for g in arrays.group_keys.tolist()], dtype=object),
            state_fingerprints=np.array(
                [str(fp) for fp in arrays.state_fingerprints.tolist()], dtype="U64"
            ),
        )
        (out_path / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return bundle


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate stratified high-precision Blackjack Dataset v1.1.")
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--num-simulations", type=int, default=2000)
    p.add_argument("--num-decks", type=int, default=6)
    p.add_argument("--seed", type=int, default=3030)
    p.add_argument("--split-seed", type=int, default=3030)
    p.add_argument("--exclude-dir", type=str, nargs="*", default=["ml_artifacts/datasets/unseen_eval_v1"])
    p.add_argument("--output-dir", type=str, default="ml_artifacts/datasets/stratified_v1")
    p.add_argument("--progress-interval", type=int, default=250)
    p.add_argument("--max-wall-time-sec", type=float, default=None)
    args = p.parse_args(argv)

    bundle = generate_stratified_oracle_dataset(
        num_samples=args.samples,
        num_simulations=args.num_simulations,
        env_config=EnvConfig(num_decks=args.num_decks, skip_immediate_terminal=True),
        seed=args.seed,
        split_seed=args.split_seed,
        exclude_group_dataset_dirs=tuple(args.exclude_dir),
        output_dir=args.output_dir,
        progress_interval=args.progress_interval,
        max_wall_time_sec=args.max_wall_time_sec,
    )
    meta = bundle.metadata
    print(f"Generated {meta['num_samples']} stratified samples in {meta['generation_time_sec']}s")
    print(f"Splits: {meta['split_counts']} | Strata: {meta['actual_strata_ratios']}")
    print(f"Dealer: {meta['dealer_bucket_ratios']} | MC SE mean={meta['label_precision']['mean_mc_std_error_per_unit']}")  # type: ignore[index]
    print(f"Excluded overlap: {meta['excluded_group_overlap']} | Zero leakage: {meta['leakage_verification']['verified_zero_leakage']}")  # type: ignore[index]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
