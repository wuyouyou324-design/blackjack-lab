"""Orchestrator for Blackjack Lab ML Improvement Phase (offline, reproducible, leakage-free).

Subcommands:
  - merge-shards: Merge stratified dataset shards into deduplicated Dataset v1.1 (exact 4,000).
  - train-supervised: Controlled 3-seed comparison (baseline / regret_weighted / ev_regret_combined).
  - train-rl: Controlled DQN (Double DQN, Sup-Init+Double DQN) & Tabular Q v2 experiments.
  - evaluate: Unified paired statistical evaluation on stratified_v1 test, formal_6d test,
              unseen_eval_v1, and live paired shoes; updates registry.json and renders SVG charts.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Sequence

import numpy as np

from app.ml.dataset import (
    DATASET_SCHEMA_VERSION,
    DatasetArrays,
    assign_group_split,
    load_dataset_arrays,
    verify_zero_leakage,
)
from app.ml.error_analysis import categorize_player_hand
from app.ml.registry import ModelRegistry
from app.ml.regret_eval import (
    RegretCompetitor,
    _record_to_tabular_key,
    build_basic_strategy_regret_competitor,
    build_dqn_regret_competitor,
    build_ev_maximizer_regret_competitor,
    build_random_regret_competitor,
    build_supervised_regret_competitor,
    build_tabular_q_regret_competitor,
    run_regret_first_evaluation,
    stream_jsonl_split_records,
)
from app.ml.regret_stats import compute_paired_difference, compute_single_state_regret
from app.ml.rl.dqn import DQNConfig
from app.ml.rl.tabular_q import TabularQConfig, TabularQLearningAgent
from app.ml.rl.trainer import train_dqn, train_tabular_q
from app.ml.state_encoder import FEATURE_DIM, FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from app.ml.stratified_dataset import DEFAULT_STRATA_RATIOS, compute_strata_quotas
from app.ml.supervised.agent import SupervisedNeuralAI
from app.ml.supervised.trainer import (
    SupervisedLossVariant,
    SupervisedTrainConfig,
    save_supervised_checkpoint,
    train_supervised_model,
)
from app.ml.svg_charts import render_paired_forest_svg, render_regret_comparison_svg
from app.ml.types import ACTION_ORDER, EnvConfig


def _dealer_bucket(up: str) -> str:
    if up in ("2", "3", "4", "5", "6"):
        return "dealer_2_6"
    if up in ("7", "8", "9"):
        return "dealer_7_9"
    if up == "A":
        return "dealer_A"
    return "dealer_10"


def cmd_merge_shards(
    shard_dirs: Sequence[str],
    output_dir: str,
    target_samples: int,
    split_seed: int,
    exclude_dirs: Sequence[str],
) -> dict[str, object]:
    excluded_groups: set[str] = set()
    for ref in exclude_dirs:
        ref_arr, _ = load_dataset_arrays(ref)
        for g in ref_arr.group_keys.tolist():
            excluded_groups.add(str(g))

    quotas = compute_strata_quotas(target_samples, DEFAULT_STRATA_RATIOS)
    seen_fps: set[str] = set()
    stratum_counts: Counter[str] = Counter()
    dealer_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    double_legal = 0
    dropped_dup = 0
    dropped_excl = 0
    dropped_quota = 0
    kept_records: list[dict[str, object]] = []
    overflow_records: list[dict[str, object]] = []
    first_meta: dict[str, object] | None = None

    for sd in shard_dirs:
        p = Path(sd)
        meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
        if first_meta is None:
            first_meta = meta
        with (p / "samples.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                fp = str(rec["state_fingerprint"])
                gk = str(rec["group_key"])
                if gk in excluded_groups:
                    dropped_excl += 1
                    continue
                if fp in seen_fps:
                    dropped_dup += 1
                    continue
                cat = categorize_player_hand(
                    int(rec["player_total"]),
                    is_soft=bool(rec["is_soft"]),
                    is_pair=bool(rec["is_pair"]),
                    is_split_hand=bool(rec["is_split_hand"]),
                )
                seen_fps.add(fp)
                if stratum_counts[cat] < quotas[cat]:
                    kept_records.append(rec)
                    stratum_counts[cat] += 1
                else:
                    overflow_records.append(rec)

    # Top up from deduplicated overflow if any stratum was slightly short
    while len(kept_records) < target_samples and overflow_records:
        rec = overflow_records.pop(0)
        cat = categorize_player_hand(
            int(rec["player_total"]),
            is_soft=bool(rec["is_soft"]),
            is_pair=bool(rec["is_pair"]),
            is_split_hand=bool(rec["is_split_hand"]),
        )
        kept_records.append(rec)
        stratum_counts[cat] += 1
    dropped_quota = len(overflow_records)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    n = len(kept_records)
    features = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    action_masks = np.zeros((n, 4), dtype=bool)
    action_evs = np.zeros((n, 4), dtype=np.float32)
    action_std_errors = np.zeros((n, 4), dtype=np.float32)
    action_method_codes = np.zeros((n, 4), dtype=np.int8)
    action_sim_counts = np.zeros((n, 4), dtype=np.int32)
    best_action_indices = np.zeros((n,), dtype=np.int64)
    split_names: list[str] = []
    group_keys: list[str] = []
    state_fps: list[str] = []

    with (out_path / "samples.jsonl").open("w", encoding="utf-8") as out_fh:
        for i, rec in enumerate(kept_records):
            gk = str(rec["group_key"])
            sp = assign_group_split(
                gk,
                split_seed=split_seed,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                unseen_ratio=0.0,
            )
            rec["sample_id"] = i
            rec["split"] = sp
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            features[i] = rec["features"]
            action_masks[i] = rec["action_mask"]
            action_evs[i] = rec["action_evs"]
            action_std_errors[i] = rec["action_std_errors"]
            action_sim_counts[i] = rec["action_sim_counts"]
            methods = rec["action_methods"]
            for j, m_str in enumerate(methods):
                if m_str == "exact_combinatorial":
                    action_method_codes[i, j] = 1
                elif m_str == "monte_carlo":
                    action_method_codes[i, j] = 2
                else:
                    action_method_codes[i, j] = 0
            best_action_indices[i] = int(rec["best_action_index"])
            split_names.append(sp)
            group_keys.append(gk)
            state_fps.append(str(rec["state_fingerprint"]))

            split_counts[sp] += 1
            dealer_counts[_dealer_bucket(str(rec["dealer_upcard"]))] += 1
            method_counts[str(rec["calculation_method"])] += 1
            action_counts[str(rec["best_action"])] += 1
            if bool(rec["action_mask"][2]):
                double_legal += 1

    split_arr = np.array(split_names, dtype="U16")
    group_arr = np.array(group_keys, dtype=object)
    fp_arr = np.array(state_fps, dtype="U64")
    leak = verify_zero_leakage(group_arr, fp_arr, split_arr)
    excl_overlap = len(set(group_keys) & excluded_groups)

    mc_mask = action_method_codes == 2
    exact_mask = action_method_codes == 1
    mc_ses = action_std_errors[mc_mask]
    denom = max(1, n)

    np.savez_compressed(
        out_path / "dataset.npz",
        features=features,
        action_masks=action_masks,
        action_evs=action_evs,
        action_std_errors=action_std_errors,
        action_method_codes=action_method_codes,
        action_sim_counts=action_sim_counts,
        best_action_indices=best_action_indices,
        split_names=split_arr,
        group_keys=group_arr,
        state_fingerprints=fp_arr,
    )

    assert first_meta is not None
    metadata: dict[str, object] = {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "env_schema_version": first_meta.get("env_schema_version"),
        "observation_schema_version": first_meta.get("observation_schema_version"),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_dim": FEATURE_DIM,
        "feature_names": list(FEATURE_NAMES),
        "action_order": [a.value for a in ACTION_ORDER],
        "sampling_strategy": "stratified_deduplicated_group_split_merged",
        "source_shards": list(shard_dirs),
        "source_seeds": [3030, 3031, 3032, 3033],
        "target_strata_ratios": dict(DEFAULT_STRATA_RATIOS),
        "target_strata_quotas": quotas,
        "actual_strata_counts": dict(stratum_counts),
        "actual_strata_ratios": {k: round(v / denom, 4) for k, v in sorted(stratum_counts.items())},
        "dealer_bucket_counts": dict(dealer_counts),
        "dealer_bucket_ratios": {k: round(v / denom, 4) for k, v in sorted(dealer_counts.items())},
        "double_down_legal_rate": round(double_legal / denom, 4),
        "oracle_model": first_meta.get("oracle_model"),
        "oracle_family": first_meta.get("oracle_family"),
        "oracle_mode": "auto",
        "oracle_num_simulations": first_meta.get("oracle_num_simulations"),
        "seed": 3030,
        "split_seed": split_seed,
        "excluded_reference_dirs": list(exclude_dirs),
        "excluded_group_overlap": excl_overlap,
        "dropped_duplicate_fingerprints": dropped_dup,
        "dropped_excluded_groups": dropped_excl,
        "dropped_excess_after_quota": dropped_quota,
        "env_config": first_meta.get("env_config"),
        "num_samples": n,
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
            "excluded_reference_group_overlap": excl_overlap,
        },
    }
    (out_path / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "num_samples": n,
        "splits": metadata["split_counts"],
        "strata": metadata["actual_strata_ratios"],
        "dealer": metadata["dealer_bucket_ratios"],
        "double_down_legal_rate": metadata["double_down_legal_rate"],
        "mc_se_mean": metadata["label_precision"]["mean_mc_std_error_per_unit"],  # type: ignore[index]
        "dropped_dup": dropped_dup,
        "excl_overlap": excl_overlap,
        "zero_leakage": leak["verified_zero_leakage"],
    }, indent=2), flush=True)
    return metadata


def cmd_train_supervised(
    dataset_dir: str,
    output_dir: str,
    seeds: Sequence[int],
    epochs: int,
) -> dict[str, object]:
    arrays, ds_meta = load_dataset_arrays(dataset_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    variants: list[tuple[str, SupervisedLossVariant, dict[str, float]]] = [
        ("baseline", "baseline", {}),
        ("regret_weighted", "regret_weighted", {"regret_weight_alpha": 4.0, "regret_weight_max": 4.0}),
        (
            "ev_regret_combined",
            "ev_regret_combined",
            {
                "regret_weight_alpha": 4.0,
                "regret_weight_max": 4.0,
                "soft_regret_weight": 0.75,
                "soft_regret_temperature": 0.5,
            },
        ),
    ]

    summary: dict[str, object] = {
        "dataset_dir": dataset_dir,
        "dataset_num_samples": len(arrays),
        "dataset_mc_se_mean": (ds_meta.get("label_precision") or {}).get("mean_mc_std_error_per_unit"),  # type: ignore[union-attr]
        "seeds": list(seeds),
        "epochs": epochs,
        "variants": {},
    }

    best_val_regret = float("inf")
    best_model_info: dict[str, object] = {}

    for label, loss_variant, extra_kw in variants:
        runs: list[dict[str, object]] = []
        val_regrets: list[float] = []
        val_agrees: list[float] = []
        val_maes: list[float] = []
        test_regrets: list[float] = []
        test_agrees: list[float] = []
        for seed in seeds:
            run_dir = out_root / label / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg = SupervisedTrainConfig(
                epochs=epochs,
                batch_size=64,
                learning_rate=1e-3,
                weight_decay=1e-4,
                policy_loss_weight=0.5,
                se_weight_scale=10.0,
                early_stopping_patience=12,
                hidden_dims=(128, 128),
                dropout=0.05,
                task_mode="dual",
                loss_variant=loss_variant,
                regret_weight_alpha=extra_kw.get("regret_weight_alpha", 4.0),
                regret_weight_max=extra_kw.get("regret_weight_max", 4.0),
                soft_regret_weight=extra_kw.get("soft_regret_weight", 0.75),
                soft_regret_temperature=extra_kw.get("soft_regret_temperature", 0.5),
                seed=seed,
                model_version=f"sup_{label}_strat_v1",
                num_threads=2,
            )
            res = train_supervised_model(arrays, config=cfg)
            paths = save_supervised_checkpoint(
                res,
                run_dir,
                checkpoint_name="best",
                dataset_metadata=ds_meta,
            )
            vm = res.split_metrics["val"]
            tm = res.split_metrics["test"]
            val_regrets.append(vm.mean_ev_regret)
            val_agrees.append(vm.oracle_agreement_rate)
            val_maes.append(vm.ev_mae)
            test_regrets.append(tm.mean_ev_regret)
            test_agrees.append(tm.oracle_agreement_rate)
            rec = {
                "seed": seed,
                "best_epoch": res.best_epoch,
                "epochs_completed": res.epochs_completed,
                "training_time_sec": round(res.training_time_sec, 4),
                "weights_path": paths["weights"],
                "metadata_path": paths["metadata"],
                "val": vm.to_dict(),
                "test": tm.to_dict(),
            }
            runs.append(rec)
            print(
                f"  [sup:{label} seed={seed}] ep={res.best_epoch}/{res.epochs_completed} "
                f"t={res.training_time_sec:.1f}s | val_regret={vm.mean_ev_regret:.4f} agree={vm.oracle_agreement_rate*100:.2f}% "
                f"| test_regret={tm.mean_ev_regret:.4f} agree={tm.oracle_agreement_rate*100:.2f}%",
                flush=True,
            )
            # Track best checkpoint STRICTLY by VAL mean_ev_regret (never peek at test!)
            if vm.mean_ev_regret < best_val_regret:
                best_val_regret = vm.mean_ev_regret
                best_model_info = {
                    "variant": label,
                    "seed": seed,
                    "val_mean_regret": round(vm.mean_ev_regret, 6),
                    "weights_path": paths["weights"],
                    "metadata_path": paths["metadata"],
                }

        summary["variants"][label] = {  # type: ignore[index]
            "loss_variant": loss_variant,
            "val_regret_mean": round(float(np.mean(val_regrets)), 6),
            "val_regret_std": round(float(np.std(val_regrets, ddof=1)) if len(val_regrets) > 1 else 0.0, 6),
            "val_agree_mean": round(float(np.mean(val_agrees)), 6),
            "val_mae_mean": round(float(np.mean(val_maes)), 6),
            "test_regret_mean": round(float(np.mean(test_regrets)), 6),
            "test_regret_std": round(float(np.std(test_regrets, ddof=1)) if len(test_regrets) > 1 else 0.0, 6),
            "test_agree_mean": round(float(np.mean(test_agrees)), 6),
            "runs": runs,
        }

    summary["best_selected_by_val"] = best_model_info
    (out_root / "supervised_comparison.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def cmd_train_rl(
    sup_summary_path: str,
    dqn_out_dir: str,
    tab_out_dir: str,
    dqn_episodes: int,
    dqn_seeds: Sequence[int],
    tab_episodes: int,
    tab_seeds: Sequence[int],
) -> dict[str, object]:
    sup_summary = json.loads(Path(sup_summary_path).read_text(encoding="utf-8"))
    best_sup = sup_summary["best_selected_by_val"]
    sup_weights = str(best_sup["weights_path"])
    sup_meta = str(best_sup["metadata_path"])

    env_cfg = EnvConfig(num_decks=6)
    dqn_root = Path(dqn_out_dir)
    dqn_root.mkdir(parents=True, exist_ok=True)
    tab_root = Path(tab_out_dir)
    tab_root.mkdir(parents=True, exist_ok=True)

    dqn_results: dict[str, list[dict[str, object]]] = {
        "double_dqn": [],
        "sup_init_double_dqn": [],
    }

    for seed in dqn_seeds:
        # Variant B: Double DQN from scratch
        cfg_b = DQNConfig(
            hidden_dims=(128, 128),
            gamma=1.0,
            learning_rate=5e-4,
            batch_size=64,
            replay_capacity=30000,
            min_replay_size=500,
            target_update_freq=200,
            train_freq=1,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_steps=max(1000, int(dqn_episodes * 1.3)),
            use_double_dqn=True,
            seed=seed,
            model_version="double_dqn_v1.1",
        )
        res_b = train_dqn(
            env_config=env_cfg,
            dqn_config=cfg_b,
            episodes=dqn_episodes,
            seed=seed,
            log_interval=max(500, dqn_episodes // 4),
            eval_episodes=1000,
            num_threads=2,
        )
        dir_b = dqn_root / "double_dqn" / f"seed_{seed}"
        paths_b = res_b.agent.save(
            dir_b,
            checkpoint_name="dqn",
            env_config=env_cfg,
            extra_metadata={
                "variant": "double_dqn",
                "replay_coverage": res_b.agent.replay.coverage_summary(),
                "eval_summary": res_b.eval_summary.to_dict() if res_b.eval_summary else None,
            },
        )
        dqn_results["double_dqn"].append({
            "seed": seed,
            "checkpoint_dir": str(dir_b),
            "training_time_sec": round(res_b.training_time_sec, 4),
            "episodes": res_b.episodes,
            "env_steps": res_b.env_steps,
            "grad_steps": res_b.grad_steps,
            "replay_coverage": res_b.agent.replay.coverage_summary(),
            "eval_summary": res_b.eval_summary.to_dict() if res_b.eval_summary else None,
            "paths": paths_b,
        })
        print(
            f"  [double_dqn seed={seed}] ep={res_b.episodes} grad={res_b.grad_steps} "
            f"t={res_b.training_time_sec:.1f}s eval_r={res_b.eval_summary.avg_reward_units:+.4f}",  # type: ignore[union-attr]
            flush=True,
        )

        # Variant C: Supervised Warm-Start + Double DQN (lower LR + gentler exploration)
        cfg_c = DQNConfig(
            hidden_dims=(128, 128),
            gamma=1.0,
            learning_rate=1e-4,
            batch_size=64,
            replay_capacity=30000,
            min_replay_size=500,
            target_update_freq=250,
            train_freq=1,
            eps_start=0.25,
            eps_end=0.03,
            eps_decay_steps=max(1000, int(dqn_episodes * 1.1)),
            use_double_dqn=True,
            seed=seed,
            model_version="sup_init_double_dqn_v1.1",
        )
        res_c = train_dqn(
            env_config=env_cfg,
            dqn_config=cfg_c,
            episodes=dqn_episodes,
            seed=seed,
            log_interval=max(500, dqn_episodes // 4),
            eval_episodes=1000,
            num_threads=2,
            supervised_init_weights=sup_weights,
            supervised_init_metadata=sup_meta,
        )
        dir_c = dqn_root / "sup_init_double_dqn" / f"seed_{seed}"
        paths_c = res_c.agent.save(
            dir_c,
            checkpoint_name="dqn",
            env_config=env_cfg,
            extra_metadata={
                "variant": "sup_init_double_dqn",
                "supervised_init": best_sup,
                "replay_coverage": res_c.agent.replay.coverage_summary(),
                "eval_summary": res_c.eval_summary.to_dict() if res_c.eval_summary else None,
            },
        )
        dqn_results["sup_init_double_dqn"].append({
            "seed": seed,
            "checkpoint_dir": str(dir_c),
            "training_time_sec": round(res_c.training_time_sec, 4),
            "episodes": res_c.episodes,
            "env_steps": res_c.env_steps,
            "grad_steps": res_c.grad_steps,
            "replay_coverage": res_c.agent.replay.coverage_summary(),
            "eval_summary": res_c.eval_summary.to_dict() if res_c.eval_summary else None,
            "paths": paths_c,
        })
        print(
            f"  [sup_init_double_dqn seed={seed}] ep={res_c.episodes} grad={res_c.grad_steps} "
            f"t={res_c.training_time_sec:.1f}s eval_r={res_c.eval_summary.avg_reward_units:+.4f}",  # type: ignore[union-attr]
            flush=True,
        )

    tab_results: list[dict[str, object]] = []
    for seed in tab_seeds:
        q_cfg = TabularQConfig(
            alpha=0.08,
            gamma=1.0,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_episodes=max(1000, int(tab_episodes * 0.8)),
            use_visit_decay_alpha=True,
            min_alpha=0.005,
            default_action_strategy="conservative_blackjack",
            key_mode="v2_compact_split",
            model_version="tabular_q_v2_compact_split",
        )
        res_t = train_tabular_q(
            env_config=env_cfg,
            q_config=q_cfg,
            episodes=tab_episodes,
            seed=seed,
            log_interval=max(2500, tab_episodes // 6),
            eval_episodes=1000,
        )
        ckpt_path = tab_root / f"tabular_q_v2_seed_{seed}.json"
        res_t.agent.save(
            ckpt_path,
            env_config=env_cfg,
            extra_metadata={
                "coverage_report": res_t.agent.coverage_report(),
                "eval_summary": res_t.eval_summary.to_dict() if res_t.eval_summary else None,
            },
        )
        cov = res_t.agent.coverage_report()
        tab_results.append({
            "seed": seed,
            "checkpoint_path": str(ckpt_path),
            "episodes": res_t.episodes,
            "training_time_sec": round(res_t.training_time_sec, 4),
            "total_updates": res_t.agent.total_updates,
            "coverage_report": cov,
            "eval_summary": res_t.eval_summary.to_dict() if res_t.eval_summary else None,
        })
        print(
            f"  [tabular_q_v2 seed={seed}] ep={res_t.episodes} states={cov['num_states']} "
            f"le3={cov['visits_le_3_ratio']*100:.1f}% ge11={cov['visits_ge_11_ratio']*100:.1f}% "
            f"t={res_t.training_time_sec:.1f}s eval_r={res_t.eval_summary.avg_reward_units:+.4f}",  # type: ignore[union-attr]
            flush=True,
        )

    out_summary = {
        "supervised_init_source": best_sup,
        "dqn_episodes": dqn_episodes,
        "dqn_results": dqn_results,
        "tabular_episodes": tab_episodes,
        "tabular_v2_results": tab_results,
    }
    (dqn_root.parent / "rl_experiments_summary.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out_summary


def analyze_tabular_visits_vs_regret(
    checkpoint_path: str,
    dataset_dir: str,
    dataset_split: str,
    *,
    override_default_strategy: str | None = None,
) -> dict[str, object]:
    agent, _ = TabularQLearningAgent.load(checkpoint_path)
    if override_default_strategy is not None:
        from dataclasses import replace

        agent.config = replace(agent.config, default_action_strategy=override_default_strategy)  # type: ignore[arg-type]

    buckets = {
        "0_unseen": [],
        "1_to_3": [],
        "4_to_10": [],
        "11_plus": [],
    }
    jsonl_path = Path(dataset_dir) / "samples.jsonl"
    from app.engine.enums import PlayerAction
    from app.ml.types import ACTION_TO_INDEX

    for batch in stream_jsonl_split_records(jsonl_path, split=dataset_split, batch_size=128):
        for rec in batch:
            legal = [PlayerAction(str(a)) for a in (rec.get("legal_actions") or [])]
            if not legal:
                continue
            mask = [bool(x) for x in (rec.get("action_mask") or [])]
            evs = [float(x) for x in (rec.get("action_evs") or [])]
            total = int(rec.get("player_total", 12))
            s_key, _ = _record_to_tabular_key(rec, key_mode=agent.config.key_mode)
            visits = agent.get_total_visits(s_key)
            if s_key not in agent.q_table:
                chosen = agent.choose_default_action(legal, player_total=total)
            else:
                q_row = agent.get_q_values(s_key)
                best_val = max(q_row[ACTION_TO_INDEX[a]] for a in legal)
                best_actions = [a for a in legal if q_row[ACTION_TO_INDEX[a]] == best_val]
                chosen = (
                    best_actions[0]
                    if len(best_actions) == 1
                    else agent.choose_default_action(legal, player_total=total, best_actions=best_actions)
                )
            chosen_idx = ACTION_TO_INDEX[chosen]
            regret, best_idx, _, _ = compute_single_state_regret(
                evs, mask, chosen_idx, stored_best_index=int(rec.get("best_action_index", 0))
            )
            item = (regret, int(chosen_idx != best_idx))
            if visits == 0:
                buckets["0_unseen"].append(item)
            elif visits <= 3:
                buckets["1_to_3"].append(item)
            elif visits <= 10:
                buckets["4_to_10"].append(item)
            else:
                buckets["11_plus"].append(item)

    result: dict[str, object] = {}
    for name, items in buckets.items():
        if not items:
            result[name] = {"n": 0, "error_rate": 0.0, "mean_regret": 0.0}
        else:
            result[name] = {
                "n": len(items),
                "error_rate": round(sum(e for _, e in items) / len(items), 4),
                "mean_regret": round(sum(r for r, _ in items) / len(items), 4),
            }
    return {
        "checkpoint": checkpoint_path,
        "key_mode": agent.config.key_mode,
        "default_action_strategy": agent.config.default_action_strategy,
        "coverage": agent.coverage_report(),
        "visit_buckets": result,
    }


def _build_tabular_ablation_competitor(
    checkpoint_path: str,
    *,
    name: str,
    default_strategy: str,
) -> RegretCompetitor:
    from dataclasses import replace
    from app.engine.enums import PlayerAction
    from app.ml.types import ACTION_TO_INDEX

    agent, meta = TabularQLearningAgent.load(checkpoint_path, name=name)
    agent.config = replace(agent.config, default_action_strategy=default_strategy)  # type: ignore[arg-type]

    def _dec_rec(rec: dict[str, object]):
        legal = [PlayerAction(str(a)) for a in (rec.get("legal_actions") or [])]
        if not legal:
            return None, None, "no_legal_actions"
        s_key, mode = _record_to_tabular_key(rec, key_mode=agent.config.key_mode)
        total = int(rec.get("player_total", 12))
        q_row = agent.get_q_values(s_key)
        if s_key not in agent.q_table:
            chosen = agent.choose_default_action(legal, player_total=total)
        else:
            best_val = max(q_row[ACTION_TO_INDEX[a]] for a in legal)
            best_actions = [a for a in legal if q_row[ACTION_TO_INDEX[a]] == best_val]
            chosen = (
                best_actions[0]
                if len(best_actions) == 1
                else agent.choose_default_action(legal, player_total=total, best_actions=best_actions)
            )
        return chosen, {a.value: float(q_row[ACTION_TO_INDEX[a]]) for a in legal}, mode

    return RegretCompetitor(
        name=name,
        model_family="tabular_rl",
        model_version=f"{agent.config.model_version}_{default_strategy}",
        checkpoint_path=checkpoint_path,
        training_time_sec=float(meta.get("training_time_sec", 0.0)),
        decide_live_fn=lambda obs: agent.decide(obs).chosen_action,
        decide_record_fn=_dec_rec,
        extra={"key_mode": agent.config.key_mode, "default_action_strategy": default_strategy},
    )


def cmd_evaluate(
    sup_summary_path: str,
    rl_summary_path: str,
    output_dir: str,
    eval_episodes: int = 2000,
    eval_seed: int = 9001,
) -> dict[str, object]:
    sup_sum = json.loads(Path(sup_summary_path).read_text(encoding="utf-8"))
    rl_sum = json.loads(Path(rl_summary_path).read_text(encoding="utf-8"))
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Pick representative seed-2026 checkpoints + aggregate ALL seeds separately
    def _sup_ckpt(variant: str, seed: int) -> tuple[str, str]:
        for run in sup_sum["variants"][variant]["runs"]:
            if int(run["seed"]) == seed:
                return str(run["weights_path"]), str(run["metadata_path"])
        raise KeyError(f"Missing supervised {variant} seed={seed}")

    def _dqn_dir(variant: str, seed: int) -> str:
        for run in rl_sum["dqn_results"][variant]:
            if int(run["seed"]) == seed:
                return str(run["checkpoint_dir"])
        raise KeyError(f"Missing dqn {variant} seed={seed}")

    tab_v2_ckpt = str(rl_sum["tabular_v2_results"][0]["checkpoint_path"])
    tab_v1_ckpt = "ml_artifacts/long_runs/tabular_q/best.json"

    # Build primary comparison roster (seed 2026 for clean 1:1 paired testing)
    s_base_w, s_base_m = _sup_ckpt("baseline", 2026)
    s_rw_w, s_rw_m = _sup_ckpt("regret_weighted", 2026)
    s_comb_w, s_comb_m = _sup_ckpt("ev_regret_combined", 2026)
    d_ddqn = _dqn_dir("double_dqn", 2026)
    d_sup = _dqn_dir("sup_init_double_dqn", 2026)

    competitors = [
        build_ev_maximizer_regret_competitor(),
        build_basic_strategy_regret_competitor(),
        build_supervised_regret_competitor(
            "ml_artifacts/long_runs/supervised/best/model.pt",
            "ml_artifacts/long_runs/supervised/best/model.meta.json",
            name="SupNN Old Baseline (formal_6d)",
        ),
        build_supervised_regret_competitor(s_base_w, s_base_m, name="SupNN A: Baseline (strat_v1)"),
        build_supervised_regret_competitor(s_rw_w, s_rw_m, name="SupNN B: Regret-Weighted"),
        build_supervised_regret_competitor(s_comb_w, s_comb_m, name="SupNN C: EV+Regret Combined"),
        build_dqn_regret_competitor("ml_artifacts/long_runs/dqn/best", name="DQN A: Old Baseline"),
        build_dqn_regret_competitor(d_ddqn, name="DQN B: Double DQN"),
        build_dqn_regret_competitor(d_sup, name="DQN C: Sup-Init + Double DQN"),
        build_tabular_q_regret_competitor(tab_v1_ckpt, name="Tabular Q A: Old v1 (first_legal)"),
        _build_tabular_ablation_competitor(
            tab_v1_ckpt,
            name="Tabular Q B: v1 + Safe Default",
            default_strategy="conservative_blackjack",
        ),
        build_tabular_q_regret_competitor(tab_v2_ckpt, name="Tabular Q C: v2 Compact+Split"),
        build_random_regret_competitor(seed=eval_seed),
    ]

    datasets_to_eval = [
        ("unseen_eval_v1", "ml_artifacts/datasets/unseen_eval_v1", "unseen", eval_episodes),
        ("stratified_v1_test", "ml_artifacts/datasets/stratified_v1", "test", 0),
        ("formal_6d_test", "ml_artifacts/datasets/formal_6d", "test", 0),
    ]

    all_reports: dict[str, object] = {}
    for tag, ds_dir, split_name, n_ep in datasets_to_eval:
        print(f"Running evaluation on {tag} (split={split_name}, live_ep={n_ep})...", flush=True)
        rep = run_regret_first_evaluation(
            competitors,
            dataset_dir=ds_dir,
            dataset_split=split_name,
            eval_episodes=n_ep,
            eval_seed=eval_seed,
            reference_model_name="SupNN A: Baseline (strat_v1)",
            output_dir=out_root / tag,
            generate_charts=True,
        )
        all_reports[tag] = rep

    # Multi-seed Supervised NN evaluation on ALL 3 datasets (strictly paired across seeds)
    multiseed_sup: dict[str, object] = {}
    for tag, ds_dir, split_name, _ in datasets_to_eval:
        ms_comps: list[RegretCompetitor] = []
        for variant in ("baseline", "regret_weighted", "ev_regret_combined"):
            for run in sup_sum["variants"][variant]["runs"]:
                sd = int(run["seed"])
                ms_comps.append(
                    build_supervised_regret_competitor(
                        str(run["weights_path"]),
                        str(run["metadata_path"]),
                        name=f"{variant}__seed_{sd}",
                    )
                )
        # Also include old formal_6d 3-seed baseline for direct dataset effect comparison
        for sd in (2026, 2027, 2028):
            p_w = f"ml_artifacts/experiments/sup_multiseed/seed_{sd}/model.pt"
            p_m = f"ml_artifacts/experiments/sup_multiseed/seed_{sd}/model.meta.json"
            if Path(p_w).exists():
                ms_comps.append(
                    build_supervised_regret_competitor(p_w, p_m, name=f"old_formal6d__seed_{sd}")
                )

        ms_rep = run_regret_first_evaluation(
            ms_comps,
            dataset_dir=ds_dir,
            dataset_split=split_name,
            eval_episodes=0,
            eval_seed=eval_seed,
            generate_charts=False,
        )
        by_group: dict[str, list[dict[str, float]]] = {}
        for m in ms_rep["models"]:  # type: ignore[attr-defined]
            grp = str(m["model_name"]).split("__seed_")[0]
            rs = m["regret_summary"]
            by_group.setdefault(grp, []).append({
                "mean_regret": rs["mean_regret"],
                "median_regret": rs["median_regret"],
                "p95_regret": rs["p95_regret"],
                "agree_strict": rs["oracle_agreement_rate"],
                "agree_noise": rs["noise_adjusted_agreement_rate"],
                "ev_mae": rs["ev_mae"],
                "ev_rmse": rs["ev_rmse"],
            })
        agg: dict[str, object] = {}
        for grp, rows in by_group.items():
            agg[grp] = {
                "n_seeds": len(rows),
                "mean_regret_mean": round(float(np.mean([r["mean_regret"] for r in rows])), 6),
                "mean_regret_std": round(float(np.std([r["mean_regret"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0, 6),
                "p95_regret_mean": round(float(np.mean([r["p95_regret"] for r in rows])), 6),
                "agree_strict_mean": round(float(np.mean([r["agree_strict"] for r in rows])), 6),
                "agree_noise_mean": round(float(np.mean([r["agree_noise"] for r in rows])), 6),
                "ev_mae_mean": round(float(np.mean([r["ev_mae"] for r in rows])), 6),
                "ev_rmse_mean": round(float(np.mean([r["ev_rmse"] for r in rows])), 6),
            }
        multiseed_sup[tag] = agg

    # Multi-seed DQN evaluation on unseen_eval_v1 + stratified_v1_test
    multiseed_dqn: dict[str, object] = {}
    for tag, ds_dir, split_name in [
        ("unseen_eval_v1", "ml_artifacts/datasets/unseen_eval_v1", "unseen"),
        ("stratified_v1_test", "ml_artifacts/datasets/stratified_v1", "test"),
    ]:
        dqn_comps: list[RegretCompetitor] = []
        for variant in ("double_dqn", "sup_init_double_dqn"):
            for run in rl_sum["dqn_results"][variant]:
                sd = int(run["seed"])
                dqn_comps.append(
                    build_dqn_regret_competitor(
                        str(run["checkpoint_dir"]),
                        name=f"{variant}__seed_{sd}",
                    )
                )
        dqn_rep = run_regret_first_evaluation(
            dqn_comps,
            dataset_dir=ds_dir,
            dataset_split=split_name,
            eval_episodes=0,
            eval_seed=eval_seed,
            generate_charts=False,
        )
        by_g: dict[str, list[dict[str, float]]] = {}
        for m in dqn_rep["models"]:  # type: ignore[attr-defined]
            grp = str(m["model_name"]).split("__seed_")[0]
            rs = m["regret_summary"]
            by_g.setdefault(grp, []).append({
                "mean_regret": rs["mean_regret"],
                "p95_regret": rs["p95_regret"],
                "agree_strict": rs["oracle_agreement_rate"],
            })
        multiseed_dqn[tag] = {
            grp: {
                "n_seeds": len(rows),
                "mean_regret_mean": round(float(np.mean([r["mean_regret"] for r in rows])), 6),
                "mean_regret_std": round(float(np.std([r["mean_regret"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0, 6),
                "p95_regret_mean": round(float(np.mean([r["p95_regret"] for r in rows])), 6),
                "agree_strict_mean": round(float(np.mean([r["agree_strict"] for r in rows])), 6),
            }
            for grp, rows in by_g.items()
        }

    # Tabular Q visitation vs error analysis on unseen_eval_v1
    tab_visits = {
        "v1_first_legal": analyze_tabular_visits_vs_regret(
            tab_v1_ckpt, "ml_artifacts/datasets/unseen_eval_v1", "unseen"
        ),
        "v1_safe_default": analyze_tabular_visits_vs_regret(
            tab_v1_ckpt,
            "ml_artifacts/datasets/unseen_eval_v1",
            "unseen",
            override_default_strategy="conservative_blackjack",
        ),
        "v2_compact_split": analyze_tabular_visits_vs_regret(
            tab_v2_ckpt, "ml_artifacts/datasets/unseen_eval_v1", "unseen"
        ),
    }

    # Targeted paired tests specifically addressing key comparisons on unseen_eval_v1
    def _paired_regret_map(ds_dir: str, split: str, comp_a: RegretCompetitor, comp_b: RegretCompetitor) -> dict[str, object]:
        rep = run_regret_first_evaluation(
            [comp_a, comp_b],
            dataset_dir=ds_dir,
            dataset_split=split,
            eval_episodes=0,
            eval_seed=eval_seed,
            reference_model_name=comp_a.name,
            generate_charts=False,
        )
        return rep["paired_regret_comparisons"][0]  # type: ignore[index]

    key_paired_tests = {
        "unseen_sup_B_minus_A": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            build_supervised_regret_competitor(s_rw_w, s_rw_m, name="SupNN B: Regret-Weighted"),
            build_supervised_regret_competitor(s_base_w, s_base_m, name="SupNN A: Baseline (strat_v1)"),
        ),
        "unseen_sup_C_minus_A": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            build_supervised_regret_competitor(s_comb_w, s_comb_m, name="SupNN C: EV+Regret Combined"),
            build_supervised_regret_competitor(s_base_w, s_base_m, name="SupNN A: Baseline (strat_v1)"),
        ),
        "unseen_sup_A_strat_minus_old_formal6d": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            build_supervised_regret_competitor(s_base_w, s_base_m, name="SupNN A: Baseline (strat_v1)"),
            build_supervised_regret_competitor(
                "ml_artifacts/long_runs/supervised/best/model.pt",
                "ml_artifacts/long_runs/supervised/best/model.meta.json",
                name="SupNN Old Baseline (formal_6d)",
            ),
        ),
        "unseen_dqn_B_double_minus_A_old": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            build_dqn_regret_competitor(d_ddqn, name="DQN B: Double DQN"),
            build_dqn_regret_competitor("ml_artifacts/long_runs/dqn/best", name="DQN A: Old Baseline"),
        ),
        "unseen_dqn_C_supinit_minus_A_old": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            build_dqn_regret_competitor(d_sup, name="DQN C: Sup-Init + Double DQN"),
            build_dqn_regret_competitor("ml_artifacts/long_runs/dqn/best", name="DQN A: Old Baseline"),
        ),
        "unseen_dqn_C_supinit_minus_B_double": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            build_dqn_regret_competitor(d_sup, name="DQN C: Sup-Init + Double DQN"),
            build_dqn_regret_competitor(d_ddqn, name="DQN B: Double DQN"),
        ),
        "unseen_tab_B_safedef_minus_A_old": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            _build_tabular_ablation_competitor(tab_v1_ckpt, name="Tabular Q B: v1 + Safe Default", default_strategy="conservative_blackjack"),
            build_tabular_q_regret_competitor(tab_v1_ckpt, name="Tabular Q A: Old v1 (first_legal)"),
        ),
        "unseen_tab_C_v2_minus_A_old": _paired_regret_map(
            "ml_artifacts/datasets/unseen_eval_v1", "unseen",
            build_tabular_q_regret_competitor(tab_v2_ckpt, name="Tabular Q C: v2 Compact+Split"),
            build_tabular_q_regret_competitor(tab_v1_ckpt, name="Tabular Q A: Old v1 (first_legal)"),
        ),
        "strat_test_sup_B_minus_A": _paired_regret_map(
            "ml_artifacts/datasets/stratified_v1", "test",
            build_supervised_regret_competitor(s_rw_w, s_rw_m, name="SupNN B: Regret-Weighted"),
            build_supervised_regret_competitor(s_base_w, s_base_m, name="SupNN A: Baseline (strat_v1)"),
        ),
        "strat_test_sup_C_minus_A": _paired_regret_map(
            "ml_artifacts/datasets/stratified_v1", "test",
            build_supervised_regret_competitor(s_comb_w, s_comb_m, name="SupNN C: EV+Regret Combined"),
            build_supervised_regret_competitor(s_base_w, s_base_m, name="SupNN A: Baseline (strat_v1)"),
        ),
    }

    # Generate focused paired forest chart for key improvement comparisons
    render_paired_forest_svg(
        list(key_paired_tests.values()),
        title="ML Improvement Phase — Key Paired Regret Differences (A − B)",
        subtitle="Negative = improvement candidate (A) lowers regret vs comparator (B). Zero crossed = inconclusive.",
        output_path=out_root / "charts" / "improvement_paired_regret.svg",
    )

    final_bundle = {
        "multiseed_supervised": multiseed_sup,
        "multiseed_dqn": multiseed_dqn,
        "key_paired_tests": key_paired_tests,
        "tabular_visit_analysis": tab_visits,
        "unseen_models_summary": all_reports["unseen_eval_v1"]["models"],  # type: ignore[index]
        "stratified_test_models_summary": all_reports["stratified_v1_test"]["models"],  # type: ignore[index]
        "formal_6d_test_models_summary": all_reports["formal_6d_test"]["models"],  # type: ignore[index]
    }
    (out_root / "improvement_summary.json").write_text(
        json.dumps(final_bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Register improved checkpoints in ml_artifacts/registry.json (non-destructively)
    registry = ModelRegistry("ml_artifacts/registry.json")
    env_dict = EnvConfig(num_decks=6).to_dict()
    for label in ("baseline", "regret_weighted", "ev_regret_combined"):
        w_p, m_p = _sup_ckpt(label, 2026)
        unseen_row = next(
            r for r in all_reports["unseen_eval_v1"]["models"]  # type: ignore[index]
            if r["checkpoint_path"] == w_p
        )
        registry.register(
            model_family="supervised_nn",
            model_version=f"sup_{label}_strat_v1",
            seed=2026,
            env_config=env_dict,
            artifact_paths={"weights": w_p, "metadata": m_p, "dataset": "ml_artifacts/datasets/stratified_v1"},
            training_time_sec=unseen_row["training_time_sec"] or 0.0,
            metrics={
                "unseen_v1_mean_regret": unseen_row["regret_summary"]["mean_regret"],
                "unseen_v1_agree": unseen_row["regret_summary"]["oracle_agreement_rate"],
                "live_avg_reward_units": unseen_row["live_reward_validation"]["avg_reward_units"],
            },
            notes="ML Improvement Phase (seed 2026 representative; full 3-seed in improvement_summary.json)",
        )
    for var_key, var_ver, d_path in [
        ("double_dqn", "double_dqn_v1.1", d_ddqn),
        ("sup_init_double_dqn", "sup_init_double_dqn_v1.1", d_sup),
    ]:
        unseen_row = next(
            r for r in all_reports["unseen_eval_v1"]["models"]  # type: ignore[index]
            if var_ver == r["model_version"]
        )
        registry.register(
            model_family="deep_rl",
            model_version=var_ver,
            seed=2026,
            env_config=env_dict,
            artifact_paths={"checkpoint_dir": d_path, "online_weights": f"{d_path}/dqn.online.pt"},
            training_time_sec=unseen_row["training_time_sec"] or 0.0,
            metrics={
                "unseen_v1_mean_regret": unseen_row["regret_summary"]["mean_regret"],
                "unseen_v1_agree": unseen_row["regret_summary"]["oracle_agreement_rate"],
                "live_avg_reward_units": unseen_row["live_reward_validation"]["avg_reward_units"],
            },
            notes="ML Improvement Phase (seed 2026 representative; 2-seed stats in improvement_summary.json)",
        )
    tab_row = next(
        r for r in all_reports["unseen_eval_v1"]["models"]  # type: ignore[index]
        if r["checkpoint_path"] == tab_v2_ckpt
    )
    registry.register(
        model_family="tabular_rl",
        model_version="tabular_q_v2_compact_split",
        seed=int(rl_sum["tabular_v2_results"][0]["seed"]),
        env_config=env_dict,
        artifact_paths={"checkpoint": tab_v2_ckpt},
        training_time_sec=tab_row["training_time_sec"] or 0.0,
        metrics={
            "unseen_v1_mean_regret": tab_row["regret_summary"]["mean_regret"],
            "unseen_v1_agree": tab_row["regret_summary"]["oracle_agreement_rate"],
            "live_avg_reward_units": tab_row["live_reward_validation"]["avg_reward_units"],
        },
        notes="ML Improvement Phase: v2_compact_split key mode + conservative_blackjack unvisited default (30k ep)",
    )

    print("Evaluation & registry update complete!", flush=True)
    return final_bundle


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("merge-shards")
    p_m.add_argument("--shards", nargs="+", required=True)
    p_m.add_argument("--output-dir", default="ml_artifacts/datasets/stratified_v1")
    p_m.add_argument("--target-samples", type=int, default=4000)
    p_m.add_argument("--split-seed", type=int, default=3030)
    p_m.add_argument("--exclude-dir", nargs="*", default=["ml_artifacts/datasets/unseen_eval_v1"])

    p_s = sub.add_parser("train-supervised")
    p_s.add_argument("--dataset-dir", default="ml_artifacts/datasets/stratified_v1")
    p_s.add_argument("--output-dir", default="ml_artifacts/improvements/supervised")
    p_s.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    p_s.add_argument("--epochs", type=int, default=60)

    p_r = sub.add_parser("train-rl")
    p_r.add_argument("--sup-summary", default="ml_artifacts/improvements/supervised/supervised_comparison.json")
    p_r.add_argument("--dqn-out-dir", default="ml_artifacts/improvements/dqn")
    p_r.add_argument("--tab-out-dir", default="ml_artifacts/improvements/tabular_q")
    p_r.add_argument("--dqn-episodes", type=int, default=8000)
    p_r.add_argument("--dqn-seeds", nargs="+", type=int, default=[2026, 2027])
    p_r.add_argument("--tab-episodes", type=int, default=30000)
    p_r.add_argument("--tab-seeds", nargs="+", type=int, default=[2026])

    p_e = sub.add_parser("evaluate")
    p_e.add_argument("--sup-summary", default="ml_artifacts/improvements/supervised/supervised_comparison.json")
    p_e.add_argument("--rl-summary", default="ml_artifacts/improvements/rl_experiments_summary.json")
    p_e.add_argument("--output-dir", default="ml_artifacts/evaluations/improvement_phase")
    p_e.add_argument("--eval-episodes", type=int, default=2000)
    p_e.add_argument("--eval-seed", type=int, default=9001)

    args = parser.parse_args()
    if args.cmd == "merge-shards":
        cmd_merge_shards(args.shards, args.output_dir, args.target_samples, args.split_seed, args.exclude_dir)
    elif args.cmd == "train-supervised":
        cmd_train_supervised(args.dataset_dir, args.output_dir, args.seeds, args.epochs)
    elif args.cmd == "train-rl":
        cmd_train_rl(
            args.sup_summary, args.dqn_out_dir, args.tab_out_dir,
            args.dqn_episodes, args.dqn_seeds, args.tab_episodes, args.tab_seeds,
        )
    elif args.cmd == "evaluate":
        cmd_evaluate(args.sup_summary, args.rl_summary, args.output_dir, args.eval_episodes, args.eval_seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
