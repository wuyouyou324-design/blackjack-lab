"""Reproducible offline multi-seed experiment runner & CLI (Phase 5).

Orchestrates already-built Phase 2-4 modules without duplicating logic:
- Dataset generation (`app.ml.dataset`) with leakage-free Group Split.
- Supervised Neural AI (`app.ml.supervised.trainer`) with early stopping & best checkpoint.
- Tabular Q-Learning (`app.ml.rl.trainer.train_tabular_q`) with periodic checkpoints.
- DQN (`app.ml.rl.trainer.train_dqn`) with replay buffer, target updates, max grad steps & checkpoints.
- Unified Evaluation Arena (`app.ml.evaluation`) on paired shoes & held-out dataset splits.
- Registry tracking (`app.ml.registry`).

Resource limits are calibrated for a 2 CPU core / 4 GiB RAM environment and strictly
run offline (never imported by or blocking FastAPI's asyncio event loop).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Sequence

from app.ml.dataset import (
    generate_oracle_dataset,
    load_dataset_arrays,
    save_dataset_bundle,
)
from app.ml.evaluation import (
    EvaluationCompetitor,
    EvaluationReport,
    evaluate_models,
    make_basic_strategy_competitor,
    make_dqn_competitor,
    make_ev_maximizer_competitor,
    make_oracle_competitor,
    make_random_competitor,
    make_supervised_competitor,
    make_tabular_q_competitor,
)
from app.ml.registry import ModelRegistry
from app.ml.rl.dqn import DQNConfig
from app.ml.rl.tabular_q import TabularQConfig
from app.ml.rl.trainer import train_dqn, train_tabular_q
from app.ml.seeds import DEFAULT_MASTER_SEED
from app.ml.supervised.trainer import (
    SupervisedTrainConfig,
    save_supervised_checkpoint,
    train_supervised_model,
)
from app.ml.types import EnvConfig

# Default safety guardrails tuned for 2 CPU cores / 4 GiB RAM (override explicitly via CLI flags).
DEFAULT_CPU_THREADS: int = 2
MAX_RECOMMENDED_DATASET_SAMPLES: int = 20000
MAX_RECOMMENDED_REPLAY_CAPACITY: int = 50000
MAX_RECOMMENDED_RL_EPISODES: int = 200000
DEFAULT_SEEDS: tuple[int, ...] = (2026, 2027, 2028)


def _check_resource_limits(
    *,
    num_samples: int | None = None,
    episodes: int | None = None,
    replay_capacity: int | None = None,
    allow_large: bool = False,
) -> None:
    if allow_large:
        return
    if num_samples is not None and num_samples > MAX_RECOMMENDED_DATASET_SAMPLES:
        raise ValueError(
            f"num_samples={num_samples} exceeds 2-CPU/4GB safe default "
            f"({MAX_RECOMMENDED_DATASET_SAMPLES}). Pass --allow-large to override."
        )
    if episodes is not None and episodes > MAX_RECOMMENDED_RL_EPISODES:
        raise ValueError(
            f"episodes={episodes} exceeds 2-CPU/4GB safe default "
            f"({MAX_RECOMMENDED_RL_EPISODES}). Pass --allow-large to override."
        )
    if replay_capacity is not None and replay_capacity > MAX_RECOMMENDED_REPLAY_CAPACITY:
        raise ValueError(
            f"replay_capacity={replay_capacity} exceeds 2-CPU/4GB safe default "
            f"({MAX_RECOMMENDED_REPLAY_CAPACITY}). Pass --allow-large to override."
        )


def _mean_std_se(values: Sequence[float]) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"n": 0.0, "mean": 0.0, "std": 0.0, "se": 0.0}
    mean = sum(values) / n
    if n == 1:
        return {"n": 1.0, "mean": round(mean, 6), "std": 0.0, "se": 0.0}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(var)
    se = math.sqrt(var / n)
    return {
        "n": float(n),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "se": round(se, 6),
    }


def aggregate_multiseed_metrics(
    reports: Sequence[EvaluationReport],
) -> dict[str, dict[str, object]]:
    """Aggregate per-model metrics (mean, std, SE) across repeated multi-seed runs."""
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    family_map: dict[str, str] = {}
    for rep in reports:
        for res in rep.results:
            grouped[res.model_name].append(res.to_dict())
            family_map[res.model_name] = res.model_family

    scalar_fields = (
        "avg_reward_units",
        "ev_percent",
        "std_error_units",
        "win_rate",
        "loss_rate",
        "push_rate",
        "bust_rate",
        "avg_inference_latency_ms",
        "training_time_sec",
        "ev_mae",
        "ev_rmse",
        "oracle_agreement_rate",
        "mean_ev_regret",
    )
    summary: dict[str, dict[str, object]] = {}
    for name, rows in grouped.items():
        stats: dict[str, object] = {
            "model_family": family_map[name],
            "num_seeds": len(rows),
            "total_illegal_actions": sum(int(r.get("illegal_action_count") or 0) for r in rows),
        }
        for field in scalar_fields:
            vals = [float(r[field]) for r in rows if r.get(field) is not None]
            if vals:
                stats[field] = _mean_std_se(vals)
        summary[name] = stats
    return summary


def _make_env_config(args: argparse.Namespace) -> EnvConfig:
    return EnvConfig(
        num_decks=args.num_decks,
        penetration=args.penetration,
        stand_on_soft_17=not args.h17,
        allow_double_after_split=not args.no_das,
        dealer_peek_for_blackjack=not args.no_peek,
        skip_immediate_terminal=False,
    )


def _cmd_dataset(args: argparse.Namespace) -> int:
    _check_resource_limits(num_samples=args.samples, allow_large=args.allow_large)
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
        max_oracle_cache_size=args.max_cache_size,
        progress_interval=args.progress_interval,
    )
    paths = save_dataset_bundle(bundle, args.output_dir)
    meta = bundle.metadata
    print(f"Dataset generated: {meta['num_samples']} samples in {meta['generation_time_sec']}s")
    print(f"Splits: {meta['split_counts']} | Zero-leakage: {meta['leakage_verification']['verified_zero_leakage']}")  # type: ignore[index]
    print(f"Methods: {meta['calculation_method_counts']}")
    print(f"Saved: {paths['npz']}")
    return 0


def _cmd_supervised(args: argparse.Namespace) -> int:
    arrays, ds_meta = load_dataset_arrays(args.dataset_dir)
    registry = ModelRegistry(args.registry)
    all_summaries: list[dict[str, object]] = []
    out_root = Path(args.output_dir)

    for seed in args.seeds:
        seed_dir = out_root / f"seed_{seed}"
        cfg = SupervisedTrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            policy_loss_weight=args.policy_weight,
            dropout=args.dropout,
            early_stopping_patience=args.patience,
            hidden_dims=tuple(args.hidden),
            task_mode=args.task_mode,
            seed=seed,
            model_version=args.model_version,
            num_threads=args.num_threads,
        )
        res = train_supervised_model(arrays, config=cfg)
        paths = save_supervised_checkpoint(res, seed_dir, dataset_metadata=ds_meta)
        summary = res.to_summary_dict()
        all_summaries.append(summary)

        registry.register(
            model_family="supervised_nn",
            model_version=cfg.model_version,
            seed=seed,
            env_config=ds_meta.get("env_config", {}),  # type: ignore[arg-type]
            artifact_paths=paths,
            metrics={k: v.to_dict() for k, v in res.split_metrics.items()},
            training_time_sec=res.training_time_sec,
            notes=f"dataset={args.dataset_dir}, best_epoch={res.best_epoch}/{res.epochs_completed}",
        )
        print(
            f"[supervised seed={seed}] best_epoch={res.best_epoch}/{res.epochs_completed} "
            f"time={res.training_time_sec:.2f}s"
        )
        for s_name, m in res.split_metrics.items():
            print(
                f"  [{s_name}] n={m.num_samples} mae={m.ev_mae:.4f} "
                f"agree={m.oracle_agreement_rate * 100:.2f}% regret={m.mean_ev_regret:.4f} "
                f"illegal={m.illegal_action_count}"
            )

    (out_root / "supervised_runs.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


def _cmd_tabular_q(args: argparse.Namespace) -> int:
    _check_resource_limits(episodes=args.episodes, allow_large=args.allow_large)
    env_cfg = _make_env_config(args)
    registry = ModelRegistry(args.registry)
    out_root = Path(args.output_dir)
    all_summaries: list[dict[str, object]] = []

    for seed in args.seeds:
        seed_dir = out_root / f"seed_{seed}"
        q_cfg = TabularQConfig(
            alpha=args.alpha,
            gamma=args.gamma,
            eps_start=args.eps_start,
            eps_end=args.eps_end,
            eps_decay_episodes=args.eps_decay_episodes or max(1, int(args.episodes * 0.8)),
            use_visit_decay_alpha=not args.fixed_alpha,
            model_version=args.model_version,
        )
        res = train_tabular_q(
            env_config=env_cfg,
            q_config=q_cfg,
            episodes=args.episodes,
            seed=seed,
            log_interval=args.log_interval,
            eval_episodes=args.eval_episodes,
            eval_interval=args.eval_interval,
            checkpoint_dir=seed_dir / "checkpoints",
            checkpoint_interval=args.checkpoint_interval,
        )
        final_path = res.agent.save(
            seed_dir / "tabular_q.json",
            env_config=env_cfg,
            extra_metadata={"eval_summary": res.eval_summary.to_dict() if res.eval_summary else None},
        )
        summary = res.to_summary_dict()
        all_summaries.append(summary)
        registry.register(
            model_family="tabular_rl",
            model_version=q_cfg.model_version,
            seed=seed,
            env_config=env_cfg.to_dict(),
            artifact_paths={"checkpoint": final_path},
            metrics={
                "num_states_visited": res.num_states_visited,
                "eval_summary": res.eval_summary.to_dict() if res.eval_summary else None,
            },
            training_time_sec=res.training_time_sec,
            notes=f"episodes={args.episodes}, periodic_ckpts={len(res.periodic_checkpoints)}",
        )
        ev = res.eval_summary
        ev_str = (
            f"avg_r={ev.avg_reward_units:+.4f}±{ev.std_error_units:.4f} win={ev.win_rate * 100:.2f}% illegal={ev.illegal_action_count}"
            if ev
            else "eval=skipped"
        )
        print(
            f"[tabular_q seed={seed}] ep={res.episodes} states={res.num_states_visited} "
            f"time={res.training_time_sec:.2f}s ckpts={len(res.periodic_checkpoints)} {ev_str}"
        )

    (out_root / "tabular_q_runs.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


def _cmd_dqn(args: argparse.Namespace) -> int:
    _check_resource_limits(
        episodes=args.episodes,
        replay_capacity=args.replay_capacity,
        allow_large=args.allow_large,
    )
    env_cfg = _make_env_config(args)
    registry = ModelRegistry(args.registry)
    out_root = Path(args.output_dir)
    all_summaries: list[dict[str, object]] = []

    for seed in args.seeds:
        seed_dir = out_root / f"seed_{seed}"
        dqn_cfg = DQNConfig(
            hidden_dims=tuple(args.hidden),
            gamma=args.gamma,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            replay_capacity=args.replay_capacity,
            min_replay_size=args.min_replay_size,
            target_update_freq=args.target_update_freq,
            tau=args.tau,
            train_freq=args.train_freq,
            eps_start=args.eps_start,
            eps_end=args.eps_end,
            eps_decay_steps=args.eps_decay_steps or max(500, int(args.episodes * 1.1)),
            use_double_dqn=args.double_dqn,
            seed=seed,
            model_version=args.model_version,
        )
        res = train_dqn(
            env_config=env_cfg,
            dqn_config=dqn_cfg,
            episodes=args.episodes,
            seed=seed,
            log_interval=args.log_interval,
            eval_episodes=args.eval_episodes,
            eval_interval=args.eval_interval,
            max_grad_steps=args.max_grad_steps,
            checkpoint_dir=seed_dir / "checkpoints",
            checkpoint_interval=args.checkpoint_interval,
            num_threads=args.num_threads,
        )
        paths = res.agent.save(
            seed_dir,
            checkpoint_name="dqn",
            env_config=env_cfg,
            extra_metadata={"eval_summary": res.eval_summary.to_dict() if res.eval_summary else None},
        )
        summary = res.to_summary_dict()
        all_summaries.append(summary)
        registry.register(
            model_family="deep_rl",
            model_version=dqn_cfg.model_version,
            seed=seed,
            env_config=env_cfg.to_dict(),
            artifact_paths=paths,
            metrics={
                "env_steps": res.env_steps,
                "grad_steps": res.grad_steps,
                "target_sync_count": res.target_sync_count,
                "eval_summary": res.eval_summary.to_dict() if res.eval_summary else None,
            },
            training_time_sec=res.training_time_sec,
            notes=f"episodes={res.episodes}, double_dqn={args.double_dqn}, periodic_ckpts={len(res.periodic_checkpoints)}",
        )
        ev = res.eval_summary
        ev_str = (
            f"avg_r={ev.avg_reward_units:+.4f}±{ev.std_error_units:.4f} win={ev.win_rate * 100:.2f}% illegal={ev.illegal_action_count}"
            if ev
            else "eval=skipped"
        )
        print(
            f"[dqn seed={seed}] ep={res.episodes} grad_steps={res.grad_steps} "
            f"syncs={res.target_sync_count} time={res.training_time_sec:.2f}s {ev_str}"
        )

    (out_root / "dqn_runs.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    env_cfg = _make_env_config(args)
    competitors: list[EvaluationCompetitor] = []
    if not args.no_baselines:
        competitors.extend(
            [
                make_random_competitor(seed=args.eval_seed),
                make_basic_strategy_competitor(),
                make_ev_maximizer_competitor(),
            ]
        )
    if args.include_oracle:
        competitors.append(
            make_oracle_competitor(
                num_simulations=args.oracle_num_simulations,
                seed=args.eval_seed,
                max_episodes=args.oracle_max_episodes,
            )
        )
    if args.supervised_ckpt:
        competitors.append(
            make_supervised_competitor(args.supervised_ckpt, args.supervised_meta)
        )
    if args.tabular_q_ckpt:
        competitors.append(make_tabular_q_competitor(args.tabular_q_ckpt))
    if args.dqn_dir:
        competitors.append(make_dqn_competitor(args.dqn_dir, checkpoint_name=args.dqn_name))

    ds_arrays = None
    leak_verified = None
    if args.dataset_dir:
        ds_arrays, ds_meta = load_dataset_arrays(args.dataset_dir)
        leak_verified = bool(
            (ds_meta.get("leakage_verification") or {}).get("verified_zero_leakage", False)  # type: ignore[union-attr]
        )

    report = evaluate_models(
        competitors,
        env_config=env_cfg,
        eval_episodes=args.eval_episodes,
        eval_seed=args.eval_seed,
        dataset_arrays=ds_arrays,
        dataset_split=args.dataset_split,
        dataset_leakage_verified=leak_verified,
        oracle_probe_states=args.oracle_probe_states,
        oracle_num_simulations=args.oracle_num_simulations,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "evaluation_report.md"
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_table = report.format_markdown_table()
    md_path.write_text(md_table + "\n", encoding="utf-8")

    print(md_table)
    print(f"\nSaved report: {json_path}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    registry = ModelRegistry(args.registry)
    entries = registry.list_entries(model_family=args.family)
    if args.json:
        print(json.dumps(entries, indent=2, ensure_ascii=False))
    elif not entries:
        print("No registered experiment entries found.")
    else:
        for e in entries:
            print(
                f"{e['run_id']} | family={e['model_family']} | ver={e['model_version']} "
                f"| seed={e['seed']} | train_s={e.get('training_time_sec')}"
            )
    return 0


def _add_rule_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--num-decks", type=int, default=6, choices=[1, 2, 6, 8])
    parser.add_argument("--penetration", type=float, default=0.75)
    parser.add_argument("--h17", action="store_true")
    parser.add_argument("--no-das", action="store_true")
    parser.add_argument("--no-peek", action="store_true")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Blackjack Lab Phase 5 formal offline training & evaluation CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # dataset
    p_ds = sub.add_parser("dataset", help="Generate leakage-free Blackjack 1.1 Oracle dataset.")
    _add_rule_flags(p_ds)
    p_ds.add_argument("--samples", type=int, default=4000)
    p_ds.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    p_ds.add_argument("--split-seed", type=int, default=None)
    p_ds.add_argument("--oracle-mode", type=str, default="auto", choices=["auto", "monte_carlo"])
    p_ds.add_argument("--num-simulations", type=int, default=1000)
    p_ds.add_argument("--policy", type=str, default="mixed", choices=["mixed", "basic_strategy", "random"])
    p_ds.add_argument("--random-action-prob", type=float, default=0.30)
    p_ds.add_argument("--train-ratio", type=float, default=0.70)
    p_ds.add_argument("--val-ratio", type=float, default=0.15)
    p_ds.add_argument("--test-ratio", type=float, default=0.15)
    p_ds.add_argument("--unseen-ratio", type=float, default=0.0)
    p_ds.add_argument("--deduplicate", action="store_true")
    p_ds.add_argument("--max-cache-size", type=int, default=20000)
    p_ds.add_argument("--progress-interval", type=int, default=500)
    p_ds.add_argument("--output-dir", type=str, default="ml_artifacts/datasets/formal_6d")
    p_ds.add_argument("--allow-large", action="store_true")
    p_ds.set_defaults(func=_cmd_dataset)

    # supervised
    p_sup = sub.add_parser("supervised", help="Train Supervised Neural AI across one or more seeds.")
    p_sup.add_argument("--dataset-dir", type=str, required=True)
    p_sup.add_argument("--output-dir", type=str, default="ml_artifacts/models/supervised")
    p_sup.add_argument("--registry", type=str, default="ml_artifacts/registry.json")
    p_sup.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p_sup.add_argument("--epochs", type=int, default=60)
    p_sup.add_argument("--batch-size", type=int, default=64)
    p_sup.add_argument("--lr", type=float, default=1e-3)
    p_sup.add_argument("--weight-decay", type=float, default=1e-4)
    p_sup.add_argument("--policy-weight", type=float, default=0.5)
    p_sup.add_argument("--dropout", type=float, default=0.05)
    p_sup.add_argument("--patience", type=int, default=12)
    p_sup.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    p_sup.add_argument("--task-mode", type=str, default="dual", choices=["dual", "ev_regression", "classification"])
    p_sup.add_argument("--num-threads", type=int, default=DEFAULT_CPU_THREADS)
    p_sup.add_argument("--model-version", type=str, default="sup_mlp_v1.0")
    p_sup.set_defaults(func=_cmd_supervised)

    # tabular-q
    p_tq = sub.add_parser("tabular-q", help="Train Tabular Q-Learning across one or more seeds.")
    _add_rule_flags(p_tq)
    p_tq.add_argument("--output-dir", type=str, default="ml_artifacts/models/tabular_q")
    p_tq.add_argument("--registry", type=str, default="ml_artifacts/registry.json")
    p_tq.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p_tq.add_argument("--episodes", type=int, default=30000)
    p_tq.add_argument("--alpha", type=float, default=0.05)
    p_tq.add_argument("--gamma", type=float, default=1.0)
    p_tq.add_argument("--eps-start", type=float, default=1.0)
    p_tq.add_argument("--eps-end", type=float, default=0.05)
    p_tq.add_argument("--eps-decay-episodes", type=int, default=0)
    p_tq.add_argument("--fixed-alpha", action="store_true")
    p_tq.add_argument("--log-interval", type=int, default=5000)
    p_tq.add_argument("--eval-episodes", type=int, default=2000)
    p_tq.add_argument("--eval-interval", type=int, default=10000)
    p_tq.add_argument("--checkpoint-interval", type=int, default=10000)
    p_tq.add_argument("--model-version", type=str, default="tabular_q_v1.0")
    p_tq.add_argument("--allow-large", action="store_true")
    p_tq.set_defaults(func=_cmd_tabular_q)

    # dqn
    p_dqn = sub.add_parser("dqn", help="Train Deep Q-Network (DQN) across one or more seeds.")
    _add_rule_flags(p_dqn)
    p_dqn.add_argument("--output-dir", type=str, default="ml_artifacts/models/dqn")
    p_dqn.add_argument("--registry", type=str, default="ml_artifacts/registry.json")
    p_dqn.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p_dqn.add_argument("--episodes", type=int, default=10000)
    p_dqn.add_argument("--max-grad-steps", type=int, default=None)
    p_dqn.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    p_dqn.add_argument("--gamma", type=float, default=1.0)
    p_dqn.add_argument("--lr", type=float, default=5e-4)
    p_dqn.add_argument("--batch-size", type=int, default=64)
    p_dqn.add_argument("--replay-capacity", type=int, default=20000)
    p_dqn.add_argument("--min-replay-size", type=int, default=500)
    p_dqn.add_argument("--target-update-freq", type=int, default=200)
    p_dqn.add_argument("--tau", type=float, default=1.0)
    p_dqn.add_argument("--train-freq", type=int, default=1)
    p_dqn.add_argument("--eps-start", type=float, default=1.0)
    p_dqn.add_argument("--eps-end", type=float, default=0.05)
    p_dqn.add_argument("--eps-decay-steps", type=int, default=0)
    p_dqn.add_argument("--double-dqn", action="store_true")
    p_dqn.add_argument("--log-interval", type=int, default=1000)
    p_dqn.add_argument("--eval-episodes", type=int, default=2000)
    p_dqn.add_argument("--eval-interval", type=int, default=5000)
    p_dqn.add_argument("--checkpoint-interval", type=int, default=5000)
    p_dqn.add_argument("--num-threads", type=int, default=DEFAULT_CPU_THREADS)
    p_dqn.add_argument("--model-version", type=str, default="dqn_mlp_v1.0")
    p_dqn.add_argument("--allow-large", action="store_true")
    p_dqn.set_defaults(func=_cmd_dqn)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run unified fair paired-shoe Evaluation Arena.")
    _add_rule_flags(p_eval)
    p_eval.add_argument("--eval-episodes", type=int, default=2000)
    p_eval.add_argument("--eval-seed", type=int, default=9001)
    p_eval.add_argument("--dataset-dir", type=str, default=None)
    p_eval.add_argument("--dataset-split", type=str, default="test")
    p_eval.add_argument("--supervised-ckpt", type=str, default=None)
    p_eval.add_argument("--supervised-meta", type=str, default=None)
    p_eval.add_argument("--tabular-q-ckpt", type=str, default=None)
    p_eval.add_argument("--dqn-dir", type=str, default=None)
    p_eval.add_argument("--dqn-name", type=str, default="dqn")
    p_eval.add_argument("--no-baselines", action="store_true")
    p_eval.add_argument("--include-oracle", action="store_true")
    p_eval.add_argument("--oracle-max-episodes", type=int, default=200)
    p_eval.add_argument("--oracle-probe-states", type=int, default=0)
    p_eval.add_argument("--oracle-num-simulations", type=int, default=800)
    p_eval.add_argument("--output-dir", type=str, default="ml_artifacts/evaluations/latest")
    p_eval.set_defaults(func=_cmd_evaluate)

    # list
    p_ls = sub.add_parser("list", help="List registered models and runs.")
    p_ls.add_argument("--registry", type=str, default="ml_artifacts/registry.json")
    p_ls.add_argument("--family", type=str, default=None)
    p_ls.add_argument("--json", action="store_true")
    p_ls.set_defaults(func=_cmd_list)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
