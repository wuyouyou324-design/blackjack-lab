"""CLI entrypoint for training and evaluating the Supervised Neural AI (Phase 3)."""

from __future__ import annotations

import argparse
import json

from app.ml.seeds import DEFAULT_MASTER_SEED
from app.ml.supervised.trainer import SupervisedTrainConfig, train_from_dataset_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Blackjack Lab Supervised Neural AI from a Blackjack 1.1 dataset."
    )
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="ml_artifacts/models/supervised")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--policy-weight", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--task-mode",
        type=str,
        default="dual",
        choices=["dual", "ev_regression", "classification"],
    )
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    parser.add_argument("--model-version", type=str, default="sup_mlp_v1.0")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = SupervisedTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        policy_loss_weight=args.policy_weight,
        dropout=args.dropout,
        early_stopping_patience=args.patience,
        task_mode=args.task_mode,
        hidden_dims=tuple(args.hidden),
        seed=args.seed,
        model_version=args.model_version,
    )
    result, paths = train_from_dataset_dir(args.dataset_dir, args.output_dir, config=cfg)
    if args.json:
        print(json.dumps({"paths": paths, "summary": result.to_summary_dict()}, indent=2))
    else:
        print(
            f"Trained {cfg.model_version} ({result.epochs_completed} epochs, "
            f"best={result.best_epoch}) in {result.training_time_sec:.2f}s"
        )
        for split_name, m in result.split_metrics.items():
            print(
                f"  [{split_name}] n={m.num_samples} mae={m.ev_mae:.4f} "
                f"agree={m.oracle_agreement_rate * 100:.2f}% regret={m.mean_ev_regret:.4f} "
                f"illegal={m.illegal_action_count} lat={m.inference_latency_ms:.4f}ms"
            )
        print(f"Saved checkpoint: {paths['weights']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
