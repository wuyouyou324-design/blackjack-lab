"""Long-running, low-resource, interruptible & resumable offline training CLI.

Calibrated for 2 CPU cores / 4 GiB RAM / CPU-only PyTorch.
Strictly offline (never imported by or blocking FastAPI).

Guarantees:
- Atomic checkpoint writes (`latest/` + `best/`) so mid-write interruption never corrupts state.
- Graceful SIGINT/SIGTERM handling: finishes current step/episode, saves `latest`, exits cleanly.
- Supervised NN uses `StreamingJSONLSplit` over `samples.jsonl` so `test`/`unseen` splits are
  NEVER loaded during training, early stopping, or model selection.
- Full resume state saved:
  * Supervised NN: model, optimizer, scheduler, epoch, grad_step, best metrics, RNG states.
  * Tabular Q-Learning: full Q-table, visit counts, episodes, updates, epsilon, RNG state.
  * DQN: online & target nets, optimizer, replay buffer (or explicit limitation flag),
    env/grad steps, target sync count, epsilon, exploration & torch RNG states.
- Append-only JSONL training log (`train_log.jsonl`) with progress and ETA estimates.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from app.ml.checkpoint_utils import (
    GracefulStopHandler,
    TrainingLogger,
    atomic_torch_save,
    atomic_write_json,
    estimate_eta_sec,
    estimate_replay_buffer_mb,
    format_duration,
    get_system_memory_info_mb,
)
from app.ml.dataset import DatasetArrays
from app.ml.env import BlackjackEnv
from app.ml.rl.dqn import DQN_CHECKPOINT_VERSION, DQNAgent, DQNConfig, _mask_q_values
from app.ml.rl.tabular_q import (
    TABULAR_Q_CHECKPOINT_VERSION,
    TabularQConfig,
    TabularQLearningAgent,
)
from app.ml.rl.trainer import evaluate_rl_agent
from app.ml.rl.types import MODEL_FAMILY_DQN, MODEL_FAMILY_TABULAR_RL
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import (
    FEATURE_DIM,
    FEATURE_SCHEMA_VERSION,
    TABULAR_SCHEMA_VERSION,
    TABULAR_STATE_LIMITATIONS,
    StateEncoder,
)
from app.ml.streaming import StreamingJSONLSplit
from app.ml.supervised.model import BlackjackSupervisedNet, SupervisedModelConfig, SupervisedTaskMode
from app.ml.supervised.trainer import (
    MODEL_FAMILY_SUPERVISED,
    SUPERVISED_CHECKPOINT_VERSION,
    SupervisedTrainConfig,
    _compute_masked_loss,
)
from app.ml.types import ACTION_ORDER, EnvConfig


def _rng_state_to_json(state: tuple[Any, ...]) -> list[Any]:
    """Convert Python `random.Random.getstate()` tuple into JSON-serializable nested lists."""
    return [state[0], list(state[1]), state[2]]


def _rng_state_from_json(raw: Any) -> tuple[Any, ...]:
    """Restore Python `random.Random.setstate()` tuple from JSON representation."""
    return (int(raw[0]), tuple(int(x) for x in raw[1]), raw[2])


def _resolve_samples_jsonl(dataset_path: str | Path) -> Path:
    p = Path(dataset_path)
    if p.is_dir():
        candidate = p / "samples.jsonl"
        if not candidate.exists():
            raise FileNotFoundError(f"Expected samples.jsonl inside {p}")
        return candidate
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    return p


@torch.no_grad()
def _eval_supervised_streaming(
    model: BlackjackSupervisedNet,
    val_stream: StreamingJSONLSplit,
    *,
    batch_size: int,
    train_cfg: SupervisedTrainConfig,
) -> dict[str, float]:
    """Evaluate supervised model over streaming `val` split with bounded RAM."""
    if len(val_stream) == 0:
        return {
            "num_samples": 0.0,
            "val_loss": 0.0,
            "val_ev_mae": 0.0,
            "val_ev_rmse": 0.0,
            "val_oracle_agreement_rate": 0.0,
            "val_mean_ev_regret": 0.0,
            "illegal_action_count": 0.0,
        }
    model.eval()
    total_n = 0
    loss_sum = 0.0
    abs_err_sum = 0.0
    sq_err_sum = 0.0
    legal_cnt_sum = 0.0
    agree_sum = 0.0
    regret_sum = 0.0
    illegal_sum = 0

    for _, batch in val_stream.iter_batches(batch_size=batch_size, shuffle=False):
        n = len(batch)
        x = torch.from_numpy(batch.features)
        mask = torch.from_numpy(batch.action_masks)
        target_ev = torch.from_numpy(batch.action_evs)
        target_se = torch.from_numpy(batch.action_std_errors)
        target_idx = torch.from_numpy(batch.best_action_indices)

        pred_evs, policy_logits = model(x)
        best_idx, _, _ = model.select_action_indices(x, mask)
        b_loss, _, _ = _compute_masked_loss(
            pred_evs, policy_logits, target_ev, target_idx, mask, target_se, train_cfg
        )

        mask_f = mask.to(dtype=pred_evs.dtype)
        legal_cnt = float(mask_f.sum().item())
        abs_err_sum += float((torch.abs(pred_evs - target_ev) * mask_f).sum().item())
        sq_err_sum += float((((pred_evs - target_ev) ** 2) * mask_f).sum().item())
        legal_cnt_sum += legal_cnt

        rows = torch.arange(n)
        agree_sum += float((best_idx == target_idx).to(dtype=torch.float32).sum().item())
        regret_sum += float((target_ev[rows, target_idx] - target_ev[rows, best_idx]).sum().item())
        illegal_sum += int((~mask[rows, best_idx]).sum().item())
        loss_sum += float(b_loss.item()) * n
        total_n += n

    denom = max(1.0, legal_cnt_sum)
    return {
        "num_samples": float(total_n),
        "val_loss": loss_sum / max(1, total_n),
        "val_ev_mae": abs_err_sum / denom,
        "val_ev_rmse": math.sqrt(sq_err_sum / denom),
        "val_oracle_agreement_rate": agree_sum / max(1, total_n),
        "val_mean_ev_regret": regret_sum / max(1, total_n),
        "illegal_action_count": float(illegal_sum),
    }


@torch.no_grad()
def _eval_dqn_on_val_stream(
    agent: DQNAgent,
    val_stream: StreamingJSONLSplit,
    *,
    batch_size: int = 256,
) -> dict[str, float]:
    """Optional validation-only Oracle agreement/MAE/regret check for DQN (never uses test)."""
    if len(val_stream) == 0:
        return {}
    agent.online_net.eval()
    total_n = 0
    abs_err_sum = 0.0
    legal_cnt_sum = 0.0
    agree_sum = 0.0
    regret_sum = 0.0
    for _, batch in val_stream.iter_batches(batch_size=batch_size, shuffle=False):
        n = len(batch)
        x = torch.from_numpy(batch.features)
        mask = torch.from_numpy(batch.action_masks)
        target_ev = torch.from_numpy(batch.action_evs)
        target_idx = torch.from_numpy(batch.best_action_indices)

        q_raw = agent.online_net(x)
        best_idx = torch.argmax(_mask_q_values(q_raw, mask), dim=-1)
        mask_f = mask.to(dtype=q_raw.dtype)
        legal_cnt_sum += float(mask_f.sum().item())
        abs_err_sum += float((torch.abs(q_raw - target_ev) * mask_f).sum().item())
        rows = torch.arange(n)
        agree_sum += float((best_idx == target_idx).to(dtype=torch.float32).sum().item())
        regret_sum += float((target_ev[rows, target_idx] - target_ev[rows, best_idx]).sum().item())
        total_n += n
    return {
        "val_ev_mae": abs_err_sum / max(1.0, legal_cnt_sum),
        "val_oracle_agreement_rate": agree_sum / max(1, total_n),
        "val_mean_ev_regret": regret_sum / max(1, total_n),
    }


def _save_supervised_bundle(
    target_dir: Path,
    *,
    model: BlackjackSupervisedNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    model_cfg: SupervisedModelConfig,
    train_cfg: SupervisedTrainConfig,
    epoch: int,
    grad_step: int,
    best_epoch: int,
    best_val_loss: float,
    no_improve_epochs: int,
    elapsed_time_sec: float,
    history: list[dict[str, float]],
    np_rng_state: dict[str, object],
    val_metrics: dict[str, float] | None,
    status: str,
) -> dict[str, str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    weights_path = target_dir / "model.pt"
    meta_path = target_dir / "model.meta.json"
    resume_path = target_dir / "resume_state.pt"

    atomic_torch_save(weights_path, model.state_dict())
    atomic_torch_save(
        resume_path,
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "np_rng_state": np_rng_state,
            "epoch": epoch,
            "grad_step": grad_step,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "no_improve_epochs": no_improve_epochs,
            "elapsed_time_sec": elapsed_time_sec,
            "history": history,
        },
    )
    meta_payload: dict[str, object] = {
        "model_family": MODEL_FAMILY_SUPERVISED,
        "model_version": train_cfg.model_version,
        "checkpoint_schema_version": SUPERVISED_CHECKPOINT_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_dim": model_cfg.input_dim,
        "action_order": [a.value for a in ACTION_ORDER],
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "status": status,
        "epoch": epoch,
        "grad_step": grad_step,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6) if math.isfinite(best_val_loss) else None,
        "no_improve_epochs": no_improve_epochs,
        "training_time_sec": round(elapsed_time_sec, 4),
        "val_metrics": {k: round(v, 6) for k, v in val_metrics.items()} if val_metrics else None,
        "test_split_accessed_during_training": False,
        "history": history,
    }
    atomic_write_json(meta_path, meta_payload)
    return {
        "weights": str(weights_path),
        "metadata": str(meta_path),
        "resume_state": str(resume_path),
    }


def run_supervised_resumable(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    epochs: int = 80,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    policy_loss_weight: float = 0.5,
    hidden_dims: tuple[int, ...] = (128, 128),
    dropout: float = 0.05,
    task_mode: SupervisedTaskMode = "dual",
    early_stopping_patience: int = 15,
    checkpoint_interval: int = 5,
    val_interval: int = 1,
    max_runtime_sec: float | None = None,
    num_threads: int = 2,
    seed: int = DEFAULT_MASTER_SEED,
    model_version: str = "sup_mlp_long_v1.0",
    resume_from: str | Path | None = None,
    echo: bool = True,
) -> dict[str, object]:
    """Streaming, resumable, time-bounded Supervised NN training (strictly `train`/`val` only)."""
    if num_threads >= 1:
        torch.set_num_threads(num_threads)

    jsonl_path = _resolve_samples_jsonl(dataset_path)
    out_root = Path(output_dir)
    latest_dir = out_root / "latest"
    best_dir = out_root / "best"
    logger = TrainingLogger(out_root / "train_log.jsonl", echo=echo)

    # Strictly index ONLY train and val splits; `test` / `unseen` are never loaded here.
    train_stream = StreamingJSONLSplit(jsonl_path, split="train", feature_dim=FEATURE_DIM)
    val_stream = StreamingJSONLSplit(jsonl_path, split="val", feature_dim=FEATURE_DIM)
    if len(train_stream) == 0:
        raise ValueError(f"Training split is empty in {jsonl_path}.")

    if resume_from is not None:
        r_dir = Path(resume_from)
        meta = json.loads((r_dir / "model.meta.json").read_text(encoding="utf-8"))
        model_cfg = SupervisedModelConfig.from_dict(meta["model_config"])
        saved_tc = dict(meta["train_config"])
        train_cfg = SupervisedTrainConfig(
            epochs=epochs,
            batch_size=int(saved_tc.get("batch_size", batch_size)),
            learning_rate=float(saved_tc.get("learning_rate", learning_rate)),
            weight_decay=float(saved_tc.get("weight_decay", weight_decay)),
            policy_loss_weight=float(saved_tc.get("policy_loss_weight", policy_loss_weight)),
            early_stopping_patience=early_stopping_patience,
            hidden_dims=model_cfg.hidden_dims,
            dropout=model_cfg.dropout,
            task_mode=model_cfg.task_mode,
            seed=int(saved_tc.get("seed", seed)),
            model_version=str(saved_tc.get("model_version", model_version)),
            num_threads=num_threads,
        )
        model = BlackjackSupervisedNet(model_cfg)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=train_cfg.learning_rate * 0.05
        )
        resume_blob = torch.load(r_dir / "resume_state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(resume_blob["model_state_dict"])
        optimizer.load_state_dict(resume_blob["optimizer_state_dict"])
        scheduler.load_state_dict(resume_blob["scheduler_state_dict"])
        torch.set_rng_state(resume_blob["torch_rng_state"])
        rng = np.random.default_rng()
        rng.bit_generator.state = resume_blob["np_rng_state"]
        start_epoch = int(resume_blob["epoch"]) + 1
        grad_step = int(resume_blob["grad_step"])
        best_epoch = int(resume_blob["best_epoch"])
        best_val_loss = float(resume_blob["best_val_loss"])
        no_improve_epochs = int(resume_blob["no_improve_epochs"])
        prior_elapsed = float(resume_blob["elapsed_time_sec"])
        history = list(resume_blob["history"])
        logger.log(
            {"event": "resumed", "model_family": MODEL_FAMILY_SUPERVISED, "from_epoch": start_epoch - 1, "grad_step": grad_step},
            message=f"[supervised] Resumed from {r_dir} at epoch {start_epoch - 1} (grad_step={grad_step})",
        )
    else:
        seed_mgr = SeedManager(seed)
        torch.manual_seed(seed_mgr.derive("train", 0) & 0x7FFF_FFFF)
        rng = np.random.default_rng(seed_mgr.derive("train", 1))
        model_cfg = SupervisedModelConfig(
            input_dim=FEATURE_DIM,
            hidden_dims=hidden_dims,
            dropout=dropout,
            task_mode=task_mode,
        )
        train_cfg = SupervisedTrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            policy_loss_weight=policy_loss_weight,
            early_stopping_patience=early_stopping_patience,
            hidden_dims=hidden_dims,
            dropout=dropout,
            task_mode=task_mode,
            seed=seed,
            model_version=model_version,
            num_threads=num_threads,
        )
        model = BlackjackSupervisedNet(model_cfg)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.05
        )
        start_epoch = 1
        grad_step = 0
        best_epoch = 0
        best_val_loss = float("inf")
        no_improve_epochs = 0
        prior_elapsed = 0.0
        history = []

    session_start = time.perf_counter()
    status = "completed"
    last_val_metrics: dict[str, float] | None = None
    last_epoch = start_epoch - 1

    with GracefulStopHandler() as stopper:
        for epoch in range(start_epoch, epochs + 1):
            if stopper.stop_requested:
                status = f"interrupted_{stopper.signal_name}"
                break
            if max_runtime_sec is not None and (time.perf_counter() - session_start) >= max_runtime_sec:
                status = "stopped_time_limit"
                break

            model.train()
            loss_sum = 0.0
            ev_sum = 0.0
            pol_sum = 0.0
            batches = 0

            for _, batch in train_stream.iter_batches(
                batch_size=train_cfg.batch_size, shuffle=True, rng=rng
            ):
                xb = torch.from_numpy(batch.features)
                mb = torch.from_numpy(batch.action_masks)
                y_ev = torch.from_numpy(batch.action_evs)
                se = torch.from_numpy(batch.action_std_errors)
                y_idx = torch.from_numpy(batch.best_action_indices)

                optimizer.zero_grad(set_to_none=True)
                pred_evs, policy_logits = model(xb)
                loss, ev_loss, pol_loss = _compute_masked_loss(
                    pred_evs, policy_logits, y_ev, y_idx, mb, se, train_cfg
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
                optimizer.step()

                grad_step += 1
                loss_sum += float(loss.item())
                ev_sum += float(ev_loss.item())
                pol_sum += float(pol_loss.item())
                batches += 1

            scheduler.step()
            last_epoch = epoch
            total_elapsed = prior_elapsed + (time.perf_counter() - session_start)
            lr_now = float(optimizer.param_groups[0]["lr"])
            entry: dict[str, float] = {
                "epoch": float(epoch),
                "grad_step": float(grad_step),
                "lr": round(lr_now, 8),
                "train_loss": round(loss_sum / max(1, batches), 6),
                "train_ev_loss": round(ev_sum / max(1, batches), 6),
                "train_policy_loss": round(pol_sum / max(1, batches), 6),
                "elapsed_sec": round(total_elapsed, 4),
            }

            is_best = False
            do_val = (val_interval > 0 and epoch % val_interval == 0) or epoch == epochs
            if do_val and len(val_stream) > 0:
                val_m = _eval_supervised_streaming(
                    model, val_stream, batch_size=max(train_cfg.batch_size, 256), train_cfg=train_cfg
                )
                last_val_metrics = val_m
                entry.update({k: round(v, 6) for k, v in val_m.items() if k != "num_samples"})
                monitor = val_m["val_loss"]
                if monitor < best_val_loss - 1e-6:
                    best_val_loss = monitor
                    best_epoch = epoch
                    no_improve_epochs = 0
                    is_best = True
                else:
                    no_improve_epochs += 1
            else:
                monitor = entry["train_loss"]
                if len(val_stream) == 0 and monitor < best_val_loss - 1e-6:
                    best_val_loss = monitor
                    best_epoch = epoch
                    no_improve_epochs = 0
                    is_best = True

            history.append(entry)
            eta = estimate_eta_sec(epoch - start_epoch + 1, epochs - start_epoch + 1, time.perf_counter() - session_start)
            eta_str = format_duration(eta) if eta is not None else "--:--"
            logger.log(
                {"event": "epoch", "model_family": MODEL_FAMILY_SUPERVISED, **entry, "is_best": is_best, "eta_sec": round(eta, 2) if eta is not None else None},
                message=(
                    f"[supervised] ep {epoch}/{epochs} ({(epoch / epochs) * 100:.1f}%) "
                    f"loss={entry['train_loss']:.4f}"
                    + (f" val_loss={entry['val_loss']:.4f} agree={entry['val_oracle_agreement_rate'] * 100:.2f}% mae={entry['val_ev_mae']:.4f} regret={entry['val_mean_ev_regret']:.4f}" if "val_loss" in entry else "")
                    + f" eta={eta_str}{' [BEST]' if is_best else ''}"
                ),
            )

            if is_best:
                _save_supervised_bundle(
                    best_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    epoch=epoch,
                    grad_step=grad_step,
                    best_epoch=best_epoch,
                    best_val_loss=best_val_loss,
                    no_improve_epochs=no_improve_epochs,
                    elapsed_time_sec=total_elapsed,
                    history=history,
                    np_rng_state=rng.bit_generator.state,
                    val_metrics=last_val_metrics,
                    status="best",
                )

            if (checkpoint_interval > 0 and epoch % checkpoint_interval == 0) or epoch == epochs:
                _save_supervised_bundle(
                    latest_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    epoch=epoch,
                    grad_step=grad_step,
                    best_epoch=best_epoch,
                    best_val_loss=best_val_loss,
                    no_improve_epochs=no_improve_epochs,
                    elapsed_time_sec=total_elapsed,
                    history=history,
                    np_rng_state=rng.bit_generator.state,
                    val_metrics=last_val_metrics,
                    status="in_progress" if epoch < epochs else "completed",
                )

            if early_stopping_patience > 0 and no_improve_epochs >= early_stopping_patience:
                status = "early_stopped"
                break

    total_elapsed = prior_elapsed + (time.perf_counter() - session_start)
    latest_paths = _save_supervised_bundle(
        latest_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        epoch=last_epoch,
        grad_step=grad_step,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        no_improve_epochs=no_improve_epochs,
        elapsed_time_sec=total_elapsed,
        history=history,
        np_rng_state=rng.bit_generator.state,
        val_metrics=last_val_metrics,
        status=status,
    )
    if not (best_dir / "model.pt").exists():
        _save_supervised_bundle(
            best_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            epoch=last_epoch,
            grad_step=grad_step,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            no_improve_epochs=no_improve_epochs,
            elapsed_time_sec=total_elapsed,
            history=history,
            np_rng_state=rng.bit_generator.state,
            val_metrics=last_val_metrics,
            status=status,
        )

    logger.log(
        {"event": "finished", "model_family": MODEL_FAMILY_SUPERVISED, "status": status, "epoch": last_epoch, "best_epoch": best_epoch, "elapsed_sec": round(total_elapsed, 4)},
        message=f"[supervised] Finished status={status} epoch={last_epoch} best_epoch={best_epoch} elapsed={format_duration(total_elapsed)}",
    )
    return {
        "model_family": MODEL_FAMILY_SUPERVISED,
        "status": status,
        "epoch": last_epoch,
        "grad_step": grad_step,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "elapsed_sec": round(total_elapsed, 4),
        "latest_dir": str(latest_dir),
        "best_dir": str(best_dir),
        "latest_paths": latest_paths,
        "test_split_accessed": False,
    }


def _save_tabular_q_state(
    path: Path,
    *,
    agent: TabularQLearningAgent,
    env_config: EnvConfig,
    seed: int,
    best_val_reward: float,
    history: list[dict[str, float]],
    val_summary: dict[str, object] | None,
    status: str,
) -> str:
    payload: dict[str, object] = {
        "model_family": MODEL_FAMILY_TABULAR_RL,
        "model_version": agent.config.model_version,
        "checkpoint_schema_version": TABULAR_Q_CHECKPOINT_VERSION,
        "tabular_schema_version": TABULAR_SCHEMA_VERSION,
        "tabular_limitations": list(TABULAR_STATE_LIMITATIONS),
        "action_order": [a.value for a in ACTION_ORDER],
        "config": agent.config.to_dict(),
        "env_config": env_config.to_dict(),
        "seed": seed,
        "status": status,
        "episodes_trained": agent.episodes_trained,
        "total_updates": agent.total_updates,
        "current_epsilon": round(agent.current_epsilon(), 8),
        "agent_rng_state": _rng_state_to_json(agent._rng.getstate()),
        "best_val_reward": round(best_val_reward, 6) if math.isfinite(best_val_reward) else None,
        "training_time_sec": round(agent.training_time_sec, 4),
        "num_states_visited": len(agent.q_table),
        "val_summary": val_summary,
        "q_table": {
            k: [round(float(v), 8) for v in vals] for k, vals in sorted(agent.q_table.items())
        },
        "visit_counts": {k: list(vals) for k, vals in sorted(agent.visit_counts.items())},
        "history": history,
        "test_seed_accessed_during_training": False,
    }
    return atomic_write_json(path, payload)


def run_tabular_q_resumable(
    *,
    env_config: EnvConfig | None = None,
    q_config: TabularQConfig | None = None,
    output_dir: str | Path,
    episodes: int = 50000,
    checkpoint_interval: int = 5000,
    eval_interval: int = 5000,
    val_episodes: int = 1000,
    max_runtime_sec: float | None = None,
    seed: int = DEFAULT_MASTER_SEED,
    resume_from: str | Path | None = None,
    echo: bool = True,
) -> dict[str, object]:
    """Resumable, time-bounded Tabular Q-Learning training with `latest.json` and `best.json`."""
    cfg = env_config if env_config is not None else EnvConfig(num_decks=6)
    train_env_cfg = EnvConfig(
        num_decks=cfg.num_decks,
        penetration=cfg.penetration,
        stand_on_soft_17=cfg.stand_on_soft_17,
        blackjack_payout_ratio=cfg.blackjack_payout_ratio,
        allow_double_after_split=cfg.allow_double_after_split,
        split_by_value=cfg.split_by_value,
        dealer_peek_for_blackjack=cfg.dealer_peek_for_blackjack,
        skip_immediate_terminal=True,
    )
    out_root = Path(output_dir)
    latest_path = out_root / "latest.json"
    best_path = out_root / "best.json"
    logger = TrainingLogger(out_root / "train_log.jsonl", echo=echo)

    encoder = StateEncoder()
    seed_mgr = SeedManager(seed)
    val_seed = seed_mgr.derive("eval", 77)  # Validation seed distinct from train & test

    if resume_from is not None:
        r_path = Path(resume_from)
        payload = json.loads(r_path.read_text(encoding="utf-8"))
        seed = int(payload.get("seed", seed))
        seed_mgr = SeedManager(seed)
        val_seed = seed_mgr.derive("eval", 77)
        q_cfg_loaded = TabularQConfig.from_dict(payload["config"])
        agent_rng = random.Random()
        if "agent_rng_state" in payload:
            agent_rng.setstate(_rng_state_from_json(payload["agent_rng_state"]))
        agent = TabularQLearningAgent(q_cfg_loaded, encoder=encoder, rng=agent_rng)
        for k, vals in payload.get("q_table", {}).items():
            agent.q_table[str(k)] = [float(v) for v in vals]
            agent.visit_counts[str(k)] = [int(c) for c in payload.get("visit_counts", {}).get(k, [0, 0, 0, 0])]
        agent.episodes_trained = int(payload.get("episodes_trained", 0))
        agent.total_updates = int(payload.get("total_updates", 0))
        agent.seed = seed
        agent.env_config_meta = cfg.to_dict()
        prior_elapsed = float(payload.get("training_time_sec", 0.0))
        bvr = payload.get("best_val_reward")
        best_val_reward = float(bvr) if bvr is not None else float("-inf")
        history = list(payload.get("history", []))
        env_seed = seed_mgr.derive("train", 10000 + agent.episodes_trained)
        logger.log(
            {"event": "resumed", "model_family": MODEL_FAMILY_TABULAR_RL, "episodes_trained": agent.episodes_trained},
            message=f"[tabular_q] Resumed from {r_path} at ep={agent.episodes_trained} states={len(agent.q_table)}",
        )
    else:
        resolved_q = q_config if q_config is not None else TabularQConfig(eps_decay_episodes=max(1, int(episodes * 0.8)))
        agent = TabularQLearningAgent(resolved_q, encoder=encoder, rng=seed_mgr.spawn_rng("agent", 0))
        agent.seed = seed
        agent.env_config_meta = cfg.to_dict()
        prior_elapsed = 0.0
        best_val_reward = float("-inf")
        history = []
        env_seed = seed_mgr.derive("train", 0)

    env = BlackjackEnv(train_env_cfg, seed=env_seed, encoder=encoder)
    start_ep = agent.episodes_trained + 1
    session_start = time.perf_counter()
    window_rewards: list[float] = []
    last_val_dict: dict[str, object] | None = None
    status = "completed"

    try:
        with GracefulStopHandler() as stopper:
            for ep in range(start_ep, episodes + 1):
                if stopper.stop_requested:
                    status = f"interrupted_{stopper.signal_name}"
                    break
                if max_runtime_sec is not None and (time.perf_counter() - session_start) >= max_runtime_sec:
                    status = "stopped_time_limit"
                    break

                obs, info = env.reset()
                terminated = bool(info.get("terminated", False))
                truncated = bool(info.get("truncated", False))
                ep_reward = 0.0
                eps = agent.current_epsilon(ep - 1)

                while not (terminated or truncated):
                    sk = encoder.encode_tabular_key(obs).to_string()
                    action, _, _ = agent.select_action(obs, explore=True, epsilon=eps)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    nk = None if done else encoder.encode_tabular_key(next_obs).to_string()
                    agent.update(
                        state_key=sk,
                        action=action,
                        reward=reward,
                        next_state_key=nk,
                        next_action_mask=next_obs.action_mask,
                        done=done,
                    )
                    ep_reward += reward
                    obs = next_obs

                agent.episodes_trained += 1
                window_rewards.append(ep_reward)

                do_eval = (eval_interval > 0 and ep % eval_interval == 0) or ep == episodes
                do_ckpt = (checkpoint_interval > 0 and ep % checkpoint_interval == 0) or ep == episodes
                if do_eval or do_ckpt:
                    agent.training_time_sec = prior_elapsed + (time.perf_counter() - session_start)
                    avg_w = sum(window_rewards) / max(1, len(window_rewards))
                    window_rewards.clear()
                    entry: dict[str, float] = {
                        "episode": float(ep),
                        "train_avg_reward": round(avg_w, 6),
                        "epsilon": round(eps, 6),
                        "states_visited": float(len(agent.q_table)),
                        "elapsed_sec": round(agent.training_time_sec, 4),
                    }
                    is_best = False
                    if do_eval and val_episodes > 0:
                        val_ev = evaluate_rl_agent(agent, env_config=cfg, num_episodes=val_episodes, eval_seed=val_seed)
                        last_val_dict = val_ev.to_dict()
                        entry["val_avg_reward"] = round(val_ev.avg_reward_units, 6)
                        entry["val_std_error"] = round(val_ev.std_error_units, 6)
                        entry["val_win_rate"] = round(val_ev.win_rate, 6)
                        if val_ev.avg_reward_units > best_val_reward:
                            best_val_reward = val_ev.avg_reward_units
                            is_best = True
                    history.append(entry)
                    eta = estimate_eta_sec(ep - start_ep + 1, episodes - start_ep + 1, time.perf_counter() - session_start)
                    eta_str = format_duration(eta) if eta is not None else "--:--"
                    logger.log(
                        {"event": "progress", "model_family": MODEL_FAMILY_TABULAR_RL, **entry, "is_best": is_best},
                        message=(
                            f"[tabular_q] ep {ep}/{episodes} ({(ep / episodes) * 100:.1f}%) "
                            f"eps={eps:.3f} states={len(agent.q_table)}"
                            + (f" val_r={entry['val_avg_reward']:+.4f}±{entry['val_std_error']:.4f}" if "val_avg_reward" in entry else "")
                            + f" eta={eta_str}{' [BEST]' if is_best else ''}"
                        ),
                    )
                    if is_best:
                        _save_tabular_q_state(
                            best_path,
                            agent=agent,
                            env_config=cfg,
                            seed=seed,
                            best_val_reward=best_val_reward,
                            history=history,
                            val_summary=last_val_dict,
                            status="best",
                        )
                    if do_ckpt:
                        _save_tabular_q_state(
                            latest_path,
                            agent=agent,
                            env_config=cfg,
                            seed=seed,
                            best_val_reward=best_val_reward,
                            history=history,
                            val_summary=last_val_dict,
                            status="in_progress" if ep < episodes else "completed",
                        )
    finally:
        env.close()

    agent.training_time_sec = prior_elapsed + (time.perf_counter() - session_start)
    _save_tabular_q_state(
        latest_path,
        agent=agent,
        env_config=cfg,
        seed=seed,
        best_val_reward=best_val_reward,
        history=history,
        val_summary=last_val_dict,
        status=status,
    )
    if not best_path.exists():
        _save_tabular_q_state(
            best_path,
            agent=agent,
            env_config=cfg,
            seed=seed,
            best_val_reward=best_val_reward,
            history=history,
            val_summary=last_val_dict,
            status=status,
        )
    logger.log(
        {"event": "finished", "model_family": MODEL_FAMILY_TABULAR_RL, "status": status, "episodes_trained": agent.episodes_trained, "elapsed_sec": round(agent.training_time_sec, 4)},
        message=f"[tabular_q] Finished status={status} ep={agent.episodes_trained} elapsed={format_duration(agent.training_time_sec)}",
    )
    return {
        "model_family": MODEL_FAMILY_TABULAR_RL,
        "status": status,
        "episodes_trained": agent.episodes_trained,
        "total_updates": agent.total_updates,
        "num_states_visited": len(agent.q_table),
        "best_val_reward": best_val_reward if math.isfinite(best_val_reward) else None,
        "elapsed_sec": round(agent.training_time_sec, 4),
        "latest_path": str(latest_path),
        "best_path": str(best_path),
        "test_seed_accessed": False,
    }


def _save_dqn_bundle(
    target_dir: Path,
    *,
    agent: DQNAgent,
    env_config: EnvConfig,
    save_replay: bool,
    best_val_reward: float,
    history: list[dict[str, float]],
    val_summary: dict[str, object] | None,
    status: str,
) -> dict[str, object]:
    target_dir.mkdir(parents=True, exist_ok=True)
    online_path = target_dir / "dqn.online.pt"
    target_path = target_dir / "dqn.target.pt"
    opt_path = target_dir / "optimizer_state.pt"
    meta_path = target_dir / "dqn.meta.json"
    trainer_state_path = target_dir / "trainer_state.json"
    replay_path = target_dir / "replay_buffer.npz"

    atomic_torch_save(online_path, agent.online_net.state_dict())
    atomic_torch_save(target_path, agent.target_net.state_dict())
    atomic_torch_save(
        opt_path,
        {
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
        },
    )

    limitations: list[str] = []
    if save_replay:
        agent.replay.save_npz(str(replay_path), compressed=True)
        replay_file_name: str | None = replay_path.name
    else:
        replay_file_name = None
        limitations.append(
            "Replay buffer was NOT saved (--no-save-replay). Resuming continues with an empty "
            "replay buffer and must refill min_replay_size transitions before gradient updates resume."
        )

    meta_payload: dict[str, object] = {
        "model_family": MODEL_FAMILY_DQN,
        "model_version": agent.config.model_version,
        "checkpoint_schema_version": DQN_CHECKPOINT_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_dim": agent.config.input_dim,
        "action_order": [a.value for a in ACTION_ORDER],
        "dqn_config": agent.config.to_dict(),
        "env_config": env_config.to_dict(),
        "seed": agent.config.seed,
        "status": status,
        "env_steps": agent.env_steps,
        "grad_steps": agent.grad_steps,
        "target_sync_count": agent.target_sync_count,
        "episodes_trained": agent.episodes_trained,
        "epsilon": round(agent.current_epsilon(), 8),
        "training_time_sec": round(agent.training_time_sec, 4),
        "replay_saved": save_replay,
        "replay_size": len(agent.replay),
        "replay_file": replay_file_name,
        "resume_limitations": limitations,
        "weights_files": {"online": online_path.name, "target": target_path.name},
        "test_seed_accessed_during_training": False,
    }
    atomic_write_json(meta_path, meta_payload)
    atomic_write_json(
        trainer_state_path,
        {
            "status": status,
            "env_steps": agent.env_steps,
            "grad_steps": agent.grad_steps,
            "target_sync_count": agent.target_sync_count,
            "episodes_trained": agent.episodes_trained,
            "epsilon": round(agent.current_epsilon(), 8),
            "explore_rng_state": _rng_state_to_json(agent._explore_rng.getstate()),
            "best_val_reward": round(best_val_reward, 6) if math.isfinite(best_val_reward) else None,
            "training_time_sec": round(agent.training_time_sec, 4),
            "replay_saved": save_replay,
            "resume_limitations": limitations,
            "val_summary": val_summary,
            "history": history,
        },
    )
    return {
        "online_weights": str(online_path),
        "target_weights": str(target_path),
        "optimizer_state": str(opt_path),
        "metadata": str(meta_path),
        "trainer_state": str(trainer_state_path),
        "replay_buffer": str(replay_path) if save_replay else None,
    }


def run_dqn_resumable(
    *,
    env_config: EnvConfig | None = None,
    dqn_config: DQNConfig | None = None,
    output_dir: str | Path,
    episodes: int = 15000,
    max_grad_steps: int | None = None,
    checkpoint_interval: int = 2000,
    eval_interval: int = 2000,
    val_episodes: int = 1000,
    val_dataset_path: str | Path | None = None,
    max_runtime_sec: float | None = None,
    save_replay: bool = True,
    num_threads: int = 2,
    seed: int = DEFAULT_MASTER_SEED,
    resume_from: str | Path | None = None,
    echo: bool = True,
) -> dict[str, object]:
    """Resumable, time-bounded DQN training saving `latest/` & `best/` + Replay Buffer."""
    if num_threads >= 1:
        torch.set_num_threads(num_threads)

    cfg = env_config if env_config is not None else EnvConfig(num_decks=6)
    train_env_cfg = EnvConfig(
        num_decks=cfg.num_decks,
        penetration=cfg.penetration,
        stand_on_soft_17=cfg.stand_on_soft_17,
        blackjack_payout_ratio=cfg.blackjack_payout_ratio,
        allow_double_after_split=cfg.allow_double_after_split,
        split_by_value=cfg.split_by_value,
        dealer_peek_for_blackjack=cfg.dealer_peek_for_blackjack,
        skip_immediate_terminal=True,
    )
    out_root = Path(output_dir)
    latest_dir = out_root / "latest"
    best_dir = out_root / "best"
    logger = TrainingLogger(out_root / "train_log.jsonl", echo=echo)

    val_stream: StreamingJSONLSplit | None = None
    if val_dataset_path is not None:
        val_stream = StreamingJSONLSplit(_resolve_samples_jsonl(val_dataset_path), split="val")

    encoder = StateEncoder()
    seed_mgr = SeedManager(seed)
    val_seed = seed_mgr.derive("eval", 88)

    if resume_from is not None:
        r_dir = Path(resume_from)
        meta = json.loads((r_dir / "dqn.meta.json").read_text(encoding="utf-8"))
        tstate = json.loads((r_dir / "trainer_state.json").read_text(encoding="utf-8"))
        loaded_cfg = DQNConfig.from_dict(meta["dqn_config"])
        seed = loaded_cfg.seed
        seed_mgr = SeedManager(seed)
        val_seed = seed_mgr.derive("eval", 88)
        agent = DQNAgent(loaded_cfg, encoder=encoder)
        agent.online_net.load_state_dict(
            torch.load(r_dir / "dqn.online.pt", map_location="cpu", weights_only=True)
        )
        agent.target_net.load_state_dict(
            torch.load(r_dir / "dqn.target.pt", map_location="cpu", weights_only=True)
        )
        opt_blob = torch.load(r_dir / "optimizer_state.pt", map_location="cpu", weights_only=False)
        agent.optimizer.load_state_dict(opt_blob["optimizer_state_dict"])
        torch.set_rng_state(opt_blob["torch_rng_state"])
        if "explore_rng_state" in tstate:
            agent._explore_rng.setstate(_rng_state_from_json(tstate["explore_rng_state"]))

        replay_file = r_dir / "replay_buffer.npz"
        replay_restored = False
        if bool(meta.get("replay_saved", False)) and replay_file.exists():
            agent.replay.load_npz(str(replay_file))
            replay_restored = True

        agent.env_steps = int(tstate.get("env_steps", 0))
        agent.grad_steps = int(tstate.get("grad_steps", 0))
        agent.target_sync_count = int(tstate.get("target_sync_count", 1))
        agent.episodes_trained = int(tstate.get("episodes_trained", 0))
        agent.env_config_meta = cfg.to_dict()
        prior_elapsed = float(tstate.get("training_time_sec", 0.0))
        bvr = tstate.get("best_val_reward")
        best_val_reward = float(bvr) if bvr is not None else float("-inf")
        history = list(tstate.get("history", []))
        env_seed = seed_mgr.derive("train", 20000 + agent.episodes_trained)
        logger.log(
            {"event": "resumed", "model_family": MODEL_FAMILY_DQN, "episodes_trained": agent.episodes_trained, "grad_steps": agent.grad_steps, "replay_restored": replay_restored, "replay_size": len(agent.replay)},
            message=(
                f"[dqn] Resumed from {r_dir} ep={agent.episodes_trained} grad_steps={agent.grad_steps} "
                f"replay_restored={replay_restored} (size={len(agent.replay)})"
            ),
        )
    else:
        resolved_dqn = dqn_config if dqn_config is not None else DQNConfig(seed=seed)
        agent = DQNAgent(resolved_dqn, encoder=encoder)
        agent.env_config_meta = cfg.to_dict()
        prior_elapsed = 0.0
        best_val_reward = float("-inf")
        history = []
        env_seed = seed_mgr.derive("train", 10)

    env = BlackjackEnv(train_env_cfg, seed=env_seed, encoder=encoder)
    start_ep = agent.episodes_trained + 1
    session_start = time.perf_counter()
    window_rewards: list[float] = []
    window_losses: list[float] = []
    last_val_dict: dict[str, object] | None = None
    status = "completed"
    hit_grad_cap = False

    try:
        with GracefulStopHandler() as stopper:
            for ep in range(start_ep, episodes + 1):
                if hit_grad_cap:
                    status = "stopped_grad_steps"
                    break
                if stopper.stop_requested:
                    status = f"interrupted_{stopper.signal_name}"
                    break
                if max_runtime_sec is not None and (time.perf_counter() - session_start) >= max_runtime_sec:
                    status = "stopped_time_limit"
                    break

                obs, info = env.reset()
                terminated = bool(info.get("terminated", False))
                truncated = bool(info.get("truncated", False))
                ep_reward = 0.0

                while not (terminated or truncated):
                    s_vec = encoder.encode_features(obs)
                    action, _, _, _ = agent.select_action(obs, explore=True)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    n_vec = encoder.encode_features(next_obs)
                    agent.store_transition(
                        state=s_vec,
                        action=action,
                        reward=reward,
                        next_state=n_vec,
                        next_action_mask=next_obs.action_mask,
                        done=done,
                    )
                    if agent.env_steps % agent.config.train_freq == 0:
                        if max_grad_steps is None or agent.grad_steps < max_grad_steps:
                            loss = agent.train_step()
                            if loss is not None:
                                window_losses.append(loss)
                        if max_grad_steps is not None and agent.grad_steps >= max_grad_steps:
                            hit_grad_cap = True
                    ep_reward += reward
                    obs = next_obs

                agent.episodes_trained += 1
                window_rewards.append(ep_reward)

                do_eval = (eval_interval > 0 and ep % eval_interval == 0) or ep == episodes or hit_grad_cap
                do_ckpt = (checkpoint_interval > 0 and ep % checkpoint_interval == 0) or ep == episodes or hit_grad_cap
                if do_eval or do_ckpt:
                    agent.training_time_sec = prior_elapsed + (time.perf_counter() - session_start)
                    avg_r = sum(window_rewards) / max(1, len(window_rewards))
                    avg_l = (sum(window_losses) / len(window_losses)) if window_losses else 0.0
                    window_rewards.clear()
                    window_losses.clear()
                    entry: dict[str, float] = {
                        "episode": float(ep),
                        "env_steps": float(agent.env_steps),
                        "grad_steps": float(agent.grad_steps),
                        "epsilon": round(agent.current_epsilon(), 6),
                        "train_avg_reward": round(avg_r, 6),
                        "train_avg_loss": round(avg_l, 6),
                        "elapsed_sec": round(agent.training_time_sec, 4),
                    }
                    is_best = False
                    if do_eval and val_episodes > 0:
                        val_ev = evaluate_rl_agent(agent, env_config=cfg, num_episodes=val_episodes, eval_seed=val_seed)
                        last_val_dict = val_ev.to_dict()
                        entry["val_avg_reward"] = round(val_ev.avg_reward_units, 6)
                        entry["val_std_error"] = round(val_ev.std_error_units, 6)
                        entry["val_win_rate"] = round(val_ev.win_rate, 6)
                        if val_stream is not None:
                            ds_vm = _eval_dqn_on_val_stream(agent, val_stream)
                            entry.update({k: round(v, 6) for k, v in ds_vm.items()})
                            last_val_dict.update({k: round(v, 6) for k, v in ds_vm.items()})
                        if val_ev.avg_reward_units > best_val_reward:
                            best_val_reward = val_ev.avg_reward_units
                            is_best = True
                    history.append(entry)
                    eta = estimate_eta_sec(ep - start_ep + 1, episodes - start_ep + 1, time.perf_counter() - session_start)
                    eta_str = format_duration(eta) if eta is not None else "--:--"
                    logger.log(
                        {"event": "progress", "model_family": MODEL_FAMILY_DQN, **entry, "is_best": is_best},
                        message=(
                            f"[dqn] ep {ep}/{episodes} ({(ep / episodes) * 100:.1f}%) "
                            f"grad={agent.grad_steps} eps={entry['epsilon']:.3f} loss={avg_l:.4f}"
                            + (f" val_r={entry['val_avg_reward']:+.4f}±{entry['val_std_error']:.4f}" if "val_avg_reward" in entry else "")
                            + f" eta={eta_str}{' [BEST]' if is_best else ''}"
                        ),
                    )
                    if is_best:
                        _save_dqn_bundle(
                            best_dir,
                            agent=agent,
                            env_config=cfg,
                            save_replay=False,  # best/ is for inference/eval; keep replay in latest/ to save disk
                            best_val_reward=best_val_reward,
                            history=history,
                            val_summary=last_val_dict,
                            status="best",
                        )
                    if do_ckpt:
                        _save_dqn_bundle(
                            latest_dir,
                            agent=agent,
                            env_config=cfg,
                            save_replay=save_replay,
                            best_val_reward=best_val_reward,
                            history=history,
                            val_summary=last_val_dict,
                            status="in_progress" if ep < episodes else "completed",
                        )
    finally:
        env.close()

    agent.training_time_sec = prior_elapsed + (time.perf_counter() - session_start)
    latest_paths = _save_dqn_bundle(
        latest_dir,
        agent=agent,
        env_config=cfg,
        save_replay=save_replay,
        best_val_reward=best_val_reward,
        history=history,
        val_summary=last_val_dict,
        status=status,
    )
    if not (best_dir / "dqn.online.pt").exists():
        _save_dqn_bundle(
            best_dir,
            agent=agent,
            env_config=cfg,
            save_replay=False,
            best_val_reward=best_val_reward,
            history=history,
            val_summary=last_val_dict,
            status=status,
        )
    logger.log(
        {"event": "finished", "model_family": MODEL_FAMILY_DQN, "status": status, "episodes_trained": agent.episodes_trained, "grad_steps": agent.grad_steps, "elapsed_sec": round(agent.training_time_sec, 4)},
        message=f"[dqn] Finished status={status} ep={agent.episodes_trained} grad={agent.grad_steps} elapsed={format_duration(agent.training_time_sec)}",
    )
    return {
        "model_family": MODEL_FAMILY_DQN,
        "status": status,
        "episodes_trained": agent.episodes_trained,
        "env_steps": agent.env_steps,
        "grad_steps": agent.grad_steps,
        "replay_saved": save_replay,
        "replay_size": len(agent.replay),
        "best_val_reward": best_val_reward if math.isfinite(best_val_reward) else None,
        "elapsed_sec": round(agent.training_time_sec, 4),
        "latest_dir": str(latest_dir),
        "best_dir": str(best_dir),
        "latest_paths": latest_paths,
        "test_seed_accessed": False,
    }


def inspect_resources_and_checkpoint(path: str | Path | None = None) -> dict[str, object]:
    """Report current system RAM/CPU budget and optional checkpoint status without training."""
    import os

    report: dict[str, object] = {
        "cpu_count": os.cpu_count(),
        "memory": get_system_memory_info_mb(),
        "replay_buffer_footprint_mb": {
            "capacity_10000": round(estimate_replay_buffer_mb(10000, FEATURE_DIM), 2),
            "capacity_20000": round(estimate_replay_buffer_mb(20000, FEATURE_DIM), 2),
            "capacity_50000": round(estimate_replay_buffer_mb(50000, FEATURE_DIM), 2),
        },
    }
    if path is not None:
        p = Path(path)
        if p.is_file() and p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            report["checkpoint"] = {
                "path": str(p),
                "model_family": data.get("model_family"),
                "status": data.get("status"),
                "episodes_trained": data.get("episodes_trained"),
                "num_states_visited": data.get("num_states_visited"),
                "current_epsilon": data.get("current_epsilon"),
                "best_val_reward": data.get("best_val_reward"),
                "training_time_sec": data.get("training_time_sec"),
            }
        elif p.is_dir():
            if (p / "model.meta.json").exists():
                meta = json.loads((p / "model.meta.json").read_text(encoding="utf-8"))
                report["checkpoint"] = {
                    "path": str(p),
                    "model_family": meta.get("model_family"),
                    "status": meta.get("status"),
                    "epoch": meta.get("epoch"),
                    "grad_step": meta.get("grad_step"),
                    "best_epoch": meta.get("best_epoch"),
                    "best_val_loss": meta.get("best_val_loss"),
                    "training_time_sec": meta.get("training_time_sec"),
                    "has_resume_state": (p / "resume_state.pt").exists(),
                }
            elif (p / "dqn.meta.json").exists():
                meta = json.loads((p / "dqn.meta.json").read_text(encoding="utf-8"))
                report["checkpoint"] = {
                    "path": str(p),
                    "model_family": meta.get("model_family"),
                    "status": meta.get("status"),
                    "episodes_trained": meta.get("episodes_trained"),
                    "grad_steps": meta.get("grad_steps"),
                    "epsilon": meta.get("epsilon"),
                    "replay_saved": meta.get("replay_saved"),
                    "replay_size": meta.get("replay_size"),
                    "resume_limitations": meta.get("resume_limitations"),
                    "training_time_sec": meta.get("training_time_sec"),
                }
            else:
                raise FileNotFoundError(f"No recognized checkpoint metadata found in {p}")
        else:
            raise FileNotFoundError(f"Checkpoint path not found: {p}")
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Blackjack Lab low-resource, resumable offline training CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # supervised
    p_sup = sub.add_parser("supervised", help="Streaming, resumable Supervised NN training.")
    p_sup.add_argument("--dataset", type=str, required=True, help="Dataset dir or samples.jsonl.")
    p_sup.add_argument("--output-dir", type=str, default="ml_artifacts/long_runs/supervised")
    p_sup.add_argument("--epochs", type=int, default=80)
    p_sup.add_argument("--batch-size", type=int, default=64)
    p_sup.add_argument("--lr", type=float, default=1e-3)
    p_sup.add_argument("--weight-decay", type=float, default=1e-4)
    p_sup.add_argument("--policy-weight", type=float, default=0.5)
    p_sup.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    p_sup.add_argument("--dropout", type=float, default=0.05)
    p_sup.add_argument("--task-mode", type=str, default="dual", choices=["dual", "ev_regression", "classification"])
    p_sup.add_argument("--patience", type=int, default=15)
    p_sup.add_argument("--checkpoint-interval", type=int, default=5)
    p_sup.add_argument("--val-interval", type=int, default=1)
    p_sup.add_argument("--max-runtime-sec", type=float, default=None)
    p_sup.add_argument("--num-threads", type=int, default=2)
    p_sup.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    p_sup.add_argument("--model-version", type=str, default="sup_mlp_long_v1.0")
    p_sup.add_argument("--resume-from", type=str, default=None)

    # tabular-q
    p_tq = sub.add_parser("tabular-q", help="Resumable Tabular Q-Learning training.")
    p_tq.add_argument("--num-decks", type=int, default=6, choices=[1, 2, 6, 8])
    p_tq.add_argument("--output-dir", type=str, default="ml_artifacts/long_runs/tabular_q")
    p_tq.add_argument("--episodes", type=int, default=50000)
    p_tq.add_argument("--alpha", type=float, default=0.05)
    p_tq.add_argument("--gamma", type=float, default=1.0)
    p_tq.add_argument("--eps-start", type=float, default=1.0)
    p_tq.add_argument("--eps-end", type=float, default=0.05)
    p_tq.add_argument("--eps-decay-episodes", type=int, default=40000)
    p_tq.add_argument("--checkpoint-interval", type=int, default=5000)
    p_tq.add_argument("--eval-interval", type=int, default=5000)
    p_tq.add_argument("--val-episodes", type=int, default=1000)
    p_tq.add_argument("--max-runtime-sec", type=float, default=None)
    p_tq.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    p_tq.add_argument("--resume-from", type=str, default=None)

    # dqn
    p_dqn = sub.add_parser("dqn", help="Resumable DQN training with Replay Buffer persistence.")
    p_dqn.add_argument("--num-decks", type=int, default=6, choices=[1, 2, 6, 8])
    p_dqn.add_argument("--output-dir", type=str, default="ml_artifacts/long_runs/dqn")
    p_dqn.add_argument("--episodes", type=int, default=15000)
    p_dqn.add_argument("--max-grad-steps", type=int, default=None)
    p_dqn.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    p_dqn.add_argument("--gamma", type=float, default=1.0)
    p_dqn.add_argument("--lr", type=float, default=5e-4)
    p_dqn.add_argument("--batch-size", type=int, default=64)
    p_dqn.add_argument("--replay-capacity", type=int, default=20000)
    p_dqn.add_argument("--min-replay-size", type=int, default=500)
    p_dqn.add_argument("--target-update-freq", type=int, default=200)
    p_dqn.add_argument("--eps-start", type=float, default=1.0)
    p_dqn.add_argument("--eps-end", type=float, default=0.05)
    p_dqn.add_argument("--eps-decay-steps", type=int, default=18000)
    p_dqn.add_argument("--double-dqn", action="store_true")
    p_dqn.add_argument("--checkpoint-interval", type=int, default=2000)
    p_dqn.add_argument("--eval-interval", type=int, default=2000)
    p_dqn.add_argument("--val-episodes", type=int, default=1000)
    p_dqn.add_argument("--val-dataset", type=str, default=None, help="Optional dataset dir/jsonl (val split only).")
    p_dqn.add_argument("--max-runtime-sec", type=float, default=None)
    p_dqn.add_argument("--no-save-replay", action="store_true")
    p_dqn.add_argument("--num-threads", type=int, default=2)
    p_dqn.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    p_dqn.add_argument("--resume-from", type=str, default=None)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect CPU/RAM budget and optional checkpoint status.")
    p_ins.add_argument("--path", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "supervised":
        res = run_supervised_resumable(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            policy_loss_weight=args.policy_weight,
            hidden_dims=tuple(args.hidden),
            dropout=args.dropout,
            task_mode=args.task_mode,
            early_stopping_patience=args.patience,
            checkpoint_interval=args.checkpoint_interval,
            val_interval=args.val_interval,
            max_runtime_sec=args.max_runtime_sec,
            num_threads=args.num_threads,
            seed=args.seed,
            model_version=args.model_version,
            resume_from=args.resume_from,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.command == "tabular-q":
        q_cfg = TabularQConfig(
            alpha=args.alpha,
            gamma=args.gamma,
            eps_start=args.eps_start,
            eps_end=args.eps_end,
            eps_decay_episodes=args.eps_decay_episodes,
        )
        res = run_tabular_q_resumable(
            env_config=EnvConfig(num_decks=args.num_decks),
            q_config=q_cfg,
            output_dir=args.output_dir,
            episodes=args.episodes,
            checkpoint_interval=args.checkpoint_interval,
            eval_interval=args.eval_interval,
            val_episodes=args.val_episodes,
            max_runtime_sec=args.max_runtime_sec,
            seed=args.seed,
            resume_from=args.resume_from,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.command == "dqn":
        dqn_cfg = DQNConfig(
            hidden_dims=tuple(args.hidden),
            gamma=args.gamma,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            replay_capacity=args.replay_capacity,
            min_replay_size=args.min_replay_size,
            target_update_freq=args.target_update_freq,
            eps_start=args.eps_start,
            eps_end=args.eps_end,
            eps_decay_steps=args.eps_decay_steps,
            use_double_dqn=args.double_dqn,
            seed=args.seed,
        )
        res = run_dqn_resumable(
            env_config=EnvConfig(num_decks=args.num_decks),
            dqn_config=dqn_cfg,
            output_dir=args.output_dir,
            episodes=args.episodes,
            max_grad_steps=args.max_grad_steps,
            checkpoint_interval=args.checkpoint_interval,
            eval_interval=args.eval_interval,
            val_episodes=args.val_episodes,
            val_dataset_path=args.val_dataset,
            max_runtime_sec=args.max_runtime_sec,
            save_replay=not args.no_save_replay,
            num_threads=args.num_threads,
            seed=args.seed,
            resume_from=args.resume_from,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.command == "inspect":
        print(json.dumps(inspect_resources_and_checkpoint(args.path), indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
