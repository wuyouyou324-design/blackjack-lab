"""Reproducible training, evaluation, and safe checkpointing for Supervised Neural AI."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from app.ml.dataset import DatasetArrays, load_dataset_arrays
from app.ml.seeds import DEFAULT_MASTER_SEED, SeedManager
from app.ml.state_encoder import FEATURE_DIM, FEATURE_SCHEMA_VERSION
from app.ml.supervised.model import (
    BlackjackSupervisedNet,
    SupervisedModelConfig,
    SupervisedTaskMode,
    mask_action_scores,
)
from app.ml.types import ACTION_ORDER

MODEL_FAMILY_SUPERVISED: Literal["supervised_nn"] = "supervised_nn"
SUPERVISED_CHECKPOINT_VERSION: str = "sup_ckpt_v1.0"


SupervisedLossVariant = Literal["baseline", "regret_weighted", "ev_regret_combined"]


@dataclass(frozen=True, slots=True)
class SupervisedTrainConfig:
    """Hyperparameters for supervised training on Blackjack 1.1 Oracle labels."""

    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    policy_loss_weight: float = 0.5
    se_weight_scale: float = 10.0
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 10
    hidden_dims: tuple[int, ...] = (128, 128)
    dropout: float = 0.05
    task_mode: SupervisedTaskMode = "dual"
    loss_variant: SupervisedLossVariant = "baseline"
    regret_weight_alpha: float = 4.0
    regret_weight_max: float = 4.0
    soft_regret_weight: float = 0.75
    soft_regret_temperature: float = 0.5
    seed: int = DEFAULT_MASTER_SEED
    model_version: str = "sup_mlp_v1.0"
    num_threads: int = 2

    def to_dict(self) -> dict[str, object]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "policy_loss_weight": self.policy_loss_weight,
            "se_weight_scale": self.se_weight_scale,
            "max_grad_norm": self.max_grad_norm,
            "early_stopping_patience": self.early_stopping_patience,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "task_mode": self.task_mode,
            "loss_variant": self.loss_variant,
            "regret_weight_alpha": self.regret_weight_alpha,
            "regret_weight_max": self.regret_weight_max,
            "soft_regret_weight": self.soft_regret_weight,
            "soft_regret_temperature": self.soft_regret_temperature,
            "seed": self.seed,
            "model_version": self.model_version,
            "num_threads": self.num_threads,
        }


@dataclass(frozen=True, slots=True)
class SplitMetrics:
    """Real evaluation metrics for one dataset split."""

    split: str
    num_samples: int
    total_loss: float
    ev_mae: float
    ev_rmse: float
    oracle_agreement_rate: float
    mean_ev_regret: float
    illegal_action_count: int
    inference_latency_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "split": self.split,
            "num_samples": self.num_samples,
            "total_loss": round(self.total_loss, 6),
            "ev_mae": round(self.ev_mae, 6),
            "ev_rmse": round(self.ev_rmse, 6),
            "oracle_agreement_rate": round(self.oracle_agreement_rate, 6),
            "mean_ev_regret": round(self.mean_ev_regret, 6),
            "illegal_action_count": self.illegal_action_count,
            "inference_latency_ms": round(self.inference_latency_ms, 4),
        }


@dataclass(frozen=True, slots=True)
class SupervisedTrainResult:
    """Complete training run result including real split metrics and history."""

    model: BlackjackSupervisedNet
    model_config: SupervisedModelConfig
    train_config: SupervisedTrainConfig
    epochs_completed: int
    best_epoch: int
    training_time_sec: float
    split_metrics: dict[str, SplitMetrics]
    history: list[dict[str, float]]

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "model_family": MODEL_FAMILY_SUPERVISED,
            "model_version": self.train_config.model_version,
            "checkpoint_schema_version": SUPERVISED_CHECKPOINT_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_dim": self.model_config.input_dim,
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "epochs_completed": self.epochs_completed,
            "best_epoch": self.best_epoch,
            "training_time_sec": round(self.training_time_sec, 4),
            "split_metrics": {k: v.to_dict() for k, v in self.split_metrics.items()},
            "history": self.history,
        }


def _compute_masked_loss(
    pred_evs: torch.Tensor,
    policy_logits: torch.Tensor,
    target_evs: torch.Tensor,
    target_best_idx: torch.Tensor,
    action_mask: torch.Tensor,
    std_errors: torch.Tensor,
    config: SupervisedTrainConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked EV regression loss + policy / regret-aware loss with bounded normalized weights."""
    mask_bool = action_mask.to(dtype=torch.bool, device=pred_evs.device)
    mask_f = mask_bool.to(dtype=pred_evs.dtype)

    # Down-weight noisy MC action labels relative to exact labels (std_error = 0 -> weight = 1.0)
    precision_weights = mask_f / (1.0 + config.se_weight_scale * torch.clamp(std_errors, min=0.0))
    ev_elem_loss = F.smooth_l1_loss(pred_evs, target_evs, beta=0.1, reduction="none")
    weight_sum = torch.clamp(precision_weights.sum(), min=1.0)
    ev_loss = (ev_elem_loss * precision_weights).sum() / weight_sum

    masked_logits = mask_action_scores(policy_logits, mask_bool)
    ce_per_sample = F.cross_entropy(masked_logits, target_best_idx, reduction="none")

    if config.loss_variant == "baseline":
        policy_loss = ce_per_sample.mean()
        soft_regret_loss = torch.zeros((), dtype=pred_evs.dtype, device=pred_evs.device)
    else:
        # Compute legal action regret vector: r(s, a) = max(0, EV*(s) - EV(s, a))
        masked_target_ev = target_evs.masked_fill(~mask_bool, -1e9)
        best_ev = masked_target_ev.max(dim=-1, keepdim=True).values
        regret_vec = torch.clamp(best_ev - target_evs, min=0.0) * mask_f

        # Max legal regret (best minus worst legal action) bounds sample importance strictly in [1.0, regret_weight_max]
        num_legal = mask_bool.sum(dim=-1)
        max_regret_per_state = regret_vec.max(dim=-1).values
        raw_weights = torch.where(
            num_legal > 1,
            torch.clamp(
                1.0 + config.regret_weight_alpha * max_regret_per_state,
                min=1.0,
                max=config.regret_weight_max,
            ),
            torch.ones_like(max_regret_per_state),
        )
        # Normalize mean sample weight to 1.0 so gradient scale stays comparable across variants
        sample_weights = raw_weights / torch.clamp(raw_weights.mean(), min=1e-6)
        policy_loss = (ce_per_sample * sample_weights).mean()

        if config.loss_variant == "ev_regret_combined":
            # Differentiable expected-regret surrogate via masked softmax over predicted logits
            temp = max(0.05, float(config.soft_regret_temperature))
            probs = F.softmax(masked_logits / temp, dim=-1) * mask_f
            # Precision-damp noisy MC states inside expected-regret surrogate
            state_se = std_errors.gather(1, target_best_idx.unsqueeze(1)).squeeze(1)
            state_prec = 1.0 / (1.0 + config.se_weight_scale * torch.clamp(state_se, min=0.0))
            exp_regret = (probs * regret_vec).sum(dim=-1)
            soft_regret_loss = (exp_regret * state_prec).sum() / torch.clamp(state_prec.sum(), min=1e-6)
        else:
            soft_regret_loss = torch.zeros((), dtype=pred_evs.dtype, device=pred_evs.device)

    if config.task_mode == "ev_regression":
        total = ev_loss
    elif config.task_mode == "classification":
        total = policy_loss + config.soft_regret_weight * soft_regret_loss
    else:
        total = (
            ev_loss
            + config.policy_loss_weight * policy_loss
            + config.soft_regret_weight * soft_regret_loss
        )
    return total, ev_loss, policy_loss


@torch.no_grad()
def evaluate_supervised_split(
    model: BlackjackSupervisedNet,
    arrays: DatasetArrays,
    *,
    split_name: str,
    train_config: SupervisedTrainConfig,
    device: torch.device | None = None,
) -> SplitMetrics:
    """Evaluate a supervised model strictly on one dataset split with action masking."""
    dev = device if device is not None else torch.device("cpu")
    n = len(arrays)
    if n == 0:
        return SplitMetrics(
            split=split_name,
            num_samples=0,
            total_loss=0.0,
            ev_mae=0.0,
            ev_rmse=0.0,
            oracle_agreement_rate=0.0,
            mean_ev_regret=0.0,
            illegal_action_count=0,
            inference_latency_ms=0.0,
        )

    model.eval()
    x = torch.from_numpy(arrays.features).to(dev)
    mask = torch.from_numpy(arrays.action_masks).to(dev)
    target_ev = torch.from_numpy(arrays.action_evs).to(dev)
    target_se = torch.from_numpy(arrays.action_std_errors).to(dev)
    target_idx = torch.from_numpy(arrays.best_action_indices).to(dev)

    t0 = time.perf_counter()
    pred_evs, policy_logits = model(x)
    best_idx, _, _ = model.select_action_indices(x, mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    total_loss, _, _ = _compute_masked_loss(
        pred_evs, policy_logits, target_ev, target_idx, mask, target_se, train_config
    )

    mask_f = mask.to(dtype=pred_evs.dtype)
    legal_count = torch.clamp(mask_f.sum(), min=1.0)
    abs_err = torch.abs(pred_evs - target_ev) * mask_f
    sq_err = ((pred_evs - target_ev) ** 2) * mask_f
    ev_mae = float((abs_err.sum() / legal_count).item())
    ev_rmse = float(torch.sqrt(sq_err.sum() / legal_count).item())

    agreement = float((best_idx == target_idx).to(dtype=torch.float32).mean().item())

    # Regret = Oracle_EV(oracle_best) - Oracle_EV(predicted_action)
    row_arange = torch.arange(n, device=dev)
    chosen_ev = target_ev[row_arange, best_idx]
    oracle_ev = target_ev[row_arange, target_idx]
    mean_regret = float((oracle_ev - chosen_ev).mean().item())

    illegal_chosen = int((~mask[row_arange, best_idx]).sum().item())

    return SplitMetrics(
        split=split_name,
        num_samples=n,
        total_loss=float(total_loss.item()),
        ev_mae=ev_mae,
        ev_rmse=ev_rmse,
        oracle_agreement_rate=agreement,
        mean_ev_regret=mean_regret,
        illegal_action_count=illegal_chosen,
        inference_latency_ms=elapsed_ms / n,
    )


def train_supervised_model(
    arrays: DatasetArrays,
    *,
    config: SupervisedTrainConfig | None = None,
) -> SupervisedTrainResult:
    """Train `BlackjackSupervisedNet` on the `train` split with early stopping on `val`."""
    cfg = config if config is not None else SupervisedTrainConfig()
    if cfg.num_threads >= 1:
        torch.set_num_threads(cfg.num_threads)
    seed_mgr = SeedManager(cfg.seed)
    torch_seed = seed_mgr.derive("train", 0) & 0x7FFF_FFFF
    np_seed = seed_mgr.derive("train", 1)

    torch.manual_seed(torch_seed)
    rng = np.random.default_rng(np_seed)
    device = torch.device("cpu")

    train_arr = arrays.subset("train")
    val_arr = arrays.subset("val")
    test_arr = arrays.subset("test")
    unseen_arr = arrays.subset("unseen")

    if len(train_arr) == 0:
        raise ValueError("Training split is empty; generate a larger dataset or adjust split ratios.")

    model_cfg = SupervisedModelConfig(
        input_dim=int(arrays.features.shape[1]),
        hidden_dims=cfg.hidden_dims,
        num_actions=int(arrays.action_evs.shape[1]),
        dropout=cfg.dropout,
        task_mode=cfg.task_mode,
    )
    model = BlackjackSupervisedNet(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    x_train = torch.from_numpy(train_arr.features).to(device)
    m_train = torch.from_numpy(train_arr.action_masks).to(device)
    y_ev_train = torch.from_numpy(train_arr.action_evs).to(device)
    se_train = torch.from_numpy(train_arr.action_std_errors).to(device)
    y_idx_train = torch.from_numpy(train_arr.best_action_indices).to(device)

    n_train = len(train_arr)
    batch_size = min(cfg.batch_size, n_train)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    no_improve_epochs = 0
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    epochs_completed = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        epoch_loss_sum = 0.0
        epoch_ev_sum = 0.0
        epoch_pol_sum = 0.0
        batches = 0

        for start in range(0, n_train, batch_size):
            idx_np = perm[start : start + batch_size]
            idx_t = torch.from_numpy(idx_np)
            xb = x_train[idx_t]
            mb = m_train[idx_t]
            y_ev_b = y_ev_train[idx_t]
            se_b = se_train[idx_t]
            y_idx_b = y_idx_train[idx_t]

            optimizer.zero_grad(set_to_none=True)
            pred_evs, policy_logits = model(xb)
            loss, ev_loss, pol_loss = _compute_masked_loss(
                pred_evs, policy_logits, y_ev_b, y_idx_b, mb, se_b, cfg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            epoch_loss_sum += float(loss.item())
            epoch_ev_sum += float(ev_loss.item())
            epoch_pol_sum += float(pol_loss.item())
            batches += 1

        epochs_completed = epoch
        train_loss_avg = epoch_loss_sum / max(1, batches)
        entry: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": round(train_loss_avg, 6),
            "train_ev_loss": round(epoch_ev_sum / max(1, batches), 6),
            "train_policy_loss": round(epoch_pol_sum / max(1, batches), 6),
        }

        monitor_loss = train_loss_avg
        if len(val_arr) > 0:
            val_metrics = evaluate_supervised_split(
                model, val_arr, split_name="val", train_config=cfg, device=device
            )
            entry["val_loss"] = round(val_metrics.total_loss, 6)
            entry["val_ev_mae"] = round(val_metrics.ev_mae, 6)
            entry["val_oracle_agreement"] = round(val_metrics.oracle_agreement_rate, 6)
            monitor_loss = val_metrics.total_loss

        history.append(entry)

        if monitor_loss < best_val_loss - 1e-6:
            best_val_loss = monitor_loss
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= cfg.early_stopping_patience:
                break

    training_time_sec = time.perf_counter() - t_start
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.eval()

    split_metrics: dict[str, SplitMetrics] = {
        "train": evaluate_supervised_split(
            model, train_arr, split_name="train", train_config=cfg, device=device
        )
    }
    if len(val_arr) > 0:
        split_metrics["val"] = evaluate_supervised_split(
            model, val_arr, split_name="val", train_config=cfg, device=device
        )
    if len(test_arr) > 0:
        split_metrics["test"] = evaluate_supervised_split(
            model, test_arr, split_name="test", train_config=cfg, device=device
        )
    if len(unseen_arr) > 0:
        split_metrics["unseen"] = evaluate_supervised_split(
            model, unseen_arr, split_name="unseen", train_config=cfg, device=device
        )

    return SupervisedTrainResult(
        model=model,
        model_config=model_cfg,
        train_config=cfg,
        epochs_completed=epochs_completed,
        best_epoch=best_epoch,
        training_time_sec=training_time_sec,
        split_metrics=split_metrics,
        history=history,
    )


def save_supervised_checkpoint(
    result: SupervisedTrainResult,
    output_dir: str | Path,
    *,
    dataset_metadata: dict[str, object] | None = None,
    checkpoint_name: str = "model",
) -> dict[str, str]:
    """Save weights via `torch.save(state_dict)` and metadata in a companion JSON file."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / f"{checkpoint_name}.pt"
    meta_path = out / f"{checkpoint_name}.meta.json"

    torch.save(result.model.state_dict(), weights_path)

    payload = result.to_summary_dict()
    payload["action_order"] = [a.value for a in ACTION_ORDER]
    if dataset_metadata is not None:
        payload["dataset_summary"] = {
            "dataset_schema_version": dataset_metadata.get("dataset_schema_version"),
            "oracle_model": dataset_metadata.get("oracle_model"),
            "num_samples": dataset_metadata.get("num_samples"),
            "split_counts": dataset_metadata.get("split_counts"),
            "env_config": dataset_metadata.get("env_config"),
            "leakage_verification": dataset_metadata.get("leakage_verification"),
        }
    history_path = out / f"{checkpoint_name}.history.json"
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    history_path.write_text(
        json.dumps(
            {
                "model_family": MODEL_FAMILY_SUPERVISED,
                "model_version": result.train_config.model_version,
                "best_epoch": result.best_epoch,
                "epochs_completed": result.epochs_completed,
                "history": result.history,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "weights": str(weights_path),
        "metadata": str(meta_path),
        "history": str(history_path),
    }


def load_supervised_checkpoint(
    weights_path: str | Path,
    metadata_path: str | Path | None = None,
) -> tuple[BlackjackSupervisedNet, dict[str, object]]:
    """Safely load `BlackjackSupervisedNet` using `weights_only=True` and JSON metadata."""
    w_path = Path(weights_path)
    m_path = Path(metadata_path) if metadata_path is not None else w_path.with_suffix(".meta.json")
    if not w_path.exists():
        raise FileNotFoundError(f"Supervised weights file not found: {w_path}")
    if not m_path.exists():
        raise FileNotFoundError(f"Supervised metadata file not found: {m_path}")

    metadata = json.loads(m_path.read_text(encoding="utf-8"))
    model_cfg = SupervisedModelConfig.from_dict(metadata["model_config"])  # type: ignore[arg-type]
    if model_cfg.input_dim != FEATURE_DIM:
        raise ValueError(
            f"Checkpoint feature dim ({model_cfg.input_dim}) does not match "
            f"current FEATURE_DIM ({FEATURE_DIM})."
        )
    model = BlackjackSupervisedNet(model_cfg)
    state_dict = torch.load(w_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def train_from_dataset_dir(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    config: SupervisedTrainConfig | None = None,
) -> tuple[SupervisedTrainResult, dict[str, str]]:
    """Convenience helper to load dataset, train model, and save checkpoint."""
    arrays, ds_meta = load_dataset_arrays(dataset_dir)
    result = train_supervised_model(arrays, config=config)
    paths = save_supervised_checkpoint(result, output_dir, dataset_metadata=ds_meta)
    return result, paths
