"""Phase 2: Train 5-seed `BlackjackResNetV2` Deep Ensemble with Expected-Regret surrogate loss."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from app.ml.v2.features import FEATURE_V2_DIM, FEATURE_V2_SCHEMA_VERSION
from app.ml.v2.models import (
    BlackjackResNetV2,
    ResNetV2Config,
    ResNetV2Ensemble,
    mask_scores,
)


def _compute_split_metrics(
    model: BlackjackResNetV2,
    X: torch.Tensor,
    M: torch.Tensor,
    EV: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        pred_ev, policy_logits = model(X)
        mask_bool = M > 0.5
        denom = mask_bool.sum().clamp(min=1).float()
        abs_err = (pred_ev - EV).abs() * M
        sq_err = ((pred_ev - EV) ** 2) * M
        ev_mae = float((abs_err.sum() / denom).item())
        ev_rmse = float(torch.sqrt(sq_err.sum() / denom).item())

        masked_ev_true = mask_scores(EV, M)
        oracle_best_ev, oracle_best_idx = masked_ev_true.max(dim=-1)

        # Action selected by predicted EV head (matches ensemble EV averaging!)
        masked_pred_ev = mask_scores(pred_ev, M)
        pred_idx = masked_pred_ev.argmax(dim=-1)
        chosen_true_ev = EV.gather(1, pred_idx.unsqueeze(1)).squeeze(1)
        regrets = (oracle_best_ev - chosen_true_ev).clamp(min=0.0)
        agree = (pred_idx == oracle_best_idx).float()

        # Also check policy head agreement for comparison
        masked_pol = mask_scores(policy_logits, M)
        pol_idx = masked_pol.argmax(dim=-1)
        pol_chosen_ev = EV.gather(1, pol_idx.unsqueeze(1)).squeeze(1)
        pol_regrets = (oracle_best_ev - pol_chosen_ev).clamp(min=0.0)
        pol_agree = (pol_idx == oracle_best_idx).float()

    return {
        "n": int(X.shape[0]),
        "ev_mae": round(ev_mae, 6),
        "ev_rmse": round(ev_rmse, 6),
        "mean_regret": round(float(regrets.mean().item()), 6),
        "p95_regret": round(float(torch.quantile(regrets, 0.95).item()), 6),
        "oracle_agreement_rate": round(float(agree.mean().item()), 6),
        "policy_mean_regret": round(float(pol_regrets.mean().item()), 6),
        "policy_agreement_rate": round(float(pol_agree.mean().item()), 6),
    }


def train_single_resnet_v2(
    arrays_path: Path,
    out_dir: Path,
    *,
    seed: int,
    epochs: int = 80,
    batch_size: int = 128,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 192,
    num_blocks: int = 3,
    dropout: float = 0.05,
    regret_loss_weight: float = 1.5,
    policy_loss_weight: float = 0.35,
    soft_temp: float = 0.12,
    num_threads: int = 2,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(num_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(arrays_path, allow_pickle=False)
    feats = data["features"].astype(np.float32)
    masks = data["action_masks"].astype(np.float32)
    evs = data["evs"].astype(np.float32)
    splits = data["splits"]

    tr_idx = splits == 0
    va_idx = splits == 1
    te_idx = splits == 2

    X_tr = torch.from_numpy(feats[tr_idx])
    M_tr = torch.from_numpy(masks[tr_idx])
    EV_tr = torch.from_numpy(evs[tr_idx])

    X_va = torch.from_numpy(feats[va_idx])
    M_va = torch.from_numpy(masks[va_idx])
    EV_va = torch.from_numpy(evs[va_idx])

    X_te = torch.from_numpy(feats[te_idx])
    M_te = torch.from_numpy(masks[te_idx])
    EV_te = torch.from_numpy(evs[te_idx])

    cfg = ResNetV2Config(
        input_dim=FEATURE_V2_DIM,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        dropout=dropout,
    )
    model = BlackjackResNetV2(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=learning_rate * 0.02)

    n_train = int(X_tr.shape[0])
    gen = torch.Generator().manual_seed(seed)

    best_score = (float("inf"), float("inf"))  # (val_mean_regret, val_ev_mae)
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        loss_sum = 0.0
        steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            mb = M_tr[idx]
            evb = EV_tr[idx]

            pred_ev, pol_logits = model(xb)
            mask_bool = mb > 0.5
            denom = mb.sum().clamp(min=1.0)

            # 1. Masked SmoothL1 (Huber) EV regression loss
            huber = F.smooth_l1_loss(pred_ev, evb, reduction="none", beta=0.05) * mb
            ev_loss = huber.sum() / denom

            # 2. Direct Expected Regret surrogate loss on predicted EVs
            masked_true_ev = mask_scores(evb, mb)
            best_true_ev, _ = masked_true_ev.max(dim=-1, keepdim=True)
            true_regret = (best_true_ev - evb).clamp(min=0.0) * mb

            masked_pred_ev = mask_scores(pred_ev, mb)
            probs_ev = F.softmax(masked_pred_ev / soft_temp, dim=-1) * mb
            expected_regret_loss = (probs_ev * true_regret).sum(dim=-1).mean()

            # 3. Soft EV-gap KL policy loss
            target_probs = F.softmax(masked_true_ev / soft_temp, dim=-1)
            log_pol_probs = F.log_softmax(mask_scores(pol_logits, mb), dim=-1)
            kl_loss = -(target_probs * log_pol_probs * mb).sum(dim=-1).mean()

            loss = ev_loss + regret_loss_weight * expected_regret_loss + policy_loss_weight * kl_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_sum += float(loss.item())
            steps += 1

        scheduler.step()

        if epoch == 1 or epoch % 5 == 0 or epoch >= epochs - 10:
            val_m = _compute_split_metrics(model, X_va, M_va, EV_va)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(loss_sum / max(1, steps), 6),
                    "val_mean_regret": val_m["mean_regret"],
                    "val_ev_mae": val_m["ev_mae"],
                    "val_agree": val_m["oracle_agreement_rate"],
                }
            )
            score = (val_m["mean_regret"], val_m["ev_mae"])
            if score < best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)

    weights_path = out_dir / "best.pt"
    torch.save(best_state, weights_path)

    split_metrics = {
        "train": _compute_split_metrics(model, X_tr, M_tr, EV_tr),
        "val": _compute_split_metrics(model, X_va, M_va, EV_va),
        "test": _compute_split_metrics(model, X_te, M_te, EV_te),
    }

    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "model_family": "supervised_nn",
        "model_version": "resnet_v2_ev_regret",
        "feature_schema_version": FEATURE_V2_SCHEMA_VERSION,
        "feature_dim": FEATURE_V2_DIM,
        "seed": seed,
        "total_params": total_params,
        "model_config": cfg.to_dict(),
        "train_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "regret_loss_weight": regret_loss_weight,
            "policy_loss_weight": policy_loss_weight,
            "soft_temp": soft_temp,
        },
        "best_epoch": best_epoch,
        "training_time_sec": round(time.perf_counter() - t0, 3),
        "split_metrics": split_metrics,
        "weights_file": "best.pt",
        "history": history,
    }
    (out_dir / "best.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def train_resnet_v2_ensemble(
    arrays_path: Path,
    out_root: Path,
    *,
    seeds: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030),
    epochs: int = 80,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    members: list[dict[str, Any]] = []
    for s in seeds:
        print(f"  [ResNetV2] Training seed {s}...", flush=True)
        meta = train_single_resnet_v2(
            arrays_path,
            out_root / f"seed_{s}",
            seed=s,
            epochs=epochs,
        )
        print(
            f"    -> seed {s} best_ep={meta['best_epoch']} "
            f"val_reg={meta['split_metrics']['val']['mean_regret']:.6f} "
            f"val_mae={meta['split_metrics']['val']['ev_mae']:.5f} "
            f"val_ag={meta['split_metrics']['val']['oracle_agreement_rate']:.4f} "
            f"({meta['training_time_sec']}s)",
            flush=True,
        )
        members.append(
            {
                "seed": s,
                "weights_file": f"seed_{s}/best.pt",
                "meta_file": f"seed_{s}/best.meta.json",
                "val_mean_regret": meta["split_metrics"]["val"]["mean_regret"],
                "val_ev_mae": meta["split_metrics"]["val"]["ev_mae"],
                "val_agreement": meta["split_metrics"]["val"]["oracle_agreement_rate"],
                "test_mean_regret": meta["split_metrics"]["test"]["mean_regret"],
                "test_ev_mae": meta["split_metrics"]["test"]["ev_mae"],
                "test_agreement": meta["split_metrics"]["test"]["oracle_agreement_rate"],
            }
        )

    best_member = min(members, key=lambda m: (m["val_mean_regret"], m["val_ev_mae"]))
    manifest = {
        "model_family": "supervised_nn_ensemble",
        "model_version": "resnet_v2_ensemble_5seed",
        "feature_schema_version": FEATURE_V2_SCHEMA_VERSION,
        "feature_dim": FEATURE_V2_DIM,
        "model_config": ResNetV2Config().to_dict(),
        "best_single_seed": best_member["seed"],
        "members": members,
    }
    manifest_path = out_root / "ensemble_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Verify ensemble metrics on coverage_v2 val & test splits
    data = np.load(arrays_path, allow_pickle=False)
    feats = data["features"].astype(np.float32)
    masks = data["action_masks"].astype(np.float32)
    evs = data["evs"].astype(np.float32)
    splits = data["splits"]

    ens = ResNetV2Ensemble.from_manifest(manifest_path)
    ens_metrics: dict[str, dict[str, float]] = {}
    for label, code in (("val", 1), ("test", 2)):
        idx = splits == code
        pred_ev, pred_action = ens.predict_ev_batch(feats[idx], masks[idx])
        true_ev = evs[idx]
        m = masks[idx]
        masked_true = np.where(m > 0.5, true_ev, -1e9)
        oracle_best_ev = masked_true.max(axis=-1)
        oracle_idx = masked_true.argmax(axis=-1)
        chosen_ev = true_ev[np.arange(len(pred_action)), pred_action]
        regret = np.maximum(0.0, oracle_best_ev - chosen_ev)
        mae = float((np.abs(pred_ev - true_ev) * m).sum() / max(1.0, m.sum()))
        ens_metrics[label] = {
            "n": int(idx.sum()),
            "mean_regret": round(float(regret.mean()), 6),
            "p95_regret": round(float(np.quantile(regret, 0.95)), 6),
            "oracle_agreement_rate": round(float((pred_action == oracle_idx).mean()), 6),
            "ev_mae": round(mae, 6),
        }

    manifest["ensemble_metrics"] = ens_metrics
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print("Training Phase 2 ResNetV2 5-seed Ensemble...", flush=True)
    res = train_resnet_v2_ensemble(
        Path("ml_artifacts/v2/datasets/coverage_v2/arrays.npz"),
        Path("ml_artifacts/v2/supervised/resnet_v2"),
        seeds=(2026, 2027, 2028, 2029, 2030),
        epochs=60,
    )
    print("ENSEMBLE DONE:", json.dumps(res["ensemble_metrics"], indent=2), flush=True)
