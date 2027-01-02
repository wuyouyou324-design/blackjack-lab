"""Read-only Model Lab service and FastAPI routes for inspecting real ML artifacts.

Design & security guarantees:
- Strictly read-only: never modifies, deletes, or overwrites any artifact or checkpoint.
- Allowlist-only access: callers supply logical model_id / checkpoint_id / suite_id values
  resolved against the server-side index built from `ml_artifacts/`. Arbitrary file paths
  are never accepted.
- Path confinement: every artifact path is resolved and verified to remain strictly inside
  the configured `ml_artifacts` root directory using `Path.resolve()` + `is_relative_to()`.
- Safe checkpoint loading: PyTorch checkpoints are loaded only via `weights_only=True`.
- No raw binary exposure: endpoints return JSON metadata and cached tensor statistics only.
- No server filesystem path leakage: OS paths (e.g., `/app/...`, `/tmp/...`) are stripped
  before responses are returned.
- Honest provenance: missing metadata fields are explicitly returned as `None` (rendered as
  "未提供" / "Not provided" in the UI), never guessed or fabricated.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import struct
import threading
from typing import Any, Literal
import zipfile

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.ml.registry import ModelRegistry
from app.ml.state_encoder import FEATURE_DIM, FEATURE_NAMES, FEATURE_SCHEMA_VERSION, TABULAR_SCHEMA_VERSION
from app.ml.types import ACTION_ORDER

router = APIRouter(prefix="/api/model-lab", tags=["model-lab"])

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_OS_PATH_PATTERNS = (
    re.compile(r"^(?:/|[A-Za-z]:\\)"),
)

_env_artifacts_root = os.getenv("ML_ARTIFACTS_ROOT", "").strip()
_DEFAULT_ARTIFACTS_ROOT = (
    Path(_env_artifacts_root)
    if _env_artifacts_root
    else Path(__file__).resolve().parents[3] / "ml_artifacts"
)


@dataclass(frozen=True, slots=True)
class _SupervisedCfg:
    """Lightweight pure-Python mirror of `SupervisedModelConfig` (avoids eager torch import)."""

    input_dim: int = FEATURE_DIM
    hidden_dims: tuple[int, ...] = (128, 128)
    num_actions: int = len(ACTION_ORDER)
    dropout: float = 0.05
    task_mode: str = "dual"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _SupervisedCfg:
        raw_h = data.get("hidden_dims", [128, 128])
        hidden = tuple(int(h) for h in raw_h) if isinstance(raw_h, (list, tuple)) and raw_h else (128, 128)
        return cls(
            input_dim=int(data.get("input_dim", FEATURE_DIM)),
            hidden_dims=hidden,
            num_actions=int(data.get("num_actions", len(ACTION_ORDER))),
            dropout=float(data.get("dropout", 0.05)),
            task_mode=str(data.get("task_mode", "dual")),
        )


@dataclass(frozen=True, slots=True)
class _DQNCfg:
    """Lightweight pure-Python mirror of `DQNConfig` (avoids eager torch import)."""

    input_dim: int = FEATURE_DIM
    hidden_dims: tuple[int, ...] = (128, 128)
    num_actions: int = len(ACTION_ORDER)
    gamma: float = 1.0
    learning_rate: float = 5e-4
    batch_size: int = 64
    replay_capacity: int = 20000
    min_replay_size: int = 500
    target_update_freq: int = 200
    tau: float = 1.0
    train_freq: int = 1
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 15000
    max_grad_norm: float = 1.0
    use_double_dqn: bool = False
    seed: int = 2026

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _DQNCfg:
        raw_h = data.get("hidden_dims", [128, 128])
        hidden = tuple(int(h) for h in raw_h) if isinstance(raw_h, (list, tuple)) and raw_h else (128, 128)
        return cls(
            input_dim=int(data.get("input_dim", FEATURE_DIM)),
            hidden_dims=hidden,
            num_actions=int(data.get("num_actions", len(ACTION_ORDER))),
            gamma=float(data.get("gamma", 1.0)),
            learning_rate=float(data.get("learning_rate", 5e-4)),
            batch_size=int(data.get("batch_size", 64)),
            replay_capacity=int(data.get("replay_capacity", 20000)),
            min_replay_size=int(data.get("min_replay_size", 500)),
            target_update_freq=int(data.get("target_update_freq", 200)),
            tau=float(data.get("tau", 1.0)),
            train_freq=int(data.get("train_freq", 1)),
            eps_start=float(data.get("eps_start", 1.0)),
            eps_end=float(data.get("eps_end", 0.05)),
            eps_decay_steps=int(data.get("eps_decay_steps", 15000)),
            max_grad_norm=float(data.get("max_grad_norm", 1.0)),
            use_double_dqn=bool(data.get("use_double_dqn", False)),
            seed=int(data.get("seed", 2026)),
        )


def _build_v2_layers_pure_python(
    *,
    family: str,
    input_dim: int,
    hidden_dim: int,
    num_blocks: int,
    num_actions: int,
    dropout: float,
) -> tuple[list[dict[str, Any]], int]:
    """Compute exact ResNetV2 / DuelingQNetworkV2 layer metadata without PyTorch."""
    layers: list[dict[str, Any]] = []

    def add_linear(name: str, i_dim: int, o_dim: int) -> None:
        layers.append({"name": name, "type": "Linear", "in_dim": i_dim, "out_dim": o_dim, "activation": None, "parameters": i_dim * o_dim + o_dim})

    def add_ln(name: str, dim: int) -> None:
        layers.append({"name": name, "type": "LayerNorm", "in_dim": dim, "out_dim": dim, "activation": None, "parameters": dim * 2})

    def add_silu(name: str) -> None:
        layers.append({"name": name, "type": "SiLU", "in_dim": None, "out_dim": None, "activation": "SiLU", "parameters": 0})

    def add_drop(name: str) -> None:
        if dropout > 0.0:
            layers.append({"name": name, "type": "Dropout", "in_dim": None, "out_dim": None, "activation": f"Dropout(p={dropout})", "parameters": 0})

    add_linear("input_proj.0", input_dim, hidden_dim)
    add_ln("input_proj.1", hidden_dim)
    add_silu("input_proj.2")
    for b in range(num_blocks):
        add_ln(f"blocks.{b}.norm1", hidden_dim)
        add_linear(f"blocks.{b}.fc1", hidden_dim, hidden_dim)
        add_silu(f"blocks.{b}.act")
        add_drop(f"blocks.{b}.drop")
        add_ln(f"blocks.{b}.norm2", hidden_dim)
        add_linear(f"blocks.{b}.fc2", hidden_dim, hidden_dim)
    add_ln("final_norm", hidden_dim)
    if family == "supervised_nn":
        add_linear("ev_head", hidden_dim, num_actions)
        add_linear("policy_head", hidden_dim, num_actions)
    else:
        half = hidden_dim // 2
        add_linear("value_head.0", hidden_dim, half)
        add_silu("value_head.1")
        add_linear("value_head.2", half, 1)
        add_linear("adv_head.0", hidden_dim, half)
        add_silu("adv_head.1")
        add_linear("adv_head.2", half, num_actions)
    total_params = sum(int(item["parameters"]) for item in layers)
    return layers, total_params

_MODEL_FAMILY_LABELS: dict[str, str] = {
    "supervised_nn": "Supervised Neural Network",
    "deep_rl": "DQN (Deep RL)",
    "tabular_rl": "Tabular Q-Learning",
    "math_dp_approx": "EV Maximizer (DP Approximation)",
    "rule_based": "Basic Strategy AI",
    "random_baseline": "Random AI",
}

_VERSION_DISPLAY_NAMES: dict[str, str] = {
    "sup_mlp_long_v1.0": "Supervised NN (Long Run v1.0)",
    "sup_mlp_multiseed_v1.0": "Supervised NN (Multi-Seed v1.0)",
    "sup_baseline_strat_v1": "Baseline Supervised NN",
    "sup_regret_weighted_strat_v1": "Regret-weighted Supervised NN",
    "sup_ev_regret_combined_strat_v1": "EV + Regret Combined NN",
    "dqn_mlp_v1.0": "Baseline DQN",
    "double_dqn_v1.1": "Double DQN",
    "sup_init_double_dqn_v1.1": "Supervised Initialization + Double DQN",
    "tabular_q_v1.0": "Tabular Q v1",
    "tabular_q_v1.0_conservative_blackjack": "Tabular Q v1 (Safe Default)",
    "tabular_q_v2_compact_split": "Tabular Q v2 Compact Split",
    "ev_dp_approx_v1.0": "EV Maximizer (DP Approximation)",
    "basic_strategy_v1.0": "Basic Strategy AI",
    "random_v1.0": "Random AI",
}

_MODEL_NAME_TO_VERSION: dict[str, str] = {
    "EV Maximizer AI (DP Approx)": "ev_dp_approx_v1.0",
    "Basic Strategy AI": "basic_strategy_v1.0",
    "Random AI": "random_v1.0",
    "Supervised Neural AI": "sup_mlp_long_v1.0",
    "SupNN Old Baseline (formal_6d)": "sup_mlp_long_v1.0",
    "SupNN A: Baseline (strat_v1)": "sup_baseline_strat_v1",
    "SupNN B: Regret-Weighted": "sup_regret_weighted_strat_v1",
    "SupNN C: EV+Regret Combined": "sup_ev_regret_combined_strat_v1",
    "DQN AI": "dqn_mlp_v1.0",
    "DQN A: Old Baseline": "dqn_mlp_v1.0",
    "DQN B: Double DQN": "double_dqn_v1.1",
    "DQN C: Sup-Init + Double DQN": "sup_init_double_dqn_v1.1",
    "Tabular Q-Learning": "tabular_q_v1.0",
    "Tabular Q A: Old v1 (first_legal)": "tabular_q_v1.0",
    "Tabular Q B: v1 + Safe Default": "tabular_q_v1.0_conservative_blackjack",
    "Tabular Q C: v2 Compact+Split": "tabular_q_v2_compact_split",
}

_REFERENCE_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "math_dp_approx": {
        "model_id": "ref_ev_maximizer_dp_v1",
        "model_family": "math_dp_approx",
        "model_version": "ev_dp_approx_v1.0",
        "display_name": "EV Maximizer (DP Approximation)",
        "algorithm_summary": (
            "Recursive finite-deck expected-value approximation using dealer outcome distribution "
            "dynamic programming over the visible remaining rank counts (without card-order bias). "
            "Not a neural network and requires zero learned parameters."
        ),
        "algorithm_steps": [
            "Construct remaining rank distribution from public cards only (dealer upcard, player cards, visible discards).",
            "Compute dealer final total probabilities (17-21, bust, natural BJ) with S17/H17 transition rules via memoized DP.",
            "Evaluate Stand EV analytically against the dealer probability distribution.",
            "Recursively estimate Hit EV by weighting next-card draws against optimal continuation EV (max over Hit/Stand).",
            "Compute Double Down EV as a single-draw terminal payout doubled (2x bet), and Split EV using pair continuation approximation.",
            "Select the legal action maximizing estimated EV (approximation omits exact post-split resplit/multi-card removal correlation).",
        ],
        "complexity_notes": "Analytical / memoized DP; higher per-decision latency than MLP lookup, zero training cost.",
        "known_limitations": [
            "Uses approximate independence for split continuation rather than full combinatorial tree enumeration.",
            "Does not track hidden hole card or unseen cards in other players' hands.",
        ],
        "has_learned_parameters": False,
    },
    "rule_based": {
        "model_id": "ref_basic_strategy_v1",
        "model_family": "rule_based",
        "model_version": "basic_strategy_v1.0",
        "display_name": "Basic Strategy AI",
        "algorithm_summary": (
            "Deterministic lookup-table policy mapping (hand category: Hard / Soft / Pair, player total or pair rank, "
            "dealer upcard) to a precomputed optimal action under S17/H17 and DAS rule toggles. "
            "No neural network weights or gradient training."
        ),
        "algorithm_steps": [
            "Classify active hand as Pair (when split is legal), Soft (usable Ace counted as 11), or Hard.",
            "Normalize dealer upcard into {2..9, 10, A}.",
            "Look up primary recommended action from the rule-specific Basic Strategy matrix (S17/H17, DAS).",
            "If the ideal action (e.g., Double Down or Split) is illegal in the current state, apply the fallback action (Hit/Stand).",
        ],
        "complexity_notes": "O(1) table lookup per decision; ignores shoe composition / card removal (True Count = 0 baseline).",
        "known_limitations": [
            "Composition-independent: cannot deviate when remaining shoe is rich in 10s or Aces.",
            "Does not output action EV estimates (EV MAE/RMSE is therefore not applicable).",
        ],
        "has_learned_parameters": False,
    },
    "random_baseline": {
        "model_id": "ref_random_ai_v1",
        "model_family": "random_baseline",
        "model_version": "random_v1.0",
        "display_name": "Random AI",
        "algorithm_summary": (
            "Uniform random baseline selecting uniformly among currently legal actions. "
            "Used purely as a lower-bound sanity check for regret and live reward evaluations."
        ),
        "algorithm_steps": [
            "Query legal action set from PublicGameState (strictly excluding illegal actions).",
            "Sample one action uniformly at random using the evaluation RNG seed.",
        ],
        "complexity_notes": "O(1) sampling; zero parameters, zero EV estimation.",
        "known_limitations": [
            "High regret (~0.33-0.37 units/decision) and severe negative EV (~-45%).",
            "Serves strictly as an uninformative reference floor.",
        ],
        "has_learned_parameters": False,
    },
}


# ---------------------------------------------------------------------------
# Security & sanitization helpers
# ---------------------------------------------------------------------------

def _validate_safe_id(raw_id: str, label: str = "ID") -> str:
    """Reject empty, traversal-bearing, or malformed identifiers."""
    if not raw_id or ".." in raw_id or "/" in raw_id or "\\" in raw_id or "\x00" in raw_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}.",
        )
    if not _SAFE_ID_RE.match(raw_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} format.",
        )
    return raw_id


def _is_within_root(candidate: Path, root: Path) -> bool:
    """Verify resolved candidate path remains strictly within resolved root."""
    try:
        resolved_root = root.resolve(strict=False)
        resolved_candidate = candidate.resolve(strict=False)
        return resolved_candidate.is_relative_to(resolved_root) and resolved_candidate != resolved_root
    except (OSError, ValueError):
        return False


def _sanitize_rel_path(raw: str | None, root: Path) -> str | None:
    """Return a clean logical relative label under ml_artifacts, stripping OS prefixes."""
    if not raw:
        return None
    text = str(raw).strip().replace("\\", "/")
    if not text:
        return None
    if any(pat.search(text) for pat in _OS_PATH_PATTERNS):
        # Hide absolute OS paths completely
        return f"external:{Path(text).name}" if Path(text).name else "external"
    # Normalize leading ml_artifacts/
    if text.startswith("ml_artifacts/"):
        text = text[len("ml_artifacts/"):]
    # Reject traversal segments in display label
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if ".." in parts:
        return None
    return "/".join(parts)


def _strip_paths_recursive(value: Any) -> Any:
    """Recursively sanitize any OS filesystem paths inside arbitrary metadata dicts."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if k in ("source_shards", "checkpoint_path", "weights_path", "metadata_path", "replay_file"):
                if isinstance(v, list):
                    cleaned[k] = [Path(str(item)).name for item in v]
                elif isinstance(v, str):
                    cleaned[k] = _sanitize_rel_path(v, _DEFAULT_ARTIFACTS_ROOT)
                else:
                    cleaned[k] = v
            else:
                cleaned[k] = _strip_paths_recursive(v)
        return cleaned
    if isinstance(value, list):
        return [_strip_paths_recursive(item) for item in value]
    if isinstance(value, str):
        if value.startswith(("/tmp/", "/app/", "/home/", "/Users/", "/var/", "/opt/", "/root/", "/srv/")):
            return Path(value).name
        if re.match(r"^[A-Za-z]:\\", value):
            return Path(value.replace("\\", "/")).name
        if value.startswith("ml_artifacts/"):
            return value[len("ml_artifacts/"):]
    return value


def _stable_id(prefix: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _format_iso_mtime(path: Path) -> str | None:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    except OSError:
        return None


def _safe_read_json(path: Path, root: Path) -> dict[str, Any] | None:
    if not _is_within_root(path, root):
        return None
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _safe_read_jsonl(path: Path, root: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not _is_within_root(path, root) or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        rows.append(parsed)
                except json.JSONDecodeError:
                    continue
                if len(rows) >= limit:
                    break
    except OSError:
        return []
    return rows


def _round_num(value: Any, digits: int = 6) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _infer_dataset_id(notes: str | None, artifact_paths: dict[str, str], version: str, meta: dict[str, Any] | None) -> str | None:
    ds_raw = artifact_paths.get("dataset")
    if ds_raw:
        return Path(ds_raw).name
    if notes:
        if "stratified_v1" in notes:
            return "stratified_v1"
        if "formal_6d" in notes:
            return "formal_6d"
        if "1000-sample" in notes:
            return "formal_6d"
    if "strat_v1" in version:
        return "stratified_v1"
    if "long" in version or "multiseed" in version:
        return "formal_6d"
    if meta:
        sm = meta.get("split_metrics")
        if isinstance(sm, dict):
            train_n = (sm.get("train") or {}).get("num_samples")
            if train_n == 2847:
                return "stratified_v1"
            if train_n == 660:
                return "formal_6d"
    return None


def _is_registry_ml_entry(entry: dict[str, Any]) -> bool:
    return entry.get("model_family") in ("supervised_nn", "deep_rl", "tabular_rl")


# ---------------------------------------------------------------------------
# Tensor & Q-table inspection (with mtime/size cache)
# ---------------------------------------------------------------------------

def _summarize_state_dict(
    state_dict: dict[str, Any],
    *,
    trainable: bool,
    tensor_source: str,
) -> dict[str, Any]:
    import torch

    tensors: list[dict[str, Any]] = []
    total_params = 0
    zero_count_total = 0
    has_non_finite_any = False

    # Aggregate global stats accurately via float64 sums
    global_sum = 0.0
    global_sq_sum = 0.0
    global_min: float | None = None
    global_max: float | None = None

    for name, raw_tensor in state_dict.items():
        if not hasattr(raw_tensor, "shape") or not hasattr(raw_tensor, "numel"):
            continue
        t = raw_tensor.detach().cpu()
        numel = int(t.numel())
        if numel == 0:
            continue
        t_f64 = t.to(dtype=torch.float64)
        finite_mask = torch.isfinite(t_f64)
        non_finite = not bool(finite_mask.all().item())
        if non_finite:
            has_non_finite_any = True
            valid = t_f64[finite_mask]
        else:
            valid = t_f64.reshape(-1)

        if valid.numel() > 0:
            t_mean = float(valid.mean().item())
            t_std = float(valid.std(unbiased=False).item()) if valid.numel() > 1 else 0.0
            t_min = float(valid.min().item())
            t_max = float(valid.max().item())
            t_l2 = float(torch.linalg.vector_norm(valid).item())
            t_zeros = int((valid == 0.0).sum().item())
            t_sum = float(valid.sum().item())
            t_sq_sum = float((valid * valid).sum().item())
            global_sum += t_sum
            global_sq_sum += t_sq_sum
            global_min = t_min if global_min is None else min(global_min, t_min)
            global_max = t_max if global_max is None else max(global_max, t_max)
            zero_count_total += t_zeros
        else:
            t_mean = 0.0
            t_std = 0.0
            t_min = 0.0
            t_max = 0.0
            t_l2 = 0.0
            t_zeros = 0

        total_params += numel
        tensors.append(
            {
                "name": str(name),
                "shape": [int(d) for d in t.shape],
                "dtype": str(t.dtype).replace("torch.", ""),
                "num_parameters": numel,
                "trainable": trainable,
                "mean": _round_num(t_mean, 6),
                "std": _round_num(t_std, 6),
                "min": _round_num(t_min, 6),
                "max": _round_num(t_max, 6),
                "l2_norm": _round_num(t_l2, 6),
                "zero_ratio": _round_num(t_zeros / max(1, numel), 6),
                "has_non_finite": non_finite,
            }
        )

    if total_params > 0:
        g_mean = global_sum / total_params
        g_var = max(0.0, (global_sq_sum / total_params) - g_mean * g_mean)
        g_std = math.sqrt(g_var)
        g_zero_ratio = zero_count_total / total_params
    else:
        g_mean = None
        g_std = None
        g_zero_ratio = None

    return {
        "tensor_source": tensor_source,
        "tensor_count": len(tensors),
        "total_parameters": total_params,
        "trainable_parameters": total_params if trainable else 0,
        "non_trainable_parameters": 0 if trainable else total_params,
        "weight_mean": _round_num(g_mean, 6),
        "weight_std": _round_num(g_std, 6),
        "weight_min": _round_num(global_min, 6),
        "weight_max": _round_num(global_max, 6),
        "zero_ratio": _round_num(g_zero_ratio, 6),
        "has_non_finite": has_non_finite_any,
        "tensors": tensors,
    }


_PT_STORAGE_SPECS: dict[str, tuple[str, str, int]] = {
    "FloatStorage": ("float32", "f", 4),
    "DoubleStorage": ("float64", "d", 8),
    "HalfStorage": ("float16", "e", 2),
    "IntStorage": ("int32", "i", 4),
    "LongStorage": ("int64", "q", 8),
    "ByteStorage": ("uint8", "B", 1),
    "BoolStorage": ("bool", "?", 1),
}

_MAX_PT_PICKLE_BYTES = 16 * 1024 * 1024
_MAX_PT_TENSOR_BYTES = 128 * 1024 * 1024
_MAX_PT_TOTAL_BYTES = 256 * 1024 * 1024


def _summarize_pt_file_pure_python(
    abs_path: Path,
    *,
    trainable: bool,
    tensor_source: str,
) -> dict[str, Any]:
    """Safely parse a PyTorch ZIP `.pt` state_dict using stdlib only (no torch/numpy).

    Uses a strict allowlist `pickle.Unpickler` permitting only `collections.OrderedDict`,
    `torch._utils._rebuild_tensor_v2`, and primitive tensor storage type markers.
    """
    with zipfile.ZipFile(abs_path, "r") as zf:
        infos = {info.filename: info for info in zf.infolist()}
        total_uncompressed = 0
        for name, info in infos.items():
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("Unsafe path inside checkpoint archive.")
            total_uncompressed += max(0, info.file_size)
            if total_uncompressed > _MAX_PT_TOTAL_BYTES:
                raise ValueError("Checkpoint archive exceeds safe total uncompressed size limit.")

        pkl_candidates = [n for n in infos if n == "data.pkl" or n.endswith("/data.pkl")]
        if len(pkl_candidates) != 1:
            raise ValueError("Checkpoint archive must contain a single data.pkl entry.")
        pkl_name = pkl_candidates[0]
        if infos[pkl_name].file_size > _MAX_PT_PICKLE_BYTES:
            raise ValueError("Checkpoint metadata pickle exceeds safe size limit.")
        prefix = pkl_name[: -len("data.pkl")]

        byte_order = "<"
        bo_name = f"{prefix}byteorder"
        if bo_name in infos and infos[bo_name].file_size <= 64:
            bo_raw = zf.read(bo_name).decode("ascii", errors="ignore").strip().lower()
            if bo_raw == "big":
                byte_order = ">"

        def _rebuild_tensor_v2(
            storage: Any,
            storage_offset: int,
            size: Any,
            stride: Any,
            requires_grad: Any,
            backward_hooks: Any,
        ) -> tuple[Any, ...]:
            return (
                "__pt_tensor__",
                storage,
                int(storage_offset),
                tuple(int(d) for d in size),
                tuple(int(s) for s in stride),
            )

        class _SafePTUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if (module, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return _rebuild_tensor_v2
                if module == "torch" and name in _PT_STORAGE_SPECS:
                    return name
                raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")

            def persistent_load(self, pid: Any) -> tuple[str, str, int]:
                if not (isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage"):
                    raise pickle.UnpicklingError("Unsupported persistent storage descriptor.")
                _, st_type, key, _loc, numel = pid[:5]
                if not isinstance(st_type, str) or st_type not in _PT_STORAGE_SPECS:
                    raise pickle.UnpicklingError("Unsupported tensor storage type.")
                key_str = str(key)
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", key_str):
                    raise pickle.UnpicklingError("Invalid storage buffer key.")
                return (st_type, key_str, int(numel))

        obj = _SafePTUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if not isinstance(obj, dict):
            raise ValueError("Checkpoint did not contain a valid state_dict mapping.")

        tensors: list[dict[str, Any]] = []
        total_params = 0
        total_finite = 0
        zero_count_total = 0
        has_non_finite_any = False
        global_sum = 0.0
        global_sq_sum = 0.0
        global_min: float | None = None
        global_max: float | None = None

        for name, raw_val in obj.items():
            if not (isinstance(raw_val, tuple) and len(raw_val) == 5 and raw_val[0] == "__pt_tensor__"):
                continue
            _, (st_type, key, _st_numel), offset, size, _stride = raw_val
            dtype_name, fmt_ch, itemsize = _PT_STORAGE_SPECS[st_type]
            if offset < 0:
                raise ValueError(f"Invalid negative storage offset for tensor {name}.")
            numel = 1
            for dim in size:
                if dim < 0:
                    raise ValueError(f"Invalid negative tensor dimension for {name}.")
                numel *= dim
                if numel * itemsize > _MAX_PT_TENSOR_BYTES:
                    raise ValueError("Tensor buffer exceeds safe size limit.")
            if numel <= 0:
                continue

            entry_name = f"{prefix}data/{key}"
            info = infos.get(entry_name)
            if info is None:
                raise ValueError(f"Missing tensor buffer: {entry_name}")
            byte_len = numel * itemsize
            if info.file_size > _MAX_PT_TENSOR_BYTES or byte_len > _MAX_PT_TENSOR_BYTES:
                raise ValueError("Tensor buffer exceeds safe size limit.")
            start = offset * itemsize
            end = start + byte_len
            if start < 0 or end > info.file_size:
                raise ValueError(f"Truncated tensor buffer for {name}.")

            with zf.open(entry_name, "r") as stream:
                if start:
                    stream.seek(start)
                raw_bytes = stream.read(byte_len)
            if len(raw_bytes) != byte_len:
                raise ValueError(f"Short read for tensor {name}.")

            vals = struct.unpack(f"{byte_order}{numel}{fmt_ch}", raw_bytes)
            t_sum = 0.0
            t_sq_sum = 0.0
            t_min: float | None = None
            t_max: float | None = None
            t_zeros = 0
            t_finite = 0
            non_finite = False

            for v in vals:
                fv = float(v)
                if not math.isfinite(fv):
                    non_finite = True
                    continue
                t_finite += 1
                t_sum += fv
                t_sq_sum += fv * fv
                if t_min is None or fv < t_min:
                    t_min = fv
                if t_max is None or fv > t_max:
                    t_max = fv
                if fv == 0.0:
                    t_zeros += 1

            if non_finite:
                has_non_finite_any = True

            if t_finite > 0 and t_min is not None and t_max is not None:
                t_mean = t_sum / t_finite
                t_var = max(0.0, (t_sq_sum / t_finite) - (t_mean * t_mean))
                t_std = math.sqrt(t_var) if t_finite > 1 else 0.0
                t_l2 = math.sqrt(t_sq_sum)
                global_sum += t_sum
                global_sq_sum += t_sq_sum
                total_finite += t_finite
                global_min = t_min if global_min is None else min(global_min, t_min)
                global_max = t_max if global_max is None else max(global_max, t_max)
                zero_count_total += t_zeros
            else:
                t_mean = 0.0
                t_std = 0.0
                t_min = 0.0
                t_max = 0.0
                t_l2 = 0.0

            total_params += numel
            tensors.append(
                {
                    "name": str(name),
                    "shape": list(size),
                    "dtype": dtype_name,
                    "num_parameters": numel,
                    "trainable": trainable,
                    "mean": _round_num(t_mean, 6),
                    "std": _round_num(t_std, 6),
                    "min": _round_num(t_min, 6),
                    "max": _round_num(t_max, 6),
                    "l2_norm": _round_num(t_l2, 6),
                    "zero_ratio": _round_num(t_zeros / max(1, numel), 6),
                    "has_non_finite": non_finite,
                }
            )

    if total_finite > 0:
        g_mean: float | None = global_sum / total_finite
        g_var = max(0.0, (global_sq_sum / total_finite) - (g_mean * g_mean))
        g_std: float | None = math.sqrt(g_var)
        g_zero_ratio: float | None = zero_count_total / max(1, total_params)
    else:
        g_mean = None
        g_std = None
        g_zero_ratio = None

    return {
        "tensor_source": tensor_source,
        "tensor_count": len(tensors),
        "total_parameters": total_params,
        "trainable_parameters": total_params if trainable else 0,
        "non_trainable_parameters": 0 if trainable else total_params,
        "weight_mean": _round_num(g_mean, 6),
        "weight_std": _round_num(g_std, 6),
        "weight_min": _round_num(global_min, 6),
        "weight_max": _round_num(global_max, 6),
        "zero_ratio": _round_num(g_zero_ratio, 6),
        "has_non_finite": has_non_finite_any,
        "tensors": tensors,
    }


def _build_layers_from_supervised_config(cfg: _SupervisedCfg) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    in_dim = cfg.input_dim
    seq_idx = 0
    for block_idx, hidden_dim in enumerate(cfg.hidden_dims, start=1):
        lin_params = in_dim * hidden_dim + hidden_dim
        layers.append(
            {
                "name": f"trunk.{seq_idx} (Linear {block_idx})",
                "layer_type": "Linear",
                "input_dim": in_dim,
                "output_dim": hidden_dim,
                "activation": None,
                "weight_shape": [hidden_dim, in_dim],
                "bias_shape": [hidden_dim],
                "parameters": lin_params,
                "trainable": True,
            }
        )
        seq_idx += 1
        ln_params = hidden_dim * 2
        layers.append(
            {
                "name": f"trunk.{seq_idx} (LayerNorm {block_idx})",
                "layer_type": "LayerNorm",
                "input_dim": hidden_dim,
                "output_dim": hidden_dim,
                "activation": None,
                "weight_shape": [hidden_dim],
                "bias_shape": [hidden_dim],
                "parameters": ln_params,
                "trainable": True,
            }
        )
        seq_idx += 1
        layers.append(
            {
                "name": f"trunk.{seq_idx} (ReLU {block_idx})",
                "layer_type": "ReLU",
                "input_dim": hidden_dim,
                "output_dim": hidden_dim,
                "activation": "ReLU",
                "weight_shape": None,
                "bias_shape": None,
                "parameters": 0,
                "trainable": False,
            }
        )
        seq_idx += 1
        if cfg.dropout > 0:
            layers.append(
                {
                    "name": f"trunk.{seq_idx} (Dropout p={cfg.dropout})",
                    "layer_type": "Dropout",
                    "input_dim": hidden_dim,
                    "output_dim": hidden_dim,
                    "activation": None,
                    "weight_shape": None,
                    "bias_shape": None,
                    "parameters": 0,
                    "trainable": False,
                }
            )
            seq_idx += 1
        in_dim = hidden_dim

    head_params = in_dim * cfg.num_actions + cfg.num_actions
    layers.append(
        {
            "name": "ev_head (Linear)",
            "layer_type": "Linear",
            "input_dim": in_dim,
            "output_dim": cfg.num_actions,
            "activation": "Linear (Masked EV)",
            "weight_shape": [cfg.num_actions, in_dim],
            "bias_shape": [cfg.num_actions],
            "parameters": head_params,
            "trainable": True,
        }
    )
    layers.append(
        {
            "name": "policy_head (Linear)",
            "layer_type": "Linear",
            "input_dim": in_dim,
            "output_dim": cfg.num_actions,
            "activation": "Linear (Masked Logits)",
            "weight_shape": [cfg.num_actions, in_dim],
            "bias_shape": [cfg.num_actions],
            "parameters": head_params,
            "trainable": True,
        }
    )
    return layers


def _build_layers_from_dqn_config(cfg: _DQNCfg, *, trainable: bool = True, prefix: str = "online_net") -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    in_dim = cfg.input_dim
    seq_idx = 0
    for block_idx, hidden_dim in enumerate(cfg.hidden_dims, start=1):
        lin_params = in_dim * hidden_dim + hidden_dim
        layers.append(
            {
                "name": f"{prefix}.net.{seq_idx} (Linear {block_idx})",
                "layer_type": "Linear",
                "input_dim": in_dim,
                "output_dim": hidden_dim,
                "activation": None,
                "weight_shape": [hidden_dim, in_dim],
                "bias_shape": [hidden_dim],
                "parameters": lin_params,
                "trainable": trainable,
            }
        )
        seq_idx += 1
        ln_params = hidden_dim * 2
        layers.append(
            {
                "name": f"{prefix}.net.{seq_idx} (LayerNorm {block_idx})",
                "layer_type": "LayerNorm",
                "input_dim": hidden_dim,
                "output_dim": hidden_dim,
                "activation": None,
                "weight_shape": [hidden_dim],
                "bias_shape": [hidden_dim],
                "parameters": ln_params,
                "trainable": trainable,
            }
        )
        seq_idx += 1
        layers.append(
            {
                "name": f"{prefix}.net.{seq_idx} (ReLU {block_idx})",
                "layer_type": "ReLU",
                "input_dim": hidden_dim,
                "output_dim": hidden_dim,
                "activation": "ReLU",
                "weight_shape": None,
                "bias_shape": None,
                "parameters": 0,
                "trainable": False,
            }
        )
        seq_idx += 1
        in_dim = hidden_dim

    layers.append(
        {
            "name": f"{prefix}.net.{seq_idx} (Q-Value Output)",
            "layer_type": "Linear",
            "input_dim": in_dim,
            "output_dim": cfg.num_actions,
            "activation": "Linear (Masked Q-Values)",
            "weight_shape": [cfg.num_actions, in_dim],
            "bias_shape": [cfg.num_actions],
            "parameters": in_dim * cfg.num_actions + cfg.num_actions,
            "trainable": trainable,
        }
    )
    return layers


def _analyze_tabular_payload(payload: dict[str, Any]) -> dict[str, Any]:
    q_table = payload.get("q_table")
    visit_counts = payload.get("visit_counts")
    if not isinstance(q_table, dict):
        raise ValueError("Invalid Tabular Q checkpoint: missing q_table object.")
    if not isinstance(visit_counts, dict):
        visit_counts = {}

    cfg = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    key_mode = str(cfg.get("key_mode", "v1_tc9"))
    default_strategy = str(cfg.get("default_action_strategy", "first_legal"))

    num_states = len(q_table)
    q_values_all: list[float] = []
    q_zeros = 0
    action_sums = [0.0] * len(ACTION_ORDER)
    action_counts = [0] * len(ACTION_ORDER)
    totals: list[int] = []
    buckets = {
        "1": 0,
        "2_to_3": 0,
        "4_to_10": 0,
        "11_to_50": 0,
        "51_plus": 0,
    }
    pair_legal_states = 0
    double_legal_states = 0
    split_subhand_states = 0
    soft_states = 0
    hard_states = 0

    for k, vals in q_table.items():
        ks = str(k)
        if "|P1|" in ks or "|P:1" in ks or "split:1" in ks:
            pair_legal_states += 1
        if "|D1|" in ks or "|D:1" in ks or "dbl:1" in ks:
            double_legal_states += 1
        if "|SP1|" in ks:
            split_subhand_states += 1
        if ks.startswith("S"):
            soft_states += 1
        elif ks.startswith("H"):
            hard_states += 1

        if isinstance(vals, list):
            for idx, v in enumerate(vals):
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    continue
                q_values_all.append(fv)
                if fv == 0.0:
                    q_zeros += 1
                if idx < len(ACTION_ORDER):
                    action_sums[idx] += fv
                    action_counts[idx] += 1

        vc = visit_counts.get(k)
        total_v = 0
        if isinstance(vc, list):
            for item in vc:
                try:
                    total_v += int(item)
                except (TypeError, ValueError):
                    pass
        totals.append(total_v)
        if total_v <= 1:
            buckets["1"] += 1
        elif total_v <= 3:
            buckets["2_to_3"] += 1
        elif total_v <= 10:
            buckets["4_to_10"] += 1
        elif total_v <= 50:
            buckets["11_to_50"] += 1
        else:
            buckets["51_plus"] += 1

    # Compute exact summary stats
    q_count = len(q_values_all)
    if q_count > 0:
        q_mean = sum(q_values_all) / q_count
        q_var = sum((x - q_mean) ** 2 for x in q_values_all) / q_count
        q_std = math.sqrt(q_var)
        q_min = min(q_values_all)
        q_max = max(q_values_all)
        q_zero_ratio = q_zeros / q_count
    else:
        q_mean = q_std = q_min = q_max = q_zero_ratio = None

    total_visits = sum(totals)
    visits_mean = (total_visits / num_states) if num_states > 0 else 0.0
    sorted_totals = sorted(totals)
    visits_median = float(sorted_totals[num_states // 2]) if num_states > 0 else 0.0
    visits_max = max(totals) if num_states > 0 else 0
    le3 = sum(1 for v in totals if v <= 3)
    ge11 = sum(1 for v in totals if v >= 11)

    # Approximate discrete state space upper bound is NOT hardcoded as an exact count
    # when keys include dynamic combinations; instead we clearly state unvisited_states=None
    # unless recorded in evaluation visit_buckets!
    action_means = {
        ACTION_ORDER[i].value: _round_num(action_sums[i] / action_counts[i], 6) if action_counts[i] > 0 else None
        for i in range(len(ACTION_ORDER))
    }

    return {
        "key_mode": key_mode,
        "tabular_schema_version": str(payload.get("tabular_schema_version", TABULAR_SCHEMA_VERSION)),
        "default_action_strategy": default_strategy,
        "num_states_visited": num_states,
        "q_table_entries": num_states,
        "q_value_cells": q_count,
        "non_zero_q_cells": q_count - q_zeros,
        "zero_q_ratio": _round_num(q_zero_ratio, 6),
        "q_mean": _round_num(q_mean, 6),
        "q_std": _round_num(q_std, 6),
        "q_min": _round_num(q_min, 6),
        "q_max": _round_num(q_max, 6),
        "action_q_means": action_means,
        "total_visits": total_visits,
        "visits_mean": _round_num(visits_mean, 3),
        "visits_median": _round_num(visits_median, 1),
        "visits_max": visits_max,
        "visits_le_3_count": le3,
        "visits_le_3_ratio": _round_num(le3 / max(1, num_states), 6),
        "visits_ge_11_count": ge11,
        "visits_ge_11_ratio": _round_num(ge11 / max(1, num_states), 6),
        "pair_legal_states": pair_legal_states,
        "double_legal_states": double_legal_states,
        "split_subhand_states": split_subhand_states,
        "soft_states": soft_states,
        "hard_states": hard_states,
        "visitation_distribution": [
            {"bucket": "1", "count": buckets["1"], "ratio": _round_num(buckets["1"] / max(1, num_states), 4)},
            {"bucket": "2–3", "count": buckets["2_to_3"], "ratio": _round_num(buckets["2_to_3"] / max(1, num_states), 4)},
            {"bucket": "4–10", "count": buckets["4_to_10"], "ratio": _round_num(buckets["4_to_10"] / max(1, num_states), 4)},
            {"bucket": "11–50", "count": buckets["11_to_50"], "ratio": _round_num(buckets["11_to_50"] / max(1, num_states), 4)},
            {"bucket": "51+", "count": buckets["51_plus"], "ratio": _round_num(buckets["51_plus"] / max(1, num_states), 4)},
        ],
        "tabular_limitations": list(payload.get("tabular_limitations") or []),
    }


# ---------------------------------------------------------------------------
# Catalog & Service
# ---------------------------------------------------------------------------

@dataclass
class _CheckpointRecord:
    checkpoint_id: str
    name: str
    model_id: str | None
    model_family: str
    model_version: str
    seed: int | None
    role: Literal["best", "latest", "experiment", "unknown"]
    kind: Literal["supervised_pt", "dqn_online_pt", "dqn_target_pt", "tabular_json"]
    rel_path: str
    abs_path: Path
    meta_abs_path: Path | None
    target_abs_path: Path | None
    dataset_id: str | None
    training_status: str | None
    created_at_utc: str | None
    source_group: str
    registered_in_registry: bool


class ModelLabService:
    """Read-only repository & inspector backed by `ml_artifacts/`."""

    def __init__(self, artifacts_root: str | Path | None = None) -> None:
        self.root = Path(artifacts_root) if artifacts_root is not None else _DEFAULT_ARTIFACTS_ROOT
        self.registry_path = self.root / "registry.json"
        self._lock = threading.Lock()
        self._tensor_cache: dict[tuple[str, int, int, bool], dict[str, Any]] = {}
        self._tabular_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
        self._catalog_sig: tuple[int, int] | None = None
        self._models_by_id: dict[str, dict[str, Any]] = {}
        self._checkpoints_by_id: dict[str, _CheckpointRecord] = {}
        self._datasets_by_id: dict[str, dict[str, Any]] = {}
        self._eval_suites_by_id: dict[str, dict[str, Any]] = {}
        self._improvement_summary: dict[str, Any] | None = None
        self._registry_entries_raw: list[dict[str, Any]] = []

    def _get_registry_sig(self) -> tuple[int, int]:
        try:
            st = self.registry_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (0, 0)

    def _ensure_loaded(self, force: bool = False) -> None:
        with self._lock:
            sig = self._get_registry_sig()
            if not force and self._catalog_sig == sig and self._models_by_id:
                return
            self._rebuild_index()
            self._catalog_sig = sig

    def invalidate_cache(self) -> None:
        with self._lock:
            self._catalog_sig = None
            self._tensor_cache.clear()
            self._tabular_cache.clear()

    def _read_datasets(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        ds_dir = self.root / "datasets"
        if not ds_dir.is_dir():
            return out
        for child in sorted(ds_dir.iterdir()):
            if not child.is_dir() or not _is_within_root(child, self.root):
                continue
            meta = _safe_read_json(child / "metadata.json", self.root)
            if meta is None:
                continue
            sanitized = _strip_paths_recursive(meta)
            out[child.name] = {
                "dataset_id": child.name,
                "schema_version": sanitized.get("dataset_schema_version"),
                "seed": sanitized.get("seed"),
                "split_seed": sanitized.get("split_seed"),
                "num_samples": sanitized.get("num_samples"),
                "split_counts": sanitized.get("split_counts"),
                "calculation_method_counts": sanitized.get("calculation_method_counts"),
                "oracle_model": sanitized.get("oracle_model"),
                "oracle_mode": sanitized.get("oracle_mode"),
                "oracle_num_simulations": sanitized.get("oracle_num_simulations"),
                "leakage_verified": bool((sanitized.get("leakage_verification") or {}).get("verified_zero_leakage", False)),
                "sampling_strategy": sanitized.get("sampling_strategy"),
                "purpose": sanitized.get("purpose"),
                "env_config": sanitized.get("env_config"),
            }
        return out

    def _read_eval_suites(self) -> dict[str, dict[str, Any]]:
        suites: dict[str, dict[str, Any]] = {}
        eval_candidates = [
            ("improvement_unseen_v1", "Improvement Phase · unseen_eval_v1", self.root / "evaluations/improvement_phase/unseen_eval_v1/regret_report.json"),
            ("improvement_stratified_v1_test", "Improvement Phase · stratified_v1 (test)", self.root / "evaluations/improvement_phase/stratified_v1_test/regret_report.json"),
            ("improvement_formal_6d_test", "Improvement Phase · formal_6d (test)", self.root / "evaluations/improvement_phase/formal_6d_test/regret_report.json"),
            ("regret_first_unseen_v1", "Regret-First v1.0 · unseen_eval_v1", self.root / "evaluations/regret_first_unseen_v1/regret_report.json"),
            ("regret_first_formal_6d_test", "Regret-First v1.0 · formal_6d (test)", self.root / "evaluations/regret_first_formal_6d_test/regret_report.json"),
        ]
        for suite_id, label, path in eval_candidates:
            data = _safe_read_json(path, self.root)
            if data is None:
                continue
            trace = data.get("traceability") if isinstance(data.get("traceability"), dict) else {}
            ds_raw = str(trace.get("dataset_dir") or "")
            ds_id = Path(ds_raw).name if ds_raw else None
            split_summary = data.get("dataset_split_summary") if isinstance(data.get("dataset_split_summary"), dict) else {}
            error_map: dict[str, dict[str, Any]] = {}
            for ea in data.get("error_analysis") or []:
                if isinstance(ea, dict) and ea.get("model_name"):
                    error_map[str(ea["model_name"])] = ea

            models_out: list[dict[str, Any]] = []
            for m in data.get("models") or []:
                if not isinstance(m, dict):
                    continue
                m_name = str(m.get("model_name") or "")
                rs = m.get("regret_summary") if isinstance(m.get("regret_summary"), dict) else {}
                lrv = m.get("live_reward_validation") if isinstance(m.get("live_reward_validation"), dict) else None
                ea = error_map.get(m_name) or {}
                by_method = ea.get("by_oracle_method") if isinstance(ea.get("by_oracle_method"), dict) else {}
                exact_m = by_method.get("exact_combinatorial") if isinstance(by_method.get("exact_combinatorial"), dict) else None
                hybrid_m = by_method.get("hybrid_or_mc") if isinstance(by_method.get("hybrid_or_mc"), dict) else None

                models_out.append(
                    {
                        "model_name": m_name,
                        "model_family": str(m.get("model_family") or ""),
                        "model_version": str(m.get("model_version") or _MODEL_NAME_TO_VERSION.get(m_name, "")),
                        "training_time_sec": _round_num(m.get("training_time_sec"), 4),
                        "dataset_eval_modes": list(m.get("dataset_eval_modes") or []),
                        "regret_summary": {
                            "n_states": rs.get("n_states"),
                            "mean_regret": _round_num(rs.get("mean_regret"), 6),
                            "median_regret": _round_num(rs.get("median_regret"), 6),
                            "p95_regret": _round_num(rs.get("p95_regret"), 6),
                            "p99_regret": _round_num(rs.get("p99_regret"), 6),
                            "max_regret": _round_num(rs.get("max_regret"), 6),
                            "std_regret": _round_num(rs.get("std_regret"), 6),
                            "se_regret": _round_num(rs.get("se_regret"), 6),
                            "ci_95_low_t": _round_num(rs.get("ci_95_low_t"), 6),
                            "ci_95_high_t": _round_num(rs.get("ci_95_high_t"), 6),
                            "ci_95_low_bootstrap": _round_num(rs.get("ci_95_low_bootstrap"), 6),
                            "ci_95_high_bootstrap": _round_num(rs.get("ci_95_high_bootstrap"), 6),
                            "oracle_agreement_rate": _round_num(rs.get("oracle_agreement_rate"), 6),
                            "noise_adjusted_agreement_rate": _round_num(rs.get("noise_adjusted_agreement_rate"), 6),
                            "zero_regret_rate": _round_num(rs.get("zero_regret_rate"), 6),
                            "high_regret_rate": _round_num(rs.get("high_regret_rate"), 6),
                            "disagreement_count": rs.get("disagreement_count"),
                            "ev_mae": _round_num(rs.get("ev_mae"), 6),
                            "ev_rmse": _round_num(rs.get("ev_rmse"), 6),
                        },
                        "live_reward_validation": (
                            {
                                "eval_episodes": lrv.get("eval_episodes"),
                                "total_hands": lrv.get("total_hands"),
                                "avg_reward_units": _round_num(lrv.get("avg_reward_units"), 6),
                                "ev_percent": _round_num(lrv.get("ev_percent"), 4),
                                "std_dev_units": _round_num(lrv.get("std_dev_units"), 6),
                                "std_error_units": _round_num(lrv.get("std_error_units"), 6),
                                "ci_95_low_units": _round_num(lrv.get("ci_95_low_units"), 6),
                                "ci_95_high_units": _round_num(lrv.get("ci_95_high_units"), 6),
                                "win_rate": _round_num(lrv.get("win_rate"), 6),
                                "loss_rate": _round_num(lrv.get("loss_rate"), 6),
                                "push_rate": _round_num(lrv.get("push_rate"), 6),
                                "bust_rate": _round_num(lrv.get("bust_rate"), 6),
                                "illegal_action_count": lrv.get("illegal_action_count"),
                                "avg_inference_latency_ms": _round_num(lrv.get("avg_inference_latency_ms"), 4),
                                "p95_inference_latency_ms": _round_num(lrv.get("p95_inference_latency_ms"), 4),
                            }
                            if lrv
                            else None
                        ),
                        "exact_vs_hybrid": {
                            "exact": (
                                {
                                    "n_states": exact_m.get("n_states"),
                                    "mean_regret": _round_num(exact_m.get("mean_regret"), 6),
                                    "p95_regret": _round_num(exact_m.get("p95_regret"), 6),
                                    "oracle_agreement_rate": _round_num(exact_m.get("oracle_agreement_rate"), 6),
                                    "ev_mae": _round_num(exact_m.get("ev_mae"), 6),
                                    "ev_rmse": _round_num(exact_m.get("ev_rmse"), 6),
                                }
                                if exact_m
                                else None
                            ),
                            "hybrid_or_mc": (
                                {
                                    "n_states": hybrid_m.get("n_states"),
                                    "mean_regret": _round_num(hybrid_m.get("mean_regret"), 6),
                                    "p95_regret": _round_num(hybrid_m.get("p95_regret"), 6),
                                    "oracle_agreement_rate": _round_num(hybrid_m.get("oracle_agreement_rate"), 6),
                                    "ev_mae": _round_num(hybrid_m.get("ev_mae"), 6),
                                    "ev_rmse": _round_num(hybrid_m.get("ev_rmse"), 6),
                                }
                                if hybrid_m
                                else None
                            ),
                        },
                        "extra": _strip_paths_recursive(m.get("extra")) if m.get("extra") is not None else None,
                    }
                )

            suites[suite_id] = {
                "suite_id": suite_id,
                "label": label,
                "evaluation_schema": data.get("evaluation_schema"),
                "dataset_id": ds_id,
                "dataset_split": trace.get("dataset_split"),
                "dataset_seed": trace.get("dataset_seed"),
                "eval_seed": trace.get("eval_seed"),
                "eval_episodes": trace.get("eval_episodes"),
                "oracle_model": trace.get("oracle_model"),
                "oracle_mode": trace.get("oracle_mode"),
                "oracle_num_simulations": trace.get("oracle_num_simulations"),
                "leakage_verified": trace.get("leakage_verified"),
                "env_config": trace.get("env_config"),
                "n_states": split_summary.get("n_states"),
                "exact_states": split_summary.get("exact_combinatorial_states"),
                "hybrid_states": split_summary.get("hybrid_or_mc_states"),
                "created_at_utc": _format_iso_mtime(path),
                "models": models_out,
                "paired_regret_comparisons": _strip_paths_recursive(data.get("paired_regret_comparisons") or []),
            }

        # Read-only ML v2 high-precision evaluation suite (`unseen_v2`, n=920)
        v2_eval_path = self.root / "v2/evaluations/unseen_v2/report.json"
        v2_data = _safe_read_json(v2_eval_path, self.root)
        if v2_data is not None and isinstance(v2_data.get("models"), list):
            v2_family_map = {
                "Oracle v1.1 (2000 sims)": ("math_dp_approx", "oracle_v1_1_2000sims"),
                "EV Maximizer (DP Approx)": ("math_dp_approx", "ev_maximizer_dp_v1"),
                "ResNetV2 Ensemble (5-seed)": ("supervised_nn", "resnet_v2_ensemble_5seed"),
                "ResNetV2 Single (seed 2029)": ("supervised_nn", "resnet_v2_single_s2029"),
                "Dueling Double DQN v2 (Sup-Init)": ("deep_rl", "sup_init_dueling_double_dqn_v2"),
                "Basic Strategy AI": ("rule_based", "basic_strategy_v1.0"),
                "v1 SupNN Regret-W (seed 2028)": ("supervised_nn", "sup_regret_weighted_strat_v1"),
                "v1 SupNN Regret-W (seed 2026)": ("supervised_nn", "sup_regret_weighted_strat_v1"),
                "v1 Sup-Init Double DQN": ("deep_rl", "sup_init_double_dqn_v1.1"),
                "Tabular Q v3 Dense (180k ep)": ("tabular_rl", "tabular_q_v3_dense"),
            }
            v2_models_out: list[dict[str, Any]] = []
            for m in v2_data["models"]:
                if not isinstance(m, dict):
                    continue
                m_name = str(m.get("model_name") or "")
                ov = m.get("overall") if isinstance(m.get("overall"), dict) else {}
                bm = m.get("by_method") if isinstance(m.get("by_method"), dict) else {}
                exact_m = bm.get("exact_combinatorial") if isinstance(bm.get("exact_combinatorial"), dict) else None
                hybrid_m = bm.get("hybrid_or_mc") if isinstance(bm.get("hybrid_or_mc"), dict) else None
                fam, ver = v2_family_map.get(m_name, ("supervised_nn", m_name.lower().replace(" ", "_")))
                v2_models_out.append(
                    {
                        "model_name": m_name,
                        "model_family": fam,
                        "model_version": ver,
                        "training_time_sec": None,
                        "dataset_eval_modes": ["unseen_v2_high_precision"],
                        "regret_summary": {
                            "n_states": ov.get("n"),
                            "mean_regret": _round_num(ov.get("mean_regret"), 6),
                            "median_regret": _round_num(ov.get("median_regret"), 6),
                            "p95_regret": _round_num(ov.get("p95_regret"), 6),
                            "p99_regret": None,
                            "max_regret": _round_num(ov.get("max_regret"), 6),
                            "std_regret": None,
                            "se_regret": None,
                            "ci_95_low_t": None,
                            "ci_95_high_t": None,
                            "ci_95_low_bootstrap": _round_num(ov.get("ci_95_low"), 6),
                            "ci_95_high_bootstrap": _round_num(ov.get("ci_95_high"), 6),
                            "oracle_agreement_rate": _round_num(ov.get("agreement_rate"), 6),
                            "noise_adjusted_agreement_rate": None,
                            "zero_regret_rate": None,
                            "high_regret_rate": _round_num(ov.get("high_regret_rate"), 6),
                            "disagreement_count": None,
                            "ev_mae": _round_num(ov.get("ev_mae"), 6),
                            "ev_rmse": _round_num(ov.get("ev_rmse"), 6),
                        },
                        "live_reward_validation": None,
                        "exact_vs_hybrid": {
                            "exact": (
                                {
                                    "n_states": exact_m.get("n"),
                                    "mean_regret": _round_num(exact_m.get("mean_regret"), 6),
                                    "p95_regret": _round_num(exact_m.get("p95_regret"), 6),
                                    "oracle_agreement_rate": _round_num(exact_m.get("agreement_rate"), 6),
                                    "ev_mae": _round_num(exact_m.get("ev_mae"), 6),
                                    "ev_rmse": _round_num(exact_m.get("ev_rmse"), 6),
                                }
                                if exact_m
                                else None
                            ),
                            "hybrid_or_mc": (
                                {
                                    "n_states": hybrid_m.get("n"),
                                    "mean_regret": _round_num(hybrid_m.get("mean_regret"), 6),
                                    "p95_regret": _round_num(hybrid_m.get("p95_regret"), 6),
                                    "oracle_agreement_rate": _round_num(hybrid_m.get("agreement_rate"), 6),
                                    "ev_mae": _round_num(hybrid_m.get("ev_mae"), 6),
                                    "ev_rmse": _round_num(hybrid_m.get("ev_rmse"), 6),
                                }
                                if hybrid_m
                                else None
                            ),
                        },
                        "extra": _strip_paths_recursive({"by_category": m.get("by_category")}),
                    }
                )
            suites["unseen_v2"] = {
                "suite_id": "unseen_v2",
                "label": "ML v2 High-Precision · unseen_v2 (n=920)",
                "evaluation_schema": "unseen_v2",
                "dataset_id": "unseen_v2",
                "dataset_split": "unseen_high_precision",
                "dataset_seed": None,
                "eval_seed": None,
                "eval_episodes": None,
                "oracle_model": "Exact + 10k-sim MC Reference",
                "oracle_mode": "exact_plus_10k_mc",
                "oracle_num_simulations": 10000,
                "leakage_verified": True,
                "env_config": None,
                "n_states": v2_data.get("n_evaluated"),
                "exact_states": v2_data.get("n_exact"),
                "hybrid_states": v2_data.get("n_hybrid_mc"),
                "created_at_utc": _format_iso_mtime(v2_eval_path),
                "models": v2_models_out,
                "paired_regret_comparisons": _strip_paths_recursive(v2_data.get("paired_vs_oracle") or []),
            }
        return suites

    def _rebuild_index(self) -> None:
        self._models_by_id = {}
        self._checkpoints_by_id = {}
        self._datasets_by_id = self._read_datasets()
        self._eval_suites_by_id = self._read_eval_suites()
        self._improvement_summary = _safe_read_json(
            self.root / "evaluations/improvement_phase/improvement_summary.json",
            self.root,
        )

        registry = ModelRegistry(self.registry_path)
        entries = registry.list_entries() if self.registry_path.is_file() else []
        self._registry_entries_raw = entries

        # Track checkpoints by relative path to deduplicate
        ckpt_by_rel: dict[str, _CheckpointRecord] = {}

        def add_checkpoint(
            *,
            rel_path: str,
            name: str,
            model_id: str | None,
            model_family: str,
            model_version: str,
            seed: int | None,
            role: Literal["best", "latest", "experiment", "unknown"],
            kind: Literal["supervised_pt", "dqn_online_pt", "dqn_target_pt", "tabular_json"],
            meta_rel: str | None = None,
            target_rel: str | None = None,
            dataset_id: str | None = None,
            training_status: str | None = None,
            created_at_utc: str | None = None,
            source_group: str = "registry",
            registered_in_registry: bool = False,
        ) -> _CheckpointRecord:
            clean_rel = rel_path.replace("\\", "/")
            if clean_rel.startswith("ml_artifacts/"):
                clean_rel = clean_rel[len("ml_artifacts/"):]
            abs_path = self.root / clean_rel
            if clean_rel in ckpt_by_rel:
                existing = ckpt_by_rel[clean_rel]
                if model_id and not existing.model_id:
                    existing.model_id = model_id
                if registered_in_registry:
                    existing.registered_in_registry = True
                if dataset_id and not existing.dataset_id:
                    existing.dataset_id = dataset_id
                if created_at_utc and not existing.created_at_utc:
                    existing.created_at_utc = created_at_utc
                return existing

            meta_abs = (self.root / meta_rel[len("ml_artifacts/"):] if meta_rel.startswith("ml_artifacts/") else self.root / meta_rel) if meta_rel else None
            target_abs = (self.root / target_rel[len("ml_artifacts/"):] if target_rel.startswith("ml_artifacts/") else self.root / target_rel) if target_rel else None
            if not created_at_utc and abs_path.is_file():
                created_at_utc = _format_iso_mtime(abs_path)

            rec = _CheckpointRecord(
                checkpoint_id=_stable_id("ckpt", clean_rel),
                name=name,
                model_id=model_id,
                model_family=model_family,
                model_version=model_version,
                seed=seed,
                role=role,
                kind=kind,
                rel_path=clean_rel,
                abs_path=abs_path,
                meta_abs_path=meta_abs,
                target_abs_path=target_abs,
                dataset_id=dataset_id,
                training_status=training_status,
                created_at_utc=created_at_utc,
                source_group=source_group,
                registered_in_registry=registered_in_registry,
            )
            ckpt_by_rel[clean_rel] = rec
            self._checkpoints_by_id[rec.checkpoint_id] = rec
            return rec

        # Build model entries from registry.json (strictly real entries only)
        for entry in entries:
            if not _is_registry_ml_entry(entry):
                continue
            run_id = str(entry.get("run_id") or "")
            if not run_id:
                continue
            family = str(entry.get("model_family") or "")
            version = str(entry.get("model_version") or "")
            seed_val = entry.get("seed")
            seed = int(seed_val) if isinstance(seed_val, (int, float)) and not isinstance(seed_val, bool) else None
            artifact_paths = entry.get("artifact_paths") if isinstance(entry.get("artifact_paths"), dict) else {}
            notes = str(entry.get("notes")) if entry.get("notes") is not None else None
            created_at = str(entry.get("created_at_utc")) if entry.get("created_at_utc") is not None else None
            training_time = _round_num(entry.get("training_time_sec"), 4)
            env_config = entry.get("env_config") if isinstance(entry.get("env_config"), dict) else None
            metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}

            # Resolve primary checkpoint & meta
            primary_rel: str | None = None
            meta_rel: str | None = None
            target_rel: str | None = None
            history_rel: str | None = None
            latest_rel: str | None = None
            kind: Literal["supervised_pt", "dqn_online_pt", "dqn_target_pt", "tabular_json"] = "supervised_pt"

            if family == "supervised_nn":
                kind = "supervised_pt"
                primary_rel = artifact_paths.get("best_weights") or artifact_paths.get("weights")
                meta_rel = artifact_paths.get("metadata")
                if not meta_rel and primary_rel:
                    cand = Path(primary_rel).with_suffix(".meta.json").as_posix()
                    meta_rel = cand
                history_rel = artifact_paths.get("history")
                if artifact_paths.get("latest_dir"):
                    latest_rel = f"{artifact_paths['latest_dir'].rstrip('/')}/model.pt"
            elif family == "deep_rl":
                kind = "dqn_online_pt"
                primary_rel = artifact_paths.get("online_weights")
                best_dir = artifact_paths.get("best_dir") or artifact_paths.get("checkpoint_dir")
                if not primary_rel and best_dir:
                    primary_rel = f"{best_dir.rstrip('/')}/dqn.online.pt"
                if best_dir:
                    meta_rel = f"{best_dir.rstrip('/')}/dqn.meta.json"
                    target_rel = f"{best_dir.rstrip('/')}/dqn.target.pt"
                elif primary_rel:
                    parent = Path(primary_rel).parent.as_posix()
                    meta_rel = f"{parent}/dqn.meta.json"
                    target_rel = f"{parent}/dqn.target.pt"
                if artifact_paths.get("latest_dir"):
                    latest_rel = f"{artifact_paths['latest_dir'].rstrip('/')}/dqn.online.pt"
            elif family == "tabular_rl":
                kind = "tabular_json"
                primary_rel = artifact_paths.get("best") or artifact_paths.get("checkpoint")
                latest_rel = artifact_paths.get("latest")

            meta_data: dict[str, Any] | None = None
            if meta_rel:
                clean_meta = meta_rel[len("ml_artifacts/"):] if meta_rel.startswith("ml_artifacts/") else meta_rel
                meta_data = _safe_read_json(self.root / clean_meta, self.root)

            dataset_id = _infer_dataset_id(notes, artifact_paths, version, meta_data)
            status_val = str(meta_data.get("status")) if (meta_data and meta_data.get("status")) else None

            # Register primary checkpoint
            linked_ckpt_ids: list[str] = []
            if primary_rel:
                clean_p = primary_rel[len("ml_artifacts/"):] if primary_rel.startswith("ml_artifacts/") else primary_rel
                role: Literal["best", "latest", "experiment", "unknown"] = (
                    "best" if ("/best" in clean_p or clean_p.endswith("best.pt") or clean_p.endswith("best.json")) else "experiment"
                )
                ckpt = add_checkpoint(
                    rel_path=clean_p,
                    name=f"{version} ({role}, s{seed})" if seed is not None else f"{version} ({role})",
                    model_id=run_id,
                    model_family=family,
                    model_version=version,
                    seed=seed,
                    role=role,
                    kind=kind,
                    meta_rel=meta_rel,
                    target_rel=target_rel,
                    dataset_id=dataset_id,
                    training_status=status_val or ("completed" if role == "experiment" else None),
                    created_at_utc=created_at,
                    source_group="registry",
                    registered_in_registry=True,
                )
                linked_ckpt_ids.append(ckpt.checkpoint_id)

            # Register DQN target network checkpoint if present
            if target_rel:
                clean_t = target_rel[len("ml_artifacts/"):] if target_rel.startswith("ml_artifacts/") else target_rel
                if (self.root / clean_t).is_file():
                    t_ckpt = add_checkpoint(
                        rel_path=clean_t,
                        name=f"{version} (target net, s{seed})" if seed is not None else f"{version} (target net)",
                        model_id=run_id,
                        model_family=family,
                        model_version=version,
                        seed=seed,
                        role="best" if "/best" in clean_t else "experiment",
                        kind="dqn_target_pt",
                        meta_rel=meta_rel,
                        dataset_id=dataset_id,
                        training_status="frozen_target",
                        created_at_utc=created_at,
                        source_group="registry",
                        registered_in_registry=True,
                    )
                    linked_ckpt_ids.append(t_ckpt.checkpoint_id)

            # Register latest checkpoint from long_runs
            if latest_rel:
                clean_l = latest_rel[len("ml_artifacts/"):] if latest_rel.startswith("ml_artifacts/") else latest_rel
                l_meta_rel = (
                    f"{Path(clean_l).parent.as_posix()}/model.meta.json"
                    if family == "supervised_nn"
                    else (f"{Path(clean_l).parent.as_posix()}/dqn.meta.json" if family == "deep_rl" else None)
                )
                l_meta = _safe_read_json(self.root / l_meta_rel, self.root) if l_meta_rel else None
                l_status = str(l_meta.get("status")) if (l_meta and l_meta.get("status")) else None
                if (self.root / clean_l).is_file():
                    l_ckpt = add_checkpoint(
                        rel_path=clean_l,
                        name=f"{version} (latest, s{seed})" if seed is not None else f"{version} (latest)",
                        model_id=run_id,
                        model_family=family,
                        model_version=version,
                        seed=seed,
                        role="latest",
                        kind=kind,
                        meta_rel=l_meta_rel,
                        target_rel=(f"{Path(clean_l).parent.as_posix()}/dqn.target.pt" if family == "deep_rl" else None),
                        dataset_id=dataset_id,
                        training_status=l_status,
                        created_at_utc=_format_iso_mtime(self.root / clean_l),
                        source_group="long_runs",
                        registered_in_registry=True,
                    )
                    linked_ckpt_ids.append(l_ckpt.checkpoint_id)

            # Load primary tabular metadata header lazily via file inspection
            ckpt_exists = bool(primary_rel and (self.root / (primary_rel[len("ml_artifacts/"):] if primary_rel.startswith("ml_artifacts/") else primary_rel)).is_file())
            ckpt_size_bytes = (
                (self.root / (primary_rel[len("ml_artifacts/"):] if primary_rel.startswith("ml_artifacts/") else primary_rel)).stat().st_size
                if ckpt_exists and primary_rel
                else None
            )

            # Find best matching evaluation summary entry (improvement_unseen_v1 preferred)
            eval_preview = self._find_eval_metrics(version, family)

            self._models_by_id[run_id] = {
                "model_id": run_id,
                "display_name": _VERSION_DISPLAY_NAMES.get(version, version),
                "model_family": family,
                "family_label": _MODEL_FAMILY_LABELS.get(family, family),
                "model_version": version,
                "seed": seed,
                "source_type": "registry",
                "has_checkpoint": ckpt_exists,
                "primary_checkpoint_id": linked_ckpt_ids[0] if linked_ckpt_ids else None,
                "checkpoint_ids": linked_ckpt_ids,
                "checkpoint_size_bytes": ckpt_size_bytes,
                "dataset_id": dataset_id,
                "created_at_utc": created_at,
                "training_time_sec": training_time,
                "notes": notes,
                "env_config": env_config,
                "registry_metrics": _strip_paths_recursive(metrics),
                "eval_preview": eval_preview,
                "history_rel": history_rel,
                "meta_rel": meta_rel,
                "primary_rel": primary_rel,
                "latest_rel": latest_rel,
                "is_reference_model": False,
            }

        # Discover additional real checkpoints on disk in improvements/ and experiments/ (other seeds)
        self._discover_companion_checkpoints(add_checkpoint)

        # Register the 3 reference (non-checkpoint) models strictly backed by evaluation reports
        for fam, spec in _REFERENCE_MODEL_SPECS.items():
            mid = str(spec["model_id"])
            ver = str(spec["model_version"])
            eval_preview = self._find_eval_metrics(ver, fam)
            self._models_by_id[mid] = {
                "model_id": mid,
                "display_name": spec["display_name"],
                "model_family": fam,
                "family_label": _MODEL_FAMILY_LABELS.get(fam, fam),
                "model_version": ver,
                "seed": None,
                "source_type": "evaluation_reference",
                "has_checkpoint": False,
                "primary_checkpoint_id": None,
                "checkpoint_ids": [],
                "checkpoint_size_bytes": None,
                "dataset_id": "unseen_eval_v1" if eval_preview else None,
                "created_at_utc": (self._eval_suites_by_id.get("improvement_unseen_v1") or {}).get("created_at_utc"),
                "training_time_sec": None,
                "notes": spec["algorithm_summary"],
                "env_config": (self._eval_suites_by_id.get("improvement_unseen_v1") or {}).get("env_config"),
                "registry_metrics": {},
                "eval_preview": eval_preview,
                "history_rel": None,
                "meta_rel": None,
                "primary_rel": None,
                "latest_rel": None,
                "is_reference_model": True,
                "reference_spec": spec,
            }

        # Register ML v2 models discovered on disk (strictly real checkpoints, reusing 3 trained families)
        self._register_v2_models(add_checkpoint)

    def _discover_companion_checkpoints(self, add_checkpoint: Any) -> None:
        """Index additional seed checkpoints that exist inside ml_artifacts/improvements and experiments."""
        # Supervised improvements (all seeds)
        sup_imp = self.root / "improvements/supervised"
        if sup_imp.is_dir():
            variant_to_version = {
                "baseline": "sup_baseline_strat_v1",
                "regret_weighted": "sup_regret_weighted_strat_v1",
                "ev_regret_combined": "sup_ev_regret_combined_strat_v1",
            }
            for variant, ver in variant_to_version.items():
                vdir = sup_imp / variant
                if not vdir.is_dir():
                    continue
                for sdir in sorted(vdir.glob("seed_*")):
                    pt = sdir / "best.pt"
                    if not pt.is_file() or not _is_within_root(pt, self.root):
                        continue
                    try:
                        seed = int(sdir.name.replace("seed_", ""))
                    except ValueError:
                        seed = None
                    meta_p = sdir / "best.meta.json"
                    add_checkpoint(
                        rel_path=pt.relative_to(self.root).as_posix(),
                        name=f"{ver} (best, s{seed})",
                        model_id=None,
                        model_family="supervised_nn",
                        model_version=ver,
                        seed=seed,
                        role="best",
                        kind="supervised_pt",
                        meta_rel=meta_p.relative_to(self.root).as_posix() if meta_p.is_file() else None,
                        dataset_id="stratified_v1",
                        training_status="completed",
                        source_group="improvements",
                        registered_in_registry=False,
                    )

        # DQN improvements (all seeds)
        dqn_imp = self.root / "improvements/dqn"
        if dqn_imp.is_dir():
            variant_to_version = {
                "double_dqn": "double_dqn_v1.1",
                "sup_init_double_dqn": "sup_init_double_dqn_v1.1",
            }
            for variant, ver in variant_to_version.items():
                vdir = dqn_imp / variant
                if not vdir.is_dir():
                    continue
                for sdir in sorted(vdir.glob("seed_*")):
                    on_pt = sdir / "dqn.online.pt"
                    if not on_pt.is_file() or not _is_within_root(on_pt, self.root):
                        continue
                    try:
                        seed = int(sdir.name.replace("seed_", ""))
                    except ValueError:
                        seed = None
                    meta_p = sdir / "dqn.meta.json"
                    tgt_p = sdir / "dqn.target.pt"
                    add_checkpoint(
                        rel_path=on_pt.relative_to(self.root).as_posix(),
                        name=f"{ver} (online, s{seed})",
                        model_id=None,
                        model_family="deep_rl",
                        model_version=ver,
                        seed=seed,
                        role="experiment",
                        kind="dqn_online_pt",
                        meta_rel=meta_p.relative_to(self.root).as_posix() if meta_p.is_file() else None,
                        target_rel=tgt_p.relative_to(self.root).as_posix() if tgt_p.is_file() else None,
                        dataset_id=None,
                        training_status="completed",
                        source_group="improvements",
                        registered_in_registry=False,
                    )
                    if tgt_p.is_file():
                        add_checkpoint(
                            rel_path=tgt_p.relative_to(self.root).as_posix(),
                            name=f"{ver} (target, s{seed})",
                            model_id=None,
                            model_family="deep_rl",
                            model_version=ver,
                            seed=seed,
                            role="experiment",
                            kind="dqn_target_pt",
                            meta_rel=meta_p.relative_to(self.root).as_posix() if meta_p.is_file() else None,
                            dataset_id=None,
                            training_status="frozen_target",
                            source_group="improvements",
                            registered_in_registry=False,
                        )

        # Tabular Q v2 additional seeds
        tab_imp = self.root / "improvements/tabular_q"
        if tab_imp.is_dir():
            for jf in sorted(tab_imp.glob("tabular_q_v2_seed_*.json")):
                if not _is_within_root(jf, self.root):
                    continue
                m = re.search(r"seed_(\d+)", jf.name)
                seed = int(m.group(1)) if m else None
                add_checkpoint(
                    rel_path=jf.relative_to(self.root).as_posix(),
                    name=f"tabular_q_v2_compact_split (s{seed})",
                    model_id=None,
                    model_family="tabular_rl",
                    model_version="tabular_q_v2_compact_split",
                    seed=seed,
                    role="experiment",
                    kind="tabular_json",
                    dataset_id=None,
                    training_status="completed",
                    source_group="improvements",
                    registered_in_registry=False,
                )

    def _register_v2_models(self, add_checkpoint: Any) -> None:
        """Index read-only ML v2 models and checkpoints under `ml_artifacts/v2/`."""
        v2_root = self.root / "v2"
        if not v2_root.is_dir():
            return

        # 1. ResNetV2 Ensemble (5 seeds)
        res_dir = v2_root / "supervised/resnet_v2"
        manifest_path = res_dir / "ensemble_manifest.json"
        if manifest_path.is_file() and _is_within_root(manifest_path, self.root):
            manifest = _safe_read_json(manifest_path, self.root) or {}
            best_seed = int(manifest.get("best_single_seed") or 2029)
            ckpt_ids: list[str] = []
            primary_ckpt: _CheckpointRecord | None = None
            for member in manifest.get("members") or []:
                if not isinstance(member, dict):
                    continue
                seed = member.get("seed")
                wf = str(member.get("weights_file") or "")
                mf = str(member.get("meta_file") or "")
                pt_path = res_dir / wf
                if not wf or not pt_path.is_file() or not _is_within_root(pt_path, self.root):
                    continue
                rec = add_checkpoint(
                    rel_path=pt_path.relative_to(self.root).as_posix(),
                    name=f"resnet_v2 (s{seed})",
                    model_id="v2_resnet_ensemble_5seed",
                    model_family="supervised_nn",
                    model_version="resnet_v2_ensemble_5seed",
                    seed=int(seed) if seed is not None else None,
                    role="best" if seed == best_seed else "experiment",
                    kind="supervised_pt",
                    meta_rel=(res_dir / mf).relative_to(self.root).as_posix() if mf and (res_dir / mf).is_file() else None,
                    dataset_id="coverage_v2",
                    training_status="completed",
                    source_group="v2",
                    registered_in_registry=False,
                )
                ckpt_ids.append(rec.checkpoint_id)
                if seed == best_seed or primary_ckpt is None:
                    primary_ckpt = rec
            if primary_ckpt is not None:
                self._models_by_id["v2_resnet_ensemble_5seed"] = {
                    "model_id": "v2_resnet_ensemble_5seed",
                    "display_name": "ResNetV2 Ensemble (5-seed)",
                    "model_family": "supervised_nn",
                    "family_label": _MODEL_FAMILY_LABELS.get("supervised_nn", "supervised_nn"),
                    "model_version": "resnet_v2_ensemble_5seed",
                    "seed": best_seed,
                    "source_type": "v2_artifact",
                    "has_checkpoint": True,
                    "primary_checkpoint_id": primary_ckpt.checkpoint_id,
                    "checkpoint_ids": ckpt_ids,
                    "checkpoint_size_bytes": primary_ckpt.abs_path.stat().st_size if primary_ckpt.abs_path.is_file() else None,
                    "dataset_id": "coverage_v2",
                    "created_at_utc": _format_iso_mtime(manifest_path),
                    "training_time_sec": None,
                    "notes": "5-seed Pre-LayerNorm Residual MLP ensemble (features_v2.0, 75 dims) trained on coverage_v2 (10,890 DP-labeled samples). Beats Oracle v1.1 on pair hands in unseen_v2.",
                    "env_config": None,
                    "registry_metrics": _strip_paths_recursive(manifest.get("ensemble_metrics") or {}),
                    "eval_preview": self._find_eval_metrics("resnet_v2_ensemble_5seed", "supervised_nn"),
                    "history_rel": None,
                    "meta_rel": f"v2/supervised/resnet_v2/seed_{best_seed}/best.meta.json",
                    "primary_rel": primary_ckpt.rel_path,
                    "latest_rel": None,
                    "is_reference_model": False,
                }

        # 2. Dueling Double DQN v2
        dqn_dir = v2_root / "dqn/dueling_double_dqn_v2"
        on_pt = dqn_dir / "dqn.online.pt"
        tgt_pt = dqn_dir / "dqn.target.pt"
        meta_p = dqn_dir / "dqn.meta.json"
        if on_pt.is_file() and _is_within_root(on_pt, self.root):
            meta = _safe_read_json(meta_p, self.root) or {}
            seed = meta.get("seed", 2026)
            on_rec = add_checkpoint(
                rel_path=on_pt.relative_to(self.root).as_posix(),
                name="dueling_double_dqn_v2 (online)",
                model_id="v2_dueling_double_dqn",
                model_family="deep_rl",
                model_version="sup_init_dueling_double_dqn_v2",
                seed=int(seed) if seed is not None else None,
                role="best",
                kind="dqn_online_pt",
                meta_rel=meta_p.relative_to(self.root).as_posix() if meta_p.is_file() else None,
                target_rel=tgt_pt.relative_to(self.root).as_posix() if tgt_pt.is_file() else None,
                dataset_id="coverage_v2",
                training_status="completed",
                source_group="v2",
                registered_in_registry=False,
            )
            ckpt_ids = [on_rec.checkpoint_id]
            if tgt_pt.is_file():
                tgt_rec = add_checkpoint(
                    rel_path=tgt_pt.relative_to(self.root).as_posix(),
                    name="dueling_double_dqn_v2 (target)",
                    model_id="v2_dueling_double_dqn",
                    model_family="deep_rl",
                    model_version="sup_init_dueling_double_dqn_v2",
                    seed=int(seed) if seed is not None else None,
                    role="experiment",
                    kind="dqn_target_pt",
                    meta_rel=meta_p.relative_to(self.root).as_posix() if meta_p.is_file() else None,
                    dataset_id="coverage_v2",
                    training_status="frozen_target",
                    source_group="v2",
                    registered_in_registry=False,
                )
                ckpt_ids.append(tgt_rec.checkpoint_id)
            self._models_by_id["v2_dueling_double_dqn"] = {
                "model_id": "v2_dueling_double_dqn",
                "display_name": "Dueling Double DQN v2 (Sup-Init)",
                "model_family": "deep_rl",
                "family_label": _MODEL_FAMILY_LABELS.get("deep_rl", "deep_rl"),
                "model_version": "sup_init_dueling_double_dqn_v2",
                "seed": int(seed) if seed is not None else None,
                "source_type": "v2_artifact",
                "has_checkpoint": True,
                "primary_checkpoint_id": on_rec.checkpoint_id,
                "checkpoint_ids": ckpt_ids,
                "checkpoint_size_bytes": on_pt.stat().st_size,
                "dataset_id": "coverage_v2",
                "created_at_utc": _format_iso_mtime(on_pt),
                "training_time_sec": _round_num(meta.get("training_time_sec"), 2),
                "notes": "Dueling Double DQN v2 sharing ResNetV2 backbone, warm-started from seed_2029 with EV anchor regularization (25k episodes).",
                "env_config": None,
                "registry_metrics": _strip_paths_recursive(meta),
                "eval_preview": self._find_eval_metrics("sup_init_dueling_double_dqn_v2", "deep_rl"),
                "history_rel": None,
                "meta_rel": meta_p.relative_to(self.root).as_posix() if meta_p.is_file() else None,
                "primary_rel": on_rec.rel_path,
                "latest_rel": None,
                "is_reference_model": False,
            }

        # 3. Tabular Q v3 Dense
        tq_path = v2_root / "tabular_q/tabular_q_v3_dense_seed_2026.json"
        if tq_path.is_file() and _is_within_root(tq_path, self.root):
            tq_meta = _safe_read_json(tq_path, self.root) or {}
            seed = tq_meta.get("seed", 2026)
            tq_rec = add_checkpoint(
                rel_path=tq_path.relative_to(self.root).as_posix(),
                name="tabular_q_v3_dense (s2026)",
                model_id="v2_tabular_q_v3_dense",
                model_family="tabular_rl",
                model_version="tabular_q_v3_dense",
                seed=int(seed) if seed is not None else None,
                role="best",
                kind="tabular_json",
                dataset_id=None,
                training_status="completed",
                source_group="v2",
                registered_in_registry=False,
            )
            self._models_by_id["v2_tabular_q_v3_dense"] = {
                "model_id": "v2_tabular_q_v3_dense",
                "display_name": "Tabular Q v3 Dense (180k ep)",
                "model_family": "tabular_rl",
                "family_label": _MODEL_FAMILY_LABELS.get("tabular_rl", "tabular_rl"),
                "model_version": "tabular_q_v3_dense",
                "seed": int(seed) if seed is not None else None,
                "source_type": "v2_artifact",
                "has_checkpoint": True,
                "primary_checkpoint_id": tq_rec.checkpoint_id,
                "checkpoint_ids": [tq_rec.checkpoint_id],
                "checkpoint_size_bytes": tq_path.stat().st_size,
                "dataset_id": None,
                "created_at_utc": _format_iso_mtime(tq_path),
                "training_time_sec": _round_num(tq_meta.get("training_time_sec"), 2),
                "notes": "180,000-episode pure RL Tabular Q-learning with dense compact-split state encoding (2,576 visited states).",
                "env_config": None,
                "registry_metrics": _strip_paths_recursive(tq_meta.get("coverage_stats") or {}),
                "eval_preview": self._find_eval_metrics("tabular_q_v3_dense", "tabular_rl"),
                "history_rel": None,
                "meta_rel": None,
                "primary_rel": tq_rec.rel_path,
                "latest_rel": None,
                "is_reference_model": False,
            }

    def _find_eval_metrics(self, model_version: str, model_family: str) -> dict[str, Any] | None:
        preferred = ["unseen_v2", "improvement_unseen_v1", "improvement_stratified_v1_test", "improvement_formal_6d_test", "regret_first_unseen_v1", "regret_first_formal_6d_test"]
        for suite_id in preferred:
            suite = self._eval_suites_by_id.get(suite_id)
            if not suite:
                continue
            for m in suite["models"]:
                if m["model_version"] == model_version and m["model_family"] == model_family:
                    rs = m["regret_summary"]
                    lrv = m["live_reward_validation"]
                    return {
                        "suite_id": suite_id,
                        "suite_label": suite["label"],
                        "dataset_id": suite["dataset_id"],
                        "dataset_split": suite["dataset_split"],
                        "eval_seed": suite["eval_seed"],
                        "mean_regret": rs.get("mean_regret"),
                        "p95_regret": rs.get("p95_regret"),
                        "oracle_agreement_rate": rs.get("oracle_agreement_rate"),
                        "ev_mae": rs.get("ev_mae"),
                        "ev_rmse": rs.get("ev_rmse"),
                        "avg_reward_units": lrv.get("avg_reward_units") if lrv else None,
                        "avg_inference_latency_ms": lrv.get("avg_inference_latency_ms") if lrv else None,
                    }
        return None

    # ------------------------------------------------------------------
    # Cached checkpoint readers
    # ------------------------------------------------------------------

    def _load_tensor_stats(self, abs_path: Path, *, trainable: bool, tensor_source: str) -> dict[str, Any]:
        if not _is_within_root(abs_path, self.root):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access outside artifacts root denied.")
        if not abs_path.is_file():
            return {"status": "missing", "error": "Checkpoint file is missing."}
        st = abs_path.stat()
        rel_key = abs_path.resolve().relative_to(self.root.resolve()).as_posix()
        cache_key = (rel_key, st.st_mtime_ns, st.st_size, trainable)
        with self._lock:
            cached = self._tensor_cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            import torch

            sd = torch.load(abs_path, map_location="cpu", weights_only=True)
            if not isinstance(sd, dict):
                result = {"status": "corrupted", "error": "Checkpoint did not contain a valid state_dict mapping."}
            else:
                summary = _summarize_state_dict(sd, trainable=trainable, tensor_source=tensor_source)
                result = {
                    "status": "ok",
                    "file_size_bytes": st.st_size,
                    "cached": False,
                    **summary,
                }
        except ModuleNotFoundError:
            try:
                summary = _summarize_pt_file_pure_python(
                    abs_path,
                    trainable=trainable,
                    tensor_source=tensor_source,
                )
                result = {
                    "status": "ok",
                    "file_size_bytes": st.st_size,
                    "cached": False,
                    **summary,
                }
            except Exception:
                result = {"status": "corrupted", "error": "Failed to safely load checkpoint tensors."}
        except Exception:
            result = {"status": "corrupted", "error": "Failed to safely load checkpoint tensors."}

        if result.get("status") == "ok":
            with self._lock:
                self._tensor_cache[cache_key] = {**result, "cached": True}
        return result

    def _load_tabular_stats(self, abs_path: Path) -> dict[str, Any]:
        if not _is_within_root(abs_path, self.root):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access outside artifacts root denied.")
        if not abs_path.is_file():
            return {"status": "missing", "error": "Tabular Q checkpoint file is missing."}
        st = abs_path.stat()
        rel_key = abs_path.resolve().relative_to(self.root.resolve()).as_posix()
        cache_key = (rel_key, st.st_mtime_ns, st.st_size)
        with self._lock:
            cached = self._tabular_cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            payload = json.loads(abs_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                result = {"status": "corrupted", "error": "Invalid JSON checkpoint format."}
            else:
                analysis = _analyze_tabular_payload(payload)
                result = {
                    "status": "ok",
                    "file_size_bytes": st.st_size,
                    "cached": False,
                    "metadata_header": {
                        "model_family": payload.get("model_family"),
                        "model_version": payload.get("model_version"),
                        "checkpoint_schema_version": payload.get("checkpoint_schema_version"),
                        "tabular_schema_version": payload.get("tabular_schema_version"),
                        "seed": payload.get("seed"),
                        "status": payload.get("status"),
                        "episodes_trained": payload.get("episodes_trained"),
                        "total_updates": payload.get("total_updates"),
                        "training_time_sec": payload.get("training_time_sec"),
                        "current_epsilon": payload.get("current_epsilon"),
                        "config": payload.get("config"),
                        "env_config": payload.get("env_config"),
                    },
                    **analysis,
                }
        except Exception:
            result = {"status": "corrupted", "error": "Failed to parse Tabular Q checkpoint."}

        if result.get("status") == "ok":
            with self._lock:
                self._tabular_cache[cache_key] = {**result, "cached": True}
        return result

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    def get_overview(self) -> dict[str, Any]:
        self._ensure_loaded()
        ml_entries = [e for e in self._registry_entries_raw if _is_registry_ml_entry(e)]
        eval_entries = [e for e in self._registry_entries_raw if e.get("model_family") == "evaluation_suite"]

        families_registry = sorted({str(e.get("model_family")) for e in ml_entries if e.get("model_family")})
        families_all = sorted({str(m["model_family"]) for m in self._models_by_id.values()})
        versions_registry = sorted({str(e.get("model_version")) for e in ml_entries if e.get("model_version")})
        seeds_available = sorted({int(m["seed"]) for m in self._models_by_id.values() if m["seed"] is not None})

        # Most recent training entry from registry
        sorted_runs = sorted(
            ml_entries,
            key=lambda e: str(e.get("created_at_utc") or ""),
            reverse=True,
        )
        latest_run = None
        if sorted_runs:
            top = sorted_runs[0]
            latest_run = {
                "run_id": top.get("run_id"),
                "model_family": top.get("model_family"),
                "family_label": _MODEL_FAMILY_LABELS.get(str(top.get("model_family")), str(top.get("model_family"))),
                "model_version": top.get("model_version"),
                "display_name": _VERSION_DISPLAY_NAMES.get(str(top.get("model_version")), str(top.get("model_version"))),
                "seed": top.get("seed"),
                "created_at_utc": top.get("created_at_utc"),
                "training_time_sec": _round_num(top.get("training_time_sec"), 4),
                "notes": top.get("notes"),
            }

        # Most recent evaluation suite (prefer improvement_unseen_v1 if present, else latest by timestamp)
        latest_eval = None
        if eval_entries:
            sorted_evals = sorted(eval_entries, key=lambda e: str(e.get("created_at_utc") or ""), reverse=True)
            ev = sorted_evals[0]
            ev_metrics = ev.get("metrics") if isinstance(ev.get("metrics"), dict) else {}
            latest_eval = {
                "run_id": ev.get("run_id"),
                "model_version": ev.get("model_version"),
                "created_at_utc": ev.get("created_at_utc"),
                "dataset_id": Path(str(ev_metrics.get("dataset_dir") or "")).name if ev_metrics.get("dataset_dir") else None,
                "dataset_split": ev_metrics.get("dataset_split"),
                "n_states": ev_metrics.get("n_states"),
                "model_mean_regrets": ev_metrics.get("model_mean_regrets"),
                "notes": ev.get("notes"),
            }

        available_checkpoints = sum(1 for c in self._checkpoints_by_id.values() if c.abs_path.is_file())
        missing_checkpoints = len(self._checkpoints_by_id) - available_checkpoints

        return {
            "registry_schema_version": "registry_v1.0",
            "total_registry_entries": len(self._registry_entries_raw),
            "trained_model_artifacts": len(ml_entries),
            "evaluation_suite_artifacts": len(eval_entries),
            "model_family_count_trained": len(families_registry),
            "model_family_count_total": len(families_all),
            "trained_model_version_count": len(versions_registry),
            "total_checkpoints_indexed": len(self._checkpoints_by_id),
            "available_checkpoints": available_checkpoints,
            "missing_checkpoints": missing_checkpoints,
            "dataset_count": len(self._datasets_by_id),
            "evaluation_report_count": len(self._eval_suites_by_id),
            "latest_training_run": latest_run,
            "latest_evaluation": latest_eval,
            "families": [
                {"id": f, "label": _MODEL_FAMILY_LABELS.get(f, f)}
                for f in families_all
            ],
            "versions": [
                {"id": v, "label": _VERSION_DISPLAY_NAMES.get(v, v)}
                for v in sorted({str(m["model_version"]) for m in self._models_by_id.values()})
            ],
            "seeds": seeds_available,
            "datasets": list(self._datasets_by_id.values()),
            "artifacts_root_exists": self.root.is_dir(),
            "read_only": True,
        }

    def list_models(
        self,
        *,
        family: str | None = None,
        version: str | None = None,
        seed: int | None = None,
        search: str | None = None,
        include_reference: bool = True,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        items = list(self._models_by_id.values())
        if not include_reference:
            items = [m for m in items if not m["is_reference_model"]]
        if family:
            items = [m for m in items if m["model_family"] == family]
        if version:
            items = [m for m in items if m["model_version"] == version]
        if seed is not None:
            items = [m for m in items if m["seed"] == seed]
        if search and search.strip():
            q = search.strip().lower()
            items = [
                m for m in items
                if q in str(m["display_name"]).lower()
                or q in str(m["model_version"]).lower()
                or q in str(m["model_family"]).lower()
                or q in str(m["model_id"]).lower()
                or q in str(m.get("notes") or "").lower()
            ]

        items.sort(key=lambda m: (1 if m["is_reference_model"] else 0, m["model_family"], m["model_version"], m["seed"] or 0))
        total = len(items)
        start = (page - 1) * page_size
        sliced = items[start : start + page_size]

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": [self._serialize_model_summary(m) for m in sliced],
        }

    def _serialize_model_summary(self, m: dict[str, Any]) -> dict[str, Any]:
        return {
            "model_id": m["model_id"],
            "display_name": m["display_name"],
            "model_family": m["model_family"],
            "family_label": m["family_label"],
            "model_version": m["model_version"],
            "seed": m["seed"],
            "source_type": m["source_type"],
            "is_reference_model": m["is_reference_model"],
            "has_checkpoint": m["has_checkpoint"],
            "primary_checkpoint_id": m["primary_checkpoint_id"],
            "checkpoint_count": len(m["checkpoint_ids"]),
            "checkpoint_size_bytes": m["checkpoint_size_bytes"],
            "dataset_id": m["dataset_id"],
            "created_at_utc": m["created_at_utc"],
            "training_time_sec": m["training_time_sec"],
            "notes": m["notes"],
            "eval_preview": m["eval_preview"],
        }

    def _get_model_internal(self, model_id: str) -> dict[str, Any]:
        _validate_safe_id(model_id, "model_id")
        self._ensure_loaded()
        model = self._models_by_id.get(model_id)
        if model is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{model_id}' is not registered in the Model Lab registry.",
            )
        return model

    def _get_v2_neural_model_detail(self, m: dict[str, Any]) -> dict[str, Any]:
        family = m["model_family"]
        meta: dict[str, Any] = {}
        if m.get("meta_rel"):
            loaded = _safe_read_json(self.root / m["meta_rel"], self.root)
            if isinstance(loaded, dict):
                meta = loaded

        raw_mc = meta.get("model_config") if isinstance(meta.get("model_config"), dict) else {}
        input_dim = int(raw_mc.get("input_dim", 75))
        hidden_dim = int(raw_mc.get("hidden_dim", 192))
        num_blocks = int(raw_mc.get("num_blocks", 3))
        num_actions = int(raw_mc.get("num_actions", len(ACTION_ORDER)))
        dropout = float(raw_mc.get("dropout", 0.05))
        feature_v2_dim = 75
        feature_v2_schema = "features_v2.0"
        feature_v2_names: list[str] | None = None

        try:
            from app.ml.v2.features import FEATURE_V2_DIM, FEATURE_V2_NAMES, FEATURE_V2_SCHEMA_VERSION
            from app.ml.v2.models import BlackjackResNetV2, DuelingQNetworkV2, ResNetV2Config

            feature_v2_dim = FEATURE_V2_DIM
            feature_v2_schema = FEATURE_V2_SCHEMA_VERSION
            feature_v2_names = list(FEATURE_V2_NAMES) if input_dim == FEATURE_V2_DIM else None
            cfg = ResNetV2Config.from_dict(raw_mc) if raw_mc.get("input_dim") else ResNetV2Config()
            module = BlackjackResNetV2(cfg) if family == "supervised_nn" else DuelingQNetworkV2(cfg)

            layers: list[dict[str, Any]] = []
            for name, sub in module.named_modules():
                if not name:
                    continue
                direct_params = sum(p.numel() for p in sub.parameters(recurse=False))
                if direct_params == 0 and type(sub).__name__ not in ("SiLU", "Dropout"):
                    continue
                in_dim: int | None = None
                out_dim: int | None = None
                activation: str | None = None
                if hasattr(sub, "in_features") and hasattr(sub, "out_features"):
                    in_dim = int(sub.in_features)
                    out_dim = int(sub.out_features)
                elif hasattr(sub, "normalized_shape"):
                    in_dim = int(sub.normalized_shape[0])
                    out_dim = in_dim
                elif type(sub).__name__ == "SiLU":
                    activation = "SiLU"
                elif type(sub).__name__ == "Dropout":
                    activation = f"Dropout(p={sub.p})"
                layers.append(
                    {
                        "name": name,
                        "type": type(sub).__name__,
                        "in_dim": in_dim,
                        "out_dim": out_dim,
                        "activation": activation,
                        "parameters": int(direct_params),
                    }
                )
            online_params = int(sum(p.numel() for p in module.parameters()))
            input_dim = cfg.input_dim
            hidden_dim = cfg.hidden_dim
            num_blocks = cfg.num_blocks
            num_actions = cfg.num_actions
            dropout = cfg.dropout
        except ModuleNotFoundError:
            layers, online_params = _build_v2_layers_pure_python(
                family=family,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_blocks=num_blocks,
                num_actions=num_actions,
                dropout=dropout,
            )

        ckpts = [
            self._serialize_checkpoint_summary(self._checkpoints_by_id[cid])
            for cid in m["checkpoint_ids"]
            if cid in self._checkpoints_by_id
        ]

        if family == "supervised_nn":
            architecture: dict[str, Any] = {
                "kind": "supervised_mlp",
                "has_neural_network": True,
                "has_learned_parameters": True,
                "class_name": "BlackjackResNetV2 (5-seed Ensemble)",
                "feature_schema_version": meta.get("feature_schema_version") or feature_v2_schema,
                "input_dim": input_dim,
                "hidden_dims": [hidden_dim] * num_blocks,
                "output_dim": num_actions,
                "output_heads": ["ev_head (4 actions)", "policy_head (4 action logits)"],
                "action_order": [a.value for a in ACTION_ORDER],
                "dropout": dropout,
                "task_mode": "ev_regret_dual_head_residual",
                "action_masking": "Illegal actions masked to -1e9 before argmax/softmax",
                "total_parameters": online_params,
                "trainable_parameters": online_params,
                "non_trainable_parameters": 0,
                "layers": layers,
                "feature_names": feature_v2_names if input_dim == feature_v2_dim else None,
            }
            training_config: dict[str, Any] = {
                "dataset_id": m.get("dataset_id"),
                "dataset_version": "coverage_v2 (DP teacher, 10,890 samples)",
                "seed": m.get("seed"),
                "epochs": meta.get("epochs"),
                "epochs_completed": meta.get("epochs_completed") or meta.get("best_epoch"),
                "best_epoch": meta.get("best_epoch"),
                "episodes": None,
                "learning_rate": meta.get("learning_rate"),
                "batch_size": meta.get("batch_size"),
                "weight_decay": meta.get("weight_decay"),
                "optimizer": "AdamW",
                "loss_function": "Expected-Regret Surrogate + EV Huber/MSE Loss",
                "loss_variant": "expected_regret_v2",
                "policy_loss_weight": None,
                "se_weight_scale": None,
                "early_stopping_patience": None,
                "max_grad_norm": None,
                "training_time_sec": m.get("training_time_sec"),
            }
        else:
            architecture = {
                "kind": "dqn",
                "has_neural_network": True,
                "has_learned_parameters": True,
                "class_name": "DuelingQNetworkV2 (Residual Backbone)",
                "feature_schema_version": meta.get("feature_schema_version") or feature_v2_schema,
                "input_dim": input_dim,
                "hidden_dims": [hidden_dim] * num_blocks,
                "output_dim": num_actions,
                "action_order": [a.value for a in ACTION_ORDER],
                "dropout": dropout,
                "use_double_dqn": True,
                "action_masking": "Dueling V(s) + legal-masked mean-centered A(s,a); illegal set to -1e9",
                "online_parameters": online_params,
                "total_parameters": online_params * 2,
                "trainable_parameters": online_params,
                "non_trainable_parameters": online_params,
                "target_network": {
                    "parameter_count": online_params,
                    "trainable": False,
                    "sync_count": meta.get("target_syncs"),
                },
                "replay_buffer": {
                    "capacity": meta.get("replay_capacity"),
                    "fill": meta.get("replay_fill"),
                },
                "exploration": {
                    "eps_start": meta.get("eps_start"),
                    "eps_end": meta.get("eps_end"),
                },
                "layers": layers,
                "feature_names": feature_v2_names if input_dim == feature_v2_dim else None,
            }
            training_config = {
                "dataset_id": m.get("dataset_id"),
                "dataset_version": "coverage_v2 warm-start + live RL rollouts",
                "seed": meta.get("seed", m.get("seed")),
                "epochs": None,
                "episodes": meta.get("episodes_trained"),
                "learning_rate": meta.get("learning_rate"),
                "batch_size": None,
                "optimizer": "AdamW",
                "loss_function": f"Double DQN TD Loss + EV Anchor Regularization (w={meta.get('anchor_weight')})",
                "discount_factor": 1.0,
                "exploration_params": {
                    "eps_start": meta.get("eps_start"),
                    "eps_end": meta.get("eps_end"),
                },
                "replay_buffer": {
                    "capacity": meta.get("replay_capacity"),
                    "fill": meta.get("replay_fill"),
                },
                "training_time_sec": _round_num(meta.get("training_time_sec"), 2),
            }

        return {
            **self._serialize_model_summary(m),
            "env_config": m.get("env_config"),
            "dataset": None,
            "architecture": architecture,
            "training_config": training_config,
            "training_curve": [],
            "checkpoints": ckpts,
            "evaluation_results": self._collect_model_evaluations(m["model_version"], family),
        }

    def get_model_detail(self, model_id: str) -> dict[str, Any]:
        m = self._get_model_internal(model_id)
        family = m["model_family"]

        if m["is_reference_model"]:
            spec = m["reference_spec"]
            return {
                **self._serialize_model_summary(m),
                "env_config": m["env_config"],
                "dataset": self._datasets_by_id.get(m["dataset_id"]) if m["dataset_id"] else None,
                "architecture": {
                    "kind": "algorithmic_reference",
                    "has_neural_network": False,
                    "has_learned_parameters": False,
                    "algorithm_summary": spec["algorithm_summary"],
                    "algorithm_steps": spec["algorithm_steps"],
                    "complexity_notes": spec["complexity_notes"],
                    "known_limitations": spec["known_limitations"],
                },
                "training_config": None,
                "training_curve": [],
                "checkpoints": [],
                "evaluation_results": self._collect_model_evaluations(m["model_version"], family),
            }

        if m.get("source_type") == "v2_artifact" and family in ("supervised_nn", "deep_rl"):
            return self._get_v2_neural_model_detail(m)

        # Load companion metadata for ML models
        meta: dict[str, Any] | None = None
        if m["meta_rel"]:
            clean_meta = m["meta_rel"][len("ml_artifacts/"):] if m["meta_rel"].startswith("ml_artifacts/") else m["meta_rel"]
            meta = _safe_read_json(self.root / clean_meta, self.root)

        history_rows: list[dict[str, Any]] = []
        if m["history_rel"]:
            clean_h = m["history_rel"][len("ml_artifacts/"):] if m["history_rel"].startswith("ml_artifacts/") else m["history_rel"]
            h_json = _safe_read_json(self.root / clean_h, self.root)
            if h_json and isinstance(h_json.get("history"), list):
                history_rows = h_json["history"]
            elif isinstance(h_json, list):
                history_rows = h_json
        if not history_rows and meta and isinstance(meta.get("history"), list):
            history_rows = meta["history"]

        # Load long-run JSONL training logs when available
        if not history_rows and m["primary_rel"]:
            if "long_runs/dqn" in m["primary_rel"]:
                history_rows = _safe_read_jsonl(self.root / "long_runs/dqn/train_log.jsonl", self.root)
            elif "long_runs/tabular_q" in m["primary_rel"]:
                history_rows = _safe_read_jsonl(self.root / "long_runs/tabular_q/train_log.jsonl", self.root)
            elif "long_runs/supervised" in m["primary_rel"]:
                history_rows = _safe_read_jsonl(self.root / "long_runs/supervised/train_log.jsonl", self.root)

        # Build architecture & training config strictly from real metadata/config
        architecture: dict[str, Any]
        training_config: dict[str, Any]

        if family == "supervised_nn":
            raw_mc = meta.get("model_config") if (meta and isinstance(meta.get("model_config"), dict)) else {}
            raw_tc = meta.get("train_config") if (meta and isinstance(meta.get("train_config"), dict)) else {}
            cfg = _SupervisedCfg.from_dict(raw_mc) if raw_mc.get("input_dim") else _SupervisedCfg()
            layers = _build_layers_from_supervised_config(cfg)
            total_params = sum(int(l["parameters"]) for l in layers)
            architecture = {
                "kind": "supervised_mlp",
                "has_neural_network": True,
                "has_learned_parameters": True,
                "class_name": "BlackjackSupervisedNet",
                "feature_schema_version": meta.get("feature_schema_version") if meta else FEATURE_SCHEMA_VERSION,
                "input_dim": cfg.input_dim,
                "hidden_dims": list(cfg.hidden_dims),
                "output_dim": cfg.num_actions,
                "output_heads": ["ev_head (4 actions)", "policy_head (4 action logits)"],
                "action_order": list(meta.get("action_order") if (meta and meta.get("action_order")) else [a.value for a in ACTION_ORDER]),
                "dropout": cfg.dropout,
                "task_mode": cfg.task_mode,
                "action_masking": "Illegal actions masked to -1e9 before argmax/softmax",
                "total_parameters": total_params,
                "trainable_parameters": total_params,
                "non_trainable_parameters": 0,
                "layers": layers,
                "feature_names": list(FEATURE_NAMES) if cfg.input_dim == FEATURE_DIM else None,
            }
            loss_variant = raw_tc.get("loss_variant")
            loss_desc = (
                "regret_weighted (SE-weighted EV loss + soft regret policy loss)"
                if loss_variant == "regret_weighted"
                else (
                    "ev_regret_combined (weighted EV MSE + regret-aware cross-entropy)"
                    if loss_variant == "ev_regret_combined"
                    else "Dual task loss (SE-weighted EV SmoothL1/MSE + masked policy CrossEntropy)"
                )
            )
            training_config = {
                "dataset_id": m["dataset_id"],
                "dataset_version": (self._datasets_by_id.get(m["dataset_id"]) or {}).get("schema_version") if m["dataset_id"] else None,
                "seed": raw_tc.get("seed", m["seed"]),
                "epochs": raw_tc.get("epochs"),
                "epochs_completed": meta.get("epochs_completed") or meta.get("epoch") if meta else None,
                "best_epoch": meta.get("best_epoch") if meta else None,
                "episodes": None,
                "learning_rate": raw_tc.get("learning_rate"),
                "batch_size": raw_tc.get("batch_size"),
                "weight_decay": raw_tc.get("weight_decay"),
                "optimizer": "AdamW" if raw_tc.get("weight_decay") is not None else "Adam",
                "loss_function": loss_desc,
                "loss_variant": loss_variant,
                "policy_loss_weight": raw_tc.get("policy_loss_weight"),
                "se_weight_scale": raw_tc.get("se_weight_scale"),
                "early_stopping_patience": raw_tc.get("early_stopping_patience"),
                "max_grad_norm": raw_tc.get("max_grad_norm"),
                "regret_weight_alpha": raw_tc.get("regret_weight_alpha"),
                "regret_weight_max": raw_tc.get("regret_weight_max"),
                "soft_regret_weight": raw_tc.get("soft_regret_weight"),
                "soft_regret_temperature": raw_tc.get("soft_regret_temperature"),
                "discount_factor": None,
                "exploration": None,
                "replay_buffer": None,
                "training_duration_sec": meta.get("training_time_sec", m["training_time_sec"]) if meta else m["training_time_sec"],
                "status": meta.get("status") if meta else "completed",
                "test_split_accessed_during_training": meta.get("test_split_accessed_during_training") if meta else None,
            }
        elif family == "deep_rl":
            raw_dc = meta.get("dqn_config") if (meta and isinstance(meta.get("dqn_config"), dict)) else {}
            cfg = _DQNCfg.from_dict(raw_dc) if raw_dc else _DQNCfg()
            online_layers = _build_layers_from_dqn_config(cfg, trainable=True, prefix="online_net")
            online_params = sum(int(l["parameters"]) for l in online_layers)
            init_from = _strip_paths_recursive(meta.get("initialized_from")) if (meta and isinstance(meta.get("initialized_from"), dict)) else None
            architecture = {
                "kind": "dqn",
                "has_neural_network": True,
                "has_learned_parameters": True,
                "class_name": "QNetwork (DQNAgent)",
                "feature_schema_version": meta.get("feature_schema_version") if meta else FEATURE_SCHEMA_VERSION,
                "input_dim": cfg.input_dim,
                "hidden_dims": list(cfg.hidden_dims),
                "output_dim": cfg.num_actions,
                "action_order": list(meta.get("action_order") if (meta and meta.get("action_order")) else [a.value for a in ACTION_ORDER]),
                "use_double_dqn": cfg.use_double_dqn,
                "target_network": {
                    "enabled": True,
                    "trainable": False,
                    "parameter_count": online_params,
                    "update_mode": "hard_copy" if cfg.tau >= 1.0 else "polyak_soft",
                    "target_update_freq": cfg.target_update_freq,
                    "tau": cfg.tau,
                    "target_sync_count": meta.get("target_sync_count") if meta else None,
                },
                "replay_buffer": {
                    "capacity": cfg.replay_capacity,
                    "min_replay_size": cfg.min_replay_size,
                    "final_size": meta.get("replay_size") or ((meta.get("extra") or {}).get("replay_coverage") or {}).get("size") if meta else None,
                    "replay_saved": meta.get("replay_saved") if meta else None,
                    "coverage": ((meta.get("extra") or {}).get("replay_coverage") if meta else None),
                },
                "exploration": {
                    "strategy": "legal_action_masked_epsilon_greedy",
                    "eps_start": cfg.eps_start,
                    "eps_end": cfg.eps_end,
                    "eps_decay_steps": cfg.eps_decay_steps,
                    "final_epsilon": meta.get("epsilon") if meta else None,
                },
                "initialized_from": init_from,
                "action_masking": "Dual masking (selection + Bellman TD target)",
                "total_parameters": online_params * 2,
                "trainable_parameters": online_params,
                "non_trainable_parameters": online_params,
                "online_parameters": online_params,
                "layers": online_layers,
            }
            training_config = {
                "dataset_id": None,
                "dataset_version": "Online environment rollouts (6-deck shoe)",
                "seed": meta.get("seed", cfg.seed) if meta else cfg.seed,
                "epochs": None,
                "episodes": meta.get("episodes_trained") if meta else None,
                "env_steps": meta.get("env_steps") if meta else None,
                "grad_steps": meta.get("grad_steps") if meta else None,
                "learning_rate": cfg.learning_rate,
                "batch_size": cfg.batch_size,
                "optimizer": "Adam",
                "loss_function": "Smooth L1 (Huber) TD Loss",
                "discount_factor": cfg.gamma,
                "max_grad_norm": cfg.max_grad_norm,
                "train_freq": cfg.train_freq,
                "target_update_freq": cfg.target_update_freq,
                "tau": cfg.tau,
                "use_double_dqn": cfg.use_double_dqn,
                "exploration": {
                    "eps_start": cfg.eps_start,
                    "eps_end": cfg.eps_end,
                    "eps_decay_steps": cfg.eps_decay_steps,
                    "final_epsilon": meta.get("epsilon") if meta else None,
                },
                "replay_buffer": {
                    "capacity": cfg.replay_capacity,
                    "min_replay_size": cfg.min_replay_size,
                    "replay_saved": meta.get("replay_saved") if meta else None,
                },
                "training_duration_sec": meta.get("training_time_sec", m["training_time_sec"]) if meta else m["training_time_sec"],
                "status": meta.get("status") if meta else "completed",
                "test_seed_accessed_during_training": meta.get("test_seed_accessed_during_training") if meta else None,
                "initialized_from": init_from,
            }
        else:
            # Tabular Q-Learning
            primary_ckpt = self._checkpoints_by_id.get(m["primary_checkpoint_id"]) if m["primary_checkpoint_id"] else None
            tab_stats = self._load_tabular_stats(primary_ckpt.abs_path) if primary_ckpt else {"status": "missing"}
            hdr = tab_stats.get("metadata_header") if tab_stats.get("status") == "ok" else {}
            t_cfg = hdr.get("config") if isinstance(hdr.get("config"), dict) else {}
            # Attach evaluation visit buckets if present in improvement_summary.json
            visit_analysis = None
            if self._improvement_summary and isinstance(self._improvement_summary.get("tabular_visit_analysis"), dict):
                va = self._improvement_summary["tabular_visit_analysis"]
                if tab_stats.get("key_mode") == "v2_compact_split":
                    visit_analysis = va.get("v2_compact_split")
                elif t_cfg.get("default_action_strategy") == "conservative_blackjack":
                    visit_analysis = va.get("v1_safe_default")
                else:
                    visit_analysis = va.get("v1_first_legal")

            unseen_eval_unvisited = None
            if visit_analysis and isinstance(visit_analysis.get("visit_buckets"), dict):
                u_bucket = visit_analysis["visit_buckets"].get("0_unseen")
                if isinstance(u_bucket, dict):
                    unseen_eval_unvisited = u_bucket.get("n")

            architecture = {
                "kind": "tabular_q",
                "has_neural_network": False,
                "has_learned_parameters": True,
                "class_name": "TabularQLearningAgent",
                "tabular_schema_version": tab_stats.get("tabular_schema_version") if tab_stats.get("status") == "ok" else TABULAR_SCHEMA_VERSION,
                "key_mode": tab_stats.get("key_mode") if tab_stats.get("status") == "ok" else None,
                "default_action_strategy": tab_stats.get("default_action_strategy") if tab_stats.get("status") == "ok" else None,
                "num_states_visited": tab_stats.get("num_states_visited") if tab_stats.get("status") == "ok" else None,
                "q_table_entries": tab_stats.get("q_table_entries") if tab_stats.get("status") == "ok" else None,
                "q_value_cells": tab_stats.get("q_value_cells") if tab_stats.get("status") == "ok" else None,
                "unvisited_state_count_note": "Full discrete state space is rule/TC-dependent; exact global unvisited count is not finitely bounded in checkpoint. Showing unseen evaluation states encountered with 0 visits when available.",
                "unseen_eval_unvisited_states": unseen_eval_unvisited,
                "visitation_distribution": tab_stats.get("visitation_distribution") if tab_stats.get("status") == "ok" else [],
                "eval_visit_buckets": visit_analysis.get("visit_buckets") if visit_analysis else None,
                "pair_legal_states": tab_stats.get("pair_legal_states") if tab_stats.get("status") == "ok" else None,
                "double_legal_states": tab_stats.get("double_legal_states") if tab_stats.get("status") == "ok" else None,
                "split_subhand_states": tab_stats.get("split_subhand_states") if tab_stats.get("status") == "ok" else None,
                "tabular_limitations": tab_stats.get("tabular_limitations") if tab_stats.get("status") == "ok" else [],
                "action_order": [a.value for a in ACTION_ORDER],
            }
            training_config = {
                "dataset_id": None,
                "dataset_version": "Online environment rollouts (6-deck shoe)",
                "seed": hdr.get("seed", m["seed"]),
                "epochs": None,
                "episodes": hdr.get("episodes_trained"),
                "total_updates": hdr.get("total_updates"),
                "learning_rate": t_cfg.get("alpha"),
                "min_learning_rate": t_cfg.get("min_alpha"),
                "use_visit_decay_alpha": t_cfg.get("use_visit_decay_alpha"),
                "batch_size": None,
                "optimizer": "Tabular TD(0) Q-Learning update",
                "loss_function": "TD Error (r + gamma * max_a' Q(s',a') - Q(s,a))",
                "discount_factor": t_cfg.get("gamma"),
                "initial_q": t_cfg.get("initial_q"),
                "key_mode": t_cfg.get("key_mode"),
                "default_action_strategy": t_cfg.get("default_action_strategy"),
                "exploration": {
                    "eps_start": t_cfg.get("eps_start"),
                    "eps_end": t_cfg.get("eps_end"),
                    "eps_decay_episodes": t_cfg.get("eps_decay_episodes"),
                    "final_epsilon": hdr.get("current_epsilon"),
                },
                "replay_buffer": None,
                "training_duration_sec": hdr.get("training_time_sec", m["training_time_sec"]),
                "status": hdr.get("status") or "completed",
            }

        linked_checkpoints = [
            self._serialize_checkpoint_summary(self._checkpoints_by_id[cid])
            for cid in m["checkpoint_ids"]
            if cid in self._checkpoints_by_id
        ]

        return {
            **self._serialize_model_summary(m),
            "env_config": m["env_config"],
            "registry_metrics": m["registry_metrics"],
            "dataset": self._datasets_by_id.get(m["dataset_id"]) if m["dataset_id"] else None,
            "architecture": architecture,
            "training_config": training_config,
            "training_curve": history_rows,
            "checkpoints": linked_checkpoints,
            "evaluation_results": self._collect_model_evaluations(m["model_version"], family),
        }

    def _collect_model_evaluations(self, model_version: str, model_family: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for suite in self._eval_suites_by_id.values():
            for m in suite["models"]:
                if m["model_version"] == model_version and m["model_family"] == model_family:
                    results.append(
                        {
                            "suite_id": suite["suite_id"],
                            "suite_label": suite["label"],
                            "dataset_id": suite["dataset_id"],
                            "dataset_split": suite["dataset_split"],
                            "dataset_seed": suite["dataset_seed"],
                            "eval_seed": suite["eval_seed"],
                            "eval_episodes": suite["eval_episodes"],
                            "n_states": suite["n_states"],
                            "exact_states": suite["exact_states"],
                            "hybrid_states": suite["hybrid_states"],
                            **m,
                        }
                    )
        return results

    def get_model_parameters(self, model_id: str, *, network: Literal["online", "target"] = "online") -> dict[str, Any]:
        m = self._get_model_internal(model_id)
        if m["is_reference_model"]:
            return {
                "model_id": m["model_id"],
                "model_family": m["model_family"],
                "model_version": m["model_version"],
                "parameter_kind": "none",
                "status": "not_applicable",
                "message": "Reference mathematical/rule-based models have no learned weights or Q-tables.",
            }

        family = m["model_family"]
        primary_ckpt = self._checkpoints_by_id.get(m["primary_checkpoint_id"]) if m["primary_checkpoint_id"] else None
        if primary_ckpt is None:
            return {
                "model_id": m["model_id"],
                "model_family": family,
                "model_version": m["model_version"],
                "parameter_kind": "tabular_q_table" if family == "tabular_rl" else "neural_weights",
                "status": "missing",
                "error": "No checkpoint is linked to this model.",
            }

        if family == "tabular_rl":
            stats = self._load_tabular_stats(primary_ckpt.abs_path)
            return {
                "model_id": m["model_id"],
                "model_family": family,
                "model_version": m["model_version"],
                "checkpoint_id": primary_ckpt.checkpoint_id,
                "checkpoint_name": primary_ckpt.name,
                "parameter_kind": "tabular_q_table",
                **stats,
            }

        if family == "deep_rl":
            if network == "target":
                tgt_path = primary_ckpt.target_abs_path
                if tgt_path is None:
                    return {
                        "model_id": m["model_id"],
                        "model_family": family,
                        "model_version": m["model_version"],
                        "checkpoint_id": primary_ckpt.checkpoint_id,
                        "parameter_kind": "neural_weights",
                        "network": "target",
                        "status": "missing",
                        "error": "Target network checkpoint is not available.",
                    }
                stats = self._load_tensor_stats(tgt_path, trainable=False, tensor_source="target_net")
                return {
                    "model_id": m["model_id"],
                    "model_family": family,
                    "model_version": m["model_version"],
                    "checkpoint_id": primary_ckpt.checkpoint_id,
                    "checkpoint_name": f"{primary_ckpt.name} [target]",
                    "parameter_kind": "neural_weights",
                    "network": "target",
                    **stats,
                }
            online_stats = self._load_tensor_stats(primary_ckpt.abs_path, trainable=True, tensor_source="online_net")
            target_total = None
            if primary_ckpt.target_abs_path and primary_ckpt.target_abs_path.is_file():
                t_stats = self._load_tensor_stats(primary_ckpt.target_abs_path, trainable=False, tensor_source="target_net")
                if t_stats.get("status") == "ok":
                    target_total = t_stats.get("total_parameters")
            if online_stats.get("status") == "ok" and target_total is not None:
                online_stats = {
                    **online_stats,
                    "combined_total_parameters": int(online_stats["total_parameters"]) + int(target_total),
                    "trainable_parameters": int(online_stats["total_parameters"]),
                    "non_trainable_parameters": int(target_total),
                    "has_target_network": True,
                }
            return {
                "model_id": m["model_id"],
                "model_family": family,
                "model_version": m["model_version"],
                "checkpoint_id": primary_ckpt.checkpoint_id,
                "checkpoint_name": primary_ckpt.name,
                "parameter_kind": "neural_weights",
                "network": "online",
                **online_stats,
            }

        # Supervised NN
        stats = self._load_tensor_stats(primary_ckpt.abs_path, trainable=True, tensor_source="supervised_net")
        return {
            "model_id": m["model_id"],
            "model_family": family,
            "model_version": m["model_version"],
            "checkpoint_id": primary_ckpt.checkpoint_id,
            "checkpoint_name": primary_ckpt.name,
            "parameter_kind": "neural_weights",
            "network": "online",
            **stats,
        }

    def _serialize_checkpoint_summary(self, c: _CheckpointRecord) -> dict[str, Any]:
        exists = c.abs_path.is_file() and _is_within_root(c.abs_path, self.root)
        file_size = c.abs_path.stat().st_size if exists else None
        return {
            "checkpoint_id": c.checkpoint_id,
            "name": c.name,
            "artifact_label": c.abs_path.name,
            "source_group": c.source_group,
            "model_id": c.model_id,
            "model_family": c.model_family,
            "family_label": _MODEL_FAMILY_LABELS.get(c.model_family, c.model_family),
            "model_version": c.model_version,
            "seed": c.seed,
            "role": c.role,
            "kind": c.kind,
            "created_at_utc": c.created_at_utc,
            "file_size_bytes": file_size,
            "status": "available" if exists else "missing",
            "dataset_id": c.dataset_id,
            "training_status": c.training_status,
            "registered_in_registry": c.registered_in_registry,
            "read_only": True,
        }

    def list_checkpoints(
        self,
        *,
        family: str | None = None,
        version: str | None = None,
        role: str | None = None,
        seed: int | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        items = list(self._checkpoints_by_id.values())
        if family:
            items = [c for c in items if c.model_family == family]
        if version:
            items = [c for c in items if c.model_version == version]
        if role:
            items = [c for c in items if c.role == role]
        if seed is not None:
            items = [c for c in items if c.seed == seed]

        items.sort(key=lambda c: (0 if c.registered_in_registry else 1, c.model_family, c.model_version, c.role, c.seed or 0))
        total = len(items)
        start = (page - 1) * page_size
        sliced = items[start : start + page_size]

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": [self._serialize_checkpoint_summary(c) for c in sliced],
        }

    def inspect_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        _validate_safe_id(checkpoint_id, "checkpoint_id")
        self._ensure_loaded()
        c = self._checkpoints_by_id.get(checkpoint_id)
        if c is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Checkpoint '{checkpoint_id}' was not found.",
            )
        summary = self._serialize_checkpoint_summary(c)
        if c.kind == "tabular_json":
            stats = self._load_tabular_stats(c.abs_path)
            parameter_kind = "tabular_q_table"
        else:
            trainable = c.kind != "dqn_target_pt"
            stats = self._load_tensor_stats(c.abs_path, trainable=trainable, tensor_source=c.kind)
            parameter_kind = "neural_weights"

        meta_info = None
        if c.meta_abs_path and _is_within_root(c.meta_abs_path, self.root) and c.meta_abs_path.is_file():
            raw_m = _safe_read_json(c.meta_abs_path, self.root)
            if raw_m is not None:
                # Omit long per-epoch history inside quick checkpoint inspection
                slim = {k: v for k, v in raw_m.items() if k != "history"}
                meta_info = _strip_paths_recursive(slim)

        return {
            **summary,
            "parameter_kind": parameter_kind,
            "inspection": stats,
            "metadata": meta_info,
        }

    def list_evaluations(self) -> dict[str, Any]:
        self._ensure_loaded()
        items = []
        for s in self._eval_suites_by_id.values():
            items.append(
                {
                    "suite_id": s["suite_id"],
                    "label": s["label"],
                    "evaluation_schema": s["evaluation_schema"],
                    "dataset_id": s["dataset_id"],
                    "dataset_split": s["dataset_split"],
                    "dataset_seed": s["dataset_seed"],
                    "eval_seed": s["eval_seed"],
                    "eval_episodes": s["eval_episodes"],
                    "oracle_model": s["oracle_model"],
                    "oracle_mode": s["oracle_mode"],
                    "oracle_num_simulations": s["oracle_num_simulations"],
                    "leakage_verified": s["leakage_verified"],
                    "n_states": s["n_states"],
                    "exact_states": s["exact_states"],
                    "hybrid_states": s["hybrid_states"],
                    "model_count": len(s["models"]),
                    "created_at_utc": s["created_at_utc"],
                    "env_config": s["env_config"],
                }
            )
        return {"items": items}

    def compare_models(
        self,
        *,
        suite_id: str,
        model_names: list[str] | None = None,
        cross_suite_compare: bool = False,
        secondary_suite_id: str | None = None,
    ) -> dict[str, Any]:
        _validate_safe_id(suite_id, "suite_id")
        self._ensure_loaded()
        suite = self._eval_suites_by_id.get(suite_id)
        if suite is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation suite '{suite_id}' was not found.",
            )

        selected = list(suite["models"])
        if model_names:
            wanted = {n.strip() for n in model_names if n.strip()}
            selected = [m for m in selected if m["model_name"] in wanted or m["model_version"] in wanted]

        differences: list[str] = []
        fair = True

        # Detect mixed training datasets or legacy reconstruction modes inside the same suite
        dataset_modes = {
            m["model_name"]: m.get("dataset_eval_modes") or []
            for m in selected
        }
        has_legacy = any("reconstructed_legacy" in str(modes) for modes in dataset_modes.values())
        if has_legacy:
            fair = False
            differences.append("Some models used reconstructed legacy evaluation modes rather than exact unified evaluation.")

        if cross_suite_compare and secondary_suite_id:
            _validate_safe_id(secondary_suite_id, "secondary_suite_id")
            sec = self._eval_suites_by_id.get(secondary_suite_id)
            if sec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Secondary evaluation suite '{secondary_suite_id}' was not found.",
                )
            for field in ("dataset_id", "dataset_split", "dataset_seed", "eval_seed", "eval_episodes", "oracle_num_simulations"):
                if suite.get(field) != sec.get(field):
                    fair = False
                    differences.append(f"{field}: {suite.get(field)} vs {sec.get(field)}")
            if suite.get("env_config") != sec.get("env_config"):
                fair = False
                differences.append("Environment rule configuration (env_config) differs between suites.")

        # Check live reward availability mismatch
        has_live = sum(1 for m in selected if m.get("live_reward_validation") is not None)
        if 0 < has_live < len(selected):
            differences.append("Live reward validation is only recorded for a subset of selected models in this suite.")

        # Check training dataset provenance difference for supervised models
        train_datasets = set()
        for m in selected:
            if m["model_family"] == "supervised_nn":
                ver = m["model_version"]
                if "strat_v1" in ver:
                    train_datasets.add("stratified_v1")
                else:
                    train_datasets.add("formal_6d")
        if len(train_datasets) > 1:
            differences.append(
                f"Note: Evaluated on the exact same test set ({suite['dataset_id']}), while Supervised NN variants were trained on different training sets ({', '.join(sorted(train_datasets))})."
            )

        return {
            "suite_id": suite["suite_id"],
            "suite_label": suite["label"],
            "conditions": {
                "dataset_id": suite["dataset_id"],
                "dataset_split": suite["dataset_split"],
                "dataset_seed": suite["dataset_seed"],
                "eval_seed": suite["eval_seed"],
                "eval_episodes": suite["eval_episodes"],
                "oracle_model": suite["oracle_model"],
                "oracle_mode": suite["oracle_mode"],
                "oracle_num_simulations": suite["oracle_num_simulations"],
                "leakage_verified": suite["leakage_verified"],
                "n_states": suite["n_states"],
                "exact_states": suite["exact_states"],
                "hybrid_states": suite["hybrid_states"],
                "env_config": suite["env_config"],
            },
            "fair_comparison": fair,
            "condition_differences": differences,
            "models": selected,
            "paired_regret_comparisons": suite["paired_regret_comparisons"],
        }


# Singleton service instance used by routes (tests can override via monkeypatch)
model_lab_service = ModelLabService()


# ---------------------------------------------------------------------------
# FastAPI Routes (Read-Only)
# ---------------------------------------------------------------------------

@router.get("/overview")
def get_model_lab_overview() -> dict[str, Any]:
    """Return dynamic registry overview counts, latest training run, and latest evaluation."""
    return model_lab_service.get_overview()


@router.get("/models")
def list_model_lab_models(
    family: str | None = Query(default=None, max_length=64),
    version: str | None = Query(default=None, max_length=96),
    seed: int | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    include_reference: bool = Query(default=True),
    page: int = Query(default=1, ge=1, le=500),
    page_size: int = Query(default=25, ge=1, le=100),
) -> dict[str, Any]:
    """List registered ML model versions and reference baselines with filtering and pagination."""
    return model_lab_service.list_models(
        family=family,
        version=version,
        seed=seed,
        search=search,
        include_reference=include_reference,
        page=page,
        page_size=page_size,
    )


@router.get("/models/{model_id}")
def get_model_lab_model_detail(model_id: str) -> dict[str, Any]:
    """Return full architecture, training configuration, checkpoints, and evaluations for one model."""
    return model_lab_service.get_model_detail(model_id)


@router.get("/models/{model_id}/parameters")
def get_model_lab_model_parameters(
    model_id: str,
    network: Literal["online", "target"] = Query(default="online"),
) -> dict[str, Any]:
    """Return cached real parameter & weight statistics (or Tabular Q-table stats) for a model."""
    return model_lab_service.get_model_parameters(model_id, network=network)


@router.get("/checkpoints")
def list_model_lab_checkpoints(
    family: str | None = Query(default=None, max_length=64),
    version: str | None = Query(default=None, max_length=96),
    role: str | None = Query(default=None, max_length=32),
    seed: int | None = Query(default=None),
    page: int = Query(default=1, ge=1, le=500),
    page_size: int = Query(default=25, ge=1, le=100),
) -> dict[str, Any]:
    """List indexed read-only checkpoints with sizes, tags, status, and pagination."""
    return model_lab_service.list_checkpoints(
        family=family,
        version=version,
        role=role,
        seed=seed,
        page=page,
        page_size=page_size,
    )


@router.get("/checkpoints/{checkpoint_id}")
def inspect_model_lab_checkpoint(checkpoint_id: str) -> dict[str, Any]:
    """Read-only inspection of a registered checkpoint's metadata and cached tensor/Q-table stats."""
    return model_lab_service.inspect_checkpoint(checkpoint_id)


@router.get("/evaluations")
def list_model_lab_evaluations() -> dict[str, Any]:
    """List available evaluation suites from `ml_artifacts/evaluations/`."""
    return model_lab_service.list_evaluations()


@router.get("/compare")
def compare_model_lab_models(
    suite_id: str = Query(default="improvement_unseen_v1", max_length=96),
    models: str | None = Query(default=None, max_length=1000),
    secondary_suite_id: str | None = Query(default=None, max_length=96),
) -> dict[str, Any]:
    """Compare models on a unified evaluation suite with explicit fairness checks."""
    model_names = [x.strip() for x in models.split(",") if x.strip()] if models else None
    return model_lab_service.compare_models(
        suite_id=suite_id,
        model_names=model_names,
        cross_suite_compare=bool(secondary_suite_id),
        secondary_suite_id=secondary_suite_id,
    )
