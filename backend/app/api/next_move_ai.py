"""Read-only multi-model inference & Oracle comparison API for Next Move Advisor.

Security & correctness guarantees:
- Leaves the existing Blackjack Engine and Oracle (`analyze_decision_v1_1`) untouched.
- Strictly read-only over `ml_artifacts/`: never retrains, overwrites, or deletes checkpoints.
- Constructs a single viewer-isolated `PublicGameState` (dealer hole card strictly hidden)
  and single `EnvObservation`, verifies `assert_no_hidden_card_leak`, and feeds the exact
  same observation + legal action mask to every model.
- Caches loaded model instances in-memory keyed by artifact mtime/size (never reloads on
  every prediction).
- Isolates load/inference failures per model so Oracle and healthy models still respond.
- Never exposes OS filesystem paths in API responses.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.engine.cards import Card
from app.engine.dealer import CardView, PublicDealerView
from app.engine.enums import GamePhase, PlayerAction, Rank, Suit
from app.engine.game import GameConfig, PublicGameState, PublicHandView, PublicPlayerView
from app.engine.hand import Hand
from app.ml.observations import assert_no_hidden_card_leak, build_env_observation
from app.ml.types import ACTION_ORDER, ACTION_TO_INDEX
from app.research.decision_model import DecisionRules, analyze_decision_v1_1
from app.research.strategy import recommend_action

router = APIRouter(prefix="/api/next-move", tags=["next-move-ai"])

_REPO_ROOT = Path(__file__).resolve().parents[3]
_env_artifacts_root = os.getenv("ML_ARTIFACTS_ROOT", "").strip()
_ARTIFACTS_ROOT = Path(_env_artifacts_root) if _env_artifacts_root else (_REPO_ROOT / "ml_artifacts")
_EVAL_REPORT_REL = "evaluations/improvement_phase/unseen_eval_v1/regret_report.json"
_V2_EVAL_REPORT_REL = "v2/evaluations/unseen_v2/report.json"

_ACTION_MAP_SUIT = (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)


# ---------------------------------------------------------------------------
# Model catalog (allowlisted real trained checkpoints + rule baseline)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    family: str
    family_label: str
    model_version: str
    eval_model_name: str
    output_kind: Literal["oracle_ev", "predicted_ev", "q_value", "none"]
    output_label_en: str
    output_label_zh: str
    selection_note_en: str
    selection_note_zh: str
    artifact_rel: str | None = None
    metadata_rel: str | None = None
    checkpoint_name: str | None = None


_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="resnet_v2_ensemble",
        display_name="ResNetV2 Ensemble (5-seed)",
        family="supervised_nn",
        family_label="Supervised Neural Network (v2)",
        model_version="resnet_v2_ensemble_5seed",
        eval_model_name="ResNetV2 Ensemble (5-seed)",
        output_kind="predicted_ev",
        output_label_en="Ensemble Mean Predicted EV (75-dim features_v2.0, 5 Residual MLPs)",
        output_label_zh="5 模型集成平均預測 EV（75 維特徵，殘差網路）",
        selection_note_en="Best trained ML model on unseen_v2 (mean regret 0.00075, agreement 97.0%); beats Oracle v1.1 on pair hands (0.00196 vs 0.00351).",
        selection_note_zh="unseen_v2（n=920）最佳訓練模型（Mean Regret 0.00075、一致率 97.0%），對子牌型超越 Oracle v1.1（0.00196 vs 0.00351）。",
        artifact_rel="v2/supervised/resnet_v2/ensemble_manifest.json",
    ),
    ModelSpec(
        model_id="dueling_dqn_v2",
        display_name="Dueling Double DQN v2",
        family="deep_rl",
        family_label="Deep Q-Network (v2)",
        model_version="sup_init_dueling_double_dqn_v2",
        eval_model_name="Dueling Double DQN v2 (Sup-Init)",
        output_kind="q_value",
        output_label_en="Dueling Q-value (V(s) + centered A(s, a), warm-started RL)",
        output_label_zh="Dueling Q-value（V(s)+去均值優勢 A(s,a)，監督暖啟動 RL）",
        selection_note_en="17.7x lower regret than v1 DQN on unseen_v2 (0.00324 vs 0.05749, agreement 94.5%).",
        selection_note_zh="unseen_v2 Regret 較 v1 DQN 降低 17.7 倍（0.00324 vs 0.05749，一致率 94.5%）。",
        artifact_rel="v2/dqn/dueling_double_dqn_v2",
        checkpoint_name="dqn",
    ),
    ModelSpec(
        model_id="tabular_q_v3_dense",
        display_name="Tabular Q v3 Dense",
        family="tabular_rl",
        family_label="Tabular Q-Learning (v2)",
        model_version="tabular_q_v3_dense",
        eval_model_name="Tabular Q v3 Dense (180k ep)",
        output_kind="q_value",
        output_label_en="Table Q-value (180k pure RL episodes, 2,576 states)",
        output_label_zh="Q-table 離散估計（18 萬局純 RL 訓練，2,576 狀態）",
        selection_note_en="Denser compact-split Q-table trained with 180k pure RL episodes (coverage v3).",
        selection_note_zh="以 18 萬局純強化學習訓練的高覆蓋率 Compact-Split Q-table。",
        artifact_rel="v2/tabular_q/tabular_q_v3_dense_seed_2026.json",
    ),
    ModelSpec(
        model_id="sup_nn_best",
        display_name="Supervised NN (Regret-Weighted)",
        family="supervised_nn",
        family_label="Supervised Neural Network",
        model_version="sup_regret_weighted_strat_v1",
        eval_model_name="SupNN B: Regret-Weighted",
        output_kind="predicted_ev",
        output_label_en="Predicted EV (model estimate, not exact math EV)",
        output_label_zh="模型預測 EV（近似估計，非精確數學 EV）",
        selection_note_en="Highest unseen Oracle agreement (78.7%) among Supervised NN v1 variants with lower p95 regret than EV+Regret Combined.",
        selection_note_zh="Supervised NN v1 版本中 Unseen 評估集 Oracle 一致率最高（78.7%），且 p95 Regret 較 EV+Regret Combined 更低。",
        artifact_rel="improvements/supervised/regret_weighted/seed_2026/best.pt",
        metadata_rel="improvements/supervised/regret_weighted/seed_2026/best.meta.json",
    ),
    ModelSpec(
        model_id="dqn_best",
        display_name="DQN (Sup-Init + Double DQN)",
        family="deep_rl",
        family_label="Deep Q-Network",
        model_version="sup_init_double_dqn_v1.1",
        eval_model_name="DQN C: Sup-Init + Double DQN",
        output_kind="q_value",
        output_label_en="Action Q-value (RL return estimate, not directly comparable to EV)",
        output_label_zh="動作 Q-value（RL 回報估計，不可與精確 EV 直接等同比較）",
        selection_note_en="Best v1 DQN across evaluation suites (unseen mean regret 0.0545, agreement 71.3%).",
        selection_note_zh="v1 評估套件中表現最佳之 DQN（Unseen Mean Regret 0.0545、一致率 71.3%）。",
        artifact_rel="improvements/dqn/sup_init_double_dqn/seed_2026",
        checkpoint_name="dqn",
    ),
    ModelSpec(
        model_id="tabular_q_best",
        display_name="Tabular Q (v2 Compact Split)",
        family="tabular_rl",
        family_label="Tabular Q-Learning",
        model_version="tabular_q_v2_compact_split",
        eval_model_name="Tabular Q C: v2 Compact+Split",
        output_kind="q_value",
        output_label_en="Table Q-value (discrete state-action value, depends on visit count)",
        output_label_zh="Q-table 狀態動作值（離散查表估計，受狀態訪問次數影響）",
        selection_note_en="Best v1 Tabular Q on stratified/formal test sets and lowest unseen p95 regret (0.5301).",
        selection_note_zh="v1 Stratified / Formal 測試集最佳 Tabular Q，且 Unseen p95 Regret 最低（0.5301）。",
        artifact_rel="improvements/tabular_q/tabular_q_v2_seed_2026.json",
    ),
    ModelSpec(
        model_id="basic_strategy",
        display_name="Basic Strategy AI",
        family="rule_based",
        family_label="Rule-Based Baseline",
        model_version="basic_strategy_v1.0",
        eval_model_name="Basic Strategy AI",
        output_kind="none",
        output_label_en="No numeric EV/Q output (deterministic strategy table lookup)",
        output_label_zh="無數值 EV/Q 輸出（靜態基本策略規則查表）",
        selection_note_en="Rule-based reference baseline independent of remaining shoe composition.",
        selection_note_zh="不依賴剩餘牌靴組成之規則型基本策略基準。",
    ),
)

_EVAL_META_CACHE: dict[str, Any] = {}
_V2_EVAL_META_CACHE: dict[str, Any] = {}
_EVAL_CACHE_LOCK = threading.Lock()
_AGENT_CACHE: dict[str, tuple[tuple[int, int], Any]] = {}
_AGENT_CACHE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class NextMoveRulesRequest(BaseModel):
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = Field(default=1.5, gt=0.5, le=3.0)
    allow_double_after_split: bool = True
    allow_resplit: bool = False
    split_by_value: bool = True
    dealer_peek_for_blackjack: bool = True


class NextMoveCompareRequest(BaseModel):
    player_cards: list[Rank] = Field(min_length=2, max_length=21)
    dealer_upcard: Rank
    is_split_hand: bool = False
    num_decks: int = Field(default=6, ge=1, le=8)
    known_removed_cards: list[Rank] = Field(default_factory=list, max_length=416)
    rules: NextMoveRulesRequest = Field(default_factory=NextMoveRulesRequest)
    calculation_mode: Literal["auto", "exact", "hybrid", "monte_carlo"] = "auto"
    num_simulations: int = Field(default=6000, ge=500, le=50000)
    seed: int = 2026


# ---------------------------------------------------------------------------
# Helpers: path confinement, caching, benchmark metrics, public state builder
# ---------------------------------------------------------------------------

def _resolve_artifact_path(rel_path: str) -> Path:
    candidate = (_ARTIFACTS_ROOT / rel_path).resolve(strict=False)
    root = _ARTIFACTS_ROOT.resolve(strict=False)
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError("Artifact path violates confinement policy.")
    return candidate


def _file_signature(path: Path) -> tuple[int, int]:
    if path.is_dir():
        online = path / "dqn.online.pt"
        target = online if online.exists() else path
        st = target.stat()
        return (st.st_mtime_ns, st.st_size)
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


@dataclass
class _V2Decision:
    chosen_action: PlayerAction
    predicted_evs: dict[str, float]
    q_values: dict[str, float]
    latency_ms: float


def _normalize_pair_label_pure(pair_label: str | None, *, is_pair: bool, player_total: int, is_soft: bool) -> str:
    """Pure-Python mirror of `normalize_pair_label` (avoids eager torch import via `app.ml.rl`)."""
    if not is_pair:
        return "none"
    tok = (pair_label or "").strip().upper()
    if tok in ("10", "J", "Q", "K", "T"):
        return "10"
    if tok in ("A", "2", "3", "4", "5", "6", "7", "8", "9"):
        return tok
    if is_soft:
        return "A"
    pv = player_total // 2
    if 2 <= pv <= 9:
        return str(pv)
    return "10"


def _format_v2_compact_split_key_pure(
    *,
    player_total: int,
    is_soft: bool,
    can_double: bool,
    can_split: bool,
    is_split_hand: bool,
    pair_label: str,
    dealer_upcard: str,
    true_count: float,
) -> str:
    """Pure-Python mirror of `format_v2_compact_split_key`."""
    kind = "S" if is_soft else "H"
    d_flag = "D1" if can_double else "D0"
    p_flag = "P1" if can_split else "P0"
    sp_flag = "SP1" if is_split_hand else "SP0"
    up_tok = dealer_upcard.strip().upper()
    if up_tok in ("J", "Q", "K", "T"):
        up_tok = "10"
    tc3 = -1 if true_count <= -1.0 else (1 if true_count >= 1.0 else 0)
    return f"{kind}{player_total}|{d_flag}|{p_flag}|{sp_flag}|pair:{pair_label}|up:{up_tok}|tc3:{tc3:+d}"


class _ResNetV2EnsembleAgent:
    """Thin read-only inference adapter over `ResNetV2Ensemble` (5-seed, 75-dim)."""

    def __init__(self, manifest_path: Path) -> None:
        import numpy as np
        from app.ml.v2.features import encode_observation_v2
        from app.ml.v2.models import ResNetV2Ensemble

        self._np = np
        self._encode_observation_v2 = encode_observation_v2
        self.ensemble = ResNetV2Ensemble.from_manifest(manifest_path)

    def decide(self, obs: Any) -> _V2Decision:
        t0 = time.perf_counter()
        x = self._encode_observation_v2(obs).reshape(1, -1)
        m = self._np.asarray(
            [[1.0 if a in obs.legal_actions else 0.0 for a in ACTION_ORDER]],
            dtype=self._np.float32,
        )
        mean_ev, best_idx = self.ensemble.predict_ev_batch(x, m)
        chosen = ACTION_ORDER[int(best_idx[0])]
        legal_evs = {
            a.value: float(mean_ev[0, ACTION_TO_INDEX[a]])
            for a in obs.legal_actions
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _V2Decision(
            chosen_action=chosen,
            predicted_evs=legal_evs,
            q_values={},
            latency_ms=latency_ms,
        )


class _DuelingDQNV2Agent:
    """Thin read-only inference adapter over `DuelingQNetworkV2`."""

    def __init__(self, model_dir: Path) -> None:
        import numpy as np
        import torch
        from app.ml.v2.features import encode_observation_v2
        from app.ml.v2.models import DuelingQNetworkV2, ResNetV2Config, mask_scores

        self._np = np
        self._torch = torch
        self._encode_observation_v2 = encode_observation_v2
        self._mask_scores = mask_scores
        meta = json.loads((model_dir / "dqn.meta.json").read_text(encoding="utf-8"))
        cfg = ResNetV2Config.from_dict(meta["model_config"])
        self.model = DuelingQNetworkV2(cfg)
        state = torch.load(model_dir / "dqn.online.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.double_dqn = True

    def decide(self, obs: Any) -> _V2Decision:
        torch = self._torch
        np = self._np
        t0 = time.perf_counter()
        with torch.no_grad():
            x = torch.from_numpy(self._encode_observation_v2(obs).reshape(1, -1).astype(np.float32, copy=False))
            m = torch.tensor(
                [[1.0 if a in obs.legal_actions else 0.0 for a in ACTION_ORDER]],
                dtype=torch.float32,
            )
            q = self.model(x, m)
            masked = self._mask_scores(q, m)
            chosen = ACTION_ORDER[int(torch.argmax(masked, dim=-1).item())]
            q_np = q[0].numpy()
        legal_qs = {
            a.value: float(q_np[ACTION_TO_INDEX[a]])
            for a in obs.legal_actions
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _V2Decision(
            chosen_action=chosen,
            predicted_evs={},
            q_values=legal_qs,
            latency_ms=latency_ms,
        )


class _TabularQV3Agent:
    """Thin read-only inference adapter over v2-format `tabular_q_v3_dense` JSON."""

    def __init__(self, json_path: Path) -> None:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        self.q_table: dict[str, list[float]] = raw.get("q_table") or {}
        self.visit_counts: dict[str, list[int]] = raw.get("visit_counts") or {}
        self.key_mode: str = str(raw.get("key_mode") or "v2_compact_split")
        self.default_strategy: str = str(raw.get("default_action_strategy") or "conservative_blackjack")

    def encode_obs_key(self, obs: Any) -> str:
        pair_lbl = _normalize_pair_label_pure(
            obs.hand_cards[0].rank.value if (obs.is_pair and obs.hand_cards and obs.hand_cards[0].rank) else None,
            is_pair=obs.is_pair,
            player_total=obs.hand_total,
            is_soft=obs.hand_is_soft,
        )
        upcard_rank = obs.dealer_upcard.rank.value if (obs.dealer_upcard and obs.dealer_upcard.rank) else "10"
        return _format_v2_compact_split_key_pure(
            player_total=obs.hand_total,
            is_soft=obs.hand_is_soft,
            can_double=PlayerAction.DOUBLE_DOWN in obs.legal_actions,
            can_split=PlayerAction.SPLIT in obs.legal_actions,
            is_split_hand=obs.hand_is_split_hand,
            pair_label=pair_lbl,
            dealer_upcard=upcard_rank,
            true_count=float(obs.true_count),
        )

    def get_total_visits(self, key: str) -> int:
        vc = self.visit_counts.get(key)
        if isinstance(vc, list):
            return int(sum(int(v) for v in vc))
        if isinstance(vc, (int, float)):
            return int(vc)
        return 0

    def decide(self, obs: Any) -> _V2Decision:
        t0 = time.perf_counter()
        key = self.encode_obs_key(obs)
        qt = self.q_table.get(key)
        if qt is not None:
            chosen = max(obs.legal_actions, key=lambda a: float(qt[ACTION_TO_INDEX[a]]))
            legal_qs = {a.value: float(qt[ACTION_TO_INDEX[a]]) for a in obs.legal_actions}
        else:
            up_val = obs.dealer_upcard.rank.value if (obs.dealer_upcard and obs.dealer_upcard.rank) else "10"
            dealer_pts = 11 if up_val == "A" else (10 if up_val in ("10", "J", "Q", "K") else int(up_val))
            if not obs.hand_is_soft and obs.hand_total >= 17:
                chosen = PlayerAction.STAND
            elif not obs.hand_is_soft and obs.hand_total <= 11:
                chosen = PlayerAction.HIT
            elif not obs.hand_is_soft and obs.hand_total >= 13 and dealer_pts <= 6:
                chosen = PlayerAction.STAND
            else:
                chosen = PlayerAction.HIT
            if chosen not in obs.legal_actions:
                chosen = obs.legal_actions[0]
            legal_qs = {a.value: 0.0 for a in obs.legal_actions}
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _V2Decision(
            chosen_action=chosen,
            predicted_evs={},
            q_values=legal_qs,
            latency_ms=latency_ms,
        )


def _load_agent_cached(spec: ModelSpec) -> tuple[Any, bool]:
    """Load real model checkpoint with thread-safe mtime/size-keyed cache."""
    if spec.artifact_rel is None:
        return None, True

    abs_path = _resolve_artifact_path(spec.artifact_rel)
    if not abs_path.exists():
        raise FileNotFoundError(f"Checkpoint artifact for '{spec.model_id}' is missing.")

    sig = _file_signature(abs_path)
    with _AGENT_CACHE_LOCK:
        cached = _AGENT_CACHE.get(spec.model_id)
        if cached is not None and cached[0] == sig:
            return cached[1], True

    if spec.model_id == "resnet_v2_ensemble":
        try:
            agent: Any = _ResNetV2EnsembleAgent(abs_path)
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyTorch/NumPy runtime is not installed in this deployment.") from exc
    elif spec.model_id == "dueling_dqn_v2":
        try:
            agent = _DuelingDQNV2Agent(abs_path)
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyTorch/NumPy runtime is not installed in this deployment.") from exc
    elif spec.model_id == "tabular_q_v3_dense":
        agent = _TabularQV3Agent(abs_path)
    elif spec.family == "supervised_nn":
        try:
            from app.ml.supervised.agent import SupervisedNeuralAI
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyTorch runtime is not installed in this deployment.") from exc
        meta_path = _resolve_artifact_path(spec.metadata_rel) if spec.metadata_rel else None
        if meta_path is not None and not meta_path.exists():
            meta_path = None
        agent = SupervisedNeuralAI.from_checkpoint(
            abs_path,
            metadata_path=meta_path,
            name=spec.display_name,
        )
    elif spec.family == "deep_rl":
        try:
            from app.ml.rl.agents import load_dqn_ai
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyTorch runtime is not installed in this deployment.") from exc
        agent = load_dqn_ai(
            abs_path,
            checkpoint_name=spec.checkpoint_name or "dqn",
            name=spec.display_name,
        )
    elif spec.family == "tabular_rl":
        try:
            from app.ml.rl.agents import load_tabular_q_ai
            agent = load_tabular_q_ai(
                abs_path,
                name=spec.display_name,
            )
        except ModuleNotFoundError:
            agent = _TabularQV3Agent(abs_path)
    else:
        raise ValueError(f"Unsupported model family '{spec.family}'.")

    with _AGENT_CACHE_LOCK:
        _AGENT_CACHE[spec.model_id] = (sig, agent)
    return agent, False


def _load_benchmark_suite() -> dict[str, Any]:
    """Load real held-out evaluation report (`unseen_eval_v1`) once and cache by mtime/size."""
    report_path = _resolve_artifact_path(_EVAL_REPORT_REL)
    if not report_path.exists():
        return {"available": False, "models": {}}

    sig = _file_signature(report_path)
    with _EVAL_CACHE_LOCK:
        if _EVAL_META_CACHE.get("sig") == sig:
            return _EVAL_META_CACHE["data"]

    raw = json.loads(report_path.read_text(encoding="utf-8"))
    trace = raw.get("traceability") or {}
    split_summary = raw.get("dataset_split_summary") or {}
    ea_by_name = {
        str(item.get("model_name")): item
        for item in (raw.get("error_analysis") or [])
        if isinstance(item, dict)
    }

    models_map: dict[str, dict[str, Any]] = {}
    for m in raw.get("models") or []:
        name = str(m.get("model_name", ""))
        rs = m.get("regret_summary") or {}
        ea = ea_by_name.get(name) or {}
        raw_cats = ea.get("by_hand_category") or {}
        hand_categories: dict[str, dict[str, Any]] = {}
        for cat_key, cat_val in raw_cats.items():
            if not isinstance(cat_val, dict):
                continue
            hand_categories[str(cat_key)] = {
                "n_states": cat_val.get("n_states"),
                "oracle_agreement_rate": cat_val.get("oracle_agreement_rate"),
                "mean_regret": cat_val.get("mean_regret"),
                "median_regret": cat_val.get("median_regret"),
                "p95_regret": cat_val.get("p95_regret"),
                "high_regret_count": cat_val.get("high_regret_count"),
            }
        models_map[name] = {
            "oracle_agreement_rate": rs.get("oracle_agreement_rate"),
            "mean_regret": rs.get("mean_regret"),
            "median_regret": rs.get("median_regret"),
            "p95_regret": rs.get("p95_regret"),
            "ci_95_low_bootstrap": rs.get("ci_95_low_bootstrap"),
            "ci_95_high_bootstrap": rs.get("ci_95_high_bootstrap"),
            "ci_95_low_t": rs.get("ci_95_low_t"),
            "ci_95_high_t": rs.get("ci_95_high_t"),
            "n_states": rs.get("n_states"),
            "ev_mae": rs.get("ev_mae"),
            "ev_rmse": rs.get("ev_rmse"),
            "high_regret_rate": rs.get("high_regret_rate"),
            "hand_categories": hand_categories,
        }

    data = {
        "available": True,
        "suite_id": "improvement_unseen_v1",
        "dataset_id": trace.get("dataset_id") or "unseen_eval_v1",
        "dataset_split": trace.get("dataset_split") or "test",
        "dataset_seed": trace.get("dataset_seed"),
        "eval_seed": trace.get("eval_seed"),
        "n_states": split_summary.get("total_states") or trace.get("n_states") or 150,
        "exact_states": split_summary.get("exact_combinatorial"),
        "hybrid_states": split_summary.get("hybrid_or_mc"),
        "models": models_map,
    }
    with _EVAL_CACHE_LOCK:
        _EVAL_META_CACHE["sig"] = sig
        _EVAL_META_CACHE["data"] = data
    return data


def _load_v2_benchmark_suite() -> dict[str, Any]:
    """Load real high-precision evaluation report (`unseen_v2`, n=920) cached by mtime/size."""
    report_path = _resolve_artifact_path(_V2_EVAL_REPORT_REL)
    if not report_path.exists():
        return {"available": False, "models": {}}

    sig = _file_signature(report_path)
    with _EVAL_CACHE_LOCK:
        if _V2_EVAL_META_CACHE.get("sig") == sig:
            return _V2_EVAL_META_CACHE["data"]

    raw = json.loads(report_path.read_text(encoding="utf-8"))
    models_map: dict[str, dict[str, Any]] = {}
    for m in raw.get("models") or []:
        name = str(m.get("model_name", ""))
        ov = m.get("overall") or {}
        by_cat = m.get("by_category") or {}
        hand_categories: dict[str, dict[str, Any]] = {}
        for cat_key, cat_val in by_cat.items():
            if not isinstance(cat_val, dict):
                continue
            hand_categories[str(cat_key)] = {
                "n_states": cat_val.get("n"),
                "oracle_agreement_rate": cat_val.get("agreement_rate"),
                "mean_regret": cat_val.get("mean_regret"),
                "median_regret": cat_val.get("median_regret"),
                "p95_regret": cat_val.get("p95_regret"),
                "high_regret_count": None,
            }
        models_map[name] = {
            "oracle_agreement_rate": ov.get("agreement_rate"),
            "mean_regret": ov.get("mean_regret"),
            "median_regret": ov.get("median_regret"),
            "p95_regret": ov.get("p95_regret"),
            "ci_95_low_bootstrap": ov.get("ci_95_low"),
            "ci_95_high_bootstrap": ov.get("ci_95_high"),
            "ci_95_low_t": None,
            "ci_95_high_t": None,
            "n_states": ov.get("n"),
            "ev_mae": ov.get("ev_mae"),
            "ev_rmse": ov.get("ev_rmse"),
            "high_regret_rate": ov.get("high_regret_rate"),
            "hand_categories": hand_categories,
            "suite_id": "unseen_v2",
        }

    data = {
        "available": True,
        "suite_id": "unseen_v2",
        "dataset_id": raw.get("benchmark") or "unseen_v2",
        "dataset_split": "unseen_high_precision",
        "dataset_seed": None,
        "eval_seed": None,
        "n_states": raw.get("n_evaluated") or 920,
        "exact_states": raw.get("n_exact"),
        "hybrid_states": raw.get("n_hybrid_mc"),
        "models": models_map,
    }
    with _EVAL_CACHE_LOCK:
        _V2_EVAL_META_CACHE["sig"] = sig
        _V2_EVAL_META_CACHE["data"] = data
    return data


def _validate_card_counts(payload: NextMoveCompareRequest) -> None:
    if payload.num_decks not in (1, 2, 4, 6, 8):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="num_decks must be one of 1, 2, 4, 6, or 8.",
        )
    counts: dict[Rank, int] = {}
    for r in payload.player_cards:
        counts[r] = counts.get(r, 0) + 1
    counts[payload.dealer_upcard] = counts.get(payload.dealer_upcard, 0) + 1
    for r in payload.known_removed_cards:
        counts[r] = counts.get(r, 0) + 1

    max_per_rank = 4 * payload.num_decks
    for r, count in counts.items():
        if count > max_per_rank:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Rank '{r.value}' appears {count} times, exceeding {max_per_rank} in a {payload.num_decks}-deck shoe.",
            )


def _classify_hand_category(
    player_total: int,
    is_soft: bool,
    is_pair: bool,
    is_split_hand: bool,
) -> str:
    if is_split_hand:
        return "split_subhand"
    if is_pair:
        return "pair"
    if is_soft:
        return "soft"
    if player_total <= 11:
        return "hard_4_11"
    if player_total <= 16:
        return "hard_12_16"
    return "hard_17_21"


def _build_shared_public_observation(
    payload: NextMoveCompareRequest,
    config: GameConfig,
) -> tuple[PublicGameState, Any, Hand, Card]:
    """Build ONE strictly masked PublicGameState & EnvObservation shared by every model."""
    player_card_objs = [
        Card(rank=r, suit=_ACTION_MAP_SUIT[i % 4])
        for i, r in enumerate(payload.player_cards)
    ]
    upcard_obj = Card(rank=payload.dealer_upcard, suit=Suit.SPADES)
    removed_card_objs = [
        Card(rank=r, suit=_ACTION_MAP_SUIT[(i + 1) % 4])
        for i, r in enumerate(payload.known_removed_cards)
    ]

    hand = Hand(
        player_card_objs,
        bet=1.0,
        is_split_hand=payload.is_split_hand,
        is_split_aces=False,
    )
    total, is_soft = hand.evaluate()
    is_natural_bj = hand.is_natural_blackjack
    is_bust = hand.is_bust

    # Public dealer view: hole card is ALWAYS masked (hidden=True, rank=None, suit=None)
    public_dealer = PublicDealerView(
        cards=(CardView.visible(upcard_obj), CardView.face_down()),
        hole_card_revealed=False,
        visible_total=Hand([upcard_obj]).total,
        total=None,
        is_soft=None,
        is_natural_blackjack=None,
        is_bust=False,
    )
    public_hand = PublicHandView(
        cards=tuple(CardView.visible(c) for c in player_card_objs),
        bet=1.0,
        total=total,
        is_soft=is_soft,
        is_bust=is_bust,
        is_natural_blackjack=is_natural_bj,
        is_split_hand=payload.is_split_hand,
        is_split_aces=False,
        is_doubled=False,
        is_stood=False,
        settlement=None,
    )
    public_player = PublicPlayerView(
        player_id="advisor_player",
        hands=(public_hand,),
    )

    total_shoe_cards = 52 * payload.num_decks
    visible_count = len(player_card_objs) + 1 + len(removed_card_objs)
    deck_remaining = max(0, total_shoe_cards - visible_count)

    # Running count strictly from public visible cards (never includes hidden hole card)
    rc = 0
    for c in (*player_card_objs, upcard_obj, *removed_card_objs):
        if c.rank in (Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE, Rank.SIX):
            rc += 1
        elif c.rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING, Rank.ACE):
            rc -= 1
    decks_rem = max(0.25, deck_remaining / 52.0)
    tc = rc / decks_rem

    public_state = PublicGameState(
        phase=GamePhase.SETTLED if is_bust else GamePhase.PLAYER_TURN,
        deal_mode=config.deal_mode,
        viewer_id="advisor_player",
        num_decks=payload.num_decks,
        dealer=public_dealer,
        players=(public_player,),
        active_player_id=None if is_bust else "advisor_player",
        active_hand_index=None if is_bust else 0,
        deck_remaining=deck_remaining,
        running_count=rc,
        true_count=round(tc, 4),
    )

    obs = build_env_observation(
        public_state,
        player_id="advisor_player",
        config=config,
        initial_bet=1.0,
        round_number=1,
        step_count=0,
        visible_history_cards=removed_card_objs,
    )
    assert_no_hidden_card_leak(obs, public_state)
    return public_state, obs, hand, upcard_obj


def _build_model_benchmark(
    spec: ModelSpec,
    bench_suite: dict[str, Any],
    v2_bench_suite: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if v2_bench_suite and v2_bench_suite.get("available"):
        v2_entry = v2_bench_suite.get("models", {}).get(spec.eval_model_name)
        if v2_entry:
            return v2_entry
    if not bench_suite.get("available"):
        return None
    entry = bench_suite.get("models", {}).get(spec.eval_model_name)
    if not entry:
        return None
    return entry


def _serialize_model_catalog() -> list[dict[str, Any]]:
    bench_suite = _load_benchmark_suite()
    v2_bench_suite = _load_v2_benchmark_suite()
    items: list[dict[str, Any]] = []
    for spec in _MODEL_SPECS:
        available = True
        load_error: str | None = None
        if spec.artifact_rel is not None:
            try:
                _load_agent_cached(spec)
            except Exception as exc:
                available = False
                load_error = f"Checkpoint unavailable ({type(exc).__name__})."
        items.append(
            {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "family_label": spec.family_label,
                "model_version": spec.model_version,
                "output_kind": spec.output_kind,
                "output_label_en": spec.output_label_en,
                "output_label_zh": spec.output_label_zh,
                "selection_note_en": spec.selection_note_en,
                "selection_note_zh": spec.selection_note_zh,
                "available": available,
                "load_error": load_error,
                "benchmark": _build_model_benchmark(spec, bench_suite, v2_bench_suite),
            }
        )
    return items


# ---------------------------------------------------------------------------
# FastAPI Routes
# ---------------------------------------------------------------------------

@router.get("/models")
def list_next_move_models() -> dict[str, Any]:
    """Return metadata, availability, and held-out benchmark stats for integrated AI models."""
    bench_suite = _load_benchmark_suite()
    v2_bench_suite = _load_v2_benchmark_suite()
    return {
        "models": _serialize_model_catalog(),
        "benchmark_suite": {
            "available": bench_suite.get("available", False),
            "suite_id": bench_suite.get("suite_id"),
            "dataset_id": bench_suite.get("dataset_id"),
            "dataset_split": bench_suite.get("dataset_split"),
            "dataset_seed": bench_suite.get("dataset_seed"),
            "eval_seed": bench_suite.get("eval_seed"),
            "n_states": bench_suite.get("n_states"),
            "exact_states": bench_suite.get("exact_states"),
            "hybrid_states": bench_suite.get("hybrid_states"),
        },
        "v2_benchmark_suite": {
            "available": v2_bench_suite.get("available", False),
            "suite_id": v2_bench_suite.get("suite_id"),
            "dataset_id": v2_bench_suite.get("dataset_id"),
            "dataset_split": v2_bench_suite.get("dataset_split"),
            "n_states": v2_bench_suite.get("n_states"),
            "exact_states": v2_bench_suite.get("exact_states"),
            "hybrid_states": v2_bench_suite.get("hybrid_states"),
        },
    }


@router.post("/compare")
def compare_next_move_models(payload: NextMoveCompareRequest) -> dict[str, Any]:
    """Run Oracle and all real trained AI models synchronously on identical public state."""
    _validate_card_counts(payload)

    rules = DecisionRules(
        stand_on_soft_17=payload.rules.stand_on_soft_17,
        blackjack_payout_ratio=payload.rules.blackjack_payout_ratio,
        allow_double_after_split=payload.rules.allow_double_after_split,
        allow_resplit=payload.rules.allow_resplit,
        split_by_value=payload.rules.split_by_value,
        dealer_peek_for_blackjack=payload.rules.dealer_peek_for_blackjack,
    )
    game_config = GameConfig(
        stand_on_soft_17=payload.rules.stand_on_soft_17,
        blackjack_payout_ratio=payload.rules.blackjack_payout_ratio,
        allow_double_after_split=payload.rules.allow_double_after_split,
        allow_resplit=payload.rules.allow_resplit,
        split_by_value=payload.rules.split_by_value,
        dealer_peek_for_blackjack=payload.rules.dealer_peek_for_blackjack,
    )

    # 1. Build ONE strictly masked public state & observation for all models
    public_state, obs, hand, upcard_obj = _build_shared_public_observation(payload, game_config)
    legal_action_values = [a.value for a in obs.legal_actions]
    hand_category = _classify_hand_category(
        obs.hand_total,
        obs.hand_is_soft,
        obs.is_pair,
        payload.is_split_hand,
    )

    # 2. Run EXISTING untouched Oracle (`analyze_decision_v1_1`)
    oracle_t0 = time.perf_counter()
    try:
        oracle_raw = analyze_decision_v1_1(
            player_cards=payload.player_cards,
            dealer_upcard=payload.dealer_upcard,
            num_decks=payload.num_decks,
            known_removed_cards=payload.known_removed_cards,
            rules=rules,
            calculation_mode=payload.calculation_mode,
            num_simulations=payload.num_simulations,
            seed=payload.seed,
        ).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    oracle_latency_ms = round((time.perf_counter() - oracle_t0) * 1000.0, 4)

    # Effective Oracle action obeying the exact same split-hand legality mask
    effective_oracle_evals = list(oracle_raw.get("action_evaluations") or [])
    if payload.is_split_hand:
        effective_oracle_evals = [
            ev
            for ev in effective_oracle_evals
            if ev.get("action") != "split"
            and not (ev.get("action") == "double_down" and not payload.rules.allow_double_after_split)
        ]
    effective_oracle_evals.sort(key=lambda r: float(r.get("ev_per_unit", -999.0)), reverse=True)
    oracle_action: str | None = (
        None
        if obs.hand_is_bust
        else (effective_oracle_evals[0]["action"] if effective_oracle_evals else oracle_raw.get("recommended_action"))
    )
    oracle_action_evs = {
        str(ev["action"]): round(float(ev["ev_per_unit"]), 6)
        for ev in effective_oracle_evals
        if ev.get("action") in legal_action_values
    }

    bench_suite = _load_benchmark_suite()
    v2_bench_suite = _load_v2_benchmark_suite()

    # 3. Run every integrated real model on the EXACT same public observation
    predictions: list[dict[str, Any]] = []
    for spec in _MODEL_SPECS:
        benchmark = _build_model_benchmark(spec, bench_suite, v2_bench_suite)

        if obs.hand_is_bust or not obs.legal_actions:
            predictions.append(
                {
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "family": spec.family,
                    "family_label": spec.family_label,
                    "model_version": spec.model_version,
                    "status": "no_legal_action",
                    "error": None,
                    "predicted_action": None,
                    "legal_actions": [],
                    "agrees_with_oracle": None,
                    "output_kind": spec.output_kind,
                    "output_label_en": spec.output_label_en,
                    "output_label_zh": spec.output_label_zh,
                    "action_outputs": {},
                    "latency_ms": 0.0,
                    "cached": True,
                    "selection_note_en": spec.selection_note_en,
                    "selection_note_zh": spec.selection_note_zh,
                    "state_meta": None,
                    "benchmark": benchmark,
                }
            )
            continue

        try:
            if spec.family == "rule_based":
                t0 = time.perf_counter()
                advice = recommend_action(
                    hand,
                    upcard_obj,
                    stand_on_soft_17=game_config.stand_on_soft_17,
                    allow_double_after_split=game_config.allow_double_after_split,
                    allow_resplit=game_config.allow_resplit,
                    split_by_value=game_config.split_by_value,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                chosen = advice.recommended_action.value
                # Sanity check legality invariant
                if chosen not in legal_action_values:
                    raise RuntimeError("Rule baseline chose an illegal action.")
                predictions.append(
                    {
                        "model_id": spec.model_id,
                        "display_name": spec.display_name,
                        "family": spec.family,
                        "family_label": spec.family_label,
                        "model_version": spec.model_version,
                        "status": "ok",
                        "error": None,
                        "predicted_action": chosen,
                        "legal_actions": legal_action_values,
                        "agrees_with_oracle": (chosen == oracle_action) if oracle_action else None,
                        "output_kind": spec.output_kind,
                        "output_label_en": spec.output_label_en,
                        "output_label_zh": spec.output_label_zh,
                        "action_outputs": {},
                        "latency_ms": latency_ms,
                        "cached": True,
                        "selection_note_en": spec.selection_note_en,
                        "selection_note_zh": spec.selection_note_zh,
                        "state_meta": {
                            "ideal_action": advice.ideal_action.value,
                            "fallback_applied": advice.ideal_action != advice.recommended_action,
                        },
                        "benchmark": benchmark,
                    }
                )
                continue

            agent, cached = _load_agent_cached(spec)
            decision = agent.decide(obs)
            chosen = decision.chosen_action.value
            if chosen not in legal_action_values:
                raise RuntimeError("Model selected an illegal action outside the public action mask.")

            action_outputs: dict[str, float] = {}
            state_meta: dict[str, Any] | None = None
            if spec.family == "supervised_nn":
                action_outputs = {k: round(float(v), 6) for k, v in decision.predicted_evs.items()}
            elif spec.family == "deep_rl":
                action_outputs = {k: round(float(v), 6) for k, v in decision.q_values.items()}
                is_double = (
                    bool(agent.double_dqn)
                    if hasattr(agent, "double_dqn")
                    else bool(agent.config.use_double_dqn)
                )
                state_meta = {"double_dqn": is_double}
            elif spec.family == "tabular_rl":
                action_outputs = {k: round(float(v), 6) for k, v in decision.q_values.items()}
                state_key = agent.encode_obs_key(obs)
                visits = int(agent.get_total_visits(state_key))
                key_mode = agent.key_mode if hasattr(agent, "key_mode") else agent.config.key_mode
                default_pol = (
                    agent.default_strategy
                    if hasattr(agent, "default_strategy")
                    else agent.config.default_action_strategy
                )
                state_meta = {
                    "key_mode": key_mode,
                    "state_visited": state_key in agent.q_table,
                    "visit_count": visits,
                    "default_policy": default_pol,
                }

            predictions.append(
                {
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "family": spec.family,
                    "family_label": spec.family_label,
                    "model_version": spec.model_version,
                    "status": "ok",
                    "error": None,
                    "predicted_action": chosen,
                    "legal_actions": legal_action_values,
                    "agrees_with_oracle": (chosen == oracle_action) if oracle_action else None,
                    "output_kind": spec.output_kind,
                    "output_label_en": spec.output_label_en,
                    "output_label_zh": spec.output_label_zh,
                    "action_outputs": action_outputs,
                    "latency_ms": round(float(decision.latency_ms), 4),
                    "cached": cached,
                    "selection_note_en": spec.selection_note_en,
                    "selection_note_zh": spec.selection_note_zh,
                    "state_meta": state_meta,
                    "benchmark": benchmark,
                }
            )
        except FileNotFoundError:
            predictions.append(
                {
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "family": spec.family,
                    "family_label": spec.family_label,
                    "model_version": spec.model_version,
                    "status": "unavailable",
                    "error": "Checkpoint file is missing or unavailable.",
                    "predicted_action": None,
                    "legal_actions": legal_action_values,
                    "agrees_with_oracle": None,
                    "output_kind": spec.output_kind,
                    "output_label_en": spec.output_label_en,
                    "output_label_zh": spec.output_label_zh,
                    "action_outputs": {},
                    "latency_ms": None,
                    "cached": False,
                    "selection_note_en": spec.selection_note_en,
                    "selection_note_zh": spec.selection_note_zh,
                    "state_meta": None,
                    "benchmark": benchmark,
                }
            )
        except Exception as exc:
            err_msg = (
                str(exc)
                if isinstance(exc, RuntimeError) and "not installed" in str(exc)
                else f"Model inference failed ({type(exc).__name__})."
            )
            predictions.append(
                {
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "family": spec.family,
                    "family_label": spec.family_label,
                    "model_version": spec.model_version,
                    "status": "error",
                    "error": err_msg,
                    "predicted_action": None,
                    "legal_actions": legal_action_values,
                    "agrees_with_oracle": None,
                    "output_kind": spec.output_kind,
                    "output_label_en": spec.output_label_en,
                    "output_label_zh": spec.output_label_zh,
                    "action_outputs": {},
                    "latency_ms": None,
                    "cached": False,
                    "selection_note_en": spec.selection_note_en,
                    "selection_note_zh": spec.selection_note_zh,
                    "state_meta": None,
                    "benchmark": benchmark,
                }
            )

    return {
        "shared_public_state": {
            "player_cards": [r.value for r in payload.player_cards],
            "dealer_upcard": payload.dealer_upcard.value,
            "dealer_hole_card_hidden": not public_state.dealer.hole_card_revealed,
            "player_total": obs.hand_total,
            "is_soft": obs.hand_is_soft,
            "is_pair": obs.is_pair,
            "is_bust": obs.hand_is_bust,
            "is_split_hand": payload.is_split_hand,
            "hand_category": hand_category,
            "legal_actions": legal_action_values,
            "num_decks": payload.num_decks,
            "running_count": public_state.running_count,
            "true_count": public_state.true_count,
            "stand_on_soft_17": payload.rules.stand_on_soft_17,
            "allow_double_after_split": payload.rules.allow_double_after_split,
            "dealer_peek_for_blackjack": payload.rules.dealer_peek_for_blackjack,
        },
        "oracle": {
            "model_id": "oracle_v1_1",
            "display_name": "Blackjack 1.1 Oracle",
            "model_version": oracle_raw.get("calculation_method") or "auto",
            "calculation_method": oracle_raw.get("calculation_method"),
            "recommended_action": oracle_action,
            "action_evs": oracle_action_evs,
            "latency_ms": oracle_latency_ms,
            "legal_actions": legal_action_values,
            "raw_analysis": oracle_raw,
        },
        "models": predictions,
        "benchmark_suite": {
            "available": bench_suite.get("available", False),
            "suite_id": bench_suite.get("suite_id"),
            "dataset_id": bench_suite.get("dataset_id"),
            "dataset_split": bench_suite.get("dataset_split"),
            "dataset_seed": bench_suite.get("dataset_seed"),
            "eval_seed": bench_suite.get("eval_seed"),
            "n_states": bench_suite.get("n_states"),
            "exact_states": bench_suite.get("exact_states"),
            "hybrid_states": bench_suite.get("hybrid_states"),
        },
        "v2_benchmark_suite": {
            "available": v2_bench_suite.get("available", False),
            "suite_id": v2_bench_suite.get("suite_id"),
            "dataset_id": v2_bench_suite.get("dataset_id"),
            "dataset_split": v2_bench_suite.get("dataset_split"),
            "n_states": v2_bench_suite.get("n_states"),
            "exact_states": v2_bench_suite.get("exact_states"),
            "hybrid_states": v2_bench_suite.get("hybrid_states"),
        },
    }
