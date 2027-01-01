"""Tabular Q-Learning baseline for Blackjack Lab (explicitly separate from DQN).

Uses the discrete, lossy `TabularStateKey` from `StateEncoder` and a dictionary Q-table
mapping `state_key -> [Q_hit, Q_stand, Q_double, Q_split]`.

Purpose:
- Validate environment transitions, action masking, and reward conservation on a
  simple, interpretable RL algorithm before scaling to neural function approximation (DQN).

Limitations (always persisted in checkpoints):
- `TabularStateKey` collapses remaining deck composition into a coarse Hi-Lo True Count
  bucket and is NOT strictly Markov for finite-deck Blackjack.
- Rule configuration is external to the key; maintain separate Q-tables per rule set.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Literal

from app.engine.enums import PlayerAction
from app.ml.rl.types import MODEL_FAMILY_TABULAR_RL, RLDecision
from app.ml.state_encoder import (
    TABULAR_SCHEMA_VERSION,
    TABULAR_STATE_LIMITATIONS,
    StateEncoder,
)
from app.ml.types import (
    ACTION_ORDER,
    ACTION_TO_INDEX,
    INDEX_TO_ACTION,
    NUM_ACTIONS,
    EnvConfig,
    EnvObservation,
)

TABULAR_Q_CHECKPOINT_VERSION: str = "tab_q_v1.0"
TabularDefaultStrategy = Literal["first_legal", "conservative_blackjack"]
TabularKeyMode = Literal["v1_tc9", "v2_compact_split"]


def bucket_true_count_compact(true_count: float) -> int:
    """Compact 3-bucket True Count representation (`-1`, `0`, `+1`) to reduce state sparsity."""
    if true_count <= -1.0:
        return -1
    if true_count >= 1.0:
        return 1
    return 0


def normalize_pair_label(pair_label: str | None, *, is_pair: bool, player_total: int, is_soft: bool) -> str:
    """Normalize pair rank labels so 10/J/Q/K pairs share a single `'10'` bucket."""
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


def format_v2_compact_split_key(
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
    """Build compact Tabular key separating split subhands and collapsing TC to 3 buckets."""
    kind = "S" if is_soft else "H"
    d_flag = "D1" if can_double else "D0"
    p_flag = "P1" if can_split else "P0"
    sp_flag = "SP1" if is_split_hand else "SP0"
    up_tok = dealer_upcard.strip().upper()
    if up_tok in ("J", "Q", "K", "T"):
        up_tok = "10"
    tc3 = bucket_true_count_compact(true_count)
    return f"{kind}{player_total}|{d_flag}|{p_flag}|{sp_flag}|pair:{pair_label}|up:{up_tok}|tc3:{tc3:+d}"


@dataclass(frozen=True, slots=True)
class TabularQConfig:
    """Hyperparameters for Tabular Q-Learning."""

    alpha: float = 0.05
    gamma: float = 1.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 10000
    use_visit_decay_alpha: bool = True
    min_alpha: float = 0.005
    initial_q: float = 0.0
    default_action_strategy: TabularDefaultStrategy = "first_legal"
    key_mode: TabularKeyMode = "v1_tc9"
    model_version: str = "tabular_q_v1.0"

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}.")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}.")
        if not (0.0 <= self.eps_end <= self.eps_start <= 1.0):
            raise ValueError("Epsilon values must satisfy 0 <= eps_end <= eps_start <= 1.")
        if self.eps_decay_episodes < 1:
            raise ValueError(f"eps_decay_episodes must be >= 1, got {self.eps_decay_episodes}.")
        if not (0.0 < self.min_alpha <= self.alpha):
            raise ValueError(f"min_alpha must be in (0, alpha], got {self.min_alpha}.")
        if self.default_action_strategy not in ("first_legal", "conservative_blackjack"):
            raise ValueError(f"Invalid default_action_strategy: {self.default_action_strategy!r}.")
        if self.key_mode not in ("v1_tc9", "v2_compact_split"):
            raise ValueError(f"Invalid key_mode: {self.key_mode!r}.")

    def to_dict(self) -> dict[str, object]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "eps_start": self.eps_start,
            "eps_end": self.eps_end,
            "eps_decay_episodes": self.eps_decay_episodes,
            "use_visit_decay_alpha": self.use_visit_decay_alpha,
            "min_alpha": self.min_alpha,
            "initial_q": self.initial_q,
            "default_action_strategy": self.default_action_strategy,
            "key_mode": self.key_mode,
            "model_version": self.model_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TabularQConfig:
        return cls(
            alpha=float(data.get("alpha", 0.05)),  # type: ignore[arg-type]
            gamma=float(data.get("gamma", 1.0)),  # type: ignore[arg-type]
            eps_start=float(data.get("eps_start", 1.0)),  # type: ignore[arg-type]
            eps_end=float(data.get("eps_end", 0.05)),  # type: ignore[arg-type]
            eps_decay_episodes=int(data.get("eps_decay_episodes", 10000)),  # type: ignore[arg-type]
            use_visit_decay_alpha=bool(data.get("use_visit_decay_alpha", True)),
            min_alpha=float(data.get("min_alpha", 0.005)),  # type: ignore[arg-type]
            initial_q=float(data.get("initial_q", 0.0)),  # type: ignore[arg-type]
            default_action_strategy=str(data.get("default_action_strategy", "first_legal")),  # type: ignore[arg-type]
            key_mode=str(data.get("key_mode", "v1_tc9")),  # type: ignore[arg-type]
            model_version=str(data.get("model_version", "tabular_q_v1.0")),
        )


class TabularQLearningAgent:
    """Discrete Tabular Q-Learning agent with strict legal-action masking."""

    model_family: Literal["tabular_rl"] = MODEL_FAMILY_TABULAR_RL

    def __init__(
        self,
        config: TabularQConfig | None = None,
        *,
        encoder: StateEncoder | None = None,
        rng: random.Random | None = None,
        name: str = "Tabular Q-Learning",
    ) -> None:
        self.config: TabularQConfig = config if config is not None else TabularQConfig()
        self.encoder: StateEncoder = encoder if encoder is not None else StateEncoder()
        self._rng: random.Random = rng if rng is not None else random.Random(2026)
        self.name: str = name
        self.q_table: dict[str, list[float]] = {}
        self.visit_counts: dict[str, list[int]] = {}
        self.episodes_trained: int = 0
        self.total_updates: int = 0
        self.training_time_sec: float = 0.0
        self.seed: int | None = None
        self.env_config_meta: dict[str, object] | None = None

    def _ensure_state(self, state_key: str) -> list[float]:
        row = self.q_table.get(state_key)
        if row is None:
            row = [self.config.initial_q] * NUM_ACTIONS
            self.q_table[state_key] = row
            self.visit_counts[state_key] = [0] * NUM_ACTIONS
        return row

    def current_epsilon(self, episode_index: int | None = None) -> float:
        ep = self.episodes_trained if episode_index is None else episode_index
        frac = min(1.0, max(0.0, ep / float(self.config.eps_decay_episodes)))
        return self.config.eps_start + frac * (self.config.eps_end - self.config.eps_start)

    def get_q_values(self, state_key: str) -> tuple[float, float, float, float]:
        row = self.q_table.get(state_key)
        if row is None:
            return (self.config.initial_q,) * NUM_ACTIONS  # type: ignore[return-value]
        return tuple(row)  # type: ignore[return-value]

    def encode_obs_key(self, obs: EnvObservation) -> str:
        """Encode an observation using this agent's configured `key_mode`."""
        if self.config.key_mode == "v2_compact_split":
            can_hit, can_stand, can_double, can_split = obs.action_mask
            _ = (can_hit, can_stand)
            pair_label = normalize_pair_label(
                obs.pair_rank_label,
                is_pair=obs.is_pair,
                player_total=obs.hand_total,
                is_soft=obs.hand_is_soft,
            )
            up_label = (
                str(obs.dealer_upcard_value)
                if obs.dealer_upcard_value is not None
                else "none"
            )
            return format_v2_compact_split_key(
                player_total=obs.hand_total,
                is_soft=obs.hand_is_soft,
                can_double=can_double,
                can_split=can_split,
                is_split_hand=obs.hand_is_split_hand,
                pair_label=pair_label,
                dealer_upcard=up_label,
                true_count=obs.true_count,
            )
        return self.encoder.encode_tabular_key(obs).to_string()

    def choose_default_action(
        self,
        legal: tuple[PlayerAction, ...] | list[PlayerAction],
        *,
        player_total: int,
        best_actions: list[PlayerAction] | None = None,
    ) -> PlayerAction:
        """Fallback strictly for unvisited states or exact Q-value ties."""
        candidates = best_actions if best_actions else list(legal)
        if self.config.default_action_strategy == "conservative_blackjack":
            if player_total >= 17 and PlayerAction.STAND in candidates:
                return PlayerAction.STAND
            if player_total < 17 and PlayerAction.HIT in candidates:
                return PlayerAction.HIT
            if PlayerAction.STAND in candidates:
                return PlayerAction.STAND
            return candidates[0]
        return candidates[0] if len(candidates) == 1 else self._rng.choice(candidates)

    def get_total_visits(self, state_key: str) -> int:
        counts = self.visit_counts.get(state_key)
        if counts is None:
            return 0
        return int(sum(counts))

    def select_action(
        self,
        obs: EnvObservation,
        *,
        explore: bool = False,
        epsilon: float | None = None,
    ) -> tuple[PlayerAction, bool, float]:
        """Select a strictly legal action using epsilon-greedy over discrete Q-values."""
        legal = obs.legal_actions
        if not legal:
            raise ValueError("No legal actions available for TabularQLearningAgent.")
        state_key = self.encode_obs_key(obs)
        eps = (self.current_epsilon() if epsilon is None else epsilon) if explore else 0.0

        if explore and self._rng.random() < eps:
            return self._rng.choice(legal), True, eps

        if state_key not in self.q_table:
            chosen = self.choose_default_action(legal, player_total=obs.hand_total)
            return chosen, False, eps

        q_row = self.get_q_values(state_key)
        best_val = max(q_row[ACTION_TO_INDEX[a]] for a in legal)
        best_actions = [a for a in legal if q_row[ACTION_TO_INDEX[a]] == best_val]
        if len(best_actions) == 1:
            chosen = best_actions[0]
        else:
            chosen = self.choose_default_action(
                legal,
                player_total=obs.hand_total,
                best_actions=best_actions,
            )
        return chosen, False, eps

    def decide(self, obs: EnvObservation) -> RLDecision:
        """Greedy decision wrapper returning structured `RLDecision`."""
        t0 = time.perf_counter()
        state_key = self.encode_obs_key(obs)
        chosen, exploratory, eps = self.select_action(obs, explore=False)
        q_row = self.get_q_values(state_key)
        q_map = {a.value: float(q_row[ACTION_TO_INDEX[a]]) for a in obs.legal_actions}
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RLDecision(
            model_name=self.name,
            model_family=self.model_family,
            model_version=self.config.model_version,
            chosen_action=chosen,
            legal_actions=obs.legal_actions,
            q_values=q_map,
            epsilon_used=eps,
            was_exploratory=exploratory,
            latency_ms=latency_ms,
        )

    def coverage_report(self) -> dict[str, object]:
        """Summarize Q-table state count, visit distribution, and slice coverage."""
        n_states = len(self.q_table)
        if n_states == 0:
            return {
                "key_mode": self.config.key_mode,
                "default_action_strategy": self.config.default_action_strategy,
                "num_states": 0,
                "total_visits": 0,
                "visits_mean": 0.0,
                "visits_le_3_count": 0,
                "visits_le_3_ratio": 0.0,
                "visits_ge_11_count": 0,
                "visits_ge_11_ratio": 0.0,
                "pair_legal_states": 0,
                "double_legal_states": 0,
                "split_subhand_states": 0,
            }
        totals = [sum(self.visit_counts.get(k, ())) for k in self.q_table]
        le3 = sum(1 for v in totals if v <= 3)
        ge11 = sum(1 for v in totals if v >= 11)
        pair_cnt = sum(1 for k in self.q_table if "|P1|" in k)
        dbl_cnt = sum(1 for k in self.q_table if "|D1|" in k)
        sp_cnt = sum(1 for k in self.q_table if "|SP1|" in k)
        return {
            "key_mode": self.config.key_mode,
            "default_action_strategy": self.config.default_action_strategy,
            "num_states": n_states,
            "total_visits": int(sum(totals)),
            "visits_mean": round(sum(totals) / float(n_states), 3),
            "visits_le_3_count": le3,
            "visits_le_3_ratio": round(le3 / float(n_states), 6),
            "visits_ge_11_count": ge11,
            "visits_ge_11_ratio": round(ge11 / float(n_states), 6),
            "pair_legal_states": pair_cnt,
            "double_legal_states": dbl_cnt,
            "split_subhand_states": sp_cnt,
        }

    def update(
        self,
        *,
        state_key: str,
        action: PlayerAction | int,
        reward: float,
        next_state_key: str | None,
        next_action_mask: tuple[bool, bool, bool, bool],
        done: bool,
    ) -> float:
        """Perform one masked Tabular Q-Learning TD update; returns TD error."""
        action_idx = ACTION_TO_INDEX[action] if isinstance(action, PlayerAction) else int(action)
        q_row = self._ensure_state(state_key)
        counts = self.visit_counts[state_key]
        counts[action_idx] += 1

        if done or next_state_key is None or not any(next_action_mask):
            max_next_q = 0.0
        else:
            next_q_row = self.get_q_values(next_state_key)
            max_next_q = max(
                next_q_row[i] for i in range(NUM_ACTIONS) if next_action_mask[i]
            )

        target = float(reward) + self.config.gamma * max_next_q
        td_error = target - q_row[action_idx]

        if self.config.use_visit_decay_alpha:
            step_alpha = max(self.config.min_alpha, self.config.alpha / (1.0 + 0.01 * counts[action_idx]))
        else:
            step_alpha = self.config.alpha

        q_row[action_idx] += step_alpha * td_error
        self.total_updates += 1
        return td_error

    def save(
        self,
        path: str | Path,
        *,
        env_config: EnvConfig | None = None,
        extra_metadata: dict[str, object] | None = None,
    ) -> str:
        """Save Tabular Q-table and explicit schema/limitation metadata to JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "model_family": MODEL_FAMILY_TABULAR_RL,
            "model_version": self.config.model_version,
            "checkpoint_schema_version": TABULAR_Q_CHECKPOINT_VERSION,
            "tabular_schema_version": TABULAR_SCHEMA_VERSION,
            "tabular_limitations": list(TABULAR_STATE_LIMITATIONS),
            "action_order": [a.value for a in ACTION_ORDER],
            "config": self.config.to_dict(),
            "env_config": (
                env_config.to_dict() if env_config is not None else self.env_config_meta
            ),
            "seed": self.seed,
            "episodes_trained": self.episodes_trained,
            "total_updates": self.total_updates,
            "training_time_sec": round(self.training_time_sec, 4),
            "num_states_visited": len(self.q_table),
            "q_table": {
                k: [round(float(v), 8) for v in vals] for k, vals in sorted(self.q_table.items())
            },
            "visit_counts": {k: list(vals) for k, vals in sorted(self.visit_counts.items())},
        }
        if extra_metadata:
            payload["extra"] = dict(extra_metadata)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return str(out)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        rng: random.Random | None = None,
        name: str = "Tabular Q-Learning",
    ) -> tuple[TabularQLearningAgent, dict[str, object]]:
        """Load a saved Tabular Q-Learning JSON checkpoint."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Tabular Q checkpoint not found: {in_path}")
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if payload.get("model_family") != MODEL_FAMILY_TABULAR_RL:
            raise ValueError(
                f"Expected model_family='{MODEL_FAMILY_TABULAR_RL}', got {payload.get('model_family')!r}."
            )
        if payload.get("tabular_schema_version") != TABULAR_SCHEMA_VERSION:
            raise ValueError(
                f"Tabular schema mismatch: checkpoint={payload.get('tabular_schema_version')!r}, "
                f"runtime={TABULAR_SCHEMA_VERSION!r}."
            )
        cfg = TabularQConfig.from_dict(payload["config"])  # type: ignore[arg-type]
        agent = cls(cfg, rng=rng, name=name)
        raw_q = payload.get("q_table", {})
        raw_c = payload.get("visit_counts", {})
        for k, vals in raw_q.items():
            agent.q_table[str(k)] = [float(v) for v in vals]
            agent.visit_counts[str(k)] = [int(c) for c in raw_c.get(k, [0] * NUM_ACTIONS)]
        agent.episodes_trained = int(payload.get("episodes_trained", 0))
        agent.total_updates = int(payload.get("total_updates", 0))
        agent.training_time_sec = float(payload.get("training_time_sec", 0.0))
        agent.seed = payload.get("seed")  # type: ignore[assignment]
        agent.env_config_meta = payload.get("env_config")  # type: ignore[assignment]
        return agent, payload
