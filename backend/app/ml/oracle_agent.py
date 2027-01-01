"""Blackjack 1.1 EV Oracle adapter for ML labeling and evaluation (non-ML mathematical reference).

Strictly wraps `app.research.decision_model.analyze_decision_v1_1` without modifying it.
Never reads dealer hole cards, undealt deck order, or internal RNG state.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import Literal

from app.engine.cards import Card
from app.engine.enums import PlayerAction
from app.ml.types import ACTION_ORDER, EnvObservation
from app.research.ai_agents import AIObservation
from app.research.decision_model import (
    MODEL_NAME,
    SUPPORTED_DECK_COUNTS,
    ActionEvaluationV11,
    CalculationMode,
    DecisionAnalysisResult,
    DecisionRules,
    analyze_decision_v1_1,
)

MODEL_FAMILY_ORACLE: Literal["math_oracle"] = "math_oracle"


@dataclass(frozen=True, slots=True)
class OracleDecision:
    """Structured decision output produced by the mathematical Blackjack 1.1 EV Oracle."""

    model_name: str
    model_family: Literal["math_oracle"]
    chosen_action: PlayerAction
    legal_actions: tuple[PlayerAction, ...]
    action_evs: dict[str, float]
    action_methods: dict[str, Literal["exact", "monte_carlo"]]
    action_std_errors: dict[str, float]
    action_sim_counts: dict[str, int]
    calculation_method: Literal["exact_combinatorial", "hybrid_exact_and_monte_carlo", "monte_carlo"]
    latency_ms: float
    seed: int | None
    is_exact: bool
    is_approximate: bool
    notes: tuple[str, ...]
    raw_result: DecisionAnalysisResult | None = None

    def ev_vector(self) -> tuple[float, float, float, float]:
        """Return 4-element EV vector aligned with `ACTION_ORDER` (illegal actions = 0.0)."""
        return tuple(float(self.action_evs.get(act.value, 0.0)) for act in ACTION_ORDER)  # type: ignore[return-value]

    def method_vector(self) -> tuple[str, str, str, str]:
        """Return 4-element method vector (`'exact'`, `'monte_carlo'`, or `'illegal'`)."""
        return tuple(self.action_methods.get(act.value, "illegal") for act in ACTION_ORDER)  # type: ignore[return-value]

    def std_error_vector(self) -> tuple[float, float, float, float]:
        """Return 4-element std error vector aligned with `ACTION_ORDER`."""
        return tuple(float(self.action_std_errors.get(act.value, 0.0)) for act in ACTION_ORDER)  # type: ignore[return-value]

    def sim_count_vector(self) -> tuple[int, int, int, int]:
        """Return 4-element MC simulation count vector aligned with `ACTION_ORDER`."""
        return tuple(int(self.action_sim_counts.get(act.value, 0)) for act in ACTION_ORDER)  # type: ignore[return-value]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_family": self.model_family,
            "chosen_action": self.chosen_action.value,
            "legal_actions": [a.value for a in self.legal_actions],
            "action_evs": {k: round(v, 6) for k, v in self.action_evs.items()},
            "action_methods": dict(self.action_methods),
            "action_std_errors": {k: round(v, 6) for k, v in self.action_std_errors.items()},
            "action_sim_counts": dict(self.action_sim_counts),
            "calculation_method": self.calculation_method,
            "latency_ms": round(self.latency_ms, 4),
            "seed": self.seed,
            "is_exact": self.is_exact,
            "is_approximate": self.is_approximate,
            "notes": list(self.notes),
        }


def _subtract_hand_and_upcard(
    visible_ranks: Sequence[str],
    player_ranks: Sequence[str],
    dealer_upcard_rank: str,
) -> tuple[str, ...]:
    """Subtract player's hand cards and dealer upcard from visible cards without double counting."""
    remaining_counts = Counter(visible_ranks)
    to_remove = Counter(player_ranks)
    to_remove[dealer_upcard_rank] += 1

    for rank, count in to_remove.items():
        if remaining_counts[rank] >= count:
            remaining_counts[rank] -= count
        else:
            remaining_counts[rank] = 0

    removed: list[str] = []
    for rank in sorted(remaining_counts.keys()):
        removed.extend([rank] * remaining_counts[rank])
    return tuple(removed)


def _rank_bucket_key(rank_str: str) -> str:
    if rank_str in ("10", "J", "Q", "K"):
        return "10"
    return rank_str


def _build_cache_key(
    *,
    player_ranks: Sequence[str],
    dealer_upcard: str,
    num_decks: int,
    known_removed: Sequence[str],
    rules: DecisionRules,
    calculation_mode: CalculationMode,
    num_simulations: int,
    seed: int,
) -> tuple[object, ...]:
    """Build exact rank-bucket equivalence key for deterministic Oracle memoization."""
    p_buckets = tuple(sorted(_rank_bucket_key(r) for r in player_ranks))
    rem_buckets = tuple(sorted(_rank_bucket_key(r) for r in known_removed))
    return (
        p_buckets,
        _rank_bucket_key(dealer_upcard),
        num_decks,
        rem_buckets,
        rules,
        calculation_mode,
        num_simulations,
        seed,
    )


class Blackjack11Oracle:
    """Adapter exposing Blackjack 1.1 (`analyze_decision_v1_1`) over public observations.

    This class is a mathematical reference oracle (exact combinatorial DP with seeded
    without-replacement Monte Carlo fallback for deep Hit/Split trees), NOT a learned model.
    """

    model_name: str = MODEL_NAME
    model_family: Literal["math_oracle"] = MODEL_FAMILY_ORACLE

    def __init__(
        self,
        *,
        calculation_mode: CalculationMode = "auto",
        num_simulations: int = 2000,
        seed: int = 2026,
        use_cache: bool = True,
        max_cache_size: int = 20000,
    ) -> None:
        if not (500 <= num_simulations <= 50000):
            raise ValueError(f"num_simulations must be in [500, 50000], got {num_simulations}.")
        if max_cache_size < 1:
            raise ValueError(f"max_cache_size must be >= 1, got {max_cache_size}.")
        self.calculation_mode: CalculationMode = calculation_mode
        self.num_simulations: int = num_simulations
        self.seed: int = seed
        self._use_cache: bool = use_cache
        self._max_cache_size: int = max_cache_size
        self._cache: dict[tuple[object, ...], DecisionAnalysisResult] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def _validate_inputs(
        self,
        *,
        num_decks: int,
        player_ranks: Sequence[str],
        legal_actions: Sequence[PlayerAction],
    ) -> None:
        if num_decks not in SUPPORTED_DECK_COUNTS:
            raise ValueError(
                f"Blackjack 1.1 supports num_decks in {SUPPORTED_DECK_COUNTS}, got {num_decks}."
            )
        if len(player_ranks) < 2:
            raise ValueError(f"Oracle requires at least 2 player cards, got {len(player_ranks)}.")
        if not legal_actions:
            raise ValueError("No legal actions available for Oracle decision.")

    def _analyze(
        self,
        *,
        player_ranks: tuple[str, ...],
        dealer_upcard_rank: str,
        num_decks: int,
        known_removed_ranks: tuple[str, ...],
        rules: DecisionRules,
        seed_override: int | None = None,
    ) -> DecisionAnalysisResult:
        resolved_seed = self.seed if seed_override is None else seed_override
        cache_key: tuple[object, ...] | None = None
        if self._use_cache:
            cache_key = _build_cache_key(
                player_ranks=player_ranks,
                dealer_upcard=dealer_upcard_rank,
                num_decks=num_decks,
                known_removed=known_removed_ranks,
                rules=rules,
                calculation_mode=self.calculation_mode,
                num_simulations=self.num_simulations,
                seed=resolved_seed,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        result = analyze_decision_v1_1(
            player_cards=player_ranks,
            dealer_upcard=dealer_upcard_rank,
            num_decks=num_decks,
            known_removed_cards=known_removed_ranks,
            rules=rules,
            calculation_mode=self.calculation_mode,
            num_simulations=self.num_simulations,
            seed=resolved_seed,
        )
        if cache_key is not None:
            if len(self._cache) >= self._max_cache_size:
                self._cache.clear()
            self._cache[cache_key] = result
        return result

    def _to_oracle_decision(
        self,
        *,
        result: DecisionAnalysisResult,
        legal_actions: tuple[PlayerAction, ...],
        is_split_hand: bool,
        latency_ms: float,
    ) -> OracleDecision:
        eval_by_action: dict[str, ActionEvaluationV11] = {
            ev.action: ev for ev in result.action_evaluations
        }
        legal_values = {a.value for a in legal_actions}
        notes: list[str] = []

        if is_split_hand:
            notes.append(
                "Split sub-hand: action set strictly filtered to environment legal_actions "
                "(no resplit; split A+10 treated as non-natural 21 when only STAND is legal)."
            )

        action_evs: dict[str, float] = {}
        action_methods: dict[str, Literal["exact", "monte_carlo"]] = {}
        action_std_errors: dict[str, float] = {}
        action_sim_counts: dict[str, int] = {}

        for act in legal_actions:
            ev_obj = eval_by_action.get(act.value)
            if ev_obj is not None:
                ev_val = float(ev_obj.ev_per_unit)
                # Guard: Split A+10 is 21 (1:1 payout), not Natural Blackjack (3:2 payout).
                if is_split_hand and act is PlayerAction.STAND and result.is_natural_blackjack:
                    d_dist = result.dealer_distribution
                    win_p = sum(d_dist[k] for k in ("17", "18", "19", "20", "Bust"))
                    loss_p = float(d_dist.get("BJ", 0.0))
                    if result.rules.dealer_peek_for_blackjack and loss_p > 0.0:
                        # Under Dealer Peek, the player only acts on a split hand after Peek confirmed no dealer BJ.
                        non_bj_mass = 1.0 - loss_p
                        if non_bj_mass > 0.0:
                            ev_val = win_p / non_bj_mass
                            notes.append(
                                "Adjusted split 21 Stand EV to 1:1 non-natural settlement conditioned on Dealer Peek (no dealer BJ)."
                            )
                        else:
                            ev_val = win_p - loss_p
                            notes.append("Adjusted split 21 Stand EV to 1:1 non-natural settlement.")
                    else:
                        ev_val = win_p - loss_p
                        notes.append("Adjusted split 21 Stand EV to 1:1 non-natural settlement.")
                action_evs[act.value] = ev_val
                action_methods[act.value] = ev_obj.method
                action_std_errors[act.value] = float(ev_obj.std_error_per_unit)
                action_sim_counts[act.value] = int(ev_obj.simulation_count or 0)
            else:
                notes.append(f"Legal action '{act.value}' absent from Oracle output; omitted.")

        if not action_evs:
            raise ValueError(
                f"Blackjack 1.1 produced no evaluations matching legal_actions={sorted(legal_values)}."
            )

        chosen = max(
            (a for a in legal_actions if a.value in action_evs),
            key=lambda a: action_evs[a.value],
        )
        methods_used = set(action_methods.values())
        if methods_used == {"exact"}:
            calc_method: Literal[
                "exact_combinatorial", "hybrid_exact_and_monte_carlo", "monte_carlo"
            ] = "exact_combinatorial"
            is_exact = True
        elif methods_used == {"monte_carlo"}:
            calc_method = "monte_carlo"
            is_exact = False
        else:
            calc_method = "hybrid_exact_and_monte_carlo"
            is_exact = False

        return OracleDecision(
            model_name=MODEL_NAME,
            model_family=MODEL_FAMILY_ORACLE,
            chosen_action=chosen,
            legal_actions=legal_actions,
            action_evs=action_evs,
            action_methods=action_methods,
            action_std_errors=action_std_errors,
            action_sim_counts=action_sim_counts,
            calculation_method=calc_method,
            latency_ms=latency_ms,
            seed=result.seed,
            is_exact=is_exact,
            is_approximate=not is_exact,
            notes=tuple(notes),
            raw_result=result,
        )

    def decide_from_env_obs(
        self,
        obs: EnvObservation,
        *,
        seed_override: int | None = None,
    ) -> OracleDecision:
        """Analyze a strictly public `EnvObservation` using Blackjack 1.1."""
        t0 = time.perf_counter()
        if obs.dealer_upcard is None or obs.dealer_upcard.hidden or obs.dealer_upcard.rank is None:
            raise ValueError("Dealer upcard is not visible in EnvObservation.")
        if any(cv.hidden or cv.rank is None for cv in obs.hand_cards):
            raise ValueError("Player hand cards are not visible in EnvObservation.")

        player_ranks = tuple(cv.rank.value for cv in obs.hand_cards if cv.rank is not None)
        upcard_rank = obs.dealer_upcard.rank.value
        self._validate_inputs(
            num_decks=obs.num_decks,
            player_ranks=player_ranks,
            legal_actions=obs.legal_actions,
        )

        visible_ranks = [
            cv.rank.value
            for cv in obs.visible_cards
            if not cv.hidden and cv.rank is not None
        ]
        known_removed = _subtract_hand_and_upcard(visible_ranks, player_ranks, upcard_rank)
        rules = DecisionRules(
            stand_on_soft_17=obs.stand_on_soft_17,
            blackjack_payout_ratio=obs.blackjack_payout_ratio,
            allow_double_after_split=obs.allow_double_after_split,
            allow_resplit=False,
            split_by_value=obs.split_by_value,
            dealer_peek_for_blackjack=obs.dealer_peek_for_blackjack,
        )
        result = self._analyze(
            player_ranks=player_ranks,
            dealer_upcard_rank=upcard_rank,
            num_decks=obs.num_decks,
            known_removed_ranks=known_removed,
            rules=rules,
            seed_override=seed_override,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._to_oracle_decision(
            result=result,
            legal_actions=obs.legal_actions,
            is_split_hand=obs.hand_is_split_hand,
            latency_ms=latency_ms,
        )

    def decide_from_ai_obs(
        self,
        obs: AIObservation,
        *,
        seed_override: int | None = None,
    ) -> OracleDecision:
        """Analyze a strictly public `AIObservation` using Blackjack 1.1."""
        t0 = time.perf_counter()
        player_ranks = tuple(c.rank.value for c in obs.hand.cards)
        upcard_rank = obs.dealer_upcard.rank.value
        self._validate_inputs(
            num_decks=obs.num_decks,
            player_ranks=player_ranks,
            legal_actions=obs.legal_actions,
        )

        visible_ranks = [c.rank.value for c in obs.visible_cards if isinstance(c, Card)]
        known_removed = _subtract_hand_and_upcard(visible_ranks, player_ranks, upcard_rank)
        rules = DecisionRules(
            stand_on_soft_17=obs.stand_on_soft_17,
            blackjack_payout_ratio=obs.blackjack_payout_ratio,
            allow_double_after_split=obs.allow_double_after_split,
            allow_resplit=False,
            split_by_value=obs.split_by_value,
            dealer_peek_for_blackjack=obs.dealer_peek_for_blackjack,
        )
        result = self._analyze(
            player_ranks=player_ranks,
            dealer_upcard_rank=upcard_rank,
            num_decks=obs.num_decks,
            known_removed_ranks=known_removed,
            rules=rules,
            seed_override=seed_override,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._to_oracle_decision(
            result=result,
            legal_actions=obs.legal_actions,
            is_split_hand=obs.hand.is_split_hand,
            latency_ms=latency_ms,
        )

    def decide(self, observation: EnvObservation | AIObservation) -> OracleDecision:
        """Unified decision method supporting both `EnvObservation` and `AIObservation`."""
        if isinstance(observation, EnvObservation):
            return self.decide_from_env_obs(observation)
        return self.decide_from_ai_obs(observation)
