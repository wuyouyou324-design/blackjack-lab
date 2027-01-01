"""Shared immutable data types, constants, and exceptions for Blackjack Lab ML environments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

from app.engine.cards import Card
from app.engine.dealer import CardView
from app.engine.enums import DealMode, GamePhase, HandOutcome, PlayerAction
from app.engine.game import GameConfig, HandSettlement
from app.engine.hand import Hand
from app.research.ai_agents import AIObservation

ACTION_ORDER: tuple[PlayerAction, ...] = (
    PlayerAction.HIT,
    PlayerAction.STAND,
    PlayerAction.DOUBLE_DOWN,
    PlayerAction.SPLIT,
)
ACTION_TO_INDEX: dict[PlayerAction, int] = {
    action: idx for idx, action in enumerate(ACTION_ORDER)
}
INDEX_TO_ACTION: dict[int, PlayerAction] = {
    idx: action for idx, action in enumerate(ACTION_ORDER)
}
NUM_ACTIONS: int = len(ACTION_ORDER)

# Rank point-value buckets aligned with Blackjack 1.1 and EVMaximizerAI (2..9, 10/J/Q/K, A=11).
POINT_BUCKETS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
POINT_BUCKET_LABELS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "A")
POINT_TO_BUCKET_INDEX: dict[int, int] = {val: idx for idx, val in enumerate(POINT_BUCKETS)}

OBSERVATION_SCHEMA_VERSION: str = "obs_v1.0"
ENV_SCHEMA_VERSION: str = "env_v1.0"


class MLEnvironmentError(Exception):
    """Base exception for Blackjack ML simulation environment errors."""


class IllegalEnvActionError(MLEnvironmentError):
    """Raised when an action is invalid or illegal in the current environment state."""


class EpisodeNotActiveError(MLEnvironmentError):
    """Raised when step() is called before reset(), after episode end, or after close()."""


@dataclass(frozen=True, slots=True)
class EnvConfig:
    """Validated rule and episode configuration shared by all ML environments.

    All rule fields map 1:1 onto `app.engine.game.GameConfig` so the simulation
    environment always enforces the exact same rules as the production game engine.
    """

    num_decks: int = 6
    penetration: float = 0.75
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = 1.5
    allow_double_after_split: bool = True
    split_by_value: bool = True
    dealer_peek_for_blackjack: bool = True
    auto_reshuffle_shoe: bool = True
    initial_bet: float = 1.0
    max_steps_per_episode: int = 32
    skip_immediate_terminal: bool = False
    deal_mode: DealMode = DealMode.FACE_UP
    player_id: str = "agent"

    def __post_init__(self) -> None:
        if isinstance(self.num_decks, bool) or not (1 <= self.num_decks <= 8):
            raise ValueError(f"num_decks must be an integer in [1, 8], got {self.num_decks!r}.")
        if (
            isinstance(self.penetration, bool)
            or not math.isfinite(self.penetration)
            or not (0.2 <= self.penetration <= 0.95)
        ):
            raise ValueError(f"penetration must be finite and in [0.2, 0.95], got {self.penetration!r}.")
        if (
            isinstance(self.blackjack_payout_ratio, bool)
            or not math.isfinite(self.blackjack_payout_ratio)
            or not (1.0 <= self.blackjack_payout_ratio <= 2.0)
        ):
            raise ValueError(
                "blackjack_payout_ratio must be finite and in [1.0, 2.0], "
                f"got {self.blackjack_payout_ratio!r}."
            )
        if (
            isinstance(self.initial_bet, bool)
            or not math.isfinite(self.initial_bet)
            or self.initial_bet <= 0.0
        ):
            raise ValueError(f"initial_bet must be finite and > 0, got {self.initial_bet!r}.")
        if isinstance(self.max_steps_per_episode, bool) or self.max_steps_per_episode < 1:
            raise ValueError(
                f"max_steps_per_episode must be >= 1, got {self.max_steps_per_episode!r}."
            )
        if not isinstance(self.deal_mode, DealMode):
            raise TypeError(f"deal_mode must be a DealMode enum, got {type(self.deal_mode).__name__}.")
        if not isinstance(self.player_id, str) or not self.player_id.strip():
            raise ValueError("player_id must be a non-empty string.")

    def to_game_config(self) -> GameConfig:
        """Convert to `app.engine.game.GameConfig` (allow_resplit strictly False)."""
        return GameConfig(
            deal_mode=self.deal_mode,
            stand_on_soft_17=self.stand_on_soft_17,
            blackjack_payout_ratio=self.blackjack_payout_ratio,
            allow_resplit=False,
            allow_double_after_split=self.allow_double_after_split,
            split_by_value=self.split_by_value,
            dealer_peek_for_blackjack=self.dealer_peek_for_blackjack,
            num_decks=self.num_decks,
            penetration=self.penetration,
            auto_reshuffle_shoe=self.auto_reshuffle_shoe,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize configuration to a JSON-friendly dictionary."""
        return {
            "num_decks": self.num_decks,
            "penetration": self.penetration,
            "stand_on_soft_17": self.stand_on_soft_17,
            "blackjack_payout_ratio": self.blackjack_payout_ratio,
            "allow_double_after_split": self.allow_double_after_split,
            "split_by_value": self.split_by_value,
            "dealer_peek_for_blackjack": self.dealer_peek_for_blackjack,
            "auto_reshuffle_shoe": self.auto_reshuffle_shoe,
            "initial_bet": self.initial_bet,
            "max_steps_per_episode": self.max_steps_per_episode,
            "skip_immediate_terminal": self.skip_immediate_terminal,
            "deal_mode": self.deal_mode.value,
            "player_id": self.player_id,
        }


@dataclass(frozen=True, slots=True)
class TabularStateKey:
    """Lossy discrete state representation intended for Tabular Q-Learning.

    Limitations:
        This abstraction compresses the finite-deck remaining card composition into a
        coarse Hi-Lo True Count bucket and drops multi-card composition details (e.g.
        6+4 vs 7+3 both map to player_total=10, is_soft=False). Therefore it is NOT a
        full Markov state for finite-deck Blackjack.
    """

    player_total: int
    is_soft: bool
    can_double: bool
    can_split: bool
    pair_type: str
    dealer_upcard: str
    true_count_bucket: int

    def as_tuple(self) -> tuple[int, bool, bool, bool, str, str, int]:
        """Return canonical hashable tuple key."""
        return (
            self.player_total,
            self.is_soft,
            self.can_double,
            self.can_split,
            self.pair_type,
            self.dealer_upcard,
            self.true_count_bucket,
        )

    def to_string(self) -> str:
        """Return deterministic human-readable string key suitable for JSON storage."""
        soft_tag = "S" if self.is_soft else "H"
        dbl_tag = "D1" if self.can_double else "D0"
        spl_tag = "P1" if self.can_split else "P0"
        return (
            f"{soft_tag}{self.player_total}|{dbl_tag}|{spl_tag}|"
            f"pair:{self.pair_type}|up:{self.dealer_upcard}|tc:{self.true_count_bucket:+d}"
        )


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """Exact step-level and cumulative reward record preserving raw engine settlements."""

    reward_units: float
    delta_net_profit: float
    cumulative_net_profit: float
    cumulative_reward_units: float
    initial_bet: float
    total_wagered: float
    outcomes: tuple[HandOutcome, ...]
    settlements: tuple[HandSettlement, ...]
    is_final: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "reward_units": self.reward_units,
            "delta_net_profit": self.delta_net_profit,
            "cumulative_net_profit": self.cumulative_net_profit,
            "cumulative_reward_units": self.cumulative_reward_units,
            "initial_bet": self.initial_bet,
            "total_wagered": self.total_wagered,
            "outcomes": [o.value for o in self.outcomes],
            "settlements": [s.to_dict() for s in self.settlements],
            "is_final": self.is_final,
        }


@dataclass(frozen=True, slots=True)
class EnvObservation:
    """Strictly public, viewer-isolated observation exposed by `BlackjackEnv`.

    By construction this object never holds a `Deck`, `Shoe`, `Dealer`, unrevealed
    dealer hole card, future card sequence, or RNG state.
    """

    phase: GamePhase
    player_id: str
    active_hand_index: int | None
    hand_cards: tuple[CardView, ...]
    hand_total: int
    hand_is_soft: bool
    hand_is_bust: bool
    hand_is_natural_blackjack: bool
    hand_is_split_hand: bool
    hand_is_split_aces: bool
    hand_is_doubled: bool
    hand_is_stood: bool
    hand_card_count: int
    is_pair: bool
    pair_value: int | None
    pair_rank_label: str | None
    dealer_upcard: CardView | None
    dealer_upcard_value: int | None
    dealer_hole_card_revealed: bool
    dealer_cards: tuple[CardView, ...]
    legal_actions: tuple[PlayerAction, ...]
    action_mask: tuple[bool, bool, bool, bool]
    visible_cards: tuple[CardView, ...]
    visible_remaining_counts: tuple[int, ...]
    visible_remaining_ratios: tuple[float, ...]
    unseen_card_count: int
    deck_remaining: int
    total_deck_cards: int
    deck_remaining_ratio: float
    running_count: int
    true_count: float
    num_decks: int
    stand_on_soft_17: bool
    allow_double_after_split: bool
    split_by_value: bool
    dealer_peek_for_blackjack: bool
    blackjack_payout_ratio: float
    initial_bet: float
    round_number: int
    step_count: int
    settlements: tuple[HandSettlement, ...]
    is_terminal: bool
    observation_schema_version: str = OBSERVATION_SCHEMA_VERSION

    def to_ai_observation(self, ai_name: str = "ml_agent") -> AIObservation:
        """Convert an active `PLAYER_TURN` observation into `AIObservation` for existing agents."""
        if self.phase is not GamePhase.PLAYER_TURN:
            raise EpisodeNotActiveError(
                f"Cannot build AIObservation when phase is '{self.phase.value}'."
            )
        if (
            self.dealer_upcard is None
            or self.dealer_upcard.hidden
            or self.dealer_upcard.rank is None
            or self.dealer_upcard.suit is None
        ):
            raise MLEnvironmentError("Dealer upcard is not visible in active observation.")
        if any(cv.hidden or cv.rank is None or cv.suit is None for cv in self.hand_cards):
            raise MLEnvironmentError("Player hand cards are not visible in active observation.")

        hand = Hand(
            [Card(cv.rank, cv.suit) for cv in self.hand_cards if cv.rank and cv.suit],
            bet=self.initial_bet * (2.0 if self.hand_is_doubled else 1.0),
            is_split_hand=self.hand_is_split_hand,
            is_split_aces=self.hand_is_split_aces,
        )
        if self.hand_is_doubled:
            hand._is_doubled = True
        if self.hand_is_stood:
            hand._is_stood = True

        visible_card_objs = tuple(
            Card(cv.rank, cv.suit)
            for cv in self.visible_cards
            if not cv.hidden and cv.rank is not None and cv.suit is not None
        )
        return AIObservation(
            ai_name=ai_name,
            hand=hand,
            dealer_upcard=Card(self.dealer_upcard.rank, self.dealer_upcard.suit),
            legal_actions=self.legal_actions,
            visible_cards=visible_card_objs,
            num_decks=self.num_decks,
            stand_on_soft_17=self.stand_on_soft_17,
            blackjack_payout_ratio=self.blackjack_payout_ratio,
            allow_double_after_split=self.allow_double_after_split,
            dealer_peek_for_blackjack=self.dealer_peek_for_blackjack,
            split_by_value=self.split_by_value,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize observation to a JSON-friendly dictionary (no hidden card fields)."""
        return {
            "observation_schema_version": self.observation_schema_version,
            "phase": self.phase.value,
            "player_id": self.player_id,
            "active_hand_index": self.active_hand_index,
            "hand_cards": [c.to_dict() for c in self.hand_cards],
            "hand_total": self.hand_total,
            "hand_is_soft": self.hand_is_soft,
            "hand_is_bust": self.hand_is_bust,
            "hand_is_natural_blackjack": self.hand_is_natural_blackjack,
            "hand_is_split_hand": self.hand_is_split_hand,
            "hand_is_split_aces": self.hand_is_split_aces,
            "hand_is_doubled": self.hand_is_doubled,
            "hand_is_stood": self.hand_is_stood,
            "hand_card_count": self.hand_card_count,
            "is_pair": self.is_pair,
            "pair_value": self.pair_value,
            "pair_rank_label": self.pair_rank_label,
            "dealer_upcard": self.dealer_upcard.to_dict() if self.dealer_upcard else None,
            "dealer_upcard_value": self.dealer_upcard_value,
            "dealer_hole_card_revealed": self.dealer_hole_card_revealed,
            "dealer_cards": [c.to_dict() for c in self.dealer_cards],
            "legal_actions": [a.value for a in self.legal_actions],
            "action_mask": list(self.action_mask),
            "visible_remaining_counts": {
                POINT_BUCKET_LABELS[i]: self.visible_remaining_counts[i]
                for i in range(len(POINT_BUCKETS))
            },
            "visible_remaining_ratios": {
                POINT_BUCKET_LABELS[i]: round(self.visible_remaining_ratios[i], 6)
                for i in range(len(POINT_BUCKETS))
            },
            "unseen_card_count": self.unseen_card_count,
            "deck_remaining": self.deck_remaining,
            "total_deck_cards": self.total_deck_cards,
            "deck_remaining_ratio": round(self.deck_remaining_ratio, 6),
            "running_count": self.running_count,
            "true_count": self.true_count,
            "num_decks": self.num_decks,
            "stand_on_soft_17": self.stand_on_soft_17,
            "allow_double_after_split": self.allow_double_after_split,
            "split_by_value": self.split_by_value,
            "dealer_peek_for_blackjack": self.dealer_peek_for_blackjack,
            "blackjack_payout_ratio": self.blackjack_payout_ratio,
            "initial_bet": self.initial_bet,
            "round_number": self.round_number,
            "step_count": self.step_count,
            "settlements": [s.to_dict() for s in self.settlements],
            "is_terminal": self.is_terminal,
        }


class ResetResult(NamedTuple):
    """Gymnasium-style 2-tuple returned by `BlackjackEnv.reset()`."""

    observation: EnvObservation
    info: dict[str, object]


class StepResult(NamedTuple):
    """Gymnasium-style 5-tuple returned by `BlackjackEnv.step()`."""

    observation: EnvObservation
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, object]


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    """Compact summary recorded at the end of a single simulated episode."""

    env_index: int
    episode_index: int
    steps: int
    reward_units: float
    net_profit: float
    initial_bet: float
    total_wagered: float
    outcomes: tuple[HandOutcome, ...]
    terminated: bool
    truncated: bool
    truncated_reason: str | None = None
    immediate_terminal: bool = False
