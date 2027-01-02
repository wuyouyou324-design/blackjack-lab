"""Pydantic v2 request and response schemas aligned with BlackjackGame public state."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.engine.enums import DealMode, GamePhase, HandOutcome, PlayerAction, Rank, Suit
from app.engine.game import GameConfig

_DEFAULT_GAME_CONFIG = GameConfig()

SeatAgentType = Literal["human", "basic_strategy", "ev_maximizer", "random"]


class CardViewSchema(BaseModel):
    """Public-safe serialized card matching CardView.to_dict()."""

    hidden: bool
    rank: Rank | None = None
    suit: Suit | None = None


class HandSettlementSchema(BaseModel):
    """Settlement record matching HandSettlement.to_dict()."""

    outcome: HandOutcome
    bet: float
    payout: float
    net_profit: float


class PublicHandViewSchema(BaseModel):
    """Public-safe hand view matching PublicHandView.to_dict()."""

    cards: list[CardViewSchema]
    bet: float
    is_split_hand: bool
    is_split_aces: bool
    is_doubled: bool
    is_stood: bool
    total: int | None
    is_soft: bool | None
    is_bust: bool | None
    is_natural_blackjack: bool | None
    settlement: HandSettlementSchema | None


class PublicPlayerViewSchema(BaseModel):
    """Public-safe player view matching PublicPlayerView.to_dict()."""

    player_id: str
    hands: list[PublicHandViewSchema]


class PublicDealerViewSchema(BaseModel):
    """Public-safe dealer view matching PublicDealerView.to_dict()."""

    cards: list[CardViewSchema]
    hole_card_revealed: bool
    visible_total: int
    total: int | None
    is_soft: bool | None
    is_bust: bool | None
    is_natural_blackjack: bool | None


class StrategyAdviceSchema(BaseModel):
    """Basic strategy hint for an active hand."""

    recommended_action: PlayerAction
    ideal_action: PlayerAction
    hand_category: str
    player_key: str
    dealer_upcard: str
    rationale: str


class DecisionFeedbackSchema(BaseModel):
    """Post-action grading feedback for Basic Strategy trainer mode."""

    chosen_action: PlayerAction
    recommended_action: PlayerAction
    is_optimal: bool
    hand_category: str
    player_key: str
    dealer_upcard: str
    player_cards: list[str]
    estimated_ev_loss_percent: float = 0.0
    rationale: str


class SeatConfigSchema(BaseModel):
    """Configuration for a human or built-in AI seat at table creation."""

    player_id: str = Field(min_length=1, max_length=40)
    seat_type: SeatAgentType = "human"
    name: str | None = Field(default=None, max_length=60)

    @field_validator("player_id")
    @classmethod
    def clean_player_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Seat player_id must be non-empty.")
        return cleaned


class SeatMetaSchema(BaseModel):
    """Public seat role and display name metadata."""

    player_id: str
    seat_type: SeatAgentType
    name: str


class AIDecisionRecordSchema(BaseModel):
    """Auditable decision & outcome log entry for AI turns."""

    round_number: int
    player_id: str
    ai_name: str
    ai_type: str
    hand_index: int
    hand_cards: list[str]
    hand_total: int
    hand_is_soft: bool
    dealer_upcard: str
    legal_actions: list[str]
    chosen_action: str
    rationale: str
    action_evs: dict[str, float] | None = None
    outcome: str | None = None
    net_profit: float | None = None


class PublicGameStateSchema(BaseModel):
    """Complete public game state matching PublicGameState.to_dict()."""

    phase: GamePhase
    deal_mode: DealMode
    viewer_id: str | None
    active_player_id: str | None
    active_hand_index: int | None
    players: list[PublicPlayerViewSchema]
    dealer: PublicDealerViewSchema
    deck_remaining: int
    num_decks: int = 1
    needs_reshuffle: bool = False
    running_count: int = 0
    true_count: float = 0.0


class GameStateResponse(BaseModel):
    """API response wrapping PublicGameState with optional viewer-authorized hint and AI logs."""

    game_id: str
    state: PublicGameStateSchema
    strategy_hint: StrategyAdviceSchema | None = None
    decision_feedback: DecisionFeedbackSchema | None = None
    seat_meta: list[SeatMetaSchema] = Field(default_factory=list)
    ai_decision_log: list[AIDecisionRecordSchema] = Field(default_factory=list)
    round_number: int = 1


class CreateGameRequest(BaseModel):
    """Request payload for creating a new Blackjack table session."""

    player_ids: list[str] = Field(default_factory=lambda: ["player_1"], min_length=1, max_length=4)
    seat_configs: list[SeatConfigSchema] | None = Field(default=None, min_length=1, max_length=4)
    deal_mode: DealMode = _DEFAULT_GAME_CONFIG.deal_mode
    num_decks: int = Field(default=_DEFAULT_GAME_CONFIG.num_decks, ge=1, le=8)
    penetration: float = Field(default=_DEFAULT_GAME_CONFIG.penetration, ge=0.25, le=0.95)
    auto_reshuffle_shoe: bool = _DEFAULT_GAME_CONFIG.auto_reshuffle_shoe
    stand_on_soft_17: bool = _DEFAULT_GAME_CONFIG.stand_on_soft_17
    blackjack_payout_ratio: float = Field(
        default=_DEFAULT_GAME_CONFIG.blackjack_payout_ratio, ge=1.0, le=2.0
    )
    allow_double_after_split: bool = _DEFAULT_GAME_CONFIG.allow_double_after_split
    split_by_value: bool = _DEFAULT_GAME_CONFIG.split_by_value
    dealer_peek_for_blackjack: bool = _DEFAULT_GAME_CONFIG.dealer_peek_for_blackjack
    initial_bet: float | None = Field(default=50.0, gt=0.0, le=100000.0)
    seed: int | None = None

    @field_validator("player_ids")
    @classmethod
    def validate_player_ids(cls, value: list[str]) -> list[str]:
        cleaned = [pid.strip() for pid in value]
        if any(not pid for pid in cleaned):
            raise ValueError("Player IDs must be non-empty.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Player IDs must be unique.")
        return cleaned


class CreateGameResponse(BaseModel):
    """Response returned upon game session creation."""

    game_id: str
    seat_tokens: dict[str, str]
    state: PublicGameStateSchema
    strategy_hint: StrategyAdviceSchema | None = None
    seat_meta: list[SeatMetaSchema] = Field(default_factory=list)
    ai_decision_log: list[AIDecisionRecordSchema] = Field(default_factory=list)
    round_number: int = 1


class StartRoundRequest(BaseModel):
    """Request payload for starting a new round on an existing table."""

    bets: float | dict[str, float] = 50.0

    @field_validator("bets", mode="before")
    @classmethod
    def validate_bets(cls, value: object) -> float | dict[str, float]:
        def _check_amount(raw: object, label: str = "Bet") -> float:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"{label} must be a numeric value.")
            amt = float(raw)
            if not math.isfinite(amt) or amt <= 0.0 or amt > 100000.0:
                raise ValueError(f"{label} must be a finite positive number up to 100,000.")
            return amt

        if isinstance(value, dict):
            if not value:
                raise ValueError("Bets mapping must not be empty.")
            cleaned: dict[str, float] = {}
            for k, v in value.items():
                if not isinstance(k, str) or not k.strip():
                    raise ValueError("Bet player IDs must be non-empty strings.")
                cleaned[k.strip()] = _check_amount(v, label=f"Bet for '{k.strip()}'")
            return cleaned
        return _check_amount(value)


class PlayerActionRequest(BaseModel):
    """Request payload for executing a player action."""

    action: PlayerAction
    player_id: str | None = None


class AISimulateRequest(BaseModel):
    """Request payload for multi-round AI vs AI batch simulation inside a live session."""

    num_rounds: int = Field(default=50, ge=1, le=500)
    bet_amount: float = Field(default=50.0, gt=0.0, le=10000.0)


class AISimulateSeatStatSchema(BaseModel):
    player_id: str
    ai_name: str
    ai_type: str
    total_rounds: int
    total_hands: int
    wins: int
    losses: int
    pushes: int
    busts: int
    blackjacks: int
    win_rate: float
    net_profit: float
    total_wagered: float
    avg_ev_percent: float
    std_dev_percent: float


class AISimulateResponse(BaseModel):
    game_id: str
    rounds_completed: int
    stopped_reason: str | None = None
    state: PublicGameStateSchema
    seat_meta: list[SeatMetaSchema]
    ai_decision_log: list[AIDecisionRecordSchema]
    round_number: int
    seat_stats: list[AISimulateSeatStatSchema]


class AIComparisonRequest(BaseModel):
    """Request parameters for fair paired AI strategy benchmark in Research Mode."""

    num_rounds: int = Field(default=500, ge=50, le=5000)
    num_decks: int = Field(default=1, ge=1, le=8)
    penetration: float = Field(default=0.75, ge=0.2, le=0.95)
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = Field(default=1.5, ge=1.0, le=2.0)
    allow_double_after_split: bool = True
    bet_unit: float = Field(default=100.0, gt=0.0, le=10000.0)
    seed: int | None = 2026


class AIStrategyBenchmarkRowSchema(BaseModel):
    ai_type: str
    ai_name: str
    total_rounds: int
    total_hands: int
    win_rate: float
    loss_rate: float
    push_rate: float
    bust_rate: float
    blackjack_rate: float
    average_ev_percent: float
    ev_per_unit: float
    std_dev_percent: float
    std_error_percent: float
    total_net_profit: float
    total_wagered: float


class AIComparisonResponse(BaseModel):
    num_rounds: int
    num_decks: int
    penetration: float
    stand_on_soft_17: bool
    blackjack_payout_ratio: float
    allow_double_after_split: bool
    seed: int | None
    paired_shoes: bool
    strategies: list[AIStrategyBenchmarkRowSchema]
    approximation_note: str


class StrategyAdviceRequest(BaseModel):
    """Request payload for querying Basic Strategy advice for custom cards."""

    player_ranks: list[Rank] = Field(min_length=2, max_length=10)
    dealer_upcard: Rank
    stand_on_soft_17: bool = True
    allow_double_after_split: bool = True
    is_split_hand: bool = False


class StrategyMatrixResponse(BaseModel):
    """Complete Hard / Soft / Pair Basic Strategy lookup matrices."""

    stand_on_soft_17: bool
    allow_double_after_split: bool
    dealer_upcards: list[str]
    hard: dict[str, dict[str, str]]
    soft: dict[str, dict[str, str]]
    pairs: dict[str, dict[str, str]]


class MonteCarloRequest(BaseModel):
    """Request parameters for multi-trial Blackjack Monte Carlo EV simulation."""

    num_trials: int = Field(default=5000, ge=100, le=50000)
    num_decks: int = Field(default=6, ge=1, le=8)
    penetration: float = Field(default=0.75, ge=0.2, le=0.95)
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = Field(default=1.5, ge=1.0, le=2.0)
    allow_double_after_split: bool = True
    strategy_mode: Literal[
        "basic_strategy", "hilo_spread", "mimic_dealer", "never_bust"
    ] = "basic_strategy"
    bet_unit: float = Field(default=100.0, gt=0.0, le=10000.0)
    seed: int | None = None
    hilo_max_spread: int = Field(default=8, ge=1, le=20)
    initial_bankroll: float = Field(default=10000.0, gt=0.0, le=1000000.0)
    kelly_fraction: float = Field(default=0.5, gt=0.0, le=1.0)


class ConvergencePointSchema(BaseModel):
    trial: int
    ev_percent: float
    win_rate_percent: float
    bankroll: float = 0.0


class DealerUpcardBreakdownSchema(BaseModel):
    upcard: str
    trials: int
    hands: int
    ev_percent: float
    win_rate_percent: float


class MonteCarloResponse(BaseModel):
    """Aggregated Monte Carlo EV and probability results."""

    num_trials: int
    total_hands: int
    num_decks: int
    penetration: float
    stand_on_soft_17: bool
    blackjack_payout_ratio: float
    strategy_mode: str
    bet_unit: float
    ev_per_unit: float
    ev_percent: float
    std_error_percent: float
    ci_95_low_percent: float
    ci_95_high_percent: float
    win_rate: float
    loss_rate: float
    push_rate: float
    blackjack_rate: float
    bust_rate: float
    total_wagered: float
    total_net_profit: float
    convergence: list[ConvergencePointSchema]
    by_dealer_upcard: list[DealerUpcardBreakdownSchema]
    roi_percent: float = 0.0
    avg_bet: float = 100.0
    initial_bankroll: float = 10000.0
    final_bankroll: float = 10000.0
    peak_bankroll: float = 10000.0
    min_bankroll: float = 10000.0
    max_drawdown_percent: float = 0.0
    risk_of_ruin_percent: float = 100.0
    kelly_full_percent: float = 0.0
    kelly_recommended_bet: float = 0.0
    bankroll_ruined: bool = False
    hilo_max_spread: int = 8
    kelly_fraction: float = 0.5


class SpotAnalysisRequest(BaseModel):
    """Request payload for conditional EV and dealer distribution analysis."""

    player_ranks: tuple[str, str]
    dealer_upcard_rank: str
    num_decks: int = Field(default=6, ge=1, le=8)
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = Field(default=1.5, ge=1.0, le=2.0)
    allow_double_after_split: bool = True
    num_trials: int = Field(default=3000, ge=100, le=20000)
    seed: int | None = None


class ActionEvaluationSchema(BaseModel):
    action: str
    ev_per_unit: float
    ev_percent: float
    win_rate: float
    push_rate: float
    loss_rate: float
    bust_rate: float


class SpotAnalysisResponse(BaseModel):
    """Response payload for conditional EV and dealer outcome probabilities."""

    player_cards: list[str]
    player_total: int
    player_is_soft: bool
    dealer_upcard: str
    num_trials: int
    recommended_action: str
    rationale: str
    action_evaluations: list[ActionEvaluationSchema]
    dealer_outcomes: dict[str, float]


_VALID_RANK_STRINGS = {r.value for r in Rank}


def _normalize_rank_token(token: str) -> str:
    cleaned = token.strip().upper()
    if cleaned not in _VALID_RANK_STRINGS:
        raise ValueError(f"Invalid card rank '{token}'. Allowed values: A, 2-10, J, Q, K.")
    return cleaned


class DecisionRulesSchema(BaseModel):
    """Blackjack rules for Blackjack 1.1 Decision Model."""

    model_config = ConfigDict(extra="forbid")

    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = Field(default=1.5, ge=1.0, le=2.0)
    allow_double_after_split: bool = True
    allow_resplit: Literal[False] = False
    split_by_value: bool = True
    dealer_peek_for_blackjack: bool = True


class DecisionAnalyzeRequest(BaseModel):
    """Request payload for Blackjack 1.1 Decision Model (forbids hole card input)."""

    model_config = ConfigDict(extra="forbid")

    player_cards: list[str] = Field(min_length=2, max_length=21)
    dealer_upcard: str
    num_decks: Literal[1, 2, 6, 8] = 1
    known_removed_cards: list[str] = Field(default_factory=list, max_length=416)
    rules: DecisionRulesSchema = Field(default_factory=DecisionRulesSchema)
    calculation_mode: Literal["auto", "monte_carlo"] = "auto"
    num_simulations: int = Field(default=10000, ge=500, le=50000)
    seed: int = 2026

    @field_validator("player_cards")
    @classmethod
    def validate_player_cards(cls, value: list[str]) -> list[str]:
        return [_normalize_rank_token(tok) for tok in value]

    @field_validator("dealer_upcard")
    @classmethod
    def validate_dealer_upcard(cls, value: str) -> str:
        return _normalize_rank_token(value)

    @field_validator("known_removed_cards")
    @classmethod
    def validate_known_removed_cards(cls, value: list[str]) -> list[str]:
        return [_normalize_rank_token(tok) for tok in value]


class ActionEvaluationV11Schema(BaseModel):
    action: str
    ev_per_unit: float
    ev_percent: float
    expected_wager_units: float
    win_prob: float
    push_prob: float
    loss_prob: float
    bust_prob: float
    method: Literal["exact", "monte_carlo"]
    simulation_count: int | None = None
    std_error_per_unit: float = 0.0
    std_error_percent: float = 0.0
    ci_95_low_percent: float | None = None
    ci_95_high_percent: float | None = None


class DecisionExplanationSchema(BaseModel):
    why_recommended: str
    why_alternatives_worse: list[str]
    dealer_upcard_impact: str
    player_hand_characteristics: str


class UncertaintySummarySchema(BaseModel):
    seed: int
    simulation_count: int
    max_std_error_per_unit: float
    max_std_error_percent: float
    recommended_action_std_error_percent: float
    recommended_action_ci_95_low_percent: float | None = None
    recommended_action_ci_95_high_percent: float | None = None


class DecisionAnalyzeResponse(BaseModel):
    """Response payload for Blackjack 1.1 Decision Model."""

    model_name: str
    player_cards: list[str]
    dealer_upcard: str
    num_decks: int
    known_removed_cards: list[str]
    rules: DecisionRulesSchema
    hand_type: Literal["hard", "soft", "pair", "natural_blackjack", "bust"]
    player_total: int
    is_soft: bool
    is_pair: bool
    is_natural_blackjack: bool
    is_bust: bool
    legal_actions: list[str]
    recommended_action: str | None
    action_ev: dict[str, float]
    probabilities: dict[str, dict[str, float]]
    action_evaluations: list[ActionEvaluationV11Schema]
    dealer_distribution: dict[str, float]
    explanation: DecisionExplanationSchema
    calculation_method: Literal["exact_combinatorial", "hybrid_exact_and_monte_carlo", "monte_carlo"]
    simulation_count: int | None = None
    seed: int | None = None
    uncertainty: UncertaintySummarySchema | None = None
    ev_formula: str
    ev_basis_note: str
    remaining_cards_count: int
    remaining_rank_counts: dict[str, int]
    assumptions_and_limits: list[str]

