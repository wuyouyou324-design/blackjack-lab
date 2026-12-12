"""Pydantic v2 request and response schemas aligned with BlackjackGame public state."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.engine.enums import DealMode, GamePhase, HandOutcome, PlayerAction, Rank, Suit
from app.engine.game import GameConfig

_DEFAULT_GAME_CONFIG = GameConfig()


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
    """API response wrapping PublicGameState with optional viewer-authorized strategy hint."""

    game_id: str
    state: PublicGameStateSchema
    strategy_hint: StrategyAdviceSchema | None = None
    decision_feedback: DecisionFeedbackSchema | None = None


class CreateGameRequest(BaseModel):
    """Request payload for creating a new Blackjack table session."""

    player_ids: list[str] = Field(default_factory=lambda: ["player_1"], min_length=1, max_length=4)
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


class StartRoundRequest(BaseModel):
    """Request payload for starting a new round on an existing table."""

    bets: float | dict[str, float] = 50.0


class PlayerActionRequest(BaseModel):
    """Request payload for executing a player action."""

    action: PlayerAction
    player_id: str | None = None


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
