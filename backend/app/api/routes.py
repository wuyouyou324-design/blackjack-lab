"""FastAPI routes bridging BlackjackGame public views and research simulations."""

import random

from fastapi import APIRouter, Header, HTTPException, Query, status

from app.api.schemas import (
    CreateGameRequest,
    CreateGameResponse,
    DecisionFeedbackSchema,
    GameStateResponse,
    MonteCarloRequest,
    MonteCarloResponse,
    PlayerActionRequest,
    PublicGameStateSchema,
    SpotAnalysisRequest,
    SpotAnalysisResponse,
    StartRoundRequest,
    StrategyAdviceRequest,
    StrategyAdviceSchema,
    StrategyMatrixResponse,
)
from app.api.store import GameSession, session_store
from app.engine.cards import Card
from app.engine.deck import Deck, EmptyDeckError, Shoe
from app.engine.enums import GamePhase, Rank, Suit
from app.engine.game import (
    BlackjackGame,
    GameConfig,
    GameStateError,
    InvalidActionError,
    InvalidBetError,
    InvalidPlayerError,
)
from app.engine.hand import Hand
from app.research.simulator import analyze_spot, estimate_action_ev_loss, run_monte_carlo
from app.research.strategy import export_strategy_matrix, recommend_action

router = APIRouter(prefix="/api", tags=["blackjack-lab"])


def _extract_bearer_token(authorization: str | None) -> str | None:
    if authorization is None:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization header must use 'Bearer <token>' format.",
        )
    return parts[1].strip()


def _get_session_or_404(game_id: str) -> GameSession:
    session = session_store.get(game_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Game session '{game_id}' was not found.",
        )
    return session


def _authorize_seat(session: GameSession, authorization: str | None) -> str:
    """Require a valid Bearer seat token and return its bound player_id."""
    token = _extract_bearer_token(authorization)
    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token is required for this operation.",
        )
    player_id = session.resolve_token(token)
    if player_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired seat token.",
        )
    return player_id


def _extract_active_hand_and_upcard(
    state_dict: dict[str, object],
    viewer_id: str | None,
) -> tuple[Hand, Card, list[str]] | None:
    if viewer_id is None:
        return None
    if state_dict["phase"] != GamePhase.PLAYER_TURN.value:
        return None
    if state_dict["active_player_id"] != viewer_id:
        return None

    active_hand_idx = state_dict["active_hand_index"]
    if not isinstance(active_hand_idx, int):
        return None

    dealer_view = state_dict["dealer"]
    if not isinstance(dealer_view, dict):
        return None
    dealer_cards = dealer_view.get("cards")
    if not isinstance(dealer_cards, list) or not dealer_cards:
        return None
    upcard_data = dealer_cards[0]
    if not isinstance(upcard_data, dict) or upcard_data.get("hidden"):
        return None

    upcard = Card(rank=Rank(upcard_data["rank"]), suit=Suit(upcard_data["suit"]))

    players = state_dict["players"]
    if not isinstance(players, list):
        return None
    viewer_player = next(
        (p for p in players if isinstance(p, dict) and p.get("player_id") == viewer_id),
        None,
    )
    if viewer_player is None:
        return None
    hands = viewer_player.get("hands")
    if not isinstance(hands, list) or active_hand_idx >= len(hands):
        return None
    hand_dict = hands[active_hand_idx]
    if not isinstance(hand_dict, dict):
        return None

    cards_data = hand_dict.get("cards")
    if not isinstance(cards_data, list) or any(
        not isinstance(c, dict) or c.get("hidden") for c in cards_data
    ):
        return None

    hand_cards = [Card(rank=Rank(c["rank"]), suit=Suit(c["suit"])) for c in cards_data]
    hand = Hand(
        hand_cards,
        bet=float(hand_dict.get("bet", 1.0)),
        is_split_hand=bool(hand_dict.get("is_split_hand", False)),
        is_split_aces=bool(hand_dict.get("is_split_aces", False)),
    )
    rank_labels = [c.rank.value for c in hand_cards]
    return (hand, upcard, rank_labels)


def _build_strategy_hint_for_viewer(
    game: BlackjackGame,
    state_dict: dict[str, object],
    viewer_id: str | None,
) -> StrategyAdviceSchema | None:
    """Compute a Basic Strategy hint only if the viewer owns the active hand."""
    extracted = _extract_active_hand_and_upcard(state_dict, viewer_id)
    if extracted is None:
        return None
    hand, upcard, _ = extracted
    decision = recommend_action(
        hand,
        upcard,
        stand_on_soft_17=game.config.stand_on_soft_17,
        allow_double_after_split=game.config.allow_double_after_split,
        allow_resplit=game.config.allow_resplit,
        split_by_value=game.config.split_by_value,
    )
    return StrategyAdviceSchema(**decision.to_dict())


@router.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint for backend supervision."""
    return {"status": "ok"}


@router.post("/games", response_model=CreateGameResponse, status_code=status.HTTP_201_CREATED)
def create_game(payload: CreateGameRequest) -> CreateGameResponse:
    """Create a new BlackjackGame session with configured Shoe/Deck and visibility rules."""
    rng = random.Random(payload.seed) if payload.seed is not None else random.Random()
    if payload.num_decks > 1:
        deck: Deck = Shoe(
            num_decks=payload.num_decks,
            penetration=payload.penetration,
            rng=rng,
            auto_shuffle=True,
        )
    else:
        deck = Deck(rng=rng, auto_shuffle=True)

    config = GameConfig(
        deal_mode=payload.deal_mode,
        stand_on_soft_17=payload.stand_on_soft_17,
        blackjack_payout_ratio=payload.blackjack_payout_ratio,
        allow_resplit=False,
        allow_double_after_split=payload.allow_double_after_split,
        split_by_value=payload.split_by_value,
        dealer_peek_for_blackjack=payload.dealer_peek_for_blackjack,
        num_decks=payload.num_decks,
        penetration=payload.penetration,
        auto_reshuffle_shoe=payload.auto_reshuffle_shoe,
    )

    try:
        game = BlackjackGame(player_ids=payload.player_ids, deck=deck, config=config)
        if payload.initial_bet is not None:
            game.start_round(payload.initial_bet)
    except (InvalidPlayerError, InvalidBetError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmptyDeckError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    session = session_store.create(game)
    initial_viewer = payload.player_ids[0] if len(payload.player_ids) == 1 else None
    state_dict = game.get_public_state(viewer_id=initial_viewer).to_dict()
    hint = _build_strategy_hint_for_viewer(game, state_dict, initial_viewer)

    return CreateGameResponse(
        game_id=session.game_id,
        seat_tokens=session.seat_tokens,
        state=PublicGameStateSchema(**state_dict),
        strategy_hint=hint,
    )


@router.get("/games/{game_id}", response_model=GameStateResponse)
def get_game_state(
    game_id: str,
    viewer_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> GameStateResponse:
    """Return PublicGameState strictly filtered by verified Bearer token identity."""
    session = _get_session_or_404(game_id)
    token = _extract_bearer_token(authorization)

    authorized_viewer_id: str | None = None
    if token is not None:
        token_player_id = session.resolve_token(token)
        if token_player_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired seat token.",
            )
        if viewer_id is not None and viewer_id != token_player_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Token does not authorize viewing the requested player perspective.",
            )
        authorized_viewer_id = token_player_id
    else:
        if viewer_id is not None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Seat Bearer token is required to request a player perspective.",
            )

    state_dict = session.game.get_public_state(viewer_id=authorized_viewer_id).to_dict()
    hint = _build_strategy_hint_for_viewer(session.game, state_dict, authorized_viewer_id)
    return GameStateResponse(
        game_id=session.game_id,
        state=PublicGameStateSchema(**state_dict),
        strategy_hint=hint,
    )


@router.post("/games/{game_id}/round", response_model=GameStateResponse)
def start_round(
    game_id: str,
    payload: StartRoundRequest,
    authorization: str | None = Header(default=None),
) -> GameStateResponse:
    """Start a new round on an existing table (requires valid seat token)."""
    session = _get_session_or_404(game_id)
    viewer_id = _authorize_seat(session, authorization)

    try:
        session.game.start_round(payload.bets)
    except (InvalidBetError, InvalidPlayerError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (GameStateError, EmptyDeckError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    state_dict = session.game.get_public_state(viewer_id=viewer_id).to_dict()
    hint = _build_strategy_hint_for_viewer(session.game, state_dict, viewer_id)
    return GameStateResponse(
        game_id=session.game_id,
        state=PublicGameStateSchema(**state_dict),
        strategy_hint=hint,
    )


@router.post("/games/{game_id}/actions", response_model=GameStateResponse)
def perform_player_action(
    game_id: str,
    payload: PlayerActionRequest,
    authorization: str | None = Header(default=None),
) -> GameStateResponse:
    """Execute a player action only when authenticated as the acting seat owner."""
    session = _get_session_or_404(game_id)
    token_player_id = _authorize_seat(session, authorization)

    if payload.player_id is not None and payload.player_id != token_player_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot execute actions on behalf of another player seat.",
        )

    pre_state_dict = session.game.get_public_state(viewer_id=token_player_id).to_dict()
    pre_context = _extract_active_hand_and_upcard(pre_state_dict, token_player_id)

    try:
        session.game.perform_action(payload.action, player_id=token_player_id)
    except InvalidActionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (GameStateError, EmptyDeckError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    feedback: DecisionFeedbackSchema | None = None
    if pre_context is not None:
        pre_hand, pre_upcard, pre_cards = pre_context
        decision = recommend_action(
            pre_hand,
            pre_upcard,
            stand_on_soft_17=session.game.config.stand_on_soft_17,
            allow_double_after_split=session.game.config.allow_double_after_split,
            allow_resplit=session.game.config.allow_resplit,
            split_by_value=session.game.config.split_by_value,
        )
        is_optimal = payload.action is decision.recommended_action
        ev_loss = (
            0.0
            if is_optimal
            else estimate_action_ev_loss(
                pre_hand,
                pre_upcard,
                chosen_action=payload.action,
                recommended_action=decision.recommended_action,
                num_decks=max(1, session.game.config.num_decks),
                stand_on_soft_17=session.game.config.stand_on_soft_17,
                blackjack_payout_ratio=session.game.config.blackjack_payout_ratio,
                allow_double_after_split=session.game.config.allow_double_after_split,
            )
        )
        feedback = DecisionFeedbackSchema(
            chosen_action=payload.action,
            recommended_action=decision.recommended_action,
            is_optimal=is_optimal,
            hand_category=decision.hand_category,
            player_key=decision.player_key,
            dealer_upcard=decision.dealer_upcard,
            player_cards=pre_cards,
            estimated_ev_loss_percent=ev_loss,
            rationale=decision.rationale,
        )

    state_dict = session.game.get_public_state(viewer_id=token_player_id).to_dict()
    hint = _build_strategy_hint_for_viewer(session.game, state_dict, token_player_id)
    return GameStateResponse(
        game_id=session.game_id,
        state=PublicGameStateSchema(**state_dict),
        strategy_hint=hint,
        decision_feedback=feedback,
    )


@router.get("/research/strategy-matrix", response_model=StrategyMatrixResponse)
def get_strategy_matrix(
    stand_on_soft_17: bool = Query(default=True),
    allow_double_after_split: bool = Query(default=True),
) -> StrategyMatrixResponse:
    """Return complete Basic Strategy lookup tables for Hard, Soft, and Pair hands."""
    matrix = export_strategy_matrix(
        stand_on_soft_17=stand_on_soft_17,
        allow_double_after_split=allow_double_after_split,
    )
    return StrategyMatrixResponse(**matrix.to_dict())


@router.post("/research/strategy-advice", response_model=StrategyAdviceSchema)
def get_strategy_advice(payload: StrategyAdviceRequest) -> StrategyAdviceSchema:
    """Compute Basic Strategy recommendation for a custom hand and dealer upcard."""
    cards = [Card(rank=r, suit=Suit.SPADES) for r in payload.player_ranks]
    hand = Hand(cards, bet=1.0, is_split_hand=payload.is_split_hand)
    upcard = Card(rank=payload.dealer_upcard, suit=Suit.HEARTS)
    decision = recommend_action(
        hand,
        upcard,
        stand_on_soft_17=payload.stand_on_soft_17,
        allow_double_after_split=payload.allow_double_after_split,
    )
    return StrategyAdviceSchema(**decision.to_dict())


@router.post("/research/simulate", response_model=MonteCarloResponse)
def simulate_monte_carlo(payload: MonteCarloRequest) -> MonteCarloResponse:
    """Run a multi-trial Monte Carlo EV simulation over a configurable Shoe."""
    try:
        result = run_monte_carlo(
            num_trials=payload.num_trials,
            num_decks=payload.num_decks,
            penetration=payload.penetration,
            stand_on_soft_17=payload.stand_on_soft_17,
            blackjack_payout_ratio=payload.blackjack_payout_ratio,
            allow_double_after_split=payload.allow_double_after_split,
            strategy_mode=payload.strategy_mode,
            bet_unit=payload.bet_unit,
            seed=payload.seed,
            hilo_max_spread=payload.hilo_max_spread,
            initial_bankroll=payload.initial_bankroll,
            kelly_fraction=payload.kelly_fraction,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return MonteCarloResponse(**result.to_dict())


@router.post("/research/analyze-spot", response_model=SpotAnalysisResponse)
def analyze_conditional_spot(payload: SpotAnalysisRequest) -> SpotAnalysisResponse:
    """Run conditional probability and per-action EV simulation for a specific hand vs upcard."""
    try:
        result = analyze_spot(
            player_ranks=payload.player_ranks,
            dealer_upcard_rank=payload.dealer_upcard_rank,
            num_decks=payload.num_decks,
            stand_on_soft_17=payload.stand_on_soft_17,
            blackjack_payout_ratio=payload.blackjack_payout_ratio,
            allow_double_after_split=payload.allow_double_after_split,
            num_trials=payload.num_trials,
            seed=payload.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return SpotAnalysisResponse(**result.to_dict())
