"""FastAPI routes bridging BlackjackGame public views, AI opponents, and research simulations."""

import math
import random

from fastapi import APIRouter, Header, HTTPException, Query, status

from app.api.schemas import (
    AIComparisonRequest,
    AIComparisonResponse,
    AIDecisionRecordSchema,
    AISimulateRequest,
    AISimulateResponse,
    AISimulateSeatStatSchema,
    CreateGameRequest,
    CreateGameResponse,
    DecisionAnalyzeRequest,
    DecisionAnalyzeResponse,
    DecisionFeedbackSchema,
    GameStateResponse,
    MonteCarloRequest,
    MonteCarloResponse,
    PlayerActionRequest,
    PublicGameStateSchema,
    SeatMetaSchema,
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
from app.engine.enums import GamePhase, HandOutcome, Rank, Suit
from app.engine.game import (
    BlackjackGame,
    GameConfig,
    GameStateError,
    InvalidActionError,
    InvalidBetError,
    InvalidPlayerError,
)
from app.engine.hand import Hand
from app.research.ai_agents import (
    AIDecisionRecord,
    BaseBlackjackAI,
    build_ai_observation_from_public_state,
    compare_ai_strategies,
    create_ai_agent,
    run_ai_round_in_game,
)
from app.research.decision_model import DecisionRules, analyze_decision_v1_1
from app.research.simulator import analyze_spot, estimate_action_ev_loss, run_monte_carlo
from app.research.strategy import export_strategy_matrix, recommend_action

router = APIRouter(prefix="/api", tags=["blackjack-lab"])

_MAX_AI_LOG_ENTRIES = 160

_DEFAULT_AI_LABELS: dict[str, str] = {
    "basic_strategy": "Basic Strategy AI",
    "ev_maximizer": "EV Maximizer AI",
    "random": "Random AI",
}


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


def _build_seat_meta(session: GameSession) -> list[SeatMetaSchema]:
    return [
        SeatMetaSchema(
            player_id=pid,
            seat_type=session.seat_types.get(pid, "human"),  # type: ignore[arg-type]
            name=session.seat_names.get(pid, pid),
        )
        for pid in session.game.player_ids
    ]


def _serialize_ai_logs(session: GameSession) -> list[AIDecisionRecordSchema]:
    return [AIDecisionRecordSchema(**rec.to_dict()) for rec in session.ai_decision_log[-60:]]


def _append_ai_logs(session: GameSession, records: list[AIDecisionRecord]) -> None:
    session.ai_decision_log.extend(records)
    if len(session.ai_decision_log) > _MAX_AI_LOG_ENTRIES:
        session.ai_decision_log = session.ai_decision_log[-_MAX_AI_LOG_ENTRIES:]


def _sync_visible_history_if_reshuffled(session: GameSession, current_remaining: int) -> None:
    if current_remaining > session.last_deck_remaining:
        for hist in session.visible_history_by_viewer.values():
            hist.clear()
    session.last_deck_remaining = current_remaining


def _record_settled_visible_cards(session: GameSession) -> None:
    if session.game.phase is not GamePhase.SETTLED:
        return
    for pid, hist in session.visible_history_by_viewer.items():
        view = session.game.get_public_state(viewer_id=pid)
        for dcv in view.dealer.cards:
            if not dcv.hidden and dcv.rank and dcv.suit:
                hist.append(Card(dcv.rank, dcv.suit))
        for pv in view.players:
            for hv in pv.hands:
                for cv in hv.cards:
                    if not cv.hidden and cv.rank and cv.suit:
                        hist.append(Card(cv.rank, cv.suit))


def _attach_round_outcomes_to_logs(session: GameSession) -> None:
    if session.game.phase is not GamePhase.SETTLED:
        return
    settled_state = session.game.get_public_state()
    seat_map = {p.player_id: p for p in settled_state.players}
    for rec in session.ai_decision_log:
        if rec.round_number != session.round_number:
            continue
        pv = seat_map.get(rec.player_id)
        if pv and pv.hands:
            target_hand = pv.hands[rec.hand_index] if rec.hand_index < len(pv.hands) else pv.hands[0]
            if target_hand.settlement is not None:
                rec.outcome = target_hand.settlement.outcome.value
                rec.net_profit = round(
                    sum(h.settlement.net_profit for h in pv.hands if h.settlement is not None),
                    2,
                )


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
    """Create a new BlackjackGame session supporting human and built-in AI seats."""
    rng = random.Random(payload.seed) if payload.seed is not None else random.Random()
    if payload.num_decks > 1 or payload.auto_reshuffle_shoe:
        deck: Deck = Shoe(
            num_decks=payload.num_decks,
            penetration=payload.penetration,
            rng=rng,
            auto_shuffle=True,
        )
    else:
        deck = Deck(rng=rng, auto_shuffle=True)

    seat_types: dict[str, str] = {}
    seat_names: dict[str, str] = {}
    ai_agents: dict[str, BaseBlackjackAI] = {}

    if payload.seat_configs:
        player_ids = [sc.player_id for sc in payload.seat_configs]
        if len(set(player_ids)) != len(player_ids):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Seat player_ids must be unique.",
            )
        for idx, sc in enumerate(payload.seat_configs):
            seat_types[sc.player_id] = sc.seat_type
            display_name = (
                sc.name.strip()
                if sc.name and sc.name.strip()
                else (_DEFAULT_AI_LABELS.get(sc.seat_type, sc.player_id))
            )
            seat_names[sc.player_id] = display_name
            if sc.seat_type != "human":
                ai_rng = random.Random(payload.seed + 100 + idx) if payload.seed is not None else random.Random()
                ai_agents[sc.player_id] = create_ai_agent(
                    sc.seat_type, name=display_name, rng=ai_rng
                )
    else:
        player_ids = payload.player_ids
        for pid in player_ids:
            seat_types[pid] = "human"
            seat_names[pid] = pid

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
        game = BlackjackGame(player_ids=player_ids, deck=deck, config=config)
        if payload.initial_bet is not None:
            game.start_round(payload.initial_bet)
    except (InvalidPlayerError, InvalidBetError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmptyDeckError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    session = session_store.create(
        game,
        seat_types=seat_types,
        seat_names=seat_names,
        ai_agents=ai_agents,
    )
    if game.phase is GamePhase.SETTLED:
        _record_settled_visible_cards(session)

    initial_viewer = player_ids[0] if len(player_ids) == 1 else None
    state_dict = game.get_public_state(viewer_id=initial_viewer).to_dict()
    hint = _build_strategy_hint_for_viewer(game, state_dict, initial_viewer)

    return CreateGameResponse(
        game_id=session.game_id,
        seat_tokens=session.seat_tokens,
        state=PublicGameStateSchema(**state_dict),
        strategy_hint=hint,
        seat_meta=_build_seat_meta(session),
        ai_decision_log=_serialize_ai_logs(session),
        round_number=session.round_number,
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
        seat_meta=_build_seat_meta(session),
        ai_decision_log=_serialize_ai_logs(session),
        round_number=session.round_number,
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

    session.round_number += 1
    post_rem = session.game.get_public_state().deck_remaining
    _sync_visible_history_if_reshuffled(session, post_rem)
    if session.game.phase is GamePhase.SETTLED:
        _record_settled_visible_cards(session)

    state_dict = session.game.get_public_state(viewer_id=viewer_id).to_dict()
    hint = _build_strategy_hint_for_viewer(session.game, state_dict, viewer_id)
    return GameStateResponse(
        game_id=session.game_id,
        state=PublicGameStateSchema(**state_dict),
        strategy_hint=hint,
        seat_meta=_build_seat_meta(session),
        ai_decision_log=_serialize_ai_logs(session),
        round_number=session.round_number,
    )


@router.post("/games/{game_id}/actions", response_model=GameStateResponse)
def perform_player_action(
    game_id: str,
    payload: PlayerActionRequest,
    authorization: str | None = Header(default=None),
) -> GameStateResponse:
    """Execute a human player action only when authenticated as the acting seat owner."""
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

    if session.game.phase is GamePhase.SETTLED:
        _attach_round_outcomes_to_logs(session)
        _record_settled_visible_cards(session)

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
        seat_meta=_build_seat_meta(session),
        ai_decision_log=_serialize_ai_logs(session),
        round_number=session.round_number,
    )


@router.post("/games/{game_id}/ai-step", response_model=GameStateResponse)
def step_ai_turn(
    game_id: str,
    authorization: str | None = Header(default=None),
) -> GameStateResponse:
    """Execute exactly one decision for the active AI-controlled seat using public state only."""
    session = _get_session_or_404(game_id)
    viewer_id = _authorize_seat(session, authorization)

    if session.game.phase is not GamePhase.PLAYER_TURN:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"No AI turn pending while game phase is '{session.game.phase.value}'.",
        )

    active_pid = session.game.active_player_id
    active_hand_idx = session.game.active_hand_index
    if active_pid is None or active_hand_idx is None or active_pid not in session.ai_agents:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Active seat '{active_pid}' is not an AI-controlled seat.",
        )

    agent = session.ai_agents[active_pid]
    ai_public = session.game.get_public_state(viewer_id=active_pid)
    history = session.visible_history_by_viewer.get(active_pid, ())
    obs = build_ai_observation_from_public_state(
        ai_public,
        ai_player_id=active_pid,
        ai_name=agent.name,
        config=session.game.config,
        visible_history_cards=history,
    )
    decision = agent.decide(obs)

    hand_cards_str = [c.rank.value for c in obs.hand.cards]
    hand_total, hand_soft = obs.hand.evaluate()

    try:
        session.game.perform_action(decision.chosen_action, player_id=active_pid)
    except (InvalidActionError, GameStateError, EmptyDeckError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    rec = AIDecisionRecord(
        round_number=session.round_number,
        player_id=active_pid,
        ai_name=agent.name,
        ai_type=agent.ai_type.value,
        hand_index=active_hand_idx,
        hand_cards=hand_cards_str,
        hand_total=hand_total,
        hand_is_soft=hand_soft,
        dealer_upcard=obs.dealer_upcard.rank.value,
        legal_actions=[a.value for a in decision.legal_actions],
        chosen_action=decision.chosen_action.value,
        rationale=decision.rationale,
        action_evs=decision.action_evs,
    )
    _append_ai_logs(session, [rec])

    if session.game.phase is GamePhase.SETTLED:
        _attach_round_outcomes_to_logs(session)
        _record_settled_visible_cards(session)

    state_dict = session.game.get_public_state(viewer_id=viewer_id).to_dict()
    hint = _build_strategy_hint_for_viewer(session.game, state_dict, viewer_id)
    return GameStateResponse(
        game_id=session.game_id,
        state=PublicGameStateSchema(**state_dict),
        strategy_hint=hint,
        seat_meta=_build_seat_meta(session),
        ai_decision_log=_serialize_ai_logs(session),
        round_number=session.round_number,
    )


@router.post("/games/{game_id}/ai-simulate", response_model=AISimulateResponse)
def simulate_ai_vs_ai_rounds(
    game_id: str,
    payload: AISimulateRequest,
    authorization: str | None = Header(default=None),
) -> AISimulateResponse:
    """Fast-simulate multiple rounds on an AI-only table strictly through BlackjackGame rules."""
    session = _get_session_or_404(game_id)
    viewer_id = _authorize_seat(session, authorization)

    if any(session.seat_types.get(pid, "human") == "human" for pid in session.game.player_ids):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch AI simulation requires all seats to be AI-controlled.",
        )

    # Finish current in-progress round if needed before starting batch loop
    if session.game.phase is GamePhase.PLAYER_TURN:
        while session.game.phase is GamePhase.PLAYER_TURN:
            active_pid = session.game.active_player_id
            active_hand_idx = session.game.active_hand_index
            if active_pid is None or active_hand_idx is None:
                break
            agent = session.ai_agents[active_pid]
            pub = session.game.get_public_state(viewer_id=active_pid)
            obs = build_ai_observation_from_public_state(
                pub,
                ai_player_id=active_pid,
                ai_name=agent.name,
                config=session.game.config,
                visible_history_cards=session.visible_history_by_viewer.get(active_pid, ()),
            )
            dec = agent.decide(obs)
            h_cards = [c.rank.value for c in obs.hand.cards]
            h_tot, h_soft = obs.hand.evaluate()
            try:
                session.game.perform_action(dec.chosen_action, player_id=active_pid)
            except EmptyDeckError:
                break
            _append_ai_logs(
                session,
                [
                    AIDecisionRecord(
                        round_number=session.round_number,
                        player_id=active_pid,
                        ai_name=agent.name,
                        ai_type=agent.ai_type.value,
                        hand_index=active_hand_idx,
                        hand_cards=h_cards,
                        hand_total=h_tot,
                        hand_is_soft=h_soft,
                        dealer_upcard=obs.dealer_upcard.rank.value,
                        legal_actions=[a.value for a in dec.legal_actions],
                        chosen_action=dec.chosen_action.value,
                        rationale=dec.rationale,
                        action_evs=dec.action_evs,
                    )
                ],
            )
        _attach_round_outcomes_to_logs(session)
        _record_settled_visible_cards(session)

    accum: dict[str, dict[str, float]] = {
        pid: {
            "rounds": 0,
            "hands": 0,
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "busts": 0,
            "blackjacks": 0,
            "net": 0.0,
            "wagered": 0.0,
            "mean_unit": 0.0,
            "m2_unit": 0.0,
        }
        for pid in session.game.player_ids
    }

    rounds_completed = 0
    stopped_reason: str | None = None

    for _ in range(payload.num_rounds):
        session.round_number += 1
        try:
            recs = run_ai_round_in_game(
                session.game,
                ai_agents=session.ai_agents,
                bets=payload.bet_amount,
                round_number=session.round_number,
                visible_history_by_viewer=session.visible_history_by_viewer,
            )
        except EmptyDeckError:
            session.round_number -= 1
            stopped_reason = "deck_exhausted"
            break

        post_rem = session.game.get_public_state().deck_remaining
        _sync_visible_history_if_reshuffled(session, post_rem)
        _append_ai_logs(session, recs)
        rounds_completed += 1

        settled = session.game.get_public_state()
        for pv in settled.players:
            st = accum[pv.player_id]
            st["rounds"] += 1
            round_net = 0.0
            for hv in pv.hands:
                if hv.settlement is None:
                    continue
                st["hands"] += 1
                st["wagered"] += hv.settlement.bet
                st["net"] += hv.settlement.net_profit
                round_net += hv.settlement.net_profit
                out = hv.settlement.outcome
                if out is HandOutcome.NATURAL_BLACKJACK:
                    st["blackjacks"] += 1
                    st["wins"] += 1
                elif out is HandOutcome.WIN:
                    st["wins"] += 1
                elif out is HandOutcome.PUSH:
                    st["pushes"] += 1
                elif out is HandOutcome.BUST:
                    st["busts"] += 1
                    st["losses"] += 1
                else:
                    st["losses"] += 1

            unit_net = round_net / payload.bet_amount
            delta = unit_net - st["mean_unit"]
            st["mean_unit"] += delta / st["rounds"]
            delta2 = unit_net - st["mean_unit"]
            st["m2_unit"] += delta * delta2

    seat_stats: list[AISimulateSeatStatSchema] = []
    for pid in session.game.player_ids:
        st = accum[pid]
        r_count = int(st["rounds"])
        h_count = int(st["hands"])
        var = st["m2_unit"] / max(1, r_count - 1)
        avg_ev = (st["net"] / (r_count * payload.bet_amount) * 100.0) if r_count > 0 else 0.0
        seat_stats.append(
            AISimulateSeatStatSchema(
                player_id=pid,
                ai_name=session.seat_names.get(pid, pid),
                ai_type=session.seat_types.get(pid, "unknown"),
                total_rounds=r_count,
                total_hands=h_count,
                wins=int(st["wins"]),
                losses=int(st["losses"]),
                pushes=int(st["pushes"]),
                busts=int(st["busts"]),
                blackjacks=int(st["blackjacks"]),
                win_rate=round(st["wins"] / max(1, h_count), 4),
                net_profit=round(st["net"], 2),
                total_wagered=round(st["wagered"], 2),
                avg_ev_percent=round(avg_ev, 4),
                std_dev_percent=round(math.sqrt(var) * 100.0, 4),
            )
        )

    state_dict = session.game.get_public_state(viewer_id=viewer_id).to_dict()
    return AISimulateResponse(
        game_id=session.game_id,
        rounds_completed=rounds_completed,
        stopped_reason=stopped_reason,
        state=PublicGameStateSchema(**state_dict),
        seat_meta=_build_seat_meta(session),
        ai_decision_log=_serialize_ai_logs(session),
        round_number=session.round_number,
        seat_stats=seat_stats,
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


@router.post("/research/compare-ai", response_model=AIComparisonResponse)
def compare_ai_strategies_endpoint(payload: AIComparisonRequest) -> AIComparisonResponse:
    """Run a fair paired comparison across Basic Strategy AI, EV Maximizer AI, and Random AI."""
    try:
        result = compare_ai_strategies(
            num_rounds=payload.num_rounds,
            num_decks=payload.num_decks,
            penetration=payload.penetration,
            stand_on_soft_17=payload.stand_on_soft_17,
            blackjack_payout_ratio=payload.blackjack_payout_ratio,
            allow_double_after_split=payload.allow_double_after_split,
            bet_unit=payload.bet_unit,
            seed=payload.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return AIComparisonResponse(**result.to_dict())


@router.post("/v1/decision/analyze", response_model=DecisionAnalyzeResponse)
@router.post("/research/decision-analyze", response_model=DecisionAnalyzeResponse)
def analyze_decision_v1_1_endpoint(payload: DecisionAnalyzeRequest) -> DecisionAnalyzeResponse:
    """Analyze a Blackjack spot using Blackjack 1.1 exact combinatorial & MC EV models."""
    rules = DecisionRules(
        stand_on_soft_17=payload.rules.stand_on_soft_17,
        blackjack_payout_ratio=payload.rules.blackjack_payout_ratio,
        allow_double_after_split=payload.rules.allow_double_after_split,
        allow_resplit=payload.rules.allow_resplit,
        split_by_value=payload.rules.split_by_value,
        dealer_peek_for_blackjack=payload.rules.dealer_peek_for_blackjack,
    )
    try:
        result = analyze_decision_v1_1(
            player_cards=payload.player_cards,
            dealer_upcard=payload.dealer_upcard,
            num_decks=payload.num_decks,
            known_removed_cards=payload.known_removed_cards,
            rules=rules,
            calculation_mode=payload.calculation_mode,
            num_simulations=payload.num_simulations,
            seed=payload.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return DecisionAnalyzeResponse(**result.to_dict())

