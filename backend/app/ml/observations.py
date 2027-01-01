"""Strictly viewer-isolated observation construction from `PublicGameState`."""

from __future__ import annotations

from collections.abc import Sequence

from app.engine.cards import Card
from app.engine.dealer import CardView
from app.engine.enums import GamePhase, PlayerAction
from app.engine.game import GameConfig, HandSettlement, PublicGameState
from app.engine.hand import Hand
from app.research.ai_agents import compute_legal_actions
from app.ml.types import (
    ACTION_TO_INDEX,
    MLEnvironmentError,
    NUM_ACTIONS,
    OBSERVATION_SCHEMA_VERSION,
    POINT_BUCKETS,
    POINT_TO_BUCKET_INDEX,
    EnvObservation,
)


def card_view_point_value(card_view: CardView) -> int | None:
    """Map a visible `CardView` to its Blackjack point bucket (2..10, 11 for Ace)."""
    if card_view.hidden or card_view.rank is None:
        return None
    rank_val = card_view.rank.value
    if rank_val == "A":
        return 11
    if rank_val in ("10", "J", "Q", "K"):
        return 10
    return int(rank_val)


def compute_visible_remaining_composition(
    num_decks: int,
    visible_cards: Sequence[CardView],
) -> tuple[tuple[int, ...], tuple[float, ...], int]:
    """Estimate remaining rank counts strictly from public `visible_cards`.

    Hidden cards (including the unrevealed dealer hole card) remain inside the unseen
    pool so no private information can leak through deck-composition features.
    """
    counts: list[int] = [
        16 * num_decks if point == 10 else 4 * num_decks for point in POINT_BUCKETS
    ]
    for cv in visible_cards:
        val = card_view_point_value(cv)
        if val is None:
            continue
        idx = POINT_TO_BUCKET_INDEX[val]
        if counts[idx] > 0:
            counts[idx] -= 1

    unseen_total = sum(counts)
    if unseen_total <= 0:
        # Defensive uniform-standard fallback if an extreme custom test deck over-depletes.
        ratios = tuple((16.0 / 52.0) if point == 10 else (4.0 / 52.0) for point in POINT_BUCKETS)
        return (tuple(counts), ratios, 0)

    ratios = tuple(c / unseen_total for c in counts)
    return (tuple(counts), ratios, unseen_total)


def build_action_mask(legal_actions: Sequence[PlayerAction]) -> tuple[bool, bool, bool, bool]:
    """Convert legal `PlayerAction`s into a fixed 4-element boolean mask."""
    mask = [False] * NUM_ACTIONS
    for action in legal_actions:
        mask[ACTION_TO_INDEX[action]] = True
    return (mask[0], mask[1], mask[2], mask[3])


def collect_visible_cards(
    public_state: PublicGameState,
    visible_history_cards: Sequence[Card],
) -> tuple[CardView, ...]:
    """Collect ONLY publicly visible cards from settled history and current `PublicGameState`."""
    collected: list[CardView] = [CardView.visible(card) for card in visible_history_cards]
    for dcv in public_state.dealer.cards:
        if not dcv.hidden and dcv.rank is not None and dcv.suit is not None:
            collected.append(CardView(hidden=False, rank=dcv.rank, suit=dcv.suit))
    for pv in public_state.players:
        for hv in pv.hands:
            for cv in hv.cards:
                if not cv.hidden and cv.rank is not None and cv.suit is not None:
                    collected.append(CardView(hidden=False, rank=cv.rank, suit=cv.suit))
    return tuple(collected)


def build_env_observation(
    public_state: PublicGameState,
    *,
    player_id: str,
    config: GameConfig,
    initial_bet: float,
    round_number: int,
    step_count: int,
    visible_history_cards: Sequence[Card] = (),
) -> EnvObservation:
    """Build a strictly viewer-isolated `EnvObservation` solely from `PublicGameState`."""
    player_view = next((p for p in public_state.players if p.player_id == player_id), None)
    if player_view is None:
        raise MLEnvironmentError(f"Player '{player_id}' not found in public game state.")

    dealer_cards = tuple(public_state.dealer.cards)
    dealer_upcard: CardView | None = dealer_cards[0] if dealer_cards else None
    dealer_upcard_value: int | None = (
        card_view_point_value(dealer_upcard) if dealer_upcard is not None else None
    )

    visible_cards = collect_visible_cards(public_state, visible_history_cards)
    effective_num_decks = max(1, public_state.num_decks)
    rem_counts, rem_ratios, unseen_count = compute_visible_remaining_composition(
        effective_num_decks, visible_cards
    )
    total_deck_cards = 52 * effective_num_decks
    deck_remaining_ratio = min(1.0, max(0.0, public_state.deck_remaining / total_deck_cards))

    # Select active hand during PLAYER_TURN, or first/last settled hand otherwise.
    active_hand_idx: int | None = None
    hand_view = None
    if public_state.phase is GamePhase.PLAYER_TURN and public_state.active_player_id == player_id:
        if (
            public_state.active_hand_index is not None
            and 0 <= public_state.active_hand_index < len(player_view.hands)
        ):
            active_hand_idx = public_state.active_hand_index
            hand_view = player_view.hands[active_hand_idx]
    elif player_view.hands:
        hand_view = player_view.hands[-1]

    settlements: list[HandSettlement] = [
        hv.settlement for hv in player_view.hands if hv.settlement is not None
    ]

    if hand_view is None:
        return EnvObservation(
            phase=public_state.phase,
            player_id=player_id,
            active_hand_index=active_hand_idx,
            hand_cards=(),
            hand_total=0,
            hand_is_soft=False,
            hand_is_bust=False,
            hand_is_natural_blackjack=False,
            hand_is_split_hand=False,
            hand_is_split_aces=False,
            hand_is_doubled=False,
            hand_is_stood=False,
            hand_card_count=0,
            is_pair=False,
            pair_value=None,
            pair_rank_label=None,
            dealer_upcard=dealer_upcard,
            dealer_upcard_value=dealer_upcard_value,
            dealer_hole_card_revealed=public_state.dealer.hole_card_revealed,
            dealer_cards=dealer_cards,
            legal_actions=(),
            action_mask=(False, False, False, False),
            visible_cards=visible_cards,
            visible_remaining_counts=rem_counts,
            visible_remaining_ratios=rem_ratios,
            unseen_card_count=unseen_count,
            deck_remaining=public_state.deck_remaining,
            total_deck_cards=total_deck_cards,
            deck_remaining_ratio=deck_remaining_ratio,
            running_count=public_state.running_count,
            true_count=public_state.true_count,
            num_decks=effective_num_decks,
            stand_on_soft_17=config.stand_on_soft_17,
            allow_double_after_split=config.allow_double_after_split,
            split_by_value=config.split_by_value,
            dealer_peek_for_blackjack=config.dealer_peek_for_blackjack,
            blackjack_payout_ratio=config.blackjack_payout_ratio,
            initial_bet=initial_bet,
            round_number=round_number,
            step_count=step_count,
            settlements=tuple(settlements),
            is_terminal=public_state.phase is GamePhase.SETTLED,
            observation_schema_version=OBSERVATION_SCHEMA_VERSION,
        )

    hand_cards = tuple(hand_view.cards)
    if any(cv.hidden or cv.rank is None or cv.suit is None for cv in hand_cards):
        raise MLEnvironmentError(
            f"Viewer '{player_id}' cannot see all cards in their own hand."
        )

    card_objs = [Card(cv.rank, cv.suit) for cv in hand_cards if cv.rank and cv.suit]
    hand_obj = Hand(
        card_objs,
        bet=hand_view.bet,
        is_split_hand=hand_view.is_split_hand,
        is_split_aces=hand_view.is_split_aces,
    )
    if hand_view.is_doubled:
        hand_obj._is_doubled = True
    if hand_view.is_stood:
        hand_obj._is_stood = True

    total, is_soft = hand_obj.evaluate()
    is_pair = hand_obj.can_split(
        allow_resplit=config.allow_resplit,
        by_value=config.split_by_value,
    )
    pair_value: int | None = None
    pair_rank_label: str | None = None
    if is_pair and len(card_objs) == 2:
        first_card = card_objs[0]
        pair_value = first_card.base_value
        pair_rank_label = "A" if first_card.is_ace else ("10" if first_card.is_ten_value else first_card.rank.value)

    if public_state.phase is GamePhase.PLAYER_TURN and public_state.active_player_id == player_id:
        legal_actions = compute_legal_actions(hand_obj, config)
    else:
        legal_actions = ()

    action_mask = build_action_mask(legal_actions)

    return EnvObservation(
        phase=public_state.phase,
        player_id=player_id,
        active_hand_index=active_hand_idx,
        hand_cards=hand_cards,
        hand_total=total,
        hand_is_soft=is_soft,
        hand_is_bust=hand_obj.is_bust,
        hand_is_natural_blackjack=hand_obj.is_natural_blackjack,
        hand_is_split_hand=hand_obj.is_split_hand,
        hand_is_split_aces=hand_obj.is_split_aces,
        hand_is_doubled=hand_obj.is_doubled,
        hand_is_stood=hand_obj.is_stood,
        hand_card_count=len(card_objs),
        is_pair=is_pair,
        pair_value=pair_value,
        pair_rank_label=pair_rank_label,
        dealer_upcard=dealer_upcard,
        dealer_upcard_value=dealer_upcard_value,
        dealer_hole_card_revealed=public_state.dealer.hole_card_revealed,
        dealer_cards=dealer_cards,
        legal_actions=legal_actions,
        action_mask=action_mask,
        visible_cards=visible_cards,
        visible_remaining_counts=rem_counts,
        visible_remaining_ratios=rem_ratios,
        unseen_card_count=unseen_count,
        deck_remaining=public_state.deck_remaining,
        total_deck_cards=total_deck_cards,
        deck_remaining_ratio=deck_remaining_ratio,
        running_count=public_state.running_count,
        true_count=public_state.true_count,
        num_decks=effective_num_decks,
        stand_on_soft_17=config.stand_on_soft_17,
        allow_double_after_split=config.allow_double_after_split,
        split_by_value=config.split_by_value,
        dealer_peek_for_blackjack=config.dealer_peek_for_blackjack,
        blackjack_payout_ratio=config.blackjack_payout_ratio,
        initial_bet=initial_bet,
        round_number=round_number,
        step_count=step_count,
        settlements=tuple(settlements),
        is_terminal=public_state.phase is GamePhase.SETTLED,
        observation_schema_version=OBSERVATION_SCHEMA_VERSION,
    )


def assert_no_hidden_card_leak(
    observation: EnvObservation,
    public_state: PublicGameState,
) -> None:
    """Assert that unrevealed dealer cards are strictly masked and absent from visible_cards."""
    if not public_state.dealer.hole_card_revealed:
        for idx, cv in enumerate(observation.dealer_cards):
            if idx >= 1 and (not cv.hidden or cv.rank is not None or cv.suit is not None):
                raise AssertionError(
                    f"Hidden dealer card at index {idx} leaked into EnvObservation."
                )
        if observation.dealer_hole_card_revealed:
            raise AssertionError("Observation claims hole card is revealed while public state masks it.")
    # Verify observation dealer card count matches public state and no hidden card leaked
    if len(observation.dealer_cards) != len(public_state.dealer.cards):
        raise AssertionError("Dealer card count mismatch between EnvObservation and PublicGameState.")
    for cv in observation.visible_cards:
        if cv.hidden or cv.rank is None or cv.suit is None:
            raise AssertionError("Hidden placeholder leaked into visible_cards.")
