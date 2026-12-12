"""Core Blackjack game state machine, player actions, settlement, and public views."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

from app.engine.dealer import CardView, Dealer, PublicDealerView
from app.engine.deck import Deck, EmptyDeckError, Shoe
from app.engine.enums import DealMode, GamePhase, HandOutcome, PlayerAction
from app.engine.hand import Hand


class GameError(Exception):
    """Base exception for Blackjack game engine errors."""


class GameStateError(GameError):
    """Raised when an operation is invalid for the current game phase."""


class InvalidActionError(GameError):
    """Raised when a player attempts an illegal Blackjack action."""


class InvalidBetError(GameError):
    """Raised when a wager is missing, non-positive, or otherwise invalid."""


class InvalidPlayerError(GameError):
    """Raised when referencing an unknown or duplicate player ID."""


@dataclass(frozen=True, slots=True)
class GameConfig:
    """Configurable rules for a Blackjack table.

    Attributes:
        deal_mode: FACE_UP (public player hands) or FACE_DOWN (private player hands).
        stand_on_soft_17: Dealer stands on Soft 17 when True (v1.0 rule).
        blackjack_payout_ratio: Profit multiplier for Natural Blackjack (1.5 = 3:2).
        allow_resplit: Whether already-split hands may be split again (False in v1.0).
        allow_double_after_split: Whether non-Ace split hands may Double Down.
        split_by_value: Whether any two equal-value cards (e.g. K+Q) may split.
        dealer_peek_for_blackjack: Whether dealer checks for Natural Blackjack on A/10 upcard.
        num_decks: Number of decks when engine initializes its own Shoe/Deck (default 1).
        penetration: Cut-card penetration ratio when using a multi-deck Shoe.
        auto_reshuffle_shoe: Whether to automatically reshuffle a Shoe before a new round
            once the cut card is reached.
    """

    deal_mode: DealMode = DealMode.FACE_UP
    stand_on_soft_17: bool = True
    blackjack_payout_ratio: float = 1.5
    allow_resplit: bool = False
    allow_double_after_split: bool = True
    split_by_value: bool = True
    dealer_peek_for_blackjack: bool = True
    num_decks: int = 1
    penetration: float = 0.75
    auto_reshuffle_shoe: bool = False


@dataclass(frozen=True, slots=True)
class HandSettlement:
    """Settlement record for a single player hand."""

    outcome: HandOutcome
    bet: float
    payout: float
    net_profit: float

    def to_dict(self) -> dict[str, object]:
        """Serialize settlement record to a JSON-friendly dictionary."""
        return {
            "outcome": self.outcome.value,
            "bet": self.bet,
            "payout": self.payout,
            "net_profit": self.net_profit,
        }


@dataclass(frozen=True, slots=True)
class PublicHandView:
    """Public-safe projection of a player hand."""

    cards: tuple[CardView, ...]
    bet: float
    is_split_hand: bool
    is_split_aces: bool
    is_doubled: bool
    is_stood: bool
    total: int | None
    is_soft: bool | None
    is_bust: bool | None
    is_natural_blackjack: bool | None
    settlement: HandSettlement | None

    def to_dict(self) -> dict[str, object]:
        """Serialize hand view to a JSON-friendly dictionary."""
        return {
            "cards": [c.to_dict() for c in self.cards],
            "bet": self.bet,
            "is_split_hand": self.is_split_hand,
            "is_split_aces": self.is_split_aces,
            "is_doubled": self.is_doubled,
            "is_stood": self.is_stood,
            "total": self.total,
            "is_soft": self.is_soft,
            "is_bust": self.is_bust,
            "is_natural_blackjack": self.is_natural_blackjack,
            "settlement": self.settlement.to_dict() if self.settlement else None,
        }


@dataclass(frozen=True, slots=True)
class PublicPlayerView:
    """Public-safe projection of a player and all of their hands."""

    player_id: str
    hands: tuple[PublicHandView, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize player view to a JSON-friendly dictionary."""
        return {
            "player_id": self.player_id,
            "hands": [h.to_dict() for h in self.hands],
        }


@dataclass(frozen=True, slots=True)
class PublicGameState:
    """Complete public-safe snapshot of the game tailored to a specific viewer."""

    phase: GamePhase
    deal_mode: DealMode
    viewer_id: str | None
    active_player_id: str | None
    active_hand_index: int | None
    players: tuple[PublicPlayerView, ...]
    dealer: PublicDealerView
    deck_remaining: int
    num_decks: int = 1
    needs_reshuffle: bool = False
    running_count: int = 0
    true_count: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Serialize public game state to a JSON-friendly dictionary."""
        return {
            "phase": self.phase.value,
            "deal_mode": self.deal_mode.value,
            "viewer_id": self.viewer_id,
            "active_player_id": self.active_player_id,
            "active_hand_index": self.active_hand_index,
            "players": [p.to_dict() for p in self.players],
            "dealer": self.dealer.to_dict(),
            "deck_remaining": self.deck_remaining,
            "num_decks": self.num_decks,
            "needs_reshuffle": self.needs_reshuffle,
            "running_count": self.running_count,
            "true_count": self.true_count,
        }


class _PlayerSeat:
    """Internal mutable player seat state (never exposed directly)."""

    def __init__(self, player_id: str) -> None:
        self.player_id: str = player_id
        self.hands: list[Hand] = []
        self.settlements: list[HandSettlement | None] = []


class BlackjackGame:
    """Stateful Blackjack round engine separating private card data from public views."""

    def __init__(
        self,
        player_ids: Sequence[str] | None = None,
        deck: Deck | None = None,
        config: GameConfig | None = None,
    ) -> None:
        """Initialize a Blackjack game instance.

        Args:
            player_ids: Ordered sequence of player identifiers. Defaults to ("player_1",).
            deck: Optional Deck instance (supports deterministic test decks or seeded RNG).
            config: Optional GameConfig specifying table rules and visibility mode.

        Raises:
            InvalidPlayerError: If player_ids is empty, contains blank IDs, or has duplicates.
        """
        ids = list(player_ids) if player_ids is not None else ["player_1"]
        if not ids:
            raise InvalidPlayerError("At least one player is required.")
        if any(not isinstance(pid, str) or not pid.strip() for pid in ids):
            raise InvalidPlayerError("Player IDs must be non-empty strings.")
        if len(set(ids)) != len(ids):
            raise InvalidPlayerError("Player IDs must be unique.")

        self._config: GameConfig = config if config is not None else GameConfig()
        if deck is not None:
            self._deck: Deck = deck
        elif self._config.num_decks > 1:
            self._deck = Shoe(
                num_decks=self._config.num_decks,
                penetration=self._config.penetration,
                auto_shuffle=True,
            )
        else:
            self._deck = Deck(auto_shuffle=True)
        self._dealer: Dealer = Dealer(stand_on_soft_17=self._config.stand_on_soft_17)
        self._seats: list[_PlayerSeat] = [_PlayerSeat(pid) for pid in ids]
        self._seat_map: dict[str, _PlayerSeat] = {s.player_id: s for s in self._seats}

        self._phase: GamePhase = GamePhase.NOT_STARTED
        self._active_player_idx: int = 0
        self._active_hand_idx: int = 0
        self._history_dealer_rc: int = 0
        self._history_player_rc: dict[str, int] = {pid: 0 for pid in ids}

    @property
    def phase(self) -> GamePhase:
        """Return the current lifecycle phase of the game."""
        return self._phase

    @property
    def config(self) -> GameConfig:
        """Return the immutable game configuration."""
        return self._config

    @property
    def player_ids(self) -> tuple[str, ...]:
        """Return ordered tuple of registered player IDs."""
        return tuple(seat.player_id for seat in self._seats)

    @property
    def active_player_id(self) -> str | None:
        """Return the ID of the player currently acting, or None if not in PLAYER_TURN."""
        if self._phase is not GamePhase.PLAYER_TURN:
            return None
        return self._seats[self._active_player_idx].player_id

    @property
    def active_hand_index(self) -> int | None:
        """Return the index of the active hand for the active player, or None."""
        if self._phase is not GamePhase.PLAYER_TURN:
            return None
        return self._active_hand_idx

    def start_round(self, bets: Mapping[str, float] | float = 10.0) -> None:
        """Deal initial cards to all players and the dealer and begin the round.

        Args:
            bets: Either a single positive wager applied to all players, or a mapping
                of `{player_id: wager}` covering every registered player.

        Raises:
            GameStateError: If a round is currently in progress (not NOT_STARTED or SETTLED).
            InvalidBetError: If bets are invalid, missing a player, or <= 0.
            EmptyDeckError: If the deck lacks enough cards for the initial deal.
        """
        if self._phase not in (GamePhase.NOT_STARTED, GamePhase.SETTLED):
            raise GameStateError(
                f"Cannot start a new round while game phase is {self._phase.value}."
            )

        resolved_bets = self._resolve_bets(bets)
        cards_needed = 2 * (len(self._seats) + 1)
        will_reshuffle = (
            self._config.auto_reshuffle_shoe
            and isinstance(self._deck, Shoe)
            and (self._deck.needs_reshuffle or self._deck.remaining < cards_needed)
        )
        if will_reshuffle:
            self._deck.reshuffle()
            self._history_dealer_rc = 0
            self._history_player_rc = {seat.player_id: 0 for seat in self._seats}

        if self._deck.remaining < cards_needed:
            raise EmptyDeckError(
                f"Deck has {self._deck.remaining} cards, need {cards_needed} to start round."
            )

        if not will_reshuffle and self._phase is GamePhase.SETTLED:
            self._history_dealer_rc += sum(c.hilo_value for c in self._dealer.hand.cards)
            for seat in self._seats:
                self._history_player_rc[seat.player_id] += sum(
                    c.hilo_value for hand in seat.hands for c in hand.cards
                )

        self._dealer.reset()
        for seat in self._seats:
            seat.hands = [Hand(bet=resolved_bets[seat.player_id])]
            seat.settlements = [None]

        # Standard Blackjack dealing order: one card to each player, then dealer, twice.
        for _ in range(2):
            for seat in self._seats:
                seat.hands[0].add_card(self._deck.draw())
            self._dealer.receive_card(self._deck.draw())

        self._phase = GamePhase.PLAYER_TURN
        self._active_player_idx = 0
        self._active_hand_idx = 0

        # Check immediate dealer Natural Blackjack (when peek is enabled and upcard is A or 10-value).
        upcard = self._dealer.upcard
        if (
            self._config.dealer_peek_for_blackjack
            and upcard is not None
            and (upcard.is_ace or upcard.is_ten_value)
            and self._dealer.hand.is_natural_blackjack
        ):
            self._dealer.reveal_hole_card()
            self._settle_all_hands()
            return

        # Advance past any player whose initial hand is already finished (Natural Blackjack).
        self._advance_to_next_actionable_hand()

    def hit(self, player_id: str | None = None) -> None:
        """Execute a Hit action for the active hand."""
        self.perform_action(PlayerAction.HIT, player_id=player_id)

    def stand(self, player_id: str | None = None) -> None:
        """Execute a Stand action for the active hand."""
        self.perform_action(PlayerAction.STAND, player_id=player_id)

    def double_down(self, player_id: str | None = None) -> None:
        """Execute a Double Down action for the active hand."""
        self.perform_action(PlayerAction.DOUBLE_DOWN, player_id=player_id)

    def split(self, player_id: str | None = None) -> None:
        """Execute a Split action for the active hand."""
        self.perform_action(PlayerAction.SPLIT, player_id=player_id)

    def perform_action(
        self, action: PlayerAction, player_id: str | None = None
    ) -> None:
        """Validate and execute a player action on the current active hand.

        Args:
            action: PlayerAction to perform (HIT, STAND, DOUBLE_DOWN, SPLIT).
            player_id: Player ID performing the action. Optional only when there is
                a single player in the game.

        Raises:
            GameStateError: If the game is not currently in PLAYER_TURN.
            InvalidPlayerError: If player_id is unknown or missing in multi-player mode.
            InvalidActionError: If it is not the player's turn or the action is illegal.
            EmptyDeckError: If drawing a card fails due to an empty deck.
        """
        if self._phase is not GamePhase.PLAYER_TURN:
            raise GameStateError(
                f"Cannot perform player action while game phase is {self._phase.value}."
            )

        resolved_pid = self._resolve_acting_player_id(player_id)
        active_seat = self._seats[self._active_player_idx]
        if resolved_pid != active_seat.player_id:
            raise InvalidActionError(
                f"It is '{active_seat.player_id}'s turn, not '{resolved_pid}'."
            )

        hand = active_seat.hands[self._active_hand_idx]
        if hand.is_finished:
            raise InvalidActionError("Active hand is already finished.")

        deck_snapshot = self._deck.peek_cards()
        dealer_snapshot = self._dealer._snapshot()
        seats_snapshot = [
            ([h.clone() for h in seat.hands], list(seat.settlements))
            for seat in self._seats
        ]
        prev_phase = self._phase
        prev_player_idx = self._active_player_idx
        prev_hand_idx = self._active_hand_idx

        try:
            if action is PlayerAction.HIT:
                self._handle_hit(hand)
            elif action is PlayerAction.STAND:
                self._handle_stand(hand)
            elif action is PlayerAction.DOUBLE_DOWN:
                self._handle_double_down(hand)
            elif action is PlayerAction.SPLIT:
                self._handle_split(active_seat, self._active_hand_idx)
            else:
                raise InvalidActionError(f"Unsupported action: {action}")

            self._advance_to_next_actionable_hand()
        except EmptyDeckError:
            self._deck._restore_cards(deck_snapshot)
            self._dealer._restore(dealer_snapshot)
            for seat, (hands_copy, settlements_copy) in zip(self._seats, seats_snapshot):
                seat.hands = hands_copy
                seat.settlements = settlements_copy
            self._phase = prev_phase
            self._active_player_idx = prev_player_idx
            self._active_hand_idx = prev_hand_idx
            raise

    def get_public_state(self, viewer_id: str | None = None) -> PublicGameState:
        """Return an isolated public snapshot respecting Face-up/Face-down rules.

        Args:
            viewer_id: Identifier of the viewer requesting the state (or None for
                an anonymous/public observer).

        Raises:
            InvalidPlayerError: If viewer_id is provided but not a registered player.
        """
        if viewer_id is not None and viewer_id not in self._seat_map:
            raise InvalidPlayerError(f"Unknown viewer_id: '{viewer_id}'.")

        player_views = tuple(
            self._build_player_view(seat, viewer_id=viewer_id) for seat in self._seats
        )

        num_decks = (
            self._deck.num_decks
            if isinstance(self._deck, Shoe)
            else self._config.num_decks
        )
        needs_reshuffle = (
            self._deck.needs_reshuffle
            if isinstance(self._deck, Shoe)
            else self._deck.is_empty
        )

        running_count = self._compute_visible_running_count(viewer_id=viewer_id)
        decks_remaining = max(0.25, self._deck.remaining / 52.0)
        true_count = round(running_count / decks_remaining, 2)

        return PublicGameState(
            phase=self._phase,
            deal_mode=self._config.deal_mode,
            viewer_id=viewer_id,
            active_player_id=self.active_player_id,
            active_hand_index=self.active_hand_index,
            players=player_views,
            dealer=self._dealer.get_public_view(),
            deck_remaining=self._deck.remaining,
            num_decks=num_decks,
            needs_reshuffle=needs_reshuffle,
            running_count=running_count,
            true_count=true_count,
        )

    def _compute_visible_running_count(self, *, viewer_id: str | None) -> int:
        """Compute Hi-Lo running count strictly from cards visible to `viewer_id`."""
        rc = self._history_dealer_rc
        if self._dealer.hole_card_revealed:
            rc += sum(c.hilo_value for c in self._dealer.hand.cards)
        elif self._dealer.upcard is not None:
            rc += self._dealer.upcard.hilo_value

        for seat in self._seats:
            if self._config.deal_mode is DealMode.FACE_UP or viewer_id == seat.player_id:
                rc += self._history_player_rc[seat.player_id]
                rc += sum(c.hilo_value for hand in seat.hands for c in hand.cards)
        return rc

    def _resolve_bets(self, bets: Mapping[str, float] | float) -> dict[str, float]:
        if isinstance(bets, (int, float)) and not isinstance(bets, bool):
            amount = float(bets)
            if not math.isfinite(amount) or amount <= 0:
                raise InvalidBetError(f"Bet must be finite and positive, got {amount}.")
            return {seat.player_id: amount for seat in self._seats}

        if isinstance(bets, Mapping):
            unknown = set(bets.keys()) - set(self._seat_map.keys())
            if unknown:
                raise InvalidPlayerError(f"Unknown player(s) in bets: {sorted(unknown)}")
            missing = set(self._seat_map.keys()) - set(bets.keys())
            if missing:
                raise InvalidBetError(f"Missing bets for player(s): {sorted(missing)}")
            resolved: dict[str, float] = {}
            for pid, raw_amount in bets.items():
                if isinstance(raw_amount, bool) or not isinstance(raw_amount, (int, float)):
                    raise InvalidBetError(f"Bet for '{pid}' must be numeric.")
                amount = float(raw_amount)
                if not math.isfinite(amount) or amount <= 0:
                    raise InvalidBetError(
                        f"Bet for '{pid}' must be finite and positive, got {amount}."
                    )
                resolved[pid] = amount
            return resolved

        raise InvalidBetError("bets must be a positive number or a player-to-bet mapping.")

    def _resolve_acting_player_id(self, player_id: str | None) -> str:
        if player_id is None:
            if len(self._seats) == 1:
                return self._seats[0].player_id
            raise InvalidPlayerError(
                "player_id must be specified when multiple players are in the game."
            )
        if player_id not in self._seat_map:
            raise InvalidPlayerError(f"Unknown player_id: '{player_id}'.")
        return player_id

    def _handle_hit(self, hand: Hand) -> None:
        card = self._deck.draw()
        hand.add_card(card)

    def _handle_stand(self, hand: Hand) -> None:
        hand.mark_stood()

    def _handle_double_down(self, hand: Hand) -> None:
        if not hand.can_double_down(
            allow_after_split=self._config.allow_double_after_split
        ):
            raise InvalidActionError(
                "Double Down is only allowed on an eligible two-card hand."
            )
        # Draw before mutating hand bet/flags so EmptyDeckError leaves state untouched.
        card = self._deck.draw()
        hand.mark_doubled(allow_after_split=self._config.allow_double_after_split)
        hand.add_card(card)

    def _handle_split(self, seat: _PlayerSeat, hand_index: int) -> None:
        hand = seat.hands[hand_index]
        if not hand.can_split(
            allow_resplit=self._config.allow_resplit,
            by_value=self._config.split_by_value,
        ):
            raise InvalidActionError(
                "Split is only allowed on an eligible initial pair and cannot be resplit."
            )

        if self._deck.remaining < 2:
            raise EmptyDeckError(
                f"Cannot split; deck needs 2 cards but only has {self._deck.remaining}."
            )

        first_card, second_card = hand.cards
        splitting_aces = first_card.is_ace and second_card.is_ace

        draw_first = self._deck.draw()
        draw_second = self._deck.draw()

        hand_one = Hand(
            [first_card, draw_first],
            bet=hand.bet,
            is_split_hand=True,
            is_split_aces=splitting_aces,
        )
        hand_two = Hand(
            [second_card, draw_second],
            bet=hand.bet,
            is_split_hand=True,
            is_split_aces=splitting_aces,
        )

        seat.hands[hand_index : hand_index + 1] = [hand_one, hand_two]
        seat.settlements[hand_index : hand_index + 1] = [None, None]

    def _advance_to_next_actionable_hand(self) -> None:
        while self._active_player_idx < len(self._seats):
            seat = self._seats[self._active_player_idx]
            while self._active_hand_idx < len(seat.hands):
                if not seat.hands[self._active_hand_idx].is_finished:
                    return
                self._active_hand_idx += 1
            self._active_player_idx += 1
            self._active_hand_idx = 0

        self._run_dealer_turn_and_settle()

    def _run_dealer_turn_and_settle(self) -> None:
        prev_phase = self._phase
        self._phase = GamePhase.DEALER_TURN
        any_live_hand = any(
            not hand.is_bust and not hand.is_natural_blackjack
            for seat in self._seats
            for hand in seat.hands
        )
        try:
            if any_live_hand:
                self._dealer.play_turn(self._deck)
            else:
                self._dealer.reveal_hole_card()
        except EmptyDeckError:
            self._phase = prev_phase
            raise

        self._settle_all_hands()

    def _settle_all_hands(self) -> None:
        dealer_hand = self._dealer.hand
        dealer_total = dealer_hand.total
        dealer_bust = dealer_hand.is_bust
        dealer_blackjack = dealer_hand.is_natural_blackjack

        for seat in self._seats:
            settlements: list[HandSettlement | None] = []
            for hand in seat.hands:
                settlements.append(
                    self._evaluate_hand_settlement(
                        hand=hand,
                        dealer_total=dealer_total,
                        dealer_bust=dealer_bust,
                        dealer_blackjack=dealer_blackjack,
                    )
                )
            seat.settlements = settlements

        self._phase = GamePhase.SETTLED

    def _evaluate_hand_settlement(
        self,
        *,
        hand: Hand,
        dealer_total: int,
        dealer_bust: bool,
        dealer_blackjack: bool,
    ) -> HandSettlement:
        bet = hand.bet

        if hand.is_bust:
            outcome = HandOutcome.BUST
            payout = 0.0
        elif hand.is_natural_blackjack:
            if dealer_blackjack:
                outcome = HandOutcome.PUSH
                payout = bet
            else:
                outcome = HandOutcome.NATURAL_BLACKJACK
                payout = bet * (1.0 + self._config.blackjack_payout_ratio)
        elif dealer_blackjack:
            outcome = HandOutcome.LOSS
            payout = 0.0
        elif dealer_bust or hand.total > dealer_total:
            outcome = HandOutcome.WIN
            payout = bet * 2.0
        elif hand.total < dealer_total:
            outcome = HandOutcome.LOSS
            payout = 0.0
        else:
            outcome = HandOutcome.PUSH
            payout = bet

        return HandSettlement(
            outcome=outcome,
            bet=bet,
            payout=payout,
            net_profit=payout - bet,
        )

    def _build_player_view(
        self, seat: _PlayerSeat, *, viewer_id: str | None
    ) -> PublicPlayerView:
        can_see_cards = (
            self._config.deal_mode is DealMode.FACE_UP
            or viewer_id == seat.player_id
        )

        hand_views: list[PublicHandView] = []
        for idx, hand in enumerate(seat.hands):
            settlement = seat.settlements[idx] if idx < len(seat.settlements) else None
            if can_see_cards:
                card_views = tuple(CardView.visible(c) for c in hand.cards)
                hand_views.append(
                    PublicHandView(
                        cards=card_views,
                        bet=hand.bet,
                        is_split_hand=hand.is_split_hand,
                        is_split_aces=hand.is_split_aces,
                        is_doubled=hand.is_doubled,
                        is_stood=hand.is_stood,
                        total=hand.total,
                        is_soft=hand.is_soft,
                        is_bust=hand.is_bust,
                        is_natural_blackjack=hand.is_natural_blackjack,
                        settlement=settlement,
                    )
                )
            else:
                masked_cards = tuple(CardView.face_down() for _ in hand.cards)
                hand_views.append(
                    PublicHandView(
                        cards=masked_cards,
                        bet=hand.bet,
                        is_split_hand=hand.is_split_hand,
                        is_split_aces=hand.is_split_aces,
                        is_doubled=hand.is_doubled,
                        is_stood=hand.is_stood,
                        total=None,
                        is_soft=None,
                        is_bust=None,
                        is_natural_blackjack=None,
                        settlement=settlement,
                    )
                )

        return PublicPlayerView(
            player_id=seat.player_id,
            hands=tuple(hand_views),
        )
