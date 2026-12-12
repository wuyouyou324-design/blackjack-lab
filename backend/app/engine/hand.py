"""Hand management, dynamic multi-Ace scoring, bust, and Blackjack evaluation."""

import math

from app.engine.cards import Card


class InvalidHandOperationError(Exception):
    """Raised when an invalid operation is attempted on a Hand."""


class Hand:
    """Represents a single Blackjack hand with dynamic Ace point evaluation.

    Tracks cards, bet amount, and hand-level flags (stood, doubled, split state).
    """

    def __init__(
        self,
        cards: list[Card] | None = None,
        bet: float = 0.0,
        *,
        is_split_hand: bool = False,
        is_split_aces: bool = False,
    ) -> None:
        """Initialize a Hand.

        Args:
            cards: Optional initial cards for the hand.
            bet: Wager assigned to this hand (must be >= 0).
            is_split_hand: True if this hand originated from a Split action.
            is_split_aces: True if this hand originated from splitting Aces.

        Raises:
            ValueError: If bet is negative.
            TypeError: If any initial card is not a Card instance.
        """
        if isinstance(bet, bool) or not isinstance(bet, (int, float)):
            raise TypeError(f"Hand bet must be numeric, got {type(bet).__name__}.")
        bet_val = float(bet)
        if not math.isfinite(bet_val) or bet_val < 0:
            raise ValueError(f"Hand bet must be finite and non-negative, got {bet}.")

        self._cards: list[Card] = []
        self._bet: float = bet_val
        self._is_split_hand: bool = is_split_hand
        self._is_split_aces: bool = is_split_aces
        self._is_doubled: bool = False
        self._is_stood: bool = False

        if cards is not None:
            for card in cards:
                self.add_card(card)

    @property
    def cards(self) -> tuple[Card, ...]:
        """Return an immutable tuple of cards currently in the hand."""
        return tuple(self._cards)

    @property
    def bet(self) -> float:
        """Return the current wager on this hand."""
        return self._bet

    @property
    def is_split_hand(self) -> bool:
        """Return True if this hand was created via Split."""
        return self._is_split_hand

    @property
    def is_split_aces(self) -> bool:
        """Return True if this hand was created by splitting a pair of Aces."""
        return self._is_split_aces

    @property
    def is_doubled(self) -> bool:
        """Return True if Double Down was executed on this hand."""
        return self._is_doubled

    @property
    def is_stood(self) -> bool:
        """Return True if the player stood on this hand."""
        return self._is_stood

    def add_card(self, card: Card) -> None:
        """Append a card to the hand.

        Raises:
            TypeError: If card is not a Card instance.
        """
        if not isinstance(card, Card):
            raise TypeError(f"Expected Card instance, got {type(card).__name__}")
        self._cards.append(card)

    def mark_stood(self) -> None:
        """Mark this hand as stood (no further actions allowed)."""
        self._is_stood = True

    def mark_doubled(self, *, allow_after_split: bool = True) -> None:
        """Double the hand's bet and mark it as doubled.

        Raises:
            InvalidHandOperationError: If the hand is not eligible to Double Down.
        """
        if not self.can_double_down(allow_after_split=allow_after_split):
            raise InvalidHandOperationError(
                "Double Down is only allowed on an eligible unfinished two-card hand."
            )
        self._bet *= 2.0
        self._is_doubled = True

    def evaluate(self) -> tuple[int, bool]:
        """Compute the optimal Blackjack point total and softness.

        All Aces start at 1. If at least one Ace is present and upgrading one
        Ace by +10 (to 11) does not exceed 21, that Ace is counted as 11 and
        the hand is considered soft. Upgrading two or more Aces to 11 always
        exceeds 21 (22+), so this general rule handles any number of Aces.

        Returns:
            A tuple (total, is_soft) where `total` is the best score and
            `is_soft` is True if an Ace is currently valued at 11.
        """
        min_total = sum(card.min_value for card in self._cards)
        ace_count = sum(1 for card in self._cards if card.is_ace)

        if ace_count > 0 and min_total + 10 <= 21:
            return (min_total + 10, True)
        return (min_total, False)

    @property
    def total(self) -> int:
        """Return the optimal Blackjack point total for this hand."""
        score, _ = self.evaluate()
        return score

    @property
    def is_soft(self) -> bool:
        """Return True if an Ace in this hand is currently counted as 11."""
        _, soft = self.evaluate()
        return soft

    @property
    def is_hard(self) -> bool:
        """Return True if no Ace in this hand is currently counted as 11."""
        return not self.is_soft

    @property
    def is_bust(self) -> bool:
        """Return True if the hand's total exceeds 21."""
        return self.total > 21

    @property
    def is_21(self) -> bool:
        """Return True if the hand's total equals 21."""
        return self.total == 21

    @property
    def is_natural_blackjack(self) -> bool:
        """Return True only for an unsplit initial 2-card hand totaling 21 (Ace + 10-value)."""
        return (
            not self._is_split_hand
            and len(self._cards) == 2
            and self.total == 21
        )

    @property
    def is_finished(self) -> bool:
        """Return True if no further player actions can be taken on this hand."""
        return (
            self._is_stood
            or self._is_doubled
            or self._is_split_aces
            or self.is_bust
            or self.is_21
        )

    def can_double_down(self, allow_after_split: bool = True) -> bool:
        """Return True if Double Down is legal for this hand."""
        if self.is_finished or len(self._cards) != 2:
            return False
        if self._is_split_hand and not allow_after_split:
            return False
        return True

    def can_split(self, *, allow_resplit: bool = False, by_value: bool = True) -> bool:
        """Return True if Split is legal for this hand.

        Args:
            allow_resplit: Whether splitting an already-split hand is allowed (False in v1.0).
            by_value: If True, cards with equal point value (e.g. K and Q) can split;
                if False, cards must share the exact same Rank.
        """
        if self.is_finished or len(self._cards) != 2:
            return False
        if self._is_split_hand and not allow_resplit:
            return False

        first, second = self._cards
        if by_value:
            return first.base_value == second.base_value
        return first.rank == second.rank

    def clone(self) -> "Hand":
        """Return an independent deep copy of this hand and its state flags."""
        copied = Hand(
            list(self._cards),
            bet=self._bet,
            is_split_hand=self._is_split_hand,
            is_split_aces=self._is_split_aces,
        )
        copied._is_doubled = self._is_doubled
        copied._is_stood = self._is_stood
        return copied

    def __len__(self) -> int:
        return len(self._cards)
