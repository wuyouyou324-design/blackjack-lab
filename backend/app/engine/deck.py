"""Deck management: standard 52-card creation, deterministic shuffling, and drawing."""

from collections import deque
from collections.abc import Sequence
import random

from app.engine.cards import Card
from app.engine.enums import Rank, Suit


class EmptyDeckError(Exception):
    """Raised when attempting to draw from an exhausted deck."""


class InvalidDeckError(ValueError):
    """Raised when constructing a deck with invalid or duplicate cards."""


def create_standard_deck() -> list[Card]:
    """Create an ordered 52-card standard deck without Jokers."""
    return [Card(rank=rank, suit=suit) for suit in Suit for rank in Rank]


class Deck:
    """Single-deck shoe supporting dependency-injected RNG and controlled card order.

    Cards are drawn from the top (index 0) of the provided card sequence so that
    controlled test decks behave intuitively in FIFO order.
    """

    def __init__(
        self,
        cards: Sequence[Card] | None = None,
        rng: random.Random | None = None,
        auto_shuffle: bool = False,
        allow_duplicates: bool = False,
    ) -> None:
        """Initialize a Deck.

        Args:
            cards: Optional custom sequence of cards (top card first). Defaults to
                a fresh 52-card standard deck.
            rng: Optional random.Random instance for reproducible shuffling.
            auto_shuffle: If True, shuffle the deck immediately upon initialization.
            allow_duplicates: Whether duplicate cards are permitted in custom decks.

        Raises:
            InvalidDeckError: If custom cards contain invalid types or duplicates
                when allow_duplicates is False.
        """
        self._rng: random.Random = rng if rng is not None else random.Random()

        if cards is None:
            initial_cards = create_standard_deck()
        else:
            initial_cards = list(cards)
            for card in initial_cards:
                if not isinstance(card, Card):
                    raise InvalidDeckError(
                        f"Deck elements must be Card instances, got {type(card).__name__}"
                    )
            if not allow_duplicates and len(set(initial_cards)) != len(initial_cards):
                raise InvalidDeckError("Deck cannot contain duplicate cards.")

        self._cards: deque[Card] = deque(initial_cards)
        if auto_shuffle:
            self.shuffle()

    def shuffle(self) -> None:
        """Shuffle the remaining cards in place using the injected RNG."""
        card_list = list(self._cards)
        self._rng.shuffle(card_list)
        self._cards = deque(card_list)

    def draw(self) -> Card:
        """Draw and return the top card from the deck.

        Raises:
            EmptyDeckError: If no cards remain in the deck.
        """
        if not self._cards:
            raise EmptyDeckError("Cannot draw from an empty deck.")
        return self._cards.popleft()

    def draw_many(self, count: int) -> list[Card]:
        """Draw multiple cards atomically from the top of the deck.

        Raises:
            ValueError: If count is negative.
            EmptyDeckError: If fewer than `count` cards remain.
        """
        if count < 0:
            raise ValueError(f"Draw count must be non-negative, got {count}.")
        if len(self._cards) < count:
            raise EmptyDeckError(
                f"Cannot draw {count} cards; only {len(self._cards)} remaining."
            )
        return [self._cards.popleft() for _ in range(count)]

    @property
    def remaining(self) -> int:
        """Return the number of cards left in the deck."""
        return len(self._cards)

    @property
    def is_empty(self) -> bool:
        """Return True if no cards remain in the deck."""
        return len(self._cards) == 0

    def peek_cards(self) -> tuple[Card, ...]:
        """Return an immutable snapshot of remaining cards in draw order (for testing/inspection)."""
        return tuple(self._cards)

    def _restore_cards(self, cards: Sequence[Card]) -> None:
        """Restore remaining cards from a snapshot after an aborted operation."""
        self._cards = deque(cards)

    def __len__(self) -> int:
        return len(self._cards)


class Shoe(Deck):
    """Multi-deck Blackjack shoe with penetration tracking and cut-card reshuffling."""

    def __init__(
        self,
        num_decks: int = 6,
        *,
        penetration: float = 0.75,
        rng: random.Random | None = None,
        auto_shuffle: bool = True,
    ) -> None:
        """Initialize a multi-deck Shoe."""
        if num_decks < 1:
            raise ValueError(f"num_decks must be >= 1, got {num_decks}.")
        if not (0.0 < penetration <= 1.0):
            raise ValueError(f"penetration must be in (0.0, 1.0], got {penetration}.")

        self._num_decks: int = num_decks
        self._penetration: float = float(penetration)
        self._total_cards: int = 52 * num_decks

        shoe_cards: list[Card] = []
        for _ in range(num_decks):
            shoe_cards.extend(create_standard_deck())

        super().__init__(
            cards=shoe_cards,
            rng=rng,
            auto_shuffle=auto_shuffle,
            allow_duplicates=True,
        )

    @property
    def num_decks(self) -> int:
        """Return the number of standard decks in this shoe."""
        return self._num_decks

    @property
    def penetration(self) -> float:
        """Return the configured cut-card penetration ratio."""
        return self._penetration

    @property
    def total_cards(self) -> int:
        """Return total number of cards in a full shoe (52 * num_decks)."""
        return self._total_cards

    @property
    def cards_dealt(self) -> int:
        """Return the number of cards dealt since the last reshuffle."""
        return self._total_cards - len(self._cards)

    @property
    def cut_card_threshold(self) -> int:
        """Return the dealt-card count at which the cut card is reached."""
        return max(1, int(self._total_cards * self._penetration))

    @property
    def needs_reshuffle(self) -> bool:
        """Return True if the cut card has been reached or passed."""
        return self.cards_dealt >= self.cut_card_threshold

    def reshuffle(self) -> None:
        """Rebuild the full multi-deck shoe and shuffle all cards."""
        shoe_cards: list[Card] = []
        for _ in range(self._num_decks):
            shoe_cards.extend(create_standard_deck())
        self._cards = deque(shoe_cards)
        self.shuffle()

