"""Playing card data model and value utilities."""

from dataclasses import dataclass

from app.engine.enums import Rank, Suit

_NUMERIC_RANK_VALUES: dict[Rank, int] = {
    Rank.TWO: 2,
    Rank.THREE: 3,
    Rank.FOUR: 4,
    Rank.FIVE: 5,
    Rank.SIX: 6,
    Rank.SEVEN: 7,
    Rank.EIGHT: 8,
    Rank.NINE: 9,
    Rank.TEN: 10,
    Rank.JACK: 10,
    Rank.QUEEN: 10,
    Rank.KING: 10,
}


@dataclass(frozen=True, slots=True)
class Card:
    """Immutable representation of a standard playing card.

    Attributes:
        rank: Card rank (A, 2-10, J, Q, K).
        suit: Card suit (Hearts, Diamonds, Clubs, Spades).
    """

    rank: Rank
    suit: Suit

    def __post_init__(self) -> None:
        if not isinstance(self.rank, Rank):
            raise TypeError(f"rank must be a Rank enum, got {type(self.rank).__name__}")
        if not isinstance(self.suit, Suit):
            raise TypeError(f"suit must be a Suit enum, got {type(self.suit).__name__}")

    @property
    def is_ace(self) -> bool:
        """Return True if the card is an Ace."""
        return self.rank is Rank.ACE

    @property
    def is_ten_value(self) -> bool:
        """Return True if the card has a point value of 10 (10, J, Q, K)."""
        return self.rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING)

    @property
    def possible_values(self) -> tuple[int, ...]:
        """Return all valid Blackjack point values for this card."""
        if self.is_ace:
            return (1, 11)
        return (_NUMERIC_RANK_VALUES[self.rank],)

    @property
    def base_value(self) -> int:
        """Return the primary point value (11 for Ace, 10 for face cards, face value otherwise)."""
        if self.is_ace:
            return 11
        return _NUMERIC_RANK_VALUES[self.rank]

    @property
    def min_value(self) -> int:
        """Return the minimum point value (1 for Ace, base_value otherwise)."""
        if self.is_ace:
            return 1
        return _NUMERIC_RANK_VALUES[self.rank]

    @property
    def hilo_value(self) -> int:
        """Return the standard Hi-Lo card counting tag (+1 for 2-6, 0 for 7-9, -1 for 10-A)."""
        if self.is_ace or self.is_ten_value:
            return -1
        if 2 <= _NUMERIC_RANK_VALUES[self.rank] <= 6:
            return 1
        return 0

    @property
    def code(self) -> str:
        """Return compact rank+suit-initial identifier (e.g. 'AS', '10H')."""
        return f"{self.rank.value}{self.suit.value[0]}"

    def to_dict(self) -> dict[str, str]:
        """Serialize card to a JSON-friendly dictionary."""
        return {"rank": self.rank.value, "suit": self.suit.value}

    def __str__(self) -> str:
        return f"{self.rank.value} of {self.suit.value}"
