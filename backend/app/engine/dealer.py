"""Dealer hand state, S17 drawing rules, and hole-card visibility projection."""

from dataclasses import dataclass

from app.engine.cards import Card
from app.engine.deck import Deck
from app.engine.enums import Rank, Suit
from app.engine.hand import Hand


@dataclass(frozen=True, slots=True)
class CardView:
    """Public-safe representation of a single card.

    When `hidden` is True, `rank` and `suit` are strictly None so secret card
    data is never leaked in public state snapshots.
    """

    hidden: bool
    rank: Rank | None = None
    suit: Suit | None = None

    @classmethod
    def visible(cls, card: Card) -> "CardView":
        """Create a visible CardView exposing the card's rank and suit."""
        return cls(hidden=False, rank=card.rank, suit=card.suit)

    @classmethod
    def face_down(cls) -> "CardView":
        """Create a masked CardView with no rank or suit information."""
        return cls(hidden=True, rank=None, suit=None)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dictionary without leaking hidden data."""
        if self.hidden:
            return {"hidden": True}
        return {
            "hidden": False,
            "rank": self.rank.value if self.rank is not None else None,
            "suit": self.suit.value if self.suit is not None else None,
        }


@dataclass(frozen=True, slots=True)
class PublicDealerView:
    """Public-safe snapshot of the dealer's state."""

    cards: tuple[CardView, ...]
    hole_card_revealed: bool
    visible_total: int
    total: int | None
    is_soft: bool | None
    is_bust: bool | None
    is_natural_blackjack: bool | None

    def to_dict(self) -> dict[str, object]:
        """Serialize dealer view to a JSON-friendly dictionary."""
        return {
            "cards": [card.to_dict() for card in self.cards],
            "hole_card_revealed": self.hole_card_revealed,
            "visible_total": self.visible_total,
            "total": self.total,
            "is_soft": self.is_soft,
            "is_bust": self.is_bust,
            "is_natural_blackjack": self.is_natural_blackjack,
        }


class Dealer:
    """Manages the Blackjack dealer's hand, hole-card visibility, and hit/stand rules.

    Default v1.0 rule: Stand on all 17s (both Hard 17 and Soft 17).
    """

    def __init__(self, *, stand_on_soft_17: bool = True) -> None:
        """Initialize a Dealer with an empty hand.

        Args:
            stand_on_soft_17: If True (v1.0 default), dealer stands on Soft 17.
                Can be set to False in future variants (H17).
        """
        self._hand: Hand = Hand()
        self._hole_card_revealed: bool = False
        self._stand_on_soft_17: bool = stand_on_soft_17

    @property
    def hand(self) -> Hand:
        """Return the dealer's internal Hand (not for public API exposure)."""
        return self._hand

    @property
    def hole_card_revealed(self) -> bool:
        """Return True if the dealer's hole card has been revealed."""
        return self._hole_card_revealed

    @property
    def upcard(self) -> Card | None:
        """Return the dealer's initial face-up card if dealt."""
        cards = self._hand.cards
        return cards[0] if cards else None

    def reset(self) -> None:
        """Clear the dealer's hand and re-hide the hole card for a new round."""
        self._hand = Hand()
        self._hole_card_revealed = False

    def _snapshot(self) -> tuple[Hand, bool]:
        """Capture dealer hand and visibility flag for atomic rollback."""
        return (self._hand.clone(), self._hole_card_revealed)

    def _restore(self, snapshot: tuple[Hand, bool]) -> None:
        """Restore dealer hand and visibility flag from a captured snapshot."""
        hand_copy, hole_revealed = snapshot
        self._hand = hand_copy.clone()
        self._hole_card_revealed = hole_revealed

    def receive_card(self, card: Card) -> None:
        """Add a card to the dealer's hand."""
        self._hand.add_card(card)

    def reveal_hole_card(self) -> None:
        """Expose the dealer's hole card."""
        self._hole_card_revealed = True

    def should_hit(self) -> bool:
        """Determine whether the dealer must draw another card under current rules."""
        if self._hand.is_bust:
            return False

        total, is_soft = self._hand.evaluate()
        if total < 17:
            return True
        if total == 17 and is_soft and not self._stand_on_soft_17:
            return True
        return False

    def play_turn(self, deck: Deck) -> list[Card]:
        """Reveal the hole card and draw cards until reaching stand threshold or busting.

        Args:
            deck: Active deck to draw cards from.

        Returns:
            List of newly drawn cards during the dealer's turn.
        """
        self.reveal_hole_card()
        drawn: list[Card] = []
        while self.should_hit():
            card = deck.draw()
            self._hand.add_card(card)
            drawn.append(card)
        return drawn

    def get_public_view(self) -> PublicDealerView:
        """Build a public-safe view that masks the hole card until revealed."""
        cards = self._hand.cards
        if not cards:
            return PublicDealerView(
                cards=(),
                hole_card_revealed=self._hole_card_revealed,
                visible_total=0,
                total=0 if self._hole_card_revealed else None,
                is_soft=False if self._hole_card_revealed else None,
                is_bust=False if self._hole_card_revealed else None,
                is_natural_blackjack=False if self._hole_card_revealed else None,
            )

        if self._hole_card_revealed:
            card_views = tuple(CardView.visible(c) for c in cards)
            return PublicDealerView(
                cards=card_views,
                hole_card_revealed=True,
                visible_total=self._hand.total,
                total=self._hand.total,
                is_soft=self._hand.is_soft,
                is_bust=self._hand.is_bust,
                is_natural_blackjack=self._hand.is_natural_blackjack,
            )

        # Card index 0 is the face-up card; card index 1 (hole card) is masked.
        card_views_list: list[CardView] = [CardView.visible(cards[0])]
        for _ in cards[1:]:
            card_views_list.append(CardView.face_down())

        upcard_only_hand = Hand([cards[0]])
        return PublicDealerView(
            cards=tuple(card_views_list),
            hole_card_revealed=False,
            visible_total=upcard_only_hand.total,
            total=None,
            is_soft=None,
            is_bust=None,
            is_natural_blackjack=None,
        )
