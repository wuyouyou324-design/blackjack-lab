"""Unit tests for Dealer hit/stand rules and hole-card privacy."""

import pytest

from app.engine.cards import Card
from app.engine.dealer import Dealer
from app.engine.deck import Deck, EmptyDeckError
from app.engine.enums import Rank, Suit


def c(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def test_dealer_must_hit_on_16_or_less() -> None:
    dealer = Dealer()
    dealer.receive_card(c(Rank.TEN))
    dealer.receive_card(c(Rank.SIX))

    assert dealer.should_hit()
    drawn = dealer.play_turn(Deck(cards=[c(Rank.FIVE)]))
    assert len(drawn) == 1
    assert dealer.hand.total == 21
    assert not dealer.should_hit()


def test_dealer_must_stand_on_hard_17() -> None:
    dealer = Dealer()
    dealer.receive_card(c(Rank.TEN))
    dealer.receive_card(c(Rank.SEVEN))

    assert not dealer.should_hit()
    drawn = dealer.play_turn(Deck(cards=[c(Rank.TWO)]))
    assert drawn == []
    assert dealer.hand.total == 17


def test_dealer_must_stand_on_soft_17() -> None:
    dealer = Dealer()
    dealer.receive_card(c(Rank.ACE))
    dealer.receive_card(c(Rank.SIX))

    assert dealer.hand.total == 17
    assert dealer.hand.is_soft
    assert not dealer.should_hit()

    drawn = dealer.play_turn(Deck(cards=[c(Rank.FOUR)]))
    assert drawn == []
    assert dealer.hand.total == 17


def test_dealer_draws_repeatedly_until_reaching_17_or_more() -> None:
    dealer = Dealer()
    dealer.receive_card(c(Rank.TWO))
    dealer.receive_card(c(Rank.THREE))

    deck = Deck(cards=[
        c(Rank.FOUR),   # 9
        c(Rank.FIVE),   # 14
        c(Rank.TWO, Suit.HEARTS),   # 16
        c(Rank.TWO, Suit.CLUBS),    # 18 -> Stand
        c(Rank.KING),   # Should not be drawn
    ])
    drawn = dealer.play_turn(deck)

    assert len(drawn) == 4
    assert dealer.hand.total == 18
    assert deck.remaining == 1


def test_dealer_stops_immediately_upon_bust() -> None:
    dealer = Dealer()
    dealer.receive_card(c(Rank.TEN))
    dealer.receive_card(c(Rank.SIX))

    deck = Deck(cards=[
        c(Rank.KING),  # 26 -> Bust
        c(Rank.TWO),   # Must not be drawn
    ])
    drawn = dealer.play_turn(deck)

    assert len(drawn) == 1
    assert dealer.hand.is_bust
    assert dealer.hand.total == 26
    assert not dealer.should_hit()
    assert deck.remaining == 1


def test_dealer_soft_hand_converts_to_hard_and_continues_drawing_if_under_17() -> None:
    # A + 4 (Soft 15) -> draws 10 -> Hard 15 -> draws 3 -> Hard 18
    dealer = Dealer()
    dealer.receive_card(c(Rank.ACE))
    dealer.receive_card(c(Rank.FOUR))

    deck = Deck(cards=[c(Rank.TEN), c(Rank.THREE)])
    drawn = dealer.play_turn(deck)

    assert len(drawn) == 2
    assert dealer.hand.total == 18
    assert dealer.hand.is_hard


def test_hole_card_stays_hidden_in_public_view_until_revealed() -> None:
    dealer = Dealer()
    upcard = c(Rank.ACE, Suit.SPADES)
    hole_card = c(Rank.KING, Suit.HEARTS)
    dealer.receive_card(upcard)
    dealer.receive_card(hole_card)

    hidden_view = dealer.get_public_view()
    assert not hidden_view.hole_card_revealed
    assert len(hidden_view.cards) == 2
    assert hidden_view.cards[0].hidden is False
    assert hidden_view.cards[0].rank == Rank.ACE
    assert hidden_view.cards[0].suit == Suit.SPADES
    assert hidden_view.cards[1].hidden is True
    assert hidden_view.cards[1].rank is None
    assert hidden_view.cards[1].suit is None
    assert hidden_view.visible_total == 11
    assert hidden_view.total is None
    assert hidden_view.is_natural_blackjack is None
    assert hidden_view.to_dict()["cards"][1] == {"hidden": True}

    dealer.reveal_hole_card()
    revealed_view = dealer.get_public_view()
    assert revealed_view.hole_card_revealed
    assert revealed_view.cards[1].hidden is False
    assert revealed_view.cards[1].rank == Rank.KING
    assert revealed_view.cards[1].suit == Suit.HEARTS
    assert revealed_view.total == 21
    assert revealed_view.is_natural_blackjack is True


def test_dealer_raises_empty_deck_error_if_deck_exhausted() -> None:
    dealer = Dealer()
    dealer.receive_card(c(Rank.FIVE))
    dealer.receive_card(c(Rank.SIX))

    with pytest.raises(EmptyDeckError):
        dealer.play_turn(Deck(cards=[]))
