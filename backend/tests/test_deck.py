"""Unit tests for Deck creation, shuffling, and drawing."""

import random

import pytest

from app.engine.cards import Card
from app.engine.deck import Deck, EmptyDeckError, InvalidDeckError
from app.engine.enums import Rank, Suit


def test_standard_deck_has_52_unique_cards() -> None:
    deck = Deck()
    assert len(deck) == 52
    assert deck.remaining == 52
    assert not deck.is_empty

    drawn = [deck.draw() for _ in range(52)]
    assert len(drawn) == 52
    assert len(set(drawn)) == 52
    assert deck.remaining == 0
    assert deck.is_empty


def test_standard_deck_has_all_suits_and_ranks_without_jokers() -> None:
    deck = Deck()
    cards = deck.peek_cards()
    suits_present = {card.suit for card in cards}
    ranks_present = {card.rank for card in cards}

    assert suits_present == {Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS, Suit.SPADES}
    assert len(ranks_present) == 13
    assert ranks_present == set(Rank)


def test_drawing_decrements_remaining_count() -> None:
    deck = Deck()
    assert deck.remaining == 52
    deck.draw()
    assert deck.remaining == 51
    deck.draw_many(5)
    assert deck.remaining == 46


def test_drawing_from_empty_deck_raises_error_and_does_not_refill() -> None:
    deck = Deck()
    for _ in range(52):
        deck.draw()

    assert deck.remaining == 0
    with pytest.raises(EmptyDeckError):
        deck.draw()
    assert deck.remaining == 0


def test_draw_many_is_atomic_when_insufficient_cards() -> None:
    c1 = Card(Rank.ACE, Suit.SPADES)
    c2 = Card(Rank.KING, Suit.HEARTS)
    deck = Deck(cards=[c1, c2])

    with pytest.raises(EmptyDeckError):
        deck.draw_many(3)

    assert deck.remaining == 2
    assert deck.draw() == c1


def test_controlled_draw_order_for_testing() -> None:
    ordered = [
        Card(Rank.ACE, Suit.SPADES),
        Card(Rank.TEN, Suit.HEARTS),
        Card(Rank.SEVEN, Suit.CLUBS),
    ]
    deck = Deck(cards=ordered)

    assert deck.draw() == ordered[0]
    assert deck.draw() == ordered[1]
    assert deck.draw() == ordered[2]
    assert deck.is_empty


def test_shuffle_preserves_card_count_and_uniqueness() -> None:
    deck = Deck(rng=random.Random(42))
    original_set = set(deck.peek_cards())
    deck.shuffle()

    assert len(deck) == 52
    assert set(deck.peek_cards()) == original_set


def test_seeded_rng_produces_reproducible_shuffle() -> None:
    deck_a = Deck(rng=random.Random(12345), auto_shuffle=True)
    deck_b = Deck(rng=random.Random(12345), auto_shuffle=True)
    deck_c = Deck(rng=random.Random(99999), auto_shuffle=True)

    assert deck_a.peek_cards() == deck_b.peek_cards()
    assert deck_a.peek_cards() != deck_c.peek_cards()


def test_duplicate_cards_rejected_by_default() -> None:
    dup = Card(Rank.ACE, Suit.SPADES)
    with pytest.raises(InvalidDeckError):
        Deck(cards=[dup, dup])
