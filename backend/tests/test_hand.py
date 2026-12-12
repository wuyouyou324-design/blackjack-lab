"""Unit tests for Hand scoring, Soft/Hard detection, Bust, and Blackjack rules."""

import pytest

from app.engine.cards import Card
from app.engine.enums import Rank, Suit
from app.engine.hand import Hand


def card(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def test_ace_plus_seven_is_soft_18() -> None:
    hand = Hand([card(Rank.ACE), card(Rank.SEVEN)])
    assert hand.total == 18
    assert hand.is_soft
    assert not hand.is_hard
    assert not hand.is_bust


def test_ace_plus_seven_plus_nine_is_hard_17() -> None:
    hand = Hand([card(Rank.ACE), card(Rank.SEVEN), card(Rank.NINE)])
    assert hand.total == 17
    assert hand.is_hard
    assert not hand.is_soft
    assert not hand.is_bust


def test_ace_plus_ace_is_soft_12() -> None:
    hand = Hand([card(Rank.ACE, Suit.SPADES), card(Rank.ACE, Suit.HEARTS)])
    assert hand.total == 12
    assert hand.is_soft


def test_ace_plus_ace_plus_nine_totals_21_with_soft_ace() -> None:
    hand = Hand([
        card(Rank.ACE, Suit.SPADES),
        card(Rank.ACE, Suit.HEARTS),
        card(Rank.NINE),
    ])
    assert hand.total == 21
    assert hand.is_21
    assert hand.is_soft
    assert not hand.is_natural_blackjack


def test_ace_plus_six_plus_nine_is_hard_16() -> None:
    hand = Hand([card(Rank.ACE), card(Rank.SIX), card(Rank.NINE)])
    assert hand.total == 16
    assert hand.is_hard


def test_multiple_aces_general_calculation() -> None:
    # A + A + A = 11 + 1 + 1 = Soft 13
    three_aces = Hand([
        card(Rank.ACE, Suit.SPADES),
        card(Rank.ACE, Suit.HEARTS),
        card(Rank.ACE, Suit.CLUBS),
    ])
    assert three_aces.total == 13
    assert three_aces.is_soft

    # A + A + A + A = 11 + 1 + 1 + 1 = Soft 14
    four_aces = Hand([
        card(Rank.ACE, Suit.SPADES),
        card(Rank.ACE, Suit.HEARTS),
        card(Rank.ACE, Suit.CLUBS),
        card(Rank.ACE, Suit.DIAMONDS),
    ])
    assert four_aces.total == 14
    assert four_aces.is_soft

    # A + A + A + 9 = 1 + 1 + 1 + 9 = Hard 12
    three_aces_nine = Hand([
        card(Rank.ACE, Suit.SPADES),
        card(Rank.ACE, Suit.HEARTS),
        card(Rank.ACE, Suit.CLUBS),
        card(Rank.NINE),
    ])
    assert three_aces_nine.total == 12
    assert three_aces_nine.is_hard

    # A + A + 9 + 10 = 1 + 1 + 9 + 10 = Hard 21
    hard_21_multi_ace = Hand([
        card(Rank.ACE, Suit.SPADES),
        card(Rank.ACE, Suit.HEARTS),
        card(Rank.NINE),
        card(Rank.TEN),
    ])
    assert hard_21_multi_ace.total == 21
    assert hard_21_multi_ace.is_hard


def test_bust_detection() -> None:
    hand = Hand([card(Rank.TEN), card(Rank.SEVEN), card(Rank.FIVE)])
    assert hand.total == 22
    assert hand.is_bust
    assert hand.is_finished

    ace_bust = Hand([card(Rank.ACE), card(Rank.TEN), card(Rank.NINE), card(Rank.TWO)])
    assert ace_bust.total == 22
    assert ace_bust.is_bust


@pytest.mark.parametrize("ten_rank", [Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING])
def test_natural_blackjack_with_two_initial_cards(ten_rank: Rank) -> None:
    hand = Hand([card(Rank.ACE), card(ten_rank)])
    assert hand.total == 21
    assert hand.is_natural_blackjack
    assert hand.is_21


def test_three_card_21_is_not_natural_blackjack() -> None:
    hand = Hand([card(Rank.SEVEN), card(Rank.SEVEN, Suit.HEARTS), card(Rank.SEVEN, Suit.CLUBS)])
    assert hand.total == 21
    assert hand.is_21
    assert not hand.is_natural_blackjack

    ace_three_card = Hand([card(Rank.ACE), card(Rank.FIVE), card(Rank.FIVE, Suit.HEARTS)])
    assert ace_three_card.total == 21
    assert ace_three_card.is_21
    assert not ace_three_card.is_natural_blackjack


def test_split_hand_21_is_not_natural_blackjack() -> None:
    split_hand = Hand(
        [card(Rank.ACE), card(Rank.KING)],
        is_split_hand=True,
        is_split_aces=True,
    )
    assert split_hand.total == 21
    assert split_hand.is_21
    assert not split_hand.is_natural_blackjack
    assert split_hand.is_finished


def test_hand_rejects_negative_bet_and_invalid_card() -> None:
    with pytest.raises(ValueError):
        Hand(bet=-10.0)

    hand = Hand()
    with pytest.raises(TypeError):
        hand.add_card("AS")  # type: ignore[arg-type]
