"""Unit tests for playing cards (Card)."""

import pytest

from app.engine.cards import Card
from app.engine.enums import Rank, Suit


@pytest.mark.parametrize(
    ("rank", "expected_value"),
    [
        (Rank.TWO, 2),
        (Rank.THREE, 3),
        (Rank.FOUR, 4),
        (Rank.FIVE, 5),
        (Rank.SIX, 6),
        (Rank.SEVEN, 7),
        (Rank.EIGHT, 8),
        (Rank.NINE, 9),
        (Rank.TEN, 10),
    ],
)
def test_numeric_card_values(rank: Rank, expected_value: int) -> None:
    card = Card(rank=rank, suit=Suit.HEARTS)
    assert card.base_value == expected_value
    assert card.min_value == expected_value
    assert card.possible_values == (expected_value,)
    assert not card.is_ace


@pytest.mark.parametrize("rank", [Rank.JACK, Rank.QUEEN, Rank.KING])
def test_face_cards_are_worth_ten(rank: Rank) -> None:
    card = Card(rank=rank, suit=Suit.SPADES)
    assert card.base_value == 10
    assert card.min_value == 10
    assert card.possible_values == (10,)
    assert card.is_ten_value
    assert not card.is_ace


def test_ace_supports_one_and_eleven() -> None:
    ace = Card(rank=Rank.ACE, suit=Suit.DIAMONDS)
    assert ace.is_ace
    assert not ace.is_ten_value
    assert ace.min_value == 1
    assert ace.base_value == 11
    assert ace.possible_values == (1, 11)


def test_card_string_and_code_representation() -> None:
    card = Card(rank=Rank.QUEEN, suit=Suit.CLUBS)
    assert str(card) == "Q of Clubs"
    assert card.code == "QC"
    assert card.to_dict() == {"rank": "Q", "suit": "Clubs"}

    ten_hearts = Card(rank=Rank.TEN, suit=Suit.HEARTS)
    assert str(ten_hearts) == "10 of Hearts"
    assert ten_hearts.code == "10H"


def test_card_equality_and_hashing() -> None:
    card_a = Card(rank=Rank.ACE, suit=Suit.SPADES)
    card_b = Card(rank=Rank.ACE, suit=Suit.SPADES)
    card_diff_suit = Card(rank=Rank.ACE, suit=Suit.HEARTS)
    card_diff_rank = Card(rank=Rank.KING, suit=Suit.SPADES)

    assert card_a == card_b
    assert hash(card_a) == hash(card_b)
    assert card_a != card_diff_suit
    assert card_a != card_diff_rank
    assert len({card_a, card_b, card_diff_suit, card_diff_rank}) == 3


def test_card_is_immutable_and_validates_types() -> None:
    card = Card(rank=Rank.FIVE, suit=Suit.CLUBS)
    with pytest.raises(AttributeError):
        card.rank = Rank.SIX  # type: ignore[misc]

    with pytest.raises(TypeError):
        Card(rank="A", suit=Suit.SPADES)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        Card(rank=Rank.ACE, suit="Spades")  # type: ignore[arg-type]
