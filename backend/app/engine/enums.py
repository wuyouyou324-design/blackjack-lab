"""Enumerations for Blackjack Lab core engine."""

from enum import Enum


class Suit(str, Enum):
    """Standard four suits of a 52-card playing deck."""

    HEARTS = "Hearts"
    DIAMONDS = "Diamonds"
    CLUBS = "Clubs"
    SPADES = "Spades"


class Rank(str, Enum):
    """Standard thirteen ranks of a 52-card playing deck."""

    ACE = "A"
    TWO = "2"
    THREE = "3"
    FOUR = "4"
    FIVE = "5"
    SIX = "6"
    SEVEN = "7"
    EIGHT = "8"
    NINE = "9"
    TEN = "10"
    JACK = "J"
    QUEEN = "Q"
    KING = "K"


class DealMode(str, Enum):
    """Visibility modes for dealt player cards."""

    FACE_UP = "face_up"
    FACE_DOWN = "face_down"


class GamePhase(str, Enum):
    """Lifecycle phases of a single Blackjack round."""

    NOT_STARTED = "not_started"
    PLAYER_TURN = "player_turn"
    DEALER_TURN = "dealer_turn"
    SETTLED = "settled"


class PlayerAction(str, Enum):
    """Actions a player may perform on an active hand."""

    HIT = "hit"
    STAND = "stand"
    DOUBLE_DOWN = "double_down"
    SPLIT = "split"


class HandOutcome(str, Enum):
    """Final settlement outcome for a single player hand."""

    NATURAL_BLACKJACK = "natural_blackjack"
    WIN = "win"
    LOSS = "loss"
    PUSH = "push"
    BUST = "bust"
