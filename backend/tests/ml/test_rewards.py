"""Tests for normalized rewards, raw settlement preservation, and split non-duplication."""

from __future__ import annotations

import math

from app.engine.cards import Card
from app.engine.enums import HandOutcome, PlayerAction, Rank, Suit
from app.ml.env import BlackjackEnv
from app.ml.rewards import verify_episode_reward_conservation
from app.ml.types import EnvConfig


def _c(rank: str, suit: Suit = Suit.SPADES) -> Card:
    return Card(Rank(rank), suit)


def test_natural_blackjack_reward_units_and_raw_settlement() -> None:
    cfg = EnvConfig(num_decks=1, initial_bet=50.0, blackjack_payout_ratio=1.5, auto_reshuffle_shoe=False)
    env = BlackjackEnv(cfg, seed=1)
    try:
        cards = [
            _c("A", Suit.CLUBS),
            _c("6", Suit.SPADES),
            _c("K", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
        ]
        obs, info = env.reset(options={"custom_cards": cards})
        assert info["terminated"] is True
        rb = info["reward_breakdown"]
        assert math.isclose(rb["reward_units"], 1.5, abs_tol=1e-9)  # type: ignore[index]
        assert math.isclose(rb["cumulative_net_profit"], 75.0, abs_tol=1e-9)  # type: ignore[index]
        assert obs.settlements[0].outcome is HandOutcome.NATURAL_BLACKJACK
        assert math.isclose(obs.settlements[0].payout, 125.0, abs_tol=1e-9)
    finally:
        env.close()


def test_double_down_win_and_loss_reward_scaling() -> None:
    cfg = EnvConfig(num_decks=1, initial_bet=20.0, auto_reshuffle_shoe=False)
    env = BlackjackEnv(cfg, seed=1)
    try:
        win_cards = [
            _c("6", Suit.CLUBS),
            _c("5", Suit.SPADES),
            _c("5", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
            _c("10", Suit.CLUBS),
            _c("9", Suit.SPADES),
        ]
        env.reset(options={"custom_cards": win_cards})
        obs, reward, term, _trunc, _i = env.step(PlayerAction.DOUBLE_DOWN)
        assert term is True
        assert math.isclose(reward, 2.0, abs_tol=1e-9)
        assert math.isclose(obs.settlements[0].net_profit, 40.0, abs_tol=1e-9)
        assert math.isclose(obs.settlements[0].bet, 40.0, abs_tol=1e-9)

        loss_cards = [
            _c("6", Suit.CLUBS),
            _c("7", Suit.SPADES),
            _c("5", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
            _c("2", Suit.CLUBS),
        ]
        env.reset(options={"custom_cards": loss_cards})
        obs2, reward2, term2, _trunc2, _i2 = env.step(PlayerAction.DOUBLE_DOWN)
        assert term2 is True
        assert math.isclose(reward2, -2.0, abs_tol=1e-9)
        assert math.isclose(obs2.settlements[0].net_profit, -40.0, abs_tol=1e-9)
    finally:
        env.close()


def test_split_mixed_and_doubled_rewards_never_double_count() -> None:
    cfg = EnvConfig(num_decks=1, initial_bet=10.0, allow_double_after_split=True, auto_reshuffle_shoe=False)
    env = BlackjackEnv(cfg, seed=1)
    try:
        # 8+8 vs 7 (hole 10 = 17):
        # hand1 gets 3 -> 11, double down gets 10 -> 21 (+20 net, +2.0 units)
        # hand2 gets 8 -> 16, stand loses to 17 (-10 net, -1.0 unit)
        # Total = +10 net = +1.0 unit
        cards = [
            _c("8", Suit.CLUBS),
            _c("7", Suit.SPADES),
            _c("8", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
            _c("3", Suit.CLUBS),
            _c("8", Suit.HEARTS),
            _c("10", Suit.CLUBS),
        ]
        env.reset(options={"custom_cards": cards})
        rewards: list[float] = []
        _, r1, term1, _, _ = env.step(PlayerAction.SPLIT)
        rewards.append(r1)
        assert not term1 and r1 == 0.0

        _, r2, term2, _, _ = env.step(PlayerAction.DOUBLE_DOWN)
        rewards.append(r2)
        assert not term2 and r2 == 0.0

        obs3, r3, term3, _, info3 = env.step(PlayerAction.STAND)
        rewards.append(r3)
        assert term3 is True
        assert len(obs3.settlements) == 2
        assert math.isclose(r3, 1.0, abs_tol=1e-9)
        assert verify_episode_reward_conservation(rewards, obs3.settlements, cfg.initial_bet)
        assert math.isclose(info3["reward_breakdown"]["total_wagered"], 30.0, abs_tol=1e-9)  # type: ignore[index]
    finally:
        env.close()


def test_split_aces_21_pays_one_to_one_not_natural_bj() -> None:
    cfg = EnvConfig(num_decks=1, initial_bet=100.0, blackjack_payout_ratio=1.5, auto_reshuffle_shoe=False)
    env = BlackjackEnv(cfg, seed=1)
    try:
        # Dealer gets 18 (9+9). Player splits A,A -> gets 10 (21, WIN +100) and 6 (17, LOSS -100) -> 0.0
        cards = [
            _c("A", Suit.CLUBS),
            _c("9", Suit.SPADES),
            _c("A", Suit.DIAMONDS),
            _c("9", Suit.HEARTS),
            _c("10", Suit.CLUBS),
            _c("6", Suit.CLUBS),
        ]
        env.reset(options={"custom_cards": cards})
        obs, reward, term, _trunc, _i = env.step(PlayerAction.SPLIT)
        assert term is True
        assert obs.settlements[0].outcome is HandOutcome.WIN
        assert obs.settlements[1].outcome is HandOutcome.LOSS
        assert math.isclose(reward, 0.0, abs_tol=1e-9)
        assert math.isclose(obs.settlements[0].net_profit, 100.0, abs_tol=1e-9)
    finally:
        env.close()
