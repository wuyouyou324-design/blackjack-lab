"""Tests verifying BlackjackEnv rules match native BlackjackGame across edge cases."""

from __future__ import annotations

import math

import pytest

from app.engine.cards import Card
from app.engine.deck import Deck
from app.engine.enums import HandOutcome, PlayerAction, Rank, Suit
from app.engine.game import BlackjackGame
from app.ml.env import BlackjackEnv
from app.ml.types import EnvConfig, IllegalEnvActionError


def _c(rank: str, suit: Suit = Suit.SPADES) -> Card:
    return Card(Rank(rank), suit)


def _compare_with_engine(
    config: EnvConfig,
    cards: list[Card],
    actions: list[PlayerAction],
) -> tuple[float, list[HandOutcome]]:
    env = BlackjackEnv(config, seed=1)
    try:
        obs, info = env.reset(options={"custom_cards": cards})
        env_reward = 0.0
        if info["immediate_terminal"]:
            env_reward = float(info["reward_breakdown"]["reward_units"])  # type: ignore[index]
        else:
            for action in actions:
                obs, r, term, trunc, _i = env.step(action)
                assert not trunc
                env_reward += r
            assert term is True
        env_outcomes = [s.outcome for s in obs.settlements]
        env_remaining = obs.deck_remaining
    finally:
        env.close()

    deck = Deck(cards=cards, auto_shuffle=False, allow_duplicates=config.num_decks > 1)
    game = BlackjackGame(player_ids=[config.player_id], deck=deck, config=config.to_game_config())
    game.start_round({config.player_id: config.initial_bet})
    for action in actions:
        game.perform_action(action, player_id=config.player_id)
    settled = game.get_public_state(viewer_id=config.player_id)
    eng_reward = (
        sum(h.settlement.net_profit for h in settled.players[0].hands if h.settlement)
        / config.initial_bet
    )
    eng_outcomes = [h.settlement.outcome for h in settled.players[0].hands if h.settlement]

    assert math.isclose(env_reward, eng_reward, abs_tol=1e-9)
    assert env_outcomes == eng_outcomes
    assert env_remaining == settled.deck_remaining
    return (env_reward, env_outcomes)


def test_hit_stand_and_double_down_match_engine() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False)
    _compare_with_engine(
        cfg,
        [_c("9", Suit.CLUBS), _c("6", Suit.SPADES), _c("3", Suit.DIAMONDS), _c("10", Suit.HEARTS), _c("5", Suit.CLUBS), _c("8", Suit.SPADES)],
        [PlayerAction.HIT, PlayerAction.STAND],
    )
    _compare_with_engine(
        cfg,
        [_c("6", Suit.CLUBS), _c("5", Suit.SPADES), _c("5", Suit.DIAMONDS), _c("10", Suit.HEARTS), _c("10", Suit.CLUBS), _c("9", Suit.SPADES)],
        [PlayerAction.DOUBLE_DOWN],
    )


def test_s17_vs_h17_rules_match_engine() -> None:
    cards = [_c("10", Suit.CLUBS), _c("A", Suit.SPADES), _c("8", Suit.DIAMONDS), _c("6", Suit.HEARTS), _c("2", Suit.CLUBS)]
    r_s17, _ = _compare_with_engine(
        EnvConfig(num_decks=1, auto_reshuffle_shoe=False, stand_on_soft_17=True),
        cards,
        [PlayerAction.STAND],
    )
    r_h17, _ = _compare_with_engine(
        EnvConfig(num_decks=1, auto_reshuffle_shoe=False, stand_on_soft_17=False),
        cards,
        [PlayerAction.STAND],
    )
    # S17: dealer stays 17 vs player 18 -> +1.0; H17: dealer hits 2 -> 19 vs player 18 -> -1.0
    assert math.isclose(r_s17, 1.0, abs_tol=1e-9)
    assert math.isclose(r_h17, -1.0, abs_tol=1e-9)


def test_peek_vs_no_peek_match_engine() -> None:
    # Dealer has Natural BJ (A+K) vs player 11 (6+5)
    cards = [_c("6", Suit.CLUBS), _c("A", Suit.SPADES), _c("5", Suit.DIAMONDS), _c("K", Suit.HEARTS), _c("10", Suit.CLUBS)]
    cfg_peek = EnvConfig(num_decks=1, auto_reshuffle_shoe=False, dealer_peek_for_blackjack=True)
    r_peek, out_peek = _compare_with_engine(cfg_peek, cards, [])
    assert math.isclose(r_peek, -1.0, abs_tol=1e-9)
    assert out_peek == [HandOutcome.LOSS]

    cfg_no_peek = EnvConfig(num_decks=1, auto_reshuffle_shoe=False, dealer_peek_for_blackjack=False)
    r_no_peek, _ = _compare_with_engine(cfg_no_peek, cards, [PlayerAction.DOUBLE_DOWN])
    assert math.isclose(r_no_peek, -2.0, abs_tol=1e-9)


def test_split_das_no_das_and_no_resplit_rules() -> None:
    cards = [
        _c("8", Suit.CLUBS),
        _c("6", Suit.SPADES),
        _c("8", Suit.DIAMONDS),
        _c("10", Suit.HEARTS),
        _c("3", Suit.CLUBS),
        _c("8", Suit.HEARTS),
        _c("10", Suit.CLUBS),
        _c("10", Suit.DIAMONDS),
    ]
    _compare_with_engine(
        EnvConfig(num_decks=1, auto_reshuffle_shoe=False, allow_double_after_split=True),
        cards,
        [PlayerAction.SPLIT, PlayerAction.DOUBLE_DOWN, PlayerAction.STAND],
    )

    env_no_das = BlackjackEnv(
        EnvConfig(num_decks=1, auto_reshuffle_shoe=False, allow_double_after_split=False),
        seed=1,
    )
    try:
        env_no_das.reset(options={"custom_cards": cards})
        obs, _, _, _, _ = env_no_das.step(PlayerAction.SPLIT)
        assert PlayerAction.DOUBLE_DOWN not in obs.legal_actions
        assert PlayerAction.SPLIT not in obs.legal_actions  # No resplit
        with pytest.raises(IllegalEnvActionError):
            env_no_das.step(PlayerAction.DOUBLE_DOWN)
    finally:
        env_no_das.close()


def test_split_by_value_flag_propagates_to_legal_actions_and_basic_strategy_ai() -> None:
    cards = [
        _c("K", Suit.CLUBS),
        _c("6", Suit.SPADES),
        _c("Q", Suit.DIAMONDS),
        _c("10", Suit.HEARTS),
    ]
    env_true = BlackjackEnv(EnvConfig(num_decks=1, auto_reshuffle_shoe=False, split_by_value=True), seed=1)
    env_false = BlackjackEnv(EnvConfig(num_decks=1, auto_reshuffle_shoe=False, split_by_value=False), seed=1)
    try:
        obs_t, _ = env_true.reset(options={"custom_cards": cards})
        obs_f, _ = env_false.reset(options={"custom_cards": cards})
        assert PlayerAction.SPLIT in obs_t.legal_actions
        assert PlayerAction.SPLIT not in obs_f.legal_actions
        assert obs_t.to_ai_observation().split_by_value is True
        assert obs_f.to_ai_observation().split_by_value is False
    finally:
        env_true.close()
        env_false.close()


def test_split_aces_21_natural_bj_exhaustion_and_reshuffle() -> None:
    _compare_with_engine(
        EnvConfig(num_decks=1, auto_reshuffle_shoe=False),
        [_c("A", Suit.CLUBS), _c("6", Suit.SPADES), _c("A", Suit.DIAMONDS), _c("10", Suit.HEARTS), _c("10", Suit.CLUBS), _c("9", Suit.SPADES), _c("5", Suit.DIAMONDS)],
        [PlayerAction.SPLIT],
    )
    _compare_with_engine(
        EnvConfig(num_decks=1, auto_reshuffle_shoe=False),
        [_c("A", Suit.CLUBS), _c("6", Suit.SPADES), _c("K", Suit.DIAMONDS), _c("9", Suit.HEARTS)],
        [],
    )

    # Deck exhaustion
    env_ex = BlackjackEnv(EnvConfig(num_decks=1, auto_reshuffle_shoe=False), seed=3)
    try:
        env_ex.reset(
            options={
                "custom_cards": [
                    _c("5", Suit.CLUBS),
                    _c("6", Suit.SPADES),
                    _c("5", Suit.DIAMONDS),
                    _c("7", Suit.HEARTS),
                ]
            }
        )
        _, r, term, trunc, info = env_ex.step(PlayerAction.HIT)
        assert trunc is True and term is False and r == 0.0 and info["truncated_reason"] == "deck_exhausted"
    finally:
        env_ex.close()

    # Shoe reshuffle clears visible history
    env_sh = BlackjackEnv(EnvConfig(num_decks=1, penetration=0.2, auto_reshuffle_shoe=True), seed=42)
    saw_reshuffle = False
    try:
        for _ in range(12):
            obs, info = env_sh.reset()
            if info["reshuffled"]:
                saw_reshuffle = True
                # Only current round's 3 visible cards remain after reshuffle
                assert len(obs.visible_cards) == 3
            while not (info["terminated"] or info["truncated"]):
                _, _, term, trunc, info = env_sh.step(PlayerAction.STAND)
                if term or trunc:
                    break
        assert saw_reshuffle is True
    finally:
        env_sh.close()
