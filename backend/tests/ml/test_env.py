"""Tests for BlackjackEnv lifecycle, actions, masks, truncation, and options."""

from __future__ import annotations

import pytest

from app.engine.cards import Card
from app.engine.enums import GamePhase, PlayerAction, Rank, Suit
from app.ml.env import BlackjackEnv
from app.ml.types import (
    ACTION_ORDER,
    EnvConfig,
    EpisodeNotActiveError,
    IllegalEnvActionError,
)


def _c(rank: str, suit: Suit = Suit.SPADES) -> Card:
    return Card(Rank(rank), suit)


def test_env_reset_step_and_tuple_unpacking() -> None:
    env = BlackjackEnv(EnvConfig(num_decks=6, penetration=0.75), seed=42)
    try:
        obs, info = env.reset()
        assert obs.phase is GamePhase.PLAYER_TURN or obs.is_terminal
        assert info["seed"] == 42
        assert len(env.encode_features()) == env.encoder.feature_dim
        if not info["terminated"]:
            next_obs, reward, terminated, truncated, step_info = env.step(PlayerAction.STAND)
            assert terminated is True
            assert truncated is False
            assert isinstance(reward, float)
            assert next_obs.is_terminal is True
            assert step_info["action_taken"] == "stand"
    finally:
        env.close()


def test_env_accepts_int_and_string_actions_and_rejects_illegal() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False)
    env = BlackjackEnv(cfg, seed=1)
    try:
        # Non-pair 9+7 vs 6: Hit/Stand/Double legal; Split illegal
        cards = [
            _c("9", Suit.CLUBS),
            _c("6", Suit.SPADES),
            _c("7", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
            _c("2", Suit.CLUBS),
            _c("3", Suit.HEARTS),
        ]
        obs, _ = env.reset(options={"custom_cards": cards})
        assert obs.action_mask == (True, True, True, False)
        with pytest.raises(IllegalEnvActionError):
            env.step(PlayerAction.SPLIT)
        with pytest.raises(IllegalEnvActionError):
            env.step(True)  # type: ignore[arg-type]
        with pytest.raises(IllegalEnvActionError):
            env.step(99)
        with pytest.raises(IllegalEnvActionError):
            env.step("surrender")

        # Hit via index 0 -> 3 cards, Double Down becomes illegal
        obs2, r2, term2, trunc2, _ = env.step(0)
        assert not term2 and not trunc2 and r2 == 0.0
        assert obs2.hand_card_count == 3
        assert obs2.action_mask == (True, True, False, False)
        with pytest.raises(IllegalEnvActionError):
            env.step("double_down")

        # Stand via string
        obs3, _r3, term3, _trunc3, _ = env.step("stand")
        assert term3 is True
        assert obs3.action_mask == (False, False, False, False)
        assert env.legal_actions() == ()
    finally:
        env.close()


def test_env_guards_step_before_reset_after_done_and_after_close() -> None:
    env = BlackjackEnv(EnvConfig(num_decks=1, auto_reshuffle_shoe=False), seed=7)
    with pytest.raises(EpisodeNotActiveError):
        env.step(PlayerAction.STAND)

    cards = [
        _c("10", Suit.CLUBS),
        _c("7", Suit.SPADES),
        _c("9", Suit.DIAMONDS),
        _c("10", Suit.HEARTS),
    ]
    env.reset(options={"custom_cards": cards})
    env.step(PlayerAction.STAND)
    with pytest.raises(EpisodeNotActiveError):
        env.step(PlayerAction.HIT)

    env.close()
    assert env.is_closed is True
    with pytest.raises(EpisodeNotActiveError):
        env.reset()
    with pytest.raises(EpisodeNotActiveError):
        env.get_observation()


def test_env_skip_immediate_terminal_tracks_skipped_rounds() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False, skip_immediate_terminal=True)
    env = BlackjackEnv(cfg, seed=11)
    try:
        # First round: player Natural BJ (A+K vs 6+9), second round: 9+7 vs 6+10 (active)
        cards = [
            _c("A", Suit.CLUBS),
            _c("6", Suit.SPADES),
            _c("K", Suit.DIAMONDS),
            _c("9", Suit.HEARTS),
            _c("9", Suit.CLUBS),
            _c("6", Suit.HEARTS),
            _c("7", Suit.DIAMONDS),
            _c("10", Suit.SPADES),
        ]
        obs, info = env.reset(options={"custom_cards": cards})
        assert obs.phase is GamePhase.PLAYER_TURN
        assert info["skipped_immediate_rounds"] == 1
        assert info["immediate_terminal"] is False
        assert obs.hand_total == 16
        # Prior settled round cards (4 cards) must now be visible history
        assert len(obs.visible_cards) == 4 + 2 + 1
    finally:
        env.close()


def test_env_max_steps_truncation() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False, max_steps_per_episode=1)
    env = BlackjackEnv(cfg, seed=9)
    try:
        cards = [
            _c("2", Suit.CLUBS),
            _c("6", Suit.SPADES),
            _c("3", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
            _c("2", Suit.HEARTS),
            _c("4", Suit.CLUBS),
        ]
        env.reset(options={"custom_cards": cards})
        _obs, reward, terminated, truncated, info = env.step(PlayerAction.HIT)
        assert terminated is False
        assert truncated is True
        assert reward == 0.0
        assert info["truncated_reason"] == "max_steps"
        assert env.episode_active is False
    finally:
        env.close()


def test_env_action_mask_matches_legal_actions_order() -> None:
    env = BlackjackEnv(EnvConfig(num_decks=2), seed=1234)
    try:
        for _ in range(30):
            _obs, info = env.reset()
            while not (info["terminated"] or info["truncated"]):
                mask = env.action_mask()
                legal = env.legal_actions()
                for idx, act in enumerate(ACTION_ORDER):
                    assert mask[idx] is (act in legal)
                _obs, _r, term, trunc, info = env.step(legal[0])
                if term or trunc:
                    break
    finally:
        env.close()
