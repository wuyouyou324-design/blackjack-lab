"""Tests for Blackjack 1.1 EV Oracle adapter (`app.ml.oracle_agent`)."""

from __future__ import annotations

import pytest

from app.engine.cards import Card
from app.engine.enums import PlayerAction, Rank, Suit
from app.ml.env import BlackjackEnv
from app.ml.oracle_agent import Blackjack11Oracle, MODEL_FAMILY_ORACLE
from app.ml.types import EnvConfig
from app.research.decision_model import DecisionRules, analyze_decision_v1_1


def _card(rank: str, suit: Suit) -> Card:
    return Card(Rank(rank), suit)


def test_oracle_matches_standalone_decision_model_no_double_counting() -> None:
    cfg = EnvConfig(num_decks=1, stand_on_soft_17=True, allow_double_after_split=True, dealer_peek_for_blackjack=True)
    env = BlackjackEnv(cfg, seed=101)
    # Initial deal order: p1, d_up, p2, d_hole
    cards = [
        _card("10", Suit.SPADES),
        _card("6", Suit.CLUBS),
        _card("10", Suit.HEARTS),
        _card("K", Suit.DIAMONDS),
        _card("2", Suit.CLUBS),
        _card("3", Suit.SPADES),
    ]
    obs, _ = env.reset(options={"custom_cards": cards})
    oracle = Blackjack11Oracle(calculation_mode="auto", num_simulations=1000, seed=2026, use_cache=False)
    dec = oracle.decide_from_env_obs(obs)

    assert dec.model_family == MODEL_FAMILY_ORACLE
    standalone = analyze_decision_v1_1(
        player_cards=("10", "10"),
        dealer_upcard="6",
        num_decks=1,
        known_removed_cards=(),
        rules=DecisionRules(
            stand_on_soft_17=True,
            blackjack_payout_ratio=1.5,
            allow_double_after_split=True,
            allow_resplit=False,
            split_by_value=True,
            dealer_peek_for_blackjack=True,
        ),
        calculation_mode="auto",
        num_simulations=1000,
        seed=2026,
    )
    assert dec.action_evs["stand"] == pytest.approx(standalone.action_ev["stand"], abs=1e-9)
    assert dec.action_evs["double_down"] == pytest.approx(standalone.action_ev["double_down"], abs=1e-9)
    assert dec.action_methods["stand"] == "exact"
    assert dec.action_methods["double_down"] == "exact"
    assert dec.chosen_action.value == standalone.recommended_action
    env.close()


def test_oracle_is_invariant_to_hidden_dealer_hole_card() -> None:
    cfg = EnvConfig(num_decks=6, dealer_peek_for_blackjack=True)
    env_a = BlackjackEnv(cfg, seed=7)
    env_b = BlackjackEnv(cfg, seed=7)
    base = [
        _card("9", Suit.SPADES),
        _card("7", Suit.CLUBS),
        _card("7", Suit.HEARTS),
    ]
    tail = [_card("4", Suit.CLUBS), _card("5", Suit.SPADES), _card("2", Suit.DIAMONDS)]
    obs_a, _ = env_a.reset(options={"custom_cards": base + [_card("2", Suit.HEARTS)] + tail})
    obs_b, _ = env_b.reset(options={"custom_cards": base + [_card("K", Suit.DIAMONDS)] + tail})

    oracle = Blackjack11Oracle(calculation_mode="auto", num_simulations=800, seed=55, use_cache=False)
    dec_a = oracle.decide_from_env_obs(obs_a)
    dec_b = oracle.decide_from_env_obs(obs_b)

    assert dec_a.chosen_action == dec_b.chosen_action
    assert dec_a.action_evs == pytest.approx(dec_b.action_evs, abs=1e-12)
    env_a.close()
    env_b.close()


def test_oracle_masks_split_hand_and_adjusts_split_21_payout() -> None:
    cfg = EnvConfig(num_decks=1, allow_double_after_split=False, dealer_peek_for_blackjack=True)
    env = BlackjackEnv(cfg, seed=12)
    # Split Aces where first sub-hand draws a 10 -> 21 (NOT natural blackjack!)
    # Order: p1(A), d_up(5), p2(A), d_hole(9), s1(10), s2(4)
    cards = [
        _card("A", Suit.SPADES),
        _card("5", Suit.CLUBS),
        _card("A", Suit.HEARTS),
        _card("9", Suit.DIAMONDS),
        _card("10", Suit.CLUBS),
        _card("4", Suit.SPADES),
        _card("K", Suit.SPADES),
    ]
    obs, _ = env.reset(options={"custom_cards": cards})
    assert PlayerAction.SPLIT in obs.legal_actions

    oracle = Blackjack11Oracle(calculation_mode="auto", num_simulations=800, seed=99, use_cache=False)
    dec = oracle.decide_from_env_obs(obs)
    assert dec.action_methods["split"] == "exact"

    # Also test a non-Ace split hand with 8+8 -> split -> first hand gets 8 (no resplit, no DAS)
    env2 = BlackjackEnv(cfg, seed=12)
    cards2 = [
        _card("8", Suit.SPADES),
        _card("6", Suit.CLUBS),
        _card("8", Suit.HEARTS),
        _card("9", Suit.DIAMONDS),
        _card("8", Suit.CLUBS),
        _card("2", Suit.SPADES),
        _card("4", Suit.HEARTS),
        _card("5", Suit.DIAMONDS),
    ]
    obs2, _ = env2.reset(options={"custom_cards": cards2})
    obs_split, _, term, trunc, _ = env2.step(PlayerAction.SPLIT)
    assert not term and not trunc
    assert obs_split.hand_is_split_hand is True
    assert PlayerAction.SPLIT not in obs_split.legal_actions
    assert PlayerAction.DOUBLE_DOWN not in obs_split.legal_actions
    dec_split = oracle.decide_from_env_obs(obs_split)
    assert set(dec_split.action_evs.keys()) == {a.value for a in obs_split.legal_actions}
    assert any("Split sub-hand" in n for n in dec_split.notes)
    env.close()
    env2.close()


def test_oracle_rejects_unsupported_deck_count() -> None:
    cfg = EnvConfig(num_decks=4)
    env = BlackjackEnv(cfg, seed=1)
    obs, _ = env.reset(options={"skip_immediate_terminal": True})
    oracle = Blackjack11Oracle(num_simulations=500, seed=1)
    with pytest.raises(ValueError, match="num_decks"):
        oracle.decide_from_env_obs(obs)
    env.close()
