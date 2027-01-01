"""Tests for StateEncoder feature schema, bounds normalization, and TabularStateKey."""

from __future__ import annotations

import math

from app.engine.cards import Card
from app.engine.enums import PlayerAction, Rank, Suit
from app.ml.env import BlackjackEnv
from app.ml.state_encoder import (
    FEATURE_DIM,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    TABULAR_SCHEMA_VERSION,
    TABULAR_STATE_LIMITATIONS,
    StateEncoder,
)
from app.ml.types import EnvConfig


def _c(rank: str, suit: Suit = Suit.SPADES) -> Card:
    return Card(Rank(rank), suit)


def test_feature_schema_metadata_and_dimension() -> None:
    encoder = StateEncoder()
    meta = encoder.get_schema_metadata()
    assert meta["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert meta["tabular_schema_version"] == TABULAR_SCHEMA_VERSION
    assert meta["feature_dim"] == FEATURE_DIM == len(FEATURE_NAMES)
    assert len(TABULAR_STATE_LIMITATIONS) >= 3
    assert any("Markov" in note for note in TABULAR_STATE_LIMITATIONS)


def test_feature_values_normalized_and_rule_flags_accurate() -> None:
    cfg = EnvConfig(
        num_decks=6,
        stand_on_soft_17=False,
        allow_double_after_split=False,
        dealer_peek_for_blackjack=False,
        blackjack_payout_ratio=1.2,
        split_by_value=True,
    )
    env = BlackjackEnv(cfg, seed=1)
    encoder = StateEncoder()
    try:
        cards = [
            _c("A", Suit.CLUBS),
            _c("10", Suit.SPADES),
            _c("A", Suit.DIAMONDS),
            _c("5", Suit.HEARTS),
            _c("7", Suit.CLUBS),
            _c("8", Suit.DIAMONDS),
        ]
        obs, _ = env.reset(options={"custom_cards": cards})
        feats = encoder.encode_features(obs)
        encoder.validate_features(feats)
        by_name = dict(zip(FEATURE_NAMES, feats))

        assert by_name["is_soft"] == 1.0
        assert by_name["is_pair"] == 1.0
        assert math.isclose(by_name["pair_value_norm"], 1.0, abs_tol=1e-9)
        assert by_name["dealer_upcard_10"] == 1.0
        assert sum(by_name[f"dealer_upcard_{lbl}"] for lbl in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "A")) == 1.0
        assert by_name["legal_split"] == 1.0
        assert by_name["rule_stand_on_soft_17"] == 0.0
        assert by_name["rule_allow_double_after_split"] == 0.0
        assert by_name["rule_dealer_peek"] == 0.0
        assert math.isclose(by_name["rule_blackjack_payout_norm"], 0.2, abs_tol=1e-9)
        assert math.isclose(by_name["rule_num_decks_norm"], 6.0 / 8.0, abs_tol=1e-9)
        assert by_name["rule_split_by_value"] == 1.0
        rem_sum = sum(
            by_name[f"visible_rem_ratio_{lbl}"]
            for lbl in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "A")
        )
        assert math.isclose(rem_sum, 1.0, abs_tol=1e-9)
    finally:
        env.close()


def test_tabular_key_distinguishes_soft_pair_and_compression() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False)
    env_a = BlackjackEnv(cfg, seed=1)
    env_b = BlackjackEnv(cfg, seed=1)
    encoder = StateEncoder()
    try:
        # Both Hard 10 vs 6, different cards (6+4 vs 7+3) -> same TabularStateKey (lossy abstraction)
        cards_a = [_c("6", Suit.CLUBS), _c("6", Suit.SPADES), _c("4", Suit.DIAMONDS), _c("10", Suit.HEARTS)]
        cards_b = [_c("7", Suit.CLUBS), _c("6", Suit.SPADES), _c("3", Suit.DIAMONDS), _c("10", Suit.HEARTS)]
        obs_a, _ = env_a.reset(options={"custom_cards": cards_a})
        obs_b, _ = env_b.reset(options={"custom_cards": cards_b})
        key_a = encoder.encode_tabular_key(obs_a)
        key_b = encoder.encode_tabular_key(obs_b)
        assert key_a == key_b
        assert key_a.player_total == 10
        assert key_a.is_soft is False
        assert key_a.can_double is True
        assert key_a.can_split is False
        assert key_a.dealer_upcard == "6"
        assert key_a.to_string().startswith("H10|D1|P0|pair:none|up:6|tc:")

        # Visible remaining composition DOES differ between 6+4 and 7+3
        feats_a = dict(zip(FEATURE_NAMES, encoder.encode_features(obs_a)))
        feats_b = dict(zip(FEATURE_NAMES, encoder.encode_features(obs_b)))
        assert feats_a["visible_rem_ratio_6"] != feats_b["visible_rem_ratio_6"]
        assert feats_a["visible_rem_ratio_7"] != feats_b["visible_rem_ratio_7"]
    finally:
        env_a.close()
        env_b.close()


def test_split_hand_feature_updates_after_split() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False, allow_double_after_split=True)
    env = BlackjackEnv(cfg, seed=2)
    encoder = StateEncoder()
    try:
        cards = [
            _c("8", Suit.CLUBS),
            _c("6", Suit.SPADES),
            _c("8", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
            _c("3", Suit.CLUBS),
            _c("9", Suit.SPADES),
        ]
        env.reset(options={"custom_cards": cards})
        obs, _r, _term, _trunc, _i = env.step(PlayerAction.SPLIT)
        by_name = dict(zip(FEATURE_NAMES, encoder.encode_features(obs)))
        assert by_name["is_split_hand"] == 1.0
        assert by_name["legal_double_down"] == 1.0
        assert by_name["legal_split"] == 0.0
    finally:
        env.close()
