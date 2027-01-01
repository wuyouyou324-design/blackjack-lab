"""Dedicated information-isolation and anti-cheating tests for the ML environment."""

from __future__ import annotations

from app.engine.cards import Card
from app.engine.enums import PlayerAction, Rank, Suit
from app.ml.env import BlackjackEnv
from app.ml.observations import assert_no_hidden_card_leak
from app.ml.state_encoder import StateEncoder
from app.ml.types import EnvConfig
from app.research.ai_agents import create_ai_agent
from app.research.decision_model import DecisionRules, analyze_decision_v1_1


def _c(rank: str, suit: Suit = Suit.SPADES) -> Card:
    return Card(Rank(rank), suit)


def test_replacing_dealer_hole_card_under_peek_never_changes_observation() -> None:
    cfg = EnvConfig(num_decks=1, dealer_peek_for_blackjack=True, auto_reshuffle_shoe=False)
    encoder = StateEncoder()
    env_a = BlackjackEnv(cfg, seed=1)
    env_b = BlackjackEnv(cfg, seed=1)
    try:
        # Dealer upcard 10S, non-BJ hole card swapped: 2H vs 7C (Peek active)
        deck_a = [
            _c("9", Suit.CLUBS),
            _c("10", Suit.SPADES),
            _c("6", Suit.DIAMONDS),
            _c("2", Suit.HEARTS),
            _c("4", Suit.CLUBS),
            _c("8", Suit.SPADES),
        ]
        deck_b = [
            _c("9", Suit.CLUBS),
            _c("10", Suit.SPADES),
            _c("6", Suit.DIAMONDS),
            _c("7", Suit.CLUBS),
            _c("4", Suit.CLUBS),
            _c("8", Suit.SPADES),
        ]
        obs_a, _ = env_a.reset(options={"custom_cards": deck_a})
        obs_b, _ = env_b.reset(options={"custom_cards": deck_b})

        assert obs_a.dealer_hole_card_revealed is False
        assert obs_b.dealer_hole_card_revealed is False
        assert obs_a.action_mask == obs_b.action_mask
        assert encoder.encode_features(obs_a) == encoder.encode_features(obs_b)
        assert encoder.encode_tabular_key(obs_a) == encoder.encode_tabular_key(obs_b)
        assert encoder.state_fingerprint(obs_a) == encoder.state_fingerprint(obs_b)
        assert_no_hidden_card_leak(obs_a, env_a._game.get_public_state(viewer_id=cfg.player_id))
        assert_no_hidden_card_leak(obs_b, env_b._game.get_public_state(viewer_id=cfg.player_id))
    finally:
        env_a.close()
        env_b.close()


def test_replacing_dealer_hole_card_under_no_peek_never_changes_observation() -> None:
    cfg = EnvConfig(num_decks=1, dealer_peek_for_blackjack=False, auto_reshuffle_shoe=False)
    encoder = StateEncoder()
    env_a = BlackjackEnv(cfg, seed=2)
    env_b = BlackjackEnv(cfg, seed=2)
    try:
        # Under No-Peek, swapping 2H for Ace of Hearts (Natural BJ!) must still be invisible
        deck_a = [
            _c("10", Suit.CLUBS),
            _c("10", Suit.SPADES),
            _c("6", Suit.DIAMONDS),
            _c("2", Suit.HEARTS),
            _c("3", Suit.CLUBS),
        ]
        deck_b = [
            _c("10", Suit.CLUBS),
            _c("10", Suit.SPADES),
            _c("6", Suit.DIAMONDS),
            _c("A", Suit.HEARTS),
            _c("3", Suit.CLUBS),
        ]
        obs_a, _ = env_a.reset(options={"custom_cards": deck_a})
        obs_b, _ = env_b.reset(options={"custom_cards": deck_b})

        assert encoder.state_fingerprint(obs_a) == encoder.state_fingerprint(obs_b)
        assert obs_a.action_mask == obs_b.action_mask
        assert obs_a.visible_remaining_counts == obs_b.visible_remaining_counts
        assert obs_a.running_count == obs_b.running_count
        assert obs_a.true_count == obs_b.true_count
    finally:
        env_a.close()
        env_b.close()


def test_replacing_future_shoe_order_never_changes_observation_or_mask() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False)
    encoder = StateEncoder()
    env_a = BlackjackEnv(cfg, seed=3)
    env_b = BlackjackEnv(cfg, seed=3)
    try:
        prefix = [
            _c("8", Suit.CLUBS),
            _c("6", Suit.SPADES),
            _c("8", Suit.DIAMONDS),
            _c("10", Suit.HEARTS),
        ]
        tail_a = [_c("2", Suit.CLUBS), _c("3", Suit.CLUBS), _c("4", Suit.CLUBS), _c("5", Suit.CLUBS)]
        tail_b = [_c("K", Suit.HEARTS), _c("Q", Suit.DIAMONDS), _c("J", Suit.SPADES), _c("A", Suit.CLUBS)]

        obs_a, _ = env_a.reset(options={"custom_cards": prefix + tail_a})
        obs_b, _ = env_b.reset(options={"custom_cards": prefix + tail_b})

        assert encoder.state_fingerprint(obs_a) == encoder.state_fingerprint(obs_b)
        assert obs_a.action_mask == obs_b.action_mask
        assert obs_a.deck_remaining == obs_b.deck_remaining
        assert obs_a.visible_remaining_ratios == obs_b.visible_remaining_ratios
    finally:
        env_a.close()
        env_b.close()


def test_identical_public_information_produces_identical_encoding() -> None:
    cfg = EnvConfig(num_decks=6, auto_reshuffle_shoe=False)
    encoder = StateEncoder()
    env_a = BlackjackEnv(cfg, seed=10)
    env_b = BlackjackEnv(cfg, seed=99)
    try:
        cards = [
            _c("9", Suit.SPADES),
            _c("7", Suit.HEARTS),
            _c("4", Suit.CLUBS),
            _c("K", Suit.DIAMONDS),
            _c("5", Suit.SPADES),
        ]
        obs_a, _ = env_a.reset(options={"custom_cards": cards})
        obs_b, _ = env_b.reset(options={"custom_cards": cards})
        assert encoder.encode_features(obs_a) == encoder.encode_features(obs_b)
        assert encoder.encode_tabular_key(obs_a) == encoder.encode_tabular_key(obs_b)
        assert obs_a.action_mask == obs_b.action_mask
    finally:
        env_a.close()
        env_b.close()


def test_ai_agents_and_oracle_cannot_access_hidden_cards() -> None:
    cfg = EnvConfig(num_decks=1, dealer_peek_for_blackjack=True, auto_reshuffle_shoe=False)
    env_a = BlackjackEnv(cfg, seed=5)
    env_b = BlackjackEnv(cfg, seed=5)
    try:
        deck_a = [
            _c("10", Suit.CLUBS),
            _c("10", Suit.SPADES),
            _c("6", Suit.DIAMONDS),
            _c("2", Suit.HEARTS),
            _c("5", Suit.CLUBS),
        ]
        deck_b = [
            _c("10", Suit.CLUBS),
            _c("10", Suit.SPADES),
            _c("6", Suit.DIAMONDS),
            _c("9", Suit.DIAMONDS),
            _c("K", Suit.HEARTS),
        ]
        obs_a, _ = env_a.reset(options={"custom_cards": deck_a})
        obs_b, _ = env_b.reset(options={"custom_cards": deck_b})

        # Ensure EnvObservation carries no hidden cards or raw RNG/deck attributes
        for forbidden_attr in ("_deck", "deck", "_rng", "rng", "_game"):
            assert not hasattr(obs_a, forbidden_attr)

        for ai_type in ("basic_strategy", "ev_maximizer"):
            agent = create_ai_agent(ai_type)
            dec_a = agent.decide(obs_a.to_ai_observation())
            dec_b = agent.decide(obs_b.to_ai_observation())
            assert dec_a.chosen_action is dec_b.chosen_action
            assert dec_a.action_evs == dec_b.action_evs

        # Blackjack 1.1 Oracle only accepts visible player ranks + dealer upcard
        rules = DecisionRules(
            stand_on_soft_17=cfg.stand_on_soft_17,
            blackjack_payout_ratio=cfg.blackjack_payout_ratio,
            allow_double_after_split=cfg.allow_double_after_split,
            split_by_value=cfg.split_by_value,
            dealer_peek_for_blackjack=cfg.dealer_peek_for_blackjack,
        )
        res_a = analyze_decision_v1_1(
            player_cards=[cv.rank.value for cv in obs_a.hand_cards if cv.rank],
            dealer_upcard=obs_a.dealer_upcard.rank.value,  # type: ignore[union-attr]
            num_decks=1,
            rules=rules,
            seed=2026,
        )
        res_b = analyze_decision_v1_1(
            player_cards=[cv.rank.value for cv in obs_b.hand_cards if cv.rank],
            dealer_upcard=obs_b.dealer_upcard.rank.value,  # type: ignore[union-attr]
            num_decks=1,
            rules=rules,
            seed=2026,
        )
        assert res_a.action_ev == res_b.action_ev
        assert res_a.recommended_action == res_b.recommended_action
    finally:
        env_a.close()
        env_b.close()


def test_serialized_observation_never_contains_hidden_dealer_rank() -> None:
    cfg = EnvConfig(num_decks=1, auto_reshuffle_shoe=False)
    env = BlackjackEnv(cfg, seed=7)
    try:
        cards = [
            _c("5", Suit.CLUBS),
            _c("7", Suit.SPADES),
            _c("9", Suit.DIAMONDS),
            _c("Q", Suit.HEARTS),
        ]
        obs, _ = env.reset(options={"custom_cards": cards})
        payload = obs.to_dict()
        assert payload["dealer_cards"][1] == {"hidden": True}  # type: ignore[index]
        # Verify dealer hole card rank Q does not appear in visible_remaining_counts deductions
        assert obs.visible_remaining_counts[8] == 16  # 10-value count untouched
    finally:
        env.close()
